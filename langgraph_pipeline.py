import os
import time
import json
import re
import threading
from typing import TypedDict, Dict
from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# --- Configuration ---
GEMINI_MAX_RETRIES = 3
GEMINI_RETRY_BASE_WAIT = 15  # seconds
OLLAMA_MODEL = "qwen2.5:3b"  # Small, fast, good at structured tasks
LOCAL_TEXT_LIMIT = 6000  # Characters to send to local model (smaller context)
# Which Gemini model to call. Defaults to gemini-3.1-flash-lite: on this
# project's free tier it has a much higher daily cap (500 RPD / 15 RPM) than
# gemini-2.5-flash (20 RPD / 5 RPM), which is what was causing the quota
# exhaustion. Check your own quota at https://aistudio.google.com/apikey
# and override with the GEMINI_MODEL env var if your account differs.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
# Rough safety margin so one huge contract can't blow past Gemini's
# per-minute input-token quota by itself. ~40k chars is roughly 10-12k
# tokens for typical English contract text - conservative for free-tier
# TPM limits. Override with the GEMINI_TEXT_LIMIT env var if your tier
# allows more.
GEMINI_TEXT_LIMIT = int(os.getenv("GEMINI_TEXT_LIMIT", "40000"))
# The two graph nodes below (extract_clauses, generate_summary) run
# CONCURRENTLY per contract, so without a shared limiter they can burst 2
# requests at once regardless of any sleep() in main.py's per-contract loop.
# This enforces a minimum gap between every outbound Gemini call, across
# both nodes, from one place. Default of 4.5s keeps combined throughput
# under ~13/min, safely inside gemini-3.1-flash-lite's 15 RPM cap - tighten
# or loosen via GEMINI_MIN_INTERVAL_SECONDS if you switch models.
GEMINI_MIN_INTERVAL_SECONDS = float(os.getenv("GEMINI_MIN_INTERVAL_SECONDS", "4.5"))

# print() gets visually clobbered by tqdm's carriage-return redraws when
# called from inside a tqdm loop (as these functions are, via main.py).
# tqdm.write() prints cleanly above the progress bar instead.
log = tqdm.write


class _RateLimiter:
    """Thread-safe minimum-interval limiter shared across all Gemini calls."""

    def __init__(self, min_interval_seconds: float):
        self.min_interval = min_interval_seconds
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self):
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            remaining = self.min_interval - elapsed
            if remaining > 0:
                time.sleep(remaining)
            self._last_call = time.monotonic()


gemini_rate_limiter = _RateLimiter(GEMINI_MIN_INTERVAL_SECONDS)


# --- State & Schema Definitions ---
class ContractState(TypedDict):
    contract_id: str
    text: str
    clauses: Dict[str, str]
    summary: str


class ClauseExtraction(BaseModel):
    termination_clause: str
    confidentiality_clause: str
    liability_clause: str


# --- LLM Initialization ---
gemini_llm = None
gemini_structured_llm = None
ollama_llm = None

# Try to initialize Gemini
gemini_api_key = os.getenv("GEMINI_API_KEY")
if gemini_api_key:
    try:
        gemini_llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL, temperature=0.1, google_api_key=gemini_api_key
        )
        gemini_structured_llm = gemini_llm.with_structured_output(ClauseExtraction)
        print(f"[Init] Gemini API initialized successfully (model: {GEMINI_MODEL}).")
    except Exception as e:
        print(f"[Init] Warning: Gemini could not be initialized: {e}")
else:
    print("[Init] GEMINI_API_KEY not found. Gemini will not be used.")

# Try to initialize Ollama (local fallback). This is optional - if the
# `langchain_ollama` package isn't installed, or no local server is running,
# we simply proceed without a local fallback instead of crashing.
try:
    from langchain_ollama import ChatOllama
    _candidate_ollama_llm = ChatOllama(model=OLLAMA_MODEL, temperature=0.1)
    _candidate_ollama_llm.invoke("test")  # quick connectivity check
    ollama_llm = _candidate_ollama_llm
    print(f"[Init] Ollama ({OLLAMA_MODEL}) initialized successfully as fallback.")
except ImportError:
    print("[Init] langchain_ollama not installed. Local fallback disabled.")
except Exception as e:
    print(f"[Init] Ollama not available: {e}. Will rely on Gemini only.")
    ollama_llm = None

if gemini_llm is None and ollama_llm is None:
    print(
        "[Init] WARNING: Neither Gemini nor Ollama is available. "
        "All clause extraction and summarization calls will fail."
    )

# --- Prompt Templates ---
CLAUSE_SYSTEM_PROMPT = """You are an expert legal AI assistant. Extract three specific clauses from the contract text.
Output ONLY valid JSON with exactly these keys: termination_clause, confidentiality_clause, liability_clause.
If a clause is not found, set its value to "Not Found".
Do NOT include any text before or after the JSON."""

SUMMARY_SYSTEM_PROMPT = """You are an expert legal AI assistant. Provide a concise 100-150 word summary of the following contract.
You MUST highlight: 1. Purpose of the agreement. 2. Key obligations of each party. 3. Notable risks or penalties."""

clause_prompt = ChatPromptTemplate.from_messages([
    ("system", CLAUSE_SYSTEM_PROMPT),
    ("human", "{text}")
])

summary_prompt = ChatPromptTemplate.from_messages([
    ("system", SUMMARY_SYSTEM_PROMPT),
    ("human", "{text}")
])


# --- Helper: Normalize LangChain message .content into plain text ---
def extract_text_content(content) -> str:
    """
    langchain's AIMessage.content is a plain str for most models, but
    Gemini 3-series "thinking" models can return it as a list of content
    blocks instead (e.g. [{'type': 'text', 'text': '...'}, ...], or a mix
    of thinking/text parts). Normalize either shape into plain text.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                # Skip non-text blocks (e.g. {'type': 'thinking', ...})
                if block.get("type", "text") in ("text", None) and "text" in block:
                    parts.append(block["text"])
        return "".join(parts)
    return str(content) if content is not None else ""


# --- Helper: Parse JSON from raw LLM text ---
def parse_clauses_from_text(text: str) -> dict:
    """Attempt to parse clause JSON from raw LLM output text."""
    default = {"termination_clause": "Error", "confidentiality_clause": "Error", "liability_clause": "Error"}
    try:
        # Models sometimes wrap JSON in ```json fences, or add nested braces -
        # grab the outermost {...} block rather than a non-greedy flat match.
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group())
            return {
                "termination_clause": parsed.get("termination_clause", "Not Found"),
                "confidentiality_clause": parsed.get("confidentiality_clause", "Not Found"),
                "liability_clause": parsed.get("liability_clause", "Not Found"),
            }
    except (json.JSONDecodeError, AttributeError):
        pass
    return default


# --- Helper: Call Gemini with retries ---
def call_gemini_with_retry(chain, input_data: dict, contract_id: str, task_name: str):
    """Call a Gemini chain with exponential backoff retries."""
    last_error = None
    for attempt in range(GEMINI_MAX_RETRIES):
        # Enforce a shared minimum gap between EVERY outbound Gemini call,
        # across both graph nodes, so concurrent extract_clauses +
        # generate_summary calls can't burst past the real per-minute quota.
        gemini_rate_limiter.wait()
        try:
            return chain.invoke(input_data)
        except Exception as e:
            last_error = e
            error_str = str(e) or repr(e)
            if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                if attempt < GEMINI_MAX_RETRIES - 1:
                    wait_time = GEMINI_RETRY_BASE_WAIT * (attempt + 1)
                    log(f"  [Gemini] Rate limited on {task_name} for {contract_id}. "
                          f"Retry {attempt + 1}/{GEMINI_MAX_RETRIES} in {wait_time}s. "
                          f"Detail: {error_str[:900]}")
                    time.sleep(wait_time)
            elif "401" in error_str or "UNAUTHENTICATED" in error_str:
                log(f"  [Gemini] Auth failed for {task_name}. Skipping retries. Detail: {error_str[:900]}")
                raise  # Don't retry auth errors
            else:
                log(f"  [Gemini] Non-retryable error on {task_name} for {contract_id}: {error_str[:900]}")
                raise
    final_detail = str(last_error) or repr(last_error)
    log(f"  [Gemini] Exhausted retries for {task_name} ({contract_id}). Last error: {final_detail[:900]}")
    raise Exception(
        f"Gemini exhausted all {GEMINI_MAX_RETRIES} retries for {task_name} "
        f"({contract_id}): {final_detail}"
    )


# --- Node: Extract Clauses ---
def extract_clauses_node(state: ContractState):
    """Extract clauses using Gemini (with retry), falling back to Ollama."""
    contract_id = state["contract_id"]

    # Attempt 1: Gemini (structured output)
    if gemini_structured_llm:
        try:
            chain = clause_prompt | gemini_structured_llm
            gemini_text = state["text"][:GEMINI_TEXT_LIMIT]
            result = call_gemini_with_retry(chain, {"text": gemini_text}, contract_id, "clause_extraction")
            return {"clauses": {
                "termination_clause": result.termination_clause,
                "confidentiality_clause": result.confidentiality_clause,
                "liability_clause": result.liability_clause
            }}
        except Exception as e:
            log(f"  [Gemini] Clause extraction failed for {contract_id}: {type(e).__name__}: {e}")

    # Attempt 2: Ollama (local fallback)
    if ollama_llm:
        try:
            log(f"  [Ollama] Falling back to local model for clause extraction: {contract_id}")
            truncated_text = state["text"][:LOCAL_TEXT_LIMIT]
            chain = clause_prompt | ollama_llm
            response = chain.invoke({"text": truncated_text})
            return {"clauses": parse_clauses_from_text(extract_text_content(response.content))}
        except Exception as e:
            log(f"  [Ollama] Clause extraction also failed for {contract_id}: {e}")

    return {"clauses": {"termination_clause": "Error", "confidentiality_clause": "Error", "liability_clause": "Error"}}


# --- Node: Generate Summary ---
def generate_summary_node(state: ContractState):
    """Generate summary using Gemini (with retry), falling back to Ollama."""
    contract_id = state["contract_id"]

    # Attempt 1: Gemini
    if gemini_llm:
        try:
            chain = summary_prompt | gemini_llm
            gemini_text = state["text"][:GEMINI_TEXT_LIMIT]
            response = call_gemini_with_retry(chain, {"text": gemini_text}, contract_id, "summarization")
            return {"summary": extract_text_content(response.content).strip()}
        except Exception as e:
            log(f"  [Gemini] Summarization failed for {contract_id}: {type(e).__name__}: {e}")

    # Attempt 2: Ollama (local fallback)
    if ollama_llm:
        try:
            log(f"  [Ollama] Falling back to local model for summarization: {contract_id}")
            truncated_text = state["text"][:LOCAL_TEXT_LIMIT]
            chain = summary_prompt | ollama_llm
            response = chain.invoke({"text": truncated_text})
            return {"summary": extract_text_content(response.content).strip()}
        except Exception as e:
            log(f"  [Ollama] Summarization also failed for {contract_id}: {e}")

    return {"summary": "Error generating summary."}


# --- Build the LangGraph ---
builder = StateGraph(ContractState)
builder.add_node("extract_clauses", extract_clauses_node)
builder.add_node("generate_summary", generate_summary_node)

# Parallel execution: both nodes run from START and converge at END
builder.add_edge(START, "extract_clauses")
builder.add_edge(START, "generate_summary")
builder.add_edge("extract_clauses", END)
builder.add_edge("generate_summary", END)

workflow = builder.compile()


def process_contract_graph(contract_id: str, text: str) -> dict:
    """Entry point to invoke the LangGraph for a single contract."""
    initial_state = {
        "contract_id": contract_id,
        "text": text,
        "clauses": {},
        "summary": ""
    }
    return workflow.invoke(initial_state)