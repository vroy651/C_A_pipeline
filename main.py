import os
import sys
import time
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

from data_loader import prepare_data
from langgraph_pipeline import process_contract_graph, gemini_llm, ollama_llm
from semantic_search import SemanticSearchIndexer


def process_contracts(num_contracts=50):
    """Main pipeline to process contracts, extract info, summarize, and output CSV."""
    if gemini_llm is None and ollama_llm is None:
        print(
            "ERROR: No LLM backend is available (Gemini API key missing/invalid "
            "and Ollama not reachable). Set GEMINI_API_KEY in .env or start a "
            "local Ollama server before running this pipeline.",
            file=sys.stderr,
        )
        sys.exit(1)

    # 1. Data Loading & Preprocessing
    contracts = prepare_data(num_contracts)
    if not contracts:
        print("ERROR: No contracts were loaded. Nothing to process.", file=sys.stderr)
        sys.exit(1)

    results = []

    # Only throttle for Gemini's free-tier rate limits; a local Ollama-only
    # run doesn't need to sleep between contracts.
    should_throttle = gemini_llm is not None

    # 2. LLM-Powered Information Extraction & Summarization via LangGraph
    print("Running LLM Extraction and Summarization via LangGraph...")
    for contract in tqdm(contracts):
        contract_id = contract['contract_id']
        text = contract['text']

        # We might need to truncate text if it exceeds context limit.
        safe_text = text[:300000]

        try:
            result_state = process_contract_graph(contract_id, safe_text)
            clauses = result_state.get('clauses', {})
            summary = result_state.get('summary', 'Error')
        except Exception as e:
            # Don't let one bad contract kill the entire 50-contract run.
            print(f"  [Pipeline] Unexpected failure on {contract_id}: {e}")
            clauses = {}
            summary = "Error"

        if should_throttle:
            # Sleep to avoid hitting Gemini free-tier rate limits (15 RPM).
            # We make 2 calls per contract, so ~8.5s keeps us under that limit.
            time.sleep(8.5)

        results.append({
            "contract_id": contract_id,
            "summary": summary,
            "termination_clause": clauses.get('termination_clause', 'Error/Not Found'),
            "confidentiality_clause": clauses.get('confidentiality_clause', 'Error/Not Found'),
            "liability_clause": clauses.get('liability_clause', 'Error/Not Found')
        })

    # Create DataFrame
    df = pd.DataFrame(results)

    # 3. Output to CSV
    output_file = "output.csv"
    df.to_csv(output_file, index=False)
    print(f"Results successfully saved to {output_file}")

    # 4. Bonus: Semantic Search Initialization
    print("Initializing Semantic Search Index over extracted clauses...")
    searcher = SemanticSearchIndexer()

    all_clauses = []
    metadata = []
    for res in results:
        for clause_type in ['termination_clause', 'confidentiality_clause', 'liability_clause']:
            clause_text = res[clause_type]
            if clause_text and clause_text not in ["Not Found", "Error/Not Found", "Error"]:
                all_clauses.append(clause_text)
                metadata.append({
                    "contract_id": res["contract_id"],
                    "type": clause_type
                })

    if all_clauses:
        searcher.add_clauses(all_clauses, metadata)
        print(f"Semantic search index ready with {len(all_clauses)} indexed clauses.")

        # Test semantic search
        query = "How can I terminate this agreement?"
        print(f"\nExample Semantic Search Query: '{query}'")
        search_results = searcher.search(query, top_k=2)
        for i, res in enumerate(search_results):
            print(f"{i + 1}. [Distance: {res['distance']:.4f}] {res['metadata']} - {res['clause'][:150]}...")
    else:
        print("No clauses were successfully extracted, skipping semantic search index.")


if __name__ == "__main__":
    # Running on a small subset for now - bump this back up to 50 once
    # you've confirmed a full run works end-to-end without quota issues.
    process_contracts(num_contracts=5)