# AI Intern Take-Home Assignment: Document Processing with LLMs

This repository contains a document processing pipeline that uses Large Language Models (LLMs) to analyze legal contracts, extract specific clauses (Termination, Confidentiality, Liability), and summarize key terms. It is built to process a subset of 50 contracts from the CUAD (Contract Understanding Atticus Dataset).

### Architecture
1. **Data Loading (`data_loader.py`)**: Downloads the CUAD dataset from Zenodo, unzips it, and parses 50 sample PDF contracts using `PyMuPDF`.
2. **LLM Orchestration (`langgraph_pipeline.py`)**: Uses **LangGraph** to construct a parallelized workflow graph (`StateGraph`). It concurrently runs nodes for structured clause extraction and contract summarization using `ChatGoogleGenerativeAI`.
3. **LLM Extraction (LangChain & Gemini 2.5 Flash)**: Leverages Pydantic for robust structured JSON outputs, avoiding messy regex or incomplete parsing.
4. **Semantic Search (`semantic_search.py`)**: A RAG-lite vector store built with `FAISS` and `sentence-transformers/all-MiniLM-L6-v2` to enable quick semantic retrieval of extracted clauses.
5. **Orchestration (`main.py`)**: Ties it all together and outputs `output.csv`. and `FAISS`.

## Prerequisites

- Python 3.9+
- A Google Gemini API Key. (You can obtain one from [Google AI Studio](https://aistudio.google.com/)).

## Setup & Execution

1. **Clone the repository** (if applicable) and navigate to the project directory:
   ```bash
   cd contract_analysis_pipeline
   ```

2. **Set up a virtual environment and install dependencies:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Configure the API Key:**
   - Copy `.env.example` to `.env`:
     ```bash
     cp .env.example .env
     ```
   - Edit `.env` and insert your Gemini API Key:
     ```
     GEMINI_API_KEY=your_actual_key_here
     ```

4. **Run the pipeline:**
   ```bash
   python main.py
   ```
   *Note: By default, the script processes 3 contracts for quick testing. To process all 50 contracts, change `process_contracts(num_contracts=3)` to `50` at the bottom of `main.py`.*

5. **View Results:**
   The pipeline generates an `output.csv` file containing the extracted data, which includes: `contract_id`, `summary`, `termination_clause`, `confidentiality_clause`, and `liability_clause`.

## Approach Explanation

The solution is highly modularized for maintainability and scalability:

- **`data_loader.py`**: Handles downloading the 300MB dataset zip, avoiding committing large files to git. It extracts only the necessary PDF directory and uses robust text extraction (`PyMuPDF`) to handle complex PDF layouts. Text is normalized to remove excess whitespace and non-ASCII characters.
- **`llm_processor.py`**: Interacts with the LLM. It leverages Gemini's `gemini-2.5-flash` model due to its massive context window, easily accommodating full-length contracts without complex text-chunking (which often breaks clauses in half). It utilizes `Pydantic` and `response_schema` to guarantee structured JSON output for the clause extraction, eliminating parsing errors. 
- **`semantic_search.py`**: Demonstrates an advanced RAG (Retrieval-Augmented Generation) capability by computing dense vector embeddings of the extracted clauses using `all-MiniLM-L6-v2` and indexing them in `FAISS` for rapid similarity search.

### Solution Flow Diagram

```mermaid
graph TD
    A[Start] --> B[data_loader.py: Download CUAD Zip]
    B --> C[data_loader.py: Extract PDF files]
    C --> D[data_loader.py: Parse PDFs to Text via PyMuPDF]
    D --> E[llm_processor.py: Prompt LLM for Clauses]
    D --> F[llm_processor.py: Prompt LLM for Summary]
    E --> G[Combine Results]
    F --> G
    G --> H[main.py: Save to output.csv]
    G --> I[semantic_search.py: Embed Clauses via SentenceTransformers]
    I --> J[semantic_search.py: Index in FAISS]
    J --> K[Ready for Semantic Search Queries]
```

## Bonus Features Implemented

1. **Semantic Search over Clauses:** A `FAISS` index is built using embeddings from `sentence-transformers`. This allows for efficient querying of specific clauses across the entire contract database based on semantic meaning rather than exact keyword matching.
2. **Structured Outputs:** Instead of basic few-shot prompting, the pipeline takes advantage of modern API structured JSON outputs enforcing the schema via `Pydantic`. This represents the current industry standard for robust LLM information extraction.
