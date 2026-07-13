import numpy as np
from sentence_transformers import SentenceTransformer
import faiss


class SemanticSearchIndexer:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        """Initializes the semantic search indexer with a specific embedding model."""
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.clauses = []
        self.metadata = []

    def add_clauses(self, clauses: list, metadata: list):
        """Adds a list of clauses and their corresponding metadata to the index."""
        if not clauses:
            return
        if len(clauses) != len(metadata):
            raise ValueError(
                f"clauses ({len(clauses)}) and metadata ({len(metadata)}) must be the same length"
            )

        print(f"Generating embeddings for {len(clauses)} clauses...")
        embeddings = self.model.encode(clauses, convert_to_numpy=True).astype('float32')

        if self.index is None:
            # Initialize FAISS index
            dim = embeddings.shape[1]
            self.index = faiss.IndexFlatL2(dim)

        self.index.add(embeddings)
        self.clauses.extend(clauses)
        self.metadata.extend(metadata)

    def search(self, query: str, top_k: int = 5):
        """Searches for the top_k most similar clauses to the query."""
        if self.index is None or self.index.ntotal == 0:
            return []

        # Can't return more results than exist in the index.
        top_k = min(top_k, self.index.ntotal)

        query_embedding = self.model.encode([query], convert_to_numpy=True).astype('float32')
        distances, indices = self.index.search(query_embedding, top_k)

        results = []
        for i, idx in enumerate(indices[0]):
            if idx == -1:
                continue
            results.append({
                "clause": self.clauses[idx],
                "metadata": self.metadata[idx],
                "distance": distances[0][i]
            })

        return results


# Example usage (will be called from main.py)
if __name__ == "__main__":
    searcher = SemanticSearchIndexer()
    sample_clauses = ["This contract can be terminated with 30 days notice.", "All information is strictly confidential."]
    sample_metadata = [{"type": "termination"}, {"type": "confidentiality"}]
    searcher.add_clauses(sample_clauses, sample_metadata)

    print(searcher.search("How do I cancel the contract?"))