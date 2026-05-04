import os
import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer
from modules.chunker import Chunk

# ─────────────────────────────────────────
# We use a free local model — no API key needed for embeddings!
# This model runs on your computer
# ─────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

class VectorStore:
    def __init__(self):
        print("Loading embedding model... (first time takes ~30 seconds)")
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.index = None        # FAISS index
        self.chunks = []         # All chunk objects
        self.embeddings = None   # All embeddings as numpy array
        print("Embedding model loaded!")

    def build(self, chunks: list[Chunk]):
        """
        Take all chunks, embed them, and build the FAISS index.
        This is the core of the RAG system.
        """
        if not chunks:
            print("No chunks to embed!")
            return

        self.chunks = chunks
        print(f"Embedding {len(chunks)} chunks... please wait")

        # Extract just the text from each chunk
        texts = [chunk.text for chunk in chunks]

        # Convert texts to vectors (embeddings)
        # Each text becomes a list of 384 numbers
        self.embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
            batch_size=32
        )

        # Convert to float32 (required by FAISS)
        self.embeddings = np.array(self.embeddings).astype('float32')

        # Build FAISS index
        dimension = self.embeddings.shape[1]  # 384 for MiniLM
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(self.embeddings)

        print(f"Vector store built! {self.index.ntotal} vectors indexed")

    def search(self, query: str, k: int = 5) -> list[dict]:
        """
        Search for the k most relevant chunks for a query.
        Returns list of dicts with chunk info and similarity score.
        """
        if self.index is None:
            print("Vector store not built yet!")
            return []

        # Embed the query using same model
        query_vector = self.model.encode([query]).astype('float32')

        # Search FAISS for k nearest neighbors
        distances, indices = self.index.search(query_vector, k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.chunks):
                chunk = self.chunks[idx]
                results.append({
                    "text": chunk.text,
                    "paper_title": chunk.paper_title,
                    "paper_filename": chunk.paper_filename,
                    "section": chunk.section,
                    "score": float(dist),
                    "chunk_index": chunk.chunk_index
                })

        return results

    def search_by_section(self, query: str, section: str, k: int = 5) -> list[dict]:
        """Search but only return results from a specific section."""
        all_results = self.search(query, k * 3)
        filtered = [r for r in all_results if r["section"] == section]
        return filtered[:k]

    def save(self, path: str = "outputs/vector_store.pkl"):
        """Save the vector store to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                "chunks": self.chunks,
                "embeddings": self.embeddings
            }, f)
        faiss.write_index(self.index, path.replace('.pkl', '.faiss'))
        print(f"Vector store saved to {path}")

    def load(self, path: str = "outputs/vector_store.pkl"):
        """Load a previously saved vector store."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.chunks = data["chunks"]
        self.embeddings = data["embeddings"]
        self.index = faiss.read_index(path.replace('.pkl', '.faiss'))
        print(f"Vector store loaded! {self.index.ntotal} vectors")