import os
from rank_bm25 import BM25Okapi

class RAGRetriever:
    def __init__(self, docs_path="docs"):
        """
        Initialize retriever.
        docs_path: folder containing markdown docs
        """
        self.docs_path = docs_path
        self.chunks = []  # List of dicts: id, filename, content, index
        self.tokenized_corpus = []  # List of token lists for BM25
        self.bm25 = None
        self._load_docs()
        self._build_index()

    def _load_docs(self):
        """
        Load all markdown files and split into paragraph chunks.
        """
        for filename in os.listdir(self.docs_path):
            if filename.endswith(".md"):
                file_path = os.path.join(self.docs_path, filename)
                with open(file_path, "r", encoding="utf-8") as f:
                    text = f.read()
                paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
                for idx, para in enumerate(paragraphs):
                    chunk_id = f"{filename}::chunk{idx}"
                    self.chunks.append({
                        "id": chunk_id,
                        "filename": filename,
                        "content": para,
                        "index": idx
                    })

    def _build_index(self):
        """
        Tokenize chunks and build BM25 index.
        """
        self.tokenized_corpus = [chunk["content"].split() for chunk in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def retrieve(self, query, top_k=5):
        """
        Retrieve top_k chunks for a query.
        Returns list of dicts: id, filename, content, score
        """
        tokens = query.split()
        scores = self.bm25.get_scores(tokens)
        # Get top_k indices
        top_indices = scores.argsort()[-top_k:][::-1]
        results = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            results.append({
                "id": chunk["id"],
                "filename": chunk["filename"],
                "content": chunk["content"],
                "score": float(scores[idx])
            })
        return results

if __name__ == "__main__":
    retriever = RAGRetriever()
    query = "customer returns policy"
    results = retriever.retrieve(query, top_k=3)
    for r in results:
        print(f"ID: {r['id']}\nScore: {r['score']}\nContent: {r['content']}\n")
