import re
import math
import numpy as np
from typing import List, Dict, Any, Tuple
from src.rag.document_loader import DocumentLoader

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

class VectorStore:
    """
    TF-IDF & Cosine Similarity vector store retriever for RAG.
    Supports scikit-learn when available and pure Python math as a seamless fallback.
    """
    def __init__(self, knowledge_base_dir: str):
        self.loader = DocumentLoader(knowledge_base_dir)
        # Store configuration parameters
        self.knowledge_base_dir = knowledge_base_dir
        self.chunks: List[Dict[str, Any]] = []
        self.is_indexed = False
        
        # Scikit-learn TF-IDF engine objects
        self.vectorizer = None
        self.tfidf_matrix = None
        
        # Pure Python fallback TF-IDF objects for zero-dependency portability
        self.vocab: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.chunk_vectors: List[Dict[int, float]] = []
        
        self._build_index()

    def _tokenize(self, text: str) -> List[str]:
        """Simple lower-case word tokenizer."""
        return re.findall(r"\b[a-z0-9]+\b", text.lower())

    def _build_index(self):
        """Builds TF-IDF vector matrix from loaded knowledge base documents."""
        self.chunks = self.loader.load_and_chunk()
        if not self.chunks:
            print("Warning: No document chunks loaded into VectorStore.")
            return

        corpus = [chunk["content"] for chunk in self.chunks]

        if SKLEARN_AVAILABLE:
            try:
                self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
                self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
                self.is_indexed = True
                return
            except Exception as e:
                print(f"Sklearn indexing failed: {e}. Using pure Python TF-IDF engine...")

        # Pure Python TF-IDF Indexing
        doc_count = len(corpus)
        tokenized_docs = [self._tokenize(doc) for doc in corpus]
        
        # Build vocabulary & Document Frequency (DF)
        df: Dict[str, int] = {}
        for tokens in tokenized_docs:
            unique_tokens = set(tokens)
            for token in unique_tokens:
                df[token] = df.get(token, 0) + 1

        # Vocabulary mapping & IDF calculation
        self.vocab = {term: i for i, term in enumerate(df.keys())}
        self.idf = {term: math.log((1 + doc_count) / (1 + count)) + 1.0 for term, count in df.items()}

        # Build term frequency vectors per chunk
        self.chunk_vectors = []
        for tokens in tokenized_docs:
            if not tokens:
                self.chunk_vectors.append({})
                continue
            tf: Dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            
            vec: Dict[int, float] = {}
            total = len(tokens)
            for term, count in tf.items():
                if term in self.vocab:
                    term_idx = self.vocab[term]
                    vec[term_idx] = (count / total) * self.idf[term]
            self.chunk_vectors.append(vec)

        self.is_indexed = True

    def search(self, query: str, top_k: int = 4, min_score: float = 0.02) -> List[Dict[str, Any]]:
        """
        Searches the indexed knowledge base for chunks most relevant to the query.
        """
        if not self.is_indexed:
            return []

        # Scikit-learn Search
        if SKLEARN_AVAILABLE and self.tfidf_matrix is not None:
            try:
                query_vec = self.vectorizer.transform([query])
                similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
                top_indices = np.argsort(similarities)[::-1]

                results = []
                for idx in top_indices:
                    score = float(similarities[idx])
                    if score >= min_score and len(results) < top_k:
                        chunk = self.chunks[idx].copy()
                        chunk["score"] = round(score, 4)
                        results.append(chunk)
                return results
            except Exception:
                pass

        # Pure Python Search Engine
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        # Build query TF-IDF vector
        q_tf: Dict[str, int] = {}
        for t in query_tokens:
            q_tf[t] = q_tf.get(t, 0) + 1
        
        q_vec: Dict[int, float] = {}
        q_norm = 0.0
        for term, count in q_tf.items():
            if term in self.vocab:
                term_idx = self.vocab[term]
                val = (count / len(query_tokens)) * self.idf[term]
                q_vec[term_idx] = val
                q_norm += val * val
        
        q_norm = math.sqrt(q_norm)
        if q_norm == 0:
            return []

        scores: List[Tuple[int, float]] = []
        for idx, doc_vec in enumerate(self.chunk_vectors):
            dot_product = 0.0
            doc_norm = 0.0
            for term_idx, val in doc_vec.items():
                doc_norm += val * val
                if term_idx in q_vec:
                    dot_product += q_vec[term_idx] * val
            
            doc_norm = math.sqrt(doc_norm)
            if doc_norm > 0:
                similarity = dot_product / (q_norm * doc_norm)
            else:
                similarity = 0.0
            
            scores.append((idx, similarity))

        # Sort by similarity descending
        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in scores:
            if score >= min_score and len(results) < top_k:
                chunk = self.chunks[idx].copy()
                chunk["score"] = round(score, 4)
                results.append(chunk)

        return results
