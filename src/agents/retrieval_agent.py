from typing import Dict, Any, List
from src.rag.vector_store import VectorStore

class RetrievalAgent:
    """
    Agent 2 (Tool Use / Retrieval RAG Pattern):
    Queries domain vector store based on query & category intent, returning grounded context snippets.
    """
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

    def retrieve(self, user_query: str, routed_intent: Dict[str, Any], top_k: int = 4, min_score: float = 0.02) -> Dict[str, Any]:
        """
        Retrieves relevant document chunks and builds a structured context payload.
        """
        category = routed_intent.get("category", "")
        keywords = routed_intent.get("keywords", [])
        
        # Augment search query with domain category keywords
        augmented_query = f"{user_query} {' '.join(keywords)} {category}"
        
        retrieved_chunks = self.vector_store.search(augmented_query, top_k=top_k, min_score=min_score)

        # Fallback search if augmented query didn't match sufficiently
        if not retrieved_chunks:
            retrieved_chunks = self.vector_store.search(user_query, top_k=top_k, min_score=min_score)

        # Format context text block for Response Agent
        context_blocks = []
        sources = []
        for i, chunk in enumerate(retrieved_chunks, 1):
            source_info = f"Document: {chunk['doc_title']} ({chunk['source_file']}) [Relevance Score: {chunk['score']}]"
            context_blocks.append(f"--- Context Snippet {i} ({source_info}) ---\n{chunk['content']}\n")
            sources.append({
                "title": chunk['doc_title'],
                "file": chunk['source_file'],
                "score": chunk['score'],
                "content_preview": chunk['content'][:180] + "..."
            })

        formatted_context = "\n".join(context_blocks) if context_blocks else "No specific document match found in knowledge base."

        return {
            "retrieved_chunks_count": len(retrieved_chunks),
            "formatted_context": formatted_context,
            "sources": sources,
            "search_query_used": augmented_query
        }
