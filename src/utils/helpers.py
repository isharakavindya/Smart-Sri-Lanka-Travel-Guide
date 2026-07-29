import os
from typing import Dict, Any
from src.llm.model_provider import ModelProvider
from src.rag.vector_store import VectorStore
from src.agents.router_agent import RouterAgent
from src.agents.retrieval_agent import RetrievalAgent
from src.agents.response_agent import ResponseAgent

class TravelGuideOrchestrator:
    """
    Main Orchestrator tying together Router, Retrieval, and Reflection Agents.
    """
    def __init__(
        self,
        knowledge_base_dir: str,
        groq_key: str = None,
        openrouter_key: str = None,
        router_model: str = "llama-3.1-8b-instant",
        reasoning_model: str = "llama-3.3-70b-versatile",
        provider: str = "groq"
    ):
        self.model_provider = ModelProvider(groq_api_key=groq_key, openrouter_api_key=openrouter_key)
        self.vector_store = VectorStore(knowledge_base_dir)
        
        self.router_agent = RouterAgent(self.model_provider, model_name=router_model, provider=provider)
        self.retrieval_agent = RetrievalAgent(self.vector_store)
        self.response_agent = ResponseAgent(self.model_provider, model_name=reasoning_model, provider=provider)

    def process_query(self, user_query: str) -> Dict[str, Any]:
        """
        Executes the multi-agent execution pipeline:
        User Query -> Router Agent -> Retrieval Agent (RAG) -> Response & Reflection Agent -> Output
        """
        # Step 1: Router Agent Intent Identification (Fast Model)
        routed_intent = self.router_agent.route(user_query)

        # Step 2: Retrieval Agent RAG Document Search (Vector Store)
        retrieval_data = self.retrieval_agent.retrieve(user_query, routed_intent)

        # Step 3: Response & Reflection Agent Synthesis and Critique (Deep Model)
        response_data = self.response_agent.generate_with_reflection(user_query, routed_intent, retrieval_data)

        return {
            "query": user_query,
            "router_intent": routed_intent,
            "retrieval_data": retrieval_data,
            "response_data": response_data
        }
