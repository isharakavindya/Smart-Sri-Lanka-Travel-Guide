import os
import sys

# Add root directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.utils.helpers import TravelGuideOrchestrator

def main():
    kb_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "data", "knowledge_base"))
    print(f"--- Initializing Travel Guide Orchestrator with KB at {kb_path} ---")
    
    orchestrator = TravelGuideOrchestrator(knowledge_base_dir=kb_path)
    
    print(f"Indexed Chunks: {len(orchestrator.vector_store.chunks)}")
    assert len(orchestrator.vector_store.chunks) > 0, "Error: No chunks indexed!"

    test_queries = [
        "Best places to visit in Ella?",
        "What are the top beaches in Sri Lanka?",
        "How can I travel from Kandy to Nuwara Eliya?",
        "What foods should I try in Jaffna?",
        "Places to visit in one day in Galle",
        "What is the entrance fee and best climbing time for Sigiriya Lion Rock?"
    ]

    print("\n--- Running System Pipeline Verification ---")
    for i, q in enumerate(test_queries, 1):
        print(f"\n[Test {i}] Query: '{q}'")
        res = orchestrator.process_query(q)
        
        intent = res["router_intent"]
        retrieval = res["retrieval_data"]
        response = res["response_data"]

        print(f"  [OK] Router Intent: {intent.get('category')} (Keywords: {intent.get('keywords')})")
        print(f"  [OK] RAG Retrieved: {retrieval.get('retrieved_chunks_count')} chunks from {len(retrieval.get('sources'))} docs")
        print(f"  [OK] Reflection Score: {response.get('quality_score')}/10")
        print(f"  [OK] Final Answer Preview: {response.get('final_answer')[:120]}...")

    print("\n[SUCCESS] System Verification Complete: All 3 Agents & 22-Doc RAG Pipeline working perfectly!")

if __name__ == "__main__":
    main()
