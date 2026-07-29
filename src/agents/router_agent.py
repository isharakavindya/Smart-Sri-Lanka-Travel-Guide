import json
from typing import Dict, Any
from src.llm.model_provider import ModelProvider

class RouterAgent:
    """
    Agent 1 (Router Pattern):
    Identifies the user's travel query intent and routes it to the target domain category.
    """
    def __init__(self, model_provider: ModelProvider, model_name: str = "llama-3.1-8b-instant", provider: str = "groq"):
        self.model_provider = model_provider
        self.model_name = model_name
        self.provider = provider

    def route(self, user_query: str) -> Dict[str, Any]:
        """
        Classifies user query into one of: Attractions, Hotels, Food, Transport, Advice/Itinerary.
        """
        system_prompt = (
            "You are an intent router for a Sri Lanka Travel AI system. "
            "Analyze the user query and classify it into EXACTLY ONE category: "
            "['Attractions', 'Hotels', 'Food', 'Transport', 'Advice/Itinerary']. "
            "Respond strictly in valid JSON format:\n"
            "{\n"
            '  "category": "<Category>",\n'
            '  "reasoning": "<Short rationale for category selection>",\n'
            '  "keywords": ["<key1>", "<key2>"]\n'
            "}"
        )

        user_prompt = f"User Question: '{user_query}'"

        res = self.model_provider.call_llm(
            prompt=user_prompt,
            system_prompt=system_prompt,
            model_name=self.model_name,
            provider=self.provider,
            temperature=0.1
        )

        try:
            # Parse JSON from model output
            clean_text = res["text"].strip()
            if "```json" in clean_text:
                clean_text = clean_text.split("```json")[1].split("```")[0].strip()
            elif "```" in clean_text:
                clean_text = clean_text.split("```")[1].split("```")[0].strip()

            parsed = json.loads(clean_text)
            parsed["raw_provider"] = res.get("provider", "Groq")
            parsed["raw_model"] = res.get("model", self.model_name)
            return parsed
        except Exception as e:
            # Simple keyword heuristic fallback
            q_lower = user_query.lower()
            cat = "Attractions"
            if any(w in q_lower for w in ["hotel", "stay", "resort", "villa"]):
                cat = "Hotels"
            elif any(w in q_lower for w in ["food", "eat", "curry", "kottu", "hopper", "restaurant"]):
                cat = "Food"
            elif any(w in q_lower for w in ["travel", "train", "bus", "tuk", "drive", "route", "how to get", "go from"]):
                cat = "Transport"
            elif any(w in q_lower for w in ["day", "itinerary", "tip", "advice"]):
                cat = "Advice/Itinerary"

            # Extracted keywords for retrieval search
            extracted_keys = [w for w in q_lower.split() if len(w) > 3 and w not in ["what", "where", "how", "best", "sri", "lanka"]]

            return {
                "category": cat,
                "reasoning": f"Keyword classification fallback based on query context.",
                "keywords": extracted_keys if extracted_keys else [cat.lower(), "sri lanka"],
                "raw_provider": res.get("provider", "Fallback Engine"),
                "raw_model": res.get("model", self.model_name)
            }
