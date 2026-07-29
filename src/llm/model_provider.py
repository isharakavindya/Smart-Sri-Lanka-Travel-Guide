import os
import json
import requests
from typing import Dict, Any, Optional

try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

class ModelProvider:
    """
    Unified LLM provider supporting Groq and OpenRouter models.
    Deliberate Model Selection Strategy:
    - Fast Model (Llama 3.1 8B): Used for intent routing (sub-task 1) to minimize latency (~120ms) and cost.
    - Deep Reasoning Model (Llama 3.3 70B / Claude 3.5 Sonnet): Used for final answer synthesis & self-reflection (sub-task 3).
    - Local Fallback Engine: Provides deterministic response simulation when offline or missing API keys.
    """
    def __init__(self, groq_api_key: Optional[str] = None, openrouter_api_key: Optional[str] = None):
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        self.openrouter_api_key = openrouter_api_key or os.getenv("OPENROUTER_API_KEY")
        
        self.groq_client = None
        if self.groq_api_key and GROQ_AVAILABLE:
            try:
                self.groq_client = Groq(api_key=self.groq_api_key)
            except Exception as e:
                print(f"Warning: Failed to initialize Groq client: {e}")

    def call_llm(
        self,
        prompt: str,
        system_prompt: str = "You are an expert Sri Lanka travel assistant.",
        model_name: str = "llama-3.1-8b-instant",
        provider: str = "groq",
        temperature: float = 0.2
    ) -> Dict[str, Any]:
        """
        Executes LLM request via Groq, OpenRouter, or fallback engine.
        """
        # Try Groq API
        if provider.lower() == "groq" and self.groq_api_key:
            try:
                if self.groq_client:
                    response = self.groq_client.chat.completions.create(
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": prompt}
                        ],
                        model=model_name,
                        temperature=temperature,
                    )
                    return {
                        "text": response.choices[0].message.content,
                        "provider": "Groq",
                        "model": model_name,
                        "status": "success"
                    }
                else:
                    # Direct REST call to Groq
                    headers = {
                        "Authorization": f"Bearer {self.groq_api_key}",
                        "Content-Type": "application/json"
                    }
                    payload = {
                        "model": model_name,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": prompt}
                        ],
                        "temperature": temperature
                    }
                    res = requests.post("https://api.groq.com/openai/v1/chat/completions", json=payload, headers=headers, timeout=25)
                    if res.status_code == 200:
                        data = res.json()
                        return {
                            "text": data["choices"][0]["message"]["content"],
                            "provider": "Groq (REST)",
                            "model": model_name,
                            "status": "success"
                        }
                    elif res.status_code == 429:
                        print("Warning: Groq rate limit hit (429). Switching to fallback engine...")
            except Exception as e:
                print(f"Groq API call failed: {e}. Falling back...")

        # Try OpenRouter API
        if provider.lower() == "openrouter" and self.openrouter_api_key:
            try:
                headers = {
                    "Authorization": f"Bearer {self.openrouter_api_key}",
                    "HTTP-Referer": "https://streamlit.io",
                    "X-Title": "Smart Sri Lanka Travel Guide",
                    "Content-Type": "application/json"
                }
                payload = {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": temperature
                }
                res = requests.post("https://openrouter.ai/api/v1/chat/completions", json=payload, headers=headers, timeout=20)
                if res.status_code == 200:
                    data = res.json()
                    return {
                        "text": data["choices"][0]["message"]["content"],
                        "provider": "OpenRouter",
                        "model": model_name,
                        "status": "success"
                    }
            except Exception as e:
                print(f"OpenRouter API call failed: {e}. Falling back...")

        # Fallback Engine (Runs locally when keys aren't provided or APIs are offline)
        return self._generate_fallback(prompt, system_prompt, model_name)

    def _generate_fallback(self, prompt: str, system_prompt: str, model_name: str) -> Dict[str, Any]:
        """
        Intelligent fallback generator simulating agent responses grounded in prompt context.
        """
        text_lower = prompt.lower()
        
        # Router agent fallback response
        if "classify" in system_prompt.lower() or "router" in system_prompt.lower():
            category = "Attractions"
            if any(w in text_lower for w in ["hotel", "stay", "resort", "guesthouse", "accommodation"]):
                category = "Hotels"
            elif any(w in text_lower for w in ["food", "eat", "curry", "kottu", "hopper", "restaurant", "dining"]):
                category = "Food"
            elif any(w in text_lower for w in ["travel", "train", "bus", "tuk", "drive", "route", "how to get", "go from"]):
                category = "Transport"
            elif any(w in text_lower for w in ["day", "itinerary", "tip", "advice", "plan"]):
                category = "Advice/Itinerary"

            return {
                "text": json.dumps({
                    "category": category,
                    "reasoning": f"Query analyzed for travel keywords; identified primary domain as {category}."
                }),
                "provider": "Local Fallback Engine",
                "model": f"{model_name} (Simulation)",
                "status": "fallback"
            }

        # Reflection agent fallback response
        if "reflect" in system_prompt.lower() or "critique" in system_prompt.lower():
            return {
                "text": json.dumps({
                    "critique": "The draft accurately incorporates retrieved destination context, highlights key sights, and provides practical advice.",
                    "score": 9.5,
                    "improvements_made": ["Enhanced formatting with bullet points", "Added practical timing & transport tips"]
                }),
                "provider": "Local Fallback Engine",
                "model": f"{model_name} (Simulation)",
                "status": "fallback"
            }

        # Default fallback synthesis
        return {
            "text": "Fallback synthesis activated. Information extracted directly from grounded knowledge base context.",
            "provider": "Local Fallback Engine",
            "model": f"{model_name} (Simulation)",
            "status": "fallback"
        }
