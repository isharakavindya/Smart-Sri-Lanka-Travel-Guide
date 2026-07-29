# Smart Sri Lanka Travel Guide (Agentic AI)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![License MIT](https://img.shields.io/badge/License-MIT-green.svg)

> **Horizon Campus — Faculty of Information Technology**  
> **Module IT41043 — Intelligent Systems (Agentic AI)**  
> **Assignment**: Designing, Building & Deploying an Agentic AI System

---

## 📌 Project Overview

Tourists visiting Sri Lanka often struggle to find consolidated, accurate, and reliable information covering attractions, hotels, regional delicacies, transport logistics, and cultural etiquette.

The **Smart Sri Lanka Travel Guide** is an autonomous Agentic AI application powered by 3 specialized AI agents operating under advanced agentic design patterns (Router, RAG Tool-Use, and Self-Reflection) over a grounded 22-document domain knowledge base.

---

## 🏗️ System Architecture & Agentic Design Patterns

```
                                 +-----------------------+
                                 |   User Query (UI)     |
                                 +-----------+-----------+
                                             |
                                             v
                                 +-----------------------+
                                 | 1. Router Agent       |  (Fast Model: Llama 3.1 8B)
                                 |    Pattern: Router    |
                                 +-----------+-----------+
                                             | Category & Keywords
                                             v
                                 +-----------------------+
                                 | 2. Retrieval Agent    |  (Pattern: Tool Use / RAG)
                                 |    22-Doc Knowledge   |
                                 +-----------+-----------+
                                             | Context Snippets
                                             v
                                 +-----------------------+
                                 | 3. Response Agent     |  (Reasoning Model: Llama 3.3 70B)
                                 |    Pattern: Reflection|  [Draft -> Self-Critique -> Refine]
                                 +-----------+-----------+
                                             |
                                             v
                                 +-----------------------+
                                 |   Final Output UI     |
                                 +-----------------------+
```

### Mandatory Agentic Design Patterns

| Pattern | Code Location | Description |
| :--- | :--- | :--- |
| **1. Router** | [`src/agents/router_agent.py`](file:///c:/Users/GF%2063/Desktop/isuru%20sir%20project/src/agents/router_agent.py) | Identifies query intent and routes to domain categories (`Attractions`, `Hotels`, `Food`, `Transport`, `Advice`). |
| **2. Tool Use / RAG** | [`src/agents/retrieval_agent.py`](file:///c:/Users/GF%2063/Desktop/isuru%20sir%20project/src/agents/retrieval_agent.py), [`src/rag/vector_store.py`](file:///c:/Users/GF%2063/Desktop/isuru%20sir%20project/src/rag/vector_store.py) | Queries TF-IDF Cosine Vector Store over 22 Sri Lanka travel markdown documents to retrieve grounded context. |
| **3. Reflection / Self-Critique** | [`src/agents/response_agent.py`](file:///c:/Users/GF%2063/Desktop/isuru%20sir%20project/src/agents/response_agent.py) | Executes a 2-stage loop: generates an initial draft, evaluates it against quality criteria, and refines the response. |

---

## 💬 Agent-to-Agent Communication Protocol

The system implements structured message exchange between agents via JSON state objects:

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant App as Streamlit UI / Orchestrator
    participant Router as 1. Router Agent
    participant Retriever as 2. Retrieval Agent (RAG)
    participant Response as 3. Response Agent (Reflection)

    User->>App: Submits travel query ("Best places in Ella?")
    App->>Router: route(user_query)
    Router-->>App: { category: "Attractions", keywords: ["ella", "places"] }
    App->>Retriever: retrieve(user_query, router_intent)
    Retriever-->>App: { formatted_context: "...", sources: [...] }
    App->>Response: generate_with_reflection(user_query, router_intent, context)
    Note over Response: Stage 1: Initial Draft<br/>Stage 2: Self-Critique<br/>Stage 3: Refined Final Output
    Response-->>App: { final_answer: "...", quality_score: 9.5 }
    App-->>User: Renders Final Answer & Execution Trace
```

---

## 🤖 Model Selection Strategy & Justification

| Sub-task | Provider & Model | Latency | Cost / 1M Tokens | Context Window | Reasoning Quality | Selection Justification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Intent Routing** | **Groq `llama-3.1-8b-instant`** | ~120 ms | $0.05 / $0.08 | 128k tokens | Moderate | Ultra-fast execution ensures instant classification without delaying pipeline start. |
| **2. Deep Synthesis & Reflection** | **Groq `llama-3.3-70b-versatile`** / **OpenRouter `claude-3.5-sonnet`** | ~800 ms | $0.59 / $0.79 | 128k tokens | Very High | Higher reasoning power handles self-critique, formatting, and travel advice synthesis. |
| **3. RAG Retrieval** | **Local TF-IDF Vector Retriever** | ~5 ms | $0.00 (Free) | Unlimited | Deterministic | Fast, in-memory keyword-vector matching with zero external API cost or C++ compilation requirements. |

---

## 📚 RAG Pipeline & Knowledge Base Evaluation

### Knowledge Base Overview
The knowledge base comprises **22 domain documents** located in [`data/knowledge_base/`](file:///c:/Users/GF%2063/Desktop/isuru%20sir%20project/data/knowledge_base):
- `01_sigiriya.md`, `02_ella.md`, `03_kandy.md`, `04_galle.md`, `05_mirissa.md`, `06_yala_national_park.md`, `07_horton_plains.md`, `08_nuwara_eliya.md`, `09_trincomalee.md`, `10_arugam_bay.md`, `11_anuradhapura.md`, `12_polonnaruwa.md`, `13_dambulla.md`, `14_jaffna.md`, `15_bentota.md`, `16_hikkaduwa.md`, `17_udawalawe.md`, `18_wilpattu.md`, `19_adams_peak.md`, `20_colombo.md`, `21_sri_lanka_food_guide.md`, `22_sri_lanka_transport_guide.md`.

### Retrieval Quality Evaluation (5 Sample Queries)

| # | Sample Query | Retrieved Sources | Relevance Evaluation |
| :-: | :--- | :--- | :--- |
| 1 | *"Best places to visit in Ella?"* | `02_ella.md`, `08_nuwara_eliya.md` | **Highly Relevant**: Accurately returned Nine Arch Bridge, Little Adam's Peak, Ella Rock, and scenic train tips. |
| 2 | *"What are the top beaches in Sri Lanka?"* | `05_mirissa.md`, `09_trincomalee.md`, `15_bentota.md` | **Highly Relevant**: Covered Mirissa whale watching, Nilaveli coral reef, and Bentota water sports. |
| 3 | *"How can I travel from Kandy to Nuwara Eliya?"* | `22_sri_lanka_transport_guide.md`, `08_nuwara_eliya.md` | **Highly Relevant**: Retrieved train routes (Nanu Oya station), driver costs, and highway bus logistics. |
| 4 | *"What foods should I try in Jaffna?"* | `14_jaffna.md`, `21_sri_lanka_food_guide.md` | **Highly Relevant**: Highlighted Jaffna Crab Curry, Rio Ice Cream, Mangoes, Kottu Roti, and Hoppers. |
| 5 | *"Places to visit in one day in Galle"* | `04_galle.md`, `15_bentota.md` | **Highly Relevant**: Retrieved hour-by-hour morning, midday, and sunset itinerary for Galle Dutch Fort. |

---

## ⚡ Quick Start & Setup Instructions

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/your-username/smart-srilanka-travel-guide.git
cd smart-srilanka-travel-guide

python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and add your Groq API key:
```env
GROQ_API_KEY=gsk_your_groq_key_here
```

### 3. Run Streamlit App
```bash
streamlit run app.py
```
Access app in browser at `http://localhost:8501`.

---

## 🌐 Deployment (Streamlit Community Cloud)

1. Push your repository to GitHub.
2. Log into [Streamlit Community Cloud](https://share.streamlit.io).
3. Connect repository and set main file path to `app.py`.
4. In Advanced Settings -> **Secrets**, securely add your API keys (never commit keys to git):
   ```toml
   GROQ_API_KEY = "gsk_your_groq_key_here"
   OPENROUTER_API_KEY = "sk-or-v1-your_openrouter_key_here"
   ```
5. Click **Deploy** to launch live application.

---

## 🛠️ Troubleshooting & Frequently Asked Questions

- **Missing API Keys**: If `GROQ_API_KEY` is not provided in `.env` or sidebar, the application automatically runs on a local smart fallback engine.
- **ModuleNotFoundError: sklearn**: The system includes a zero-dependency pure Python TF-IDF engine so it runs seamlessly even if `scikit-learn` is not installed.
- **Streamlit Cloud Secrets**: Enter API keys in TOML format under `App -> Settings -> Secrets` without quotes escaping issues.

## 🛠️ Known Limitations & Future Work

- **Offline Map Integration**: Currently uses text-based directions; future versions could embed interactive Leaflet maps.
- **Multilingual Support**: Can be extended to support native Sinhala and Tamil queries.
