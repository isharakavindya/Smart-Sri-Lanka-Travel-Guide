import os
import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="Smart Sri Lanka Travel Guide (Agentic AI)",
    page_icon="🏝️",
    layout="wide",
    initial_sidebar_state="expanded"
)

from src.utils.helpers import TravelGuideOrchestrator

# Custom CSS for Premium Design & Theme
st.markdown("""
<style>
    /* Main Theme Overrides */
    .stApp {
        background-color: #0f172a;
        color: #f8fafc;
    }
    
    /* Header Container */
    .hero-container {
        background: linear-gradient(135deg, #0d9488 0%, #0284c7 50%, #4f46e5 100%);
        padding: 2.2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.8rem;
        box-shadow: 0 10px 25px -5px rgba(13, 148, 136, 0.3);
    }
    .hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        margin-bottom: 0.4rem;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        font-size: 1.1rem;
        opacity: 0.92;
        margin-bottom: 1rem;
    }
    
    /* Badge styling */
    .pattern-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.2);
        backdrop-filter: blur(10px);
        padding: 0.35rem 0.85rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-right: 0.5rem;
        margin-top: 0.4rem;
        border: 1px solid rgba(255, 255, 255, 0.3);
        transition: transform 0.2s ease, background 0.2s ease;
    }
    .pattern-badge:hover {
        transform: translateY(-2px);
        background: rgba(255, 255, 255, 0.3);
    }
    
    /* Step Cards */
    .step-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }
    .step-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #38bdf8;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    /* Answer Box */
    .final-answer-card {
        background-color: #1e293b;
        border-left: 5px solid #0d9488;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
        margin-top: 1rem;
    }
    
    /* Source pill */
    .source-pill {
        background-color: #334155;
        color: #cbd5e1;
        padding: 0.25rem 0.6rem;
        border-radius: 6px;
        font-size: 0.8rem;
        margin-right: 0.4rem;
    }
</style>
""", unsafe_allow_html=True)

# Application Header
st.markdown("""
<div class="hero-container">
    <div class="hero-title">🏝️ Smart Sri Lanka Travel Guide</div>
    <div class="hero-subtitle">Multi-Agent AI Assistant for Sri Lankan Tourism (RAG Grounded & Self-Reflecting)</div>
    <div>
        <span class="pattern-badge">⚡ Pattern 1: Router Agent</span>
        <span class="pattern-badge">🔍 Pattern 2: Tool Use / RAG</span>
        <span class="pattern-badge">🪞 Pattern 3: Self-Reflection</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Sidebar Settings
st.sidebar.title("⚙️ Agent & Model Configuration")

provider = st.sidebar.selectbox(
    "Select LLM Provider",
    ["groq", "openrouter"],
    index=0,
    help="Groq provides ultra-low latency; OpenRouter accesses multi-vendor models."
)

if provider == "groq":
    groq_api_key = st.sidebar.text_input(
        "Groq API Key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Get free key at https://console.groq.com"
    )
    openrouter_api_key = None
    
    router_model = st.sidebar.selectbox(
        "Fast Router Model (Sub-task 1)",
        ["llama-3.1-8b-instant", "gemma2-9b-it"],
        index=0
    )
    
    reasoning_model = st.sidebar.selectbox(
        "Deep Reasoning Model (Sub-task 3)",
        ["llama-3.3-70b-versatile", "mixtral-8x7b-32768", "llama-3.1-8b-instant"],
        index=0
    )
else:
    openrouter_api_key = st.sidebar.text_input(
        "OpenRouter API Key",
        value=os.getenv("OPENROUTER_API_KEY", ""),
        type="password",
        help="Get key at https://openrouter.ai"
    )
    groq_api_key = None
    
    router_model = st.sidebar.selectbox(
        "Fast Router Model",
        ["meta-llama/llama-3.1-8b-instruct:free", "openai/gpt-4o-mini"],
        index=0
    )
    
    reasoning_model = st.sidebar.selectbox(
        "Deep Reasoning Model",
        ["anthropic/claude-3.5-sonnet", "openai/gpt-4o", "meta-llama/llama-3.3-70b-instruct"],
        index=0
    )

st.sidebar.markdown("---")
st.sidebar.markdown("### 📚 Knowledge Base Status")
kb_path = os.path.join(os.path.dirname(__file__), "data", "knowledge_base")
doc_count = len([f for f in os.listdir(kb_path) if f.endswith(".md")]) if os.path.exists(kb_path) else 0

st.sidebar.success(f"Loaded **{doc_count} Domain Documents** (RAG Ready)")
st.sidebar.info("Includes Sigiriya, Ella, Kandy, Galle, Mirissa, Yala, Jaffna, Food & Transport Guides.")

# Pre-defined sample query buttons
st.markdown("##### 💡 Frequently Asked Tourist Questions")
sample_cols = st.columns(3)
sample_query = None

if sample_cols[0].button("📍 Best places to visit in Ella?"):
    sample_query = "Best places to visit in Ella?"
if sample_cols[1].button("🏖️ Top beaches in Sri Lanka?"):
    sample_query = "What are the top beaches in Sri Lanka?"
if sample_cols[2].button("🚂 Travel from Kandy to Nuwara Eliya?"):
    sample_query = "How can I travel from Kandy to Nuwara Eliya?"

sample_cols2 = st.columns(2)
if sample_cols2[0].button("🍲 What foods should I try in Jaffna?"):
    sample_query = "What foods should I try in Jaffna?"
if sample_cols2[1].button("🏰 Places to visit in one day in Galle"):
    sample_query = "Places to visit in one day in Galle"

# Query Input Field
user_query = st.text_input(
    "Ask anything about traveling, transport, hotels, food, or attractions in Sri Lanka:",
    value=sample_query if sample_query else "",
    placeholder="e.g. What is the best time to climb Sigiriya and entry fees?",
    key="travel_query_input"
)

ask_btn = st.button("🚀 Ask AI Agents", type="primary", use_container_width=True)

if ask_btn and user_query:
    with st.spinner("🤖 Agent pipeline executing... (Router -> Retrieval -> Reflection)"):
        # Initialize Orchestrator
        orchestrator = TravelGuideOrchestrator(
            knowledge_base_dir=kb_path,
            groq_key=groq_api_key,
            openrouter_key=openrouter_api_key,
            router_model=router_model,
            reasoning_model=reasoning_model,
            provider=provider
        )
        
        result = orchestrator.process_query(user_query)

        router_intent = result["router_intent"]
        retrieval_data = result["retrieval_data"]
        response_data = result["response_data"]

        # Display Agent Execution Trace
        st.markdown("### 🔄 Agent Execution Trace & Communication Flow")
        
        tab_flow, tab_router, tab_retrieval, tab_reflection = st.tabs([
            "📊 Pipeline Overview", 
            "1️⃣ Router Agent", 
            "2️⃣ Retrieval Agent (RAG)", 
            "3️⃣ Reflection Agent"
        ])
        
        with tab_flow:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.info(f"**Step 1: Router**\n\nCategory: **{router_intent.get('category')}**\n\nModel: {router_intent.get('raw_model', router_model)}")
            with col2:
                st.info(f"**Step 2: RAG Retrieval**\n\nRetrieved: **{retrieval_data.get('retrieved_chunks_count')} Chunks**\n\nSources: {len(retrieval_data.get('sources', []))} Docs")
            with col3:
                st.info(f"**Step 3: Self-Reflection**\n\nScore: **{response_data.get('quality_score')}/10**\n\nModel: {response_data.get('model_used', reasoning_model)}")

        with tab_router:
            st.markdown(f"**Identified Intent Category**: `{router_intent.get('category')}`")
            st.markdown(f"**Agent Rationale**: {router_intent.get('reasoning')}")
            st.markdown(f"**Search Keywords Extracted**: `{', '.join(router_intent.get('keywords', []))}`")

        with tab_retrieval:
            st.markdown(f"**Search Query Used**: `{retrieval_data.get('search_query_used')}`")
            st.markdown("#### Retrieved Grounded Knowledge Snippets:")
            for src in retrieval_data.get("sources", []):
                with st.expander(f"📄 {src['title']} ({src['file']}) - Score: {src['score']}"):
                    st.write(src['content_preview'])

        with tab_reflection:
            st.markdown(f"**Initial Answer Draft**: Quality Score `{response_data.get('quality_score')}/10`")
            with st.expander("Show Initial Draft before Critique"):
                st.write(response_data.get("initial_draft"))
            
            st.markdown(f"**Self-Critique Assessment**:\n> {response_data.get('reflection_critique')}")
            
            st.markdown("**Iterative Improvements Applied**:")
            for imp in response_data.get("suggested_improvements", []):
                st.markdown(f"- ✅ {imp}")

        # Final Polished Answer Output
        st.markdown("---")
        st.markdown("### 🌟 Final Answer")
        
        st.markdown(f"""
        <div class="final-answer-card">
            {response_data.get('final_answer')}
        </div>
        """, unsafe_allow_html=True)
        
        # Sources Footer
        st.markdown("#### 📖 Referenced Knowledge Base Sources")
        sources_html = "".join([f'<span class="source-pill">📄 {s["title"]}</span>' for s in retrieval_data.get("sources", [])])
        st.markdown(sources_html, unsafe_allow_html=True)
        
        st.markdown("---")
        st.caption("🎓 **Horizon Campus — Faculty of Information Technology** | IT41043 Intelligent Systems (Agentic AI) Submission")
