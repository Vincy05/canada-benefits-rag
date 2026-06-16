import os
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from sentence_transformers import CrossEncoder
from openai import OpenAI

load_dotenv()

def get_secret(key):
    """Get API key from .env (local) or st.secrets (Streamlit Cloud)."""
    value = os.getenv(key)
    if not value and key in st.secrets:
        value = st.secrets[key]
    return value

# ── PAGE CONFIG ──
st.set_page_config(
    page_title="Canada Benefits Assistant",
    page_icon="🍁",
    layout="wide"
)


# ── EMBEDDINGS ──
@st.cache_resource
def get_embeddings():
    return OpenAIEmbeddings(
        model="Qwen/Qwen3-Embedding-8B",
        openai_api_base="https://api.studio.nebius.ai/v1",
        openai_api_key=get_secret("NEBIUS_API_KEY"),
        check_embedding_ctx_length=False
    )


# ── LOAD VECTOR STORES (cached) ──
@st.cache_resource
def load_vectorstore(collection_name, persist_dir):
    embeddings = get_embeddings()
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_dir
    )


# ── RERANKER (cached) ──
@st.cache_resource
def get_reranker():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


# ── RETRIEVE WITH RERANKING ──
def retrieve_with_reranking(vectorstore, query, k_initial=10, k_final=3):
    candidates = vectorstore.similarity_search(query, k=k_initial)

    reranker = get_reranker()
    pairs = [[query, doc.page_content] for doc in candidates]
    scores = reranker.predict(pairs)

    scored = list(zip(candidates, scores))
    scored.sort(key=lambda x: x[1], reverse=True)

    return scored[:k_final]


# ── GENERATION ──
def generate_answer(question, scored_chunks):
    context_parts = []
    sources = []
    for i, (doc, score) in enumerate(scored_chunks, 1):
        source_url = doc.metadata.get("source", "unknown")
        sources.append(source_url)
        context_parts.append(
            f"[Source {i}: {source_url}]\n{doc.page_content}"
        )

    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are a helpful assistant that answers questions about
Canadian government benefits (EI, CPP, OAS, CCB, GST/HST credit) using
ONLY the information provided in the sources below.

SOURCES:
{context}

QUESTION: {question}

INSTRUCTIONS:
- Answer using ONLY information from the sources above.
- Cite which source number(s) you used, like [Source 1], [Source 2].
- The sources may not directly state the exact figure asked for,
  but may contain closely related information (e.g. "maximum
  insurable earnings" relates to "maximum salary while on EI",
  or residency-based partial pension rules relate to "OAS while
  living abroad"). If so, use that related information to give
  the most helpful answer you can, and note that it's based on
  related information.
- Only say "I couldn't find this in the official benefit pages I
  have access to — please check canada.ca directly or speak with
  Service Canada" if the sources contain NOTHING relevant to the
  question at all.
- Do not invent dollar amounts, dates, or eligibility rules that
  are not stated or directly implied in the sources.
- Keep the answer concise and in plain language.
"""

    client = OpenAI(api_key=get_secret("OPENAI_API_KEY"))

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content, sources


# ── HEADER ──
st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(135deg, #d52b1e 0%, #b01e14 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        text-align: center;
        color: white;
    }
    .main-header h1 { font-size: 2.2rem; margin-bottom: 0.5rem; }
    .source-box {
        background: #f0f2f6;
        padding: 0.75rem;
        border-radius: 6px;
        font-size: 0.85rem;
        margin-top: 0.5rem;
    }
    </style>
    <div class="main-header">
        <h1>🍁 Canada Benefits Assistant</h1>
        <p>Currently covering <strong>Federal Benefits</strong> —
        EI · CPP · OAS · CCB · GST/HST Credit</p>
        <p style="font-size:0.85rem; opacity:0.85;">
        🚧 Provincial benefits coming soon —
        provincial benefits coming soon</p>
    </div>
""", unsafe_allow_html=True)


# ── SIDEBAR ──
with st.sidebar:
    st.header("🍁 Canada Benefits Assistant")
    st.markdown("""
    Many Canadians don't know what benefits they're
    entitled to — or find government pages too
    complicated to navigate. This app makes it simple.

    Ask any question in plain English and get a
    grounded answer cited directly from official
    government pages.
    """)

    st.success("✅ Currently Available — Federal Benefits")
    st.markdown("""
    - 🧾 Employment Insurance (EI)
    - 👴 Canada Pension Plan (CPP)
    - 🏦 Old Age Security (OAS)
    - 👶 Canada Child Benefit (CCB)
    - 💰 GST/HST Credit
    """)

    st.warning("🚧 Coming Soon — Provincial Benefits")
    st.markdown("""
    - 🏔️ British Columbia
    - 🌾 Alberta
    - 🍁 Ontario
    - ❄️ And more provinces...
    """)

    st.markdown("""
    ---
    **How it works:**
    - 63 official canada.ca pages indexed
    - AI finds the most relevant pages
    - Answer generated with citations
    - Sources shown so you can verify

    **Built by:** Vincy Sesumichael
    BI Specialist → Agentic AI
    GenAcademy Bootcamp — Week 2

    ---
    ⚠️ *Not official government advice.
    Always verify with canada.ca or call
    Service Canada: 1-800-206-7218*
    """)

    st.markdown("---")

    # ── QUICK LINKS ──
    st.subheader("🔗 Quick Resources")

    with st.expander("🇨🇦 Canada Benefits — Full List"):
        st.markdown("""
**Federal Benefits (canada.ca)**

🧾 **Employment Insurance (EI)**
[Apply for EI](https://www.canada.ca/en/services/benefits/ei.html)

👴 **Canada Pension Plan (CPP)**
[CPP Overview](https://www.canada.ca/en/services/benefits/publicpensions/cpp.html)

🏦 **Old Age Security (OAS)**
[OAS Overview](https://www.canada.ca/en/services/benefits/publicpensions/cpp/old-age-security.html)

👶 **Canada Child Benefit (CCB)**
[CCB Overview](https://www.canada.ca/en/revenue-agency/services/child-family-benefits/canada-child-benefit-overview.html)

💰 **GST/HST Credit**
[GST Credit](https://www.canada.ca/en/revenue-agency/services/child-family-benefits/goods-services-tax-harmonized-sales-tax-gst-hst-credit.html)

🦷 **Canadian Dental Care Plan**
[Dental Plan](https://www.canada.ca/en/health-canada/services/dental-care/canadian-dental-care-plan.html)

♿ **Canada Disability Benefit**
[Disability Benefit](https://www.canada.ca/en/employment-social-development/programs/canada-disability-benefit.html)

📅 **All Benefit Payment Dates**
[Payment Dates](https://www.canada.ca/en/services/benefits/calendar.html)
        """)

    with st.expander("📰 Canada Benefits News"):
        st.markdown("""
**Stay up to date on benefit changes**

📢 **Government of Canada News**
[Latest Announcements](https://www.canada.ca/en/news.html)

💬 **Federal Budget Updates**
[Federal Budget](https://www.budget.canada.ca/index-en.html)

📋 **Service Canada Updates**
[Service Canada News](https://www.canada.ca/en/employment-social-development/news.html)

🔔 **EI Premium Rate Changes**
[EI Rates](https://www.canada.ca/en/revenue-agency/services/tax/businesses/topics/payroll/payroll-deductions-contributions/employment-insurance-ei/ei-premium-rates-maximums.html)

💡 *Benefit amounts change every January —
always check canada.ca for the latest figures.*
        """)

    with st.expander("🌐 Benefits and More"):
        st.markdown("""
**Additional Resources**

🏛️ **Benefit Finder Tool**
[Find Your Benefits](https://benefitsfinder.services.gc.ca/hm)

📞 **Service Canada — Contact**
[Find an Office](https://www.canada.ca/en/employment-social-development/corporate/contact/service-canada-offices.html)
1-800-206-7218

🏥 **Provincial Benefits**
[BC Benefits](https://www2.gov.bc.ca/gov/content/family-social-supports)
[Ontario Benefits](https://www.ontario.ca/page/social-assistance)
[Alberta Benefits](https://www.alberta.ca/income-support.aspx)

🧮 **Benefit Calculators**
[EI Estimator](https://www.canada.ca/en/employment-social-development/services/my-account/ei-benefits-estimator.html)
[OAS Estimator](https://www.canada.ca/en/services/benefits/publicpensions/cpp/old-age-security/payments/tab1-1.html)
[CCB Calculator](https://www.canada.ca/en/revenue-agency/services/child-family-benefits/child-family-benefits-calculator.html)

📱 **My Service Canada Account**
[Sign In](https://www.canada.ca/en/employment-social-development/services/my-account.html)

⚠️ *Not official government advice.
Always verify with canada.ca or call
Service Canada: 1-800-206-7218*
        """)


# ── LOAD STORES ──
# Use semantic chunking — best retrieval quality
active_store = load_vectorstore("semantic_chunks", "./chroma_semantic")


# ── EXAMPLE QUESTIONS ──
st.markdown("**Try asking:**")
example_cols = st.columns(3)
examples = [
    "How much will I receive from CPP at age 65?",
    "Am I eligible for EI if I quit my job?",
    "Can I get OAS if I live outside Canada?"
]
for col, ex in zip(example_cols, examples):
    if col.button(ex):
        st.session_state["question_input"] = ex


# ── QUESTION INPUT ──
question = st.text_input(
    "Ask a question about Canadian government benefits:",
    key="question_input",
    placeholder="e.g. How much will I receive from CPP at age 65?"
)

ask_clicked = st.button("Ask", type="primary")


# ── HANDLE QUERY ──
if ask_clicked and question:
    with st.spinner("Searching official benefit pages..."):
        scored_chunks = retrieve_with_reranking(
            active_store, question, k_initial=10, k_final=3
        )
        answer, sources = generate_answer(question, scored_chunks)

    st.markdown("### Answer")
    st.markdown(answer)

    st.markdown("### Sources used")
    for i, (doc, score) in enumerate(scored_chunks, 1):
        source_url = doc.metadata.get("source", "unknown")
        with st.expander(f"Source {i}: {source_url} (relevance score: {score:.2f})"):
            st.markdown(f"<div class='source-box'>{doc.page_content}</div>",
                        unsafe_allow_html=True)

elif ask_clicked and not question:
    st.warning("Please enter a question first.")