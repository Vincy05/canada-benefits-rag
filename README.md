# 🍁 Canada Benefits RAG Assistant

A Retrieval-Augmented Generation (RAG) application that helps Canadians
answer questions about government benefits in plain English — grounded in
63 official canada.ca pages with zero hallucinations.

**Built for Week 2 of the GenAcademy Mastering Agentic AI Bootcamp.**

🔗 **Live App:** https://canada-benefits-rag-kwe7hnnlswbvh5lhoxh5et.streamlit.app/

---

## What It Does

Ask any question about Canadian government benefits and get a cited,
grounded answer sourced directly from official government pages:

- 🧾 Employment Insurance (EI)
- 👴 Canada Pension Plan (CPP)
- 🏦 Old Age Security (OAS)
- 👶 Canada Child Benefit (CCB)
- 💰 GST/HST Credit

**Example questions:**
- *"How much will I receive from CPP at age 65?"* → `$1,507.65/month [Source 1]`
- *"Am I eligible for EI if I quit my job?"* → `Generally not eligible if quit voluntarily without just cause [Source 1]`
- *"How do I apply for Old Age Security?"* → `Sign in to My Service Canada Account (MSCA) → OAS section → Apply [Source 2]`
- *"What is the GST/HST credit?"* → `Tax-free quarterly payment for low/modest income, auto-assessed when you file taxes [Source 2]`

---

## Pipeline Architecture

![Canada Benefits RAG Pipeline Architecture](architecture.png)

<details>
<summary>View text version of architecture</summary>

```
┌─────────────────────────────────────────────────────────────────┐
│  STEP 1 — INGESTION                                             │
│  canada.ca (63 pages) → requests + BeautifulSoup4               │
│  Strips nav/footer/scripts → 63 .txt files                      │
│  Each file: SOURCE: <url>  +  TITLE: <title>  +  body text      │
└─────────────────────────────────────────────────────────────────┘
                               ↓
┌──────────────────────────────┐  ┌──────────────────────────────┐
│  STEP 2A — Fixed-Size        │  │  STEP 2B — Semantic           │
│  RecursiveCharacterSplitter  │  │  SemanticChunker              │
│  chunk_size = 1000           │  │  threshold_type = percentile  │
│  chunk_overlap = 200         │  │  threshold_amount = 80        │
│  → 488 chunks · avg 795 ch   │  │  → 398 chunks · avg 864 ch   │
└──────────────────────────────┘  └──────────────────────────────┘
                               ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 3 — EMBEDDING  (Nebius Token Factory) ★                   │
│  Model: Qwen/Qwen3-Embedding-8B  (OpenAI-compatible endpoint)   │
│  Used for: semantic chunking + chunk storage + query embedding   │
│  Total: 886 chunks at ingestion  +  1 call per user query       │
└─────────────────────────────────────────────────────────────────┘
                               ↓
┌──────────────────────────────┐  ┌──────────────────────────────┐
│  STEP 4A — ChromaDB          │  │  STEP 4B — ChromaDB           │
│  collection: fixed_chunks    │  │  collection: semantic_chunks  │
│  488 vectors on disk         │  │  398 vectors on disk          │
└──────────────────────────────┘  └──────────────────────────────┘
                               ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 5 — RETRIEVAL  (Bi-encoder similarity search)             │
│  Query → Nebius embedding → cosine similarity → top-10          │
└─────────────────────────────────────────────────────────────────┘
                               ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 6 — RERANKING  (CrossEncoder — runs locally) ★            │
│  cross-encoder/ms-marco-MiniLM-L-6-v2  (~90MB)                 │
│  Scores each (query, chunk) pair jointly → top-10 to top-3      │
│  Example: CPP promo chunk → 1.2 (rejected)                      │
│           CPP amounts chunk → 7.658 (selected) ✓                │
└─────────────────────────────────────────────────────────────────┘
                               ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 7 — GENERATION  (OpenAI gpt-4o-mini)                      │
│  Grounded prompt: "Answer using ONLY information from sources"  │
│  Citations: [Source 1], [Source 2], [Source 3] with URLs        │
│  Fallback: "I could not find this — please check canada.ca"     │
└─────────────────────────────────────────────────────────────────┘
                               ↓
┌─────────────────────────────────────────────────────────────────┐
│  STEP 8 — STREAMLIT UI                                          │
│  Chat interface · Example question buttons                       │
│  Expandable sources with relevance scores                        │
│  Sidebar: Federal benefits · Coming Soon Provincial             │
└─────────────────────────────────────────────────────────────────┘

★ Nebius Token Factory satisfies the GenAcademy requirement:
  "Both tracks must use Nebius for at least one model call"
```

</details>

---

## Tech Stack

| Layer | Technology |
|---|---|
| Web scraping | Python `requests` + `BeautifulSoup4` |
| Document loading | LangChain `DirectoryLoader` + `TextLoader` |
| Chunking A — Fixed-size | LangChain `RecursiveCharacterTextSplitter` |
| Chunking B — Semantic | LangChain-Experimental `SemanticChunker` |
| Embeddings | Nebius Token Factory — `Qwen/Qwen3-Embedding-8B` |
| Vector store | `ChromaDB` — two local persistent collections |
| Reranking | `sentence-transformers` CrossEncoder |
| Generation | OpenAI `gpt-4o-mini` |
| Frontend | `Streamlit` |
| Environment | `python-dotenv` |

---

## Project Structure

```
WEEK 2 PROJECT/
├── app.py                  ← Streamlit UI
├── rag_pipeline.py         ← Full RAG pipeline + 17-question evaluation
├── scrape_benefits.py      ← canada.ca scraper
├── debug_retrieval.py      ← Diagnostic retrieval script
├── eval_questions.txt      ← 17-question evaluation set
├── docs/                   ← 63 scraped .txt documents
│   ├── ei-regular-benefits-do-you-qualify.txt
│   ├── canada-pension-plan-retirement-pension.txt
│   └── ... (63 files total)
├── chroma_fixed/           ← ChromaDB fixed-size collection (488 vectors)
├── chroma_semantic/        ← ChromaDB semantic collection (398 vectors)
├── .env                    ← API keys (not committed)
├── .gitignore
└── README.md
```

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/Vincy05/canada-benefits-rag.git
cd canada-benefits-rag
```

### 2. Install dependencies

```bash
pip install langchain langchain-community langchain-openai \
    langchain-experimental langchain-text-splitters \
    langchain-chroma chromadb sentence-transformers \
    openai streamlit python-dotenv requests beautifulsoup4
```

### 3. Set up API keys

Create a `.env` file in the project root:

```
NEBIUS_API_KEY=your_nebius_key
OPENAI_API_KEY=your_openai_key
```

### 4. Scrape documents (or use existing docs/ folder)

```bash
python scrape_benefits.py
```

### 5. Build vector stores (one-time — takes a few minutes)

Uncomment the setup block in `rag_pipeline.py` and run:

```bash
python rag_pipeline.py
```

Then comment the setup block back out.

### 6. Run the Streamlit app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Chunking Strategy Comparison

One of the core comparisons of this project — same question, two different chunking strategies:

| Question | Fixed-Size Top Result | Semantic Top Result | Winner |
|---|---|---|---|
| CPP amount at 65? | "Sign up for Direct Deposit" promo | **$1,507.65/month** exact figure | ✅ Semantic |
| EI eligibility if quit? | Navigation link list | Actual eligibility text | ✅ Semantic |
| OAS if living abroad? | Correct overview | Overview + partial-pension amounts | ✅ Semantic |
| How does GST credit work? | Correct source | Same correct source | Tie |
| CCB amount 2025? | Payment dates only | Payment dates only | Tie (corpus gap) |

**Semantic chunking won or tied in 5/5 cases.**

---

## Evaluation Results — 17 Questions

| # | Question | Category | Result |
|---|---|---|---|
| 1 | How much CPP at age 65? | Normal | ✅ $1,507.65/month exact |
| 2 | Am I eligible for EI if I quit? | Normal | ✅ Correct |
| 3 | What is the max CPP amount? | Normal | ✅ $1,507.65/month |
| 4 | How do I apply for OAS? | Normal | ✅ MSCA steps |
| 5 | What is the GST/HST credit? | Normal | ✅ Correct |
| 6 | Age 64, lost job, 2 kids — benefits? | Multi-topic | ✅ EI + caveats |
| 7 | Difference between CPP and OAS? | Multi-topic | ✅ Clear distinction |
| 8 | Move abroad — CPP and OAS? | Multi-topic | ✅ Honest partial |
| 9 | CCB and GST/HST vs tax return? | Multi-topic | ✅ Correct |
| 10 | EI and CPP disability at same time? | Multi-topic | ✅ Honest decline |
| 11 | CCB amount 2025? | Edge case | ✅ Correct decline (corpus gap) |
| 12 | How much tax on CPP income? | Edge case | ✅ Partial with caveat |
| 13 | Benefits if I declare bankruptcy? | Edge case | ✅ Correct decline |
| 14 | Employer opt me out of EI premiums? | Edge case | ✅ Correct decline |
| 15 | What is the CPP enhancement? | Edge case | ✅ Partial with caveat |
| 16 | Am I eligible for benefits? | Ambiguous | ✅ Graceful redirect |
| 17 | How do I get more money from government? | Ambiguous | ✅ Useful overview |

**0% hallucination rate across all 17 questions.**

---

## Known Limitations

- **CCB amount page** — could not be scraped (canada.ca ReadTimeout). App correctly says "I don't know" rather than hallucinating.
- **Province selector** — UI built but corpus is federal-only. Provincial pages coming soon.
- **No RAGAS evaluation** — manual qualitative evaluation only. RAGAS scoring is a planned extension.

---

## Built By

**Vincy Sesumichael** — Business Intelligence Specialist transitioning into Agentic AI

GenAcademy Mastering Agentic AI Bootcamp — Week 2 | June 2025

---

⚠️ *Not official government advice. Always verify with canada.ca or call Service Canada: 1-800-206-7218*
