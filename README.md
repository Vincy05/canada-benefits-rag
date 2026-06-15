# 🍁 Canada Benefits RAG Assistant

A Retrieval-Augmented Generation (RAG) application that helps Canadians
answer questions about government benefits in plain English — grounded in
63 official canada.ca pages with zero hallucinations.

**Built for Week 2 of the GenAcademy Mastering Agentic AI Bootcamp.**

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
- *"How much will I receive from CPP at age 65?"*
- *"Am I eligible for EI if I quit my job?"*
- *"How do I apply for Old Age Security?"*
- *"What is the GST/HST credit and who is eligible?"*

---

## Pipeline Architecture

```
canada.ca (63 pages)
        |
   BeautifulSoup scraper
        |
   63 .txt documents
        |
   +------------------+------------------+
   |                                     |
Fixed-size chunking               Semantic chunking
488 chunks · avg 795 chars        398 chunks · avg 864 chars
   |                                     |
   +------------------+------------------+
                      |
   Nebius Qwen3-Embedding-8B
                      |
   ChromaDB (two collections)
   fixed_chunks · semantic_chunks
                      |
   Vector similarity retrieval (top-10)
                      |
   CrossEncoder reranking → top-3
                      |
   OpenAI gpt-4o-mini generation
   (grounded · cited · I-don't-know fallback)
                      |
   Streamlit chat UI
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Web scraping | Python requests + BeautifulSoup4 |
| Document loading | LangChain DirectoryLoader + TextLoader |
| Chunking A (fixed-size) | LangChain RecursiveCharacterTextSplitter |
| Chunking B (semantic) | LangChain-Experimental SemanticChunker |
| Embeddings | Nebius Token Factory — Qwen/Qwen3-Embedding-8B |
| Vector store | ChromaDB — two local persistent collections |
| Reranking | sentence-transformers CrossEncoder |
| Generation | OpenAI gpt-4o-mini |
| Frontend | Streamlit |

---

## Project Structure

```
WEEK 2 PROJECT/
├── app.py                  ← Streamlit UI
├── rag_pipeline.py         ← Full RAG pipeline + evaluation
├── scrape_benefits.py      ← canada.ca scraper
├── debug_retrieval.py      ← Diagnostic retrieval script
├── eval_questions.txt      ← 17-question evaluation set
├── docs/                   ← 63 scraped .txt documents
├── chroma_fixed/           ← ChromaDB fixed-size collection
├── chroma_semantic/        ← ChromaDB semantic collection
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
    openai anthropic streamlit python-dotenv \
    requests beautifulsoup4
```

### 3. Set up API keys

Create a `.env` file:

```
NEBIUS_API_KEY=your_nebius_key
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key
```

### 4. Scrape documents (or use existing docs/ folder)

```bash
python scrape_benefits.py
```

### 5. Build vector stores (one-time, takes a few minutes)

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

## Evaluation Results

17 questions tested across Normal, Multi-topic, Edge case, and Ambiguous
categories:

- **0% hallucination rate** across all 17 questions
- **12/17 direct useful answers** with citations
- **4/17 correct honest declines** (genuine corpus gaps)
- **1/17 partial answer** with honest caveat (CPP abroad)

Key finding: Semantic chunking outperformed fixed-size chunking in 4/5
test cases. The clearest win — CPP amount question: fixed-size returned
a "Sign up for Direct Deposit" promotional block, semantic chunking
returned "$1,507.65/month" exact answer.

---

## Known Limitations

- CCB amount page not scraped (canada.ca ReadTimeout) — correctly
  returns "I don't know" rather than hallucinating
- Province selector UI built but corpus is federal-only
- No formal RAGAS evaluation (manual qualitative only)

---

## Built By

**Vincy Sesumichael** — Business Intelligence Specialist transitioning
into Agentic AI

GenAcademy Mastering Agentic AI Bootcamp — Week 2 | June 2025

---

⚠️ *Not official government advice. Always verify with canada.ca or
call Service Canada: 1-800-206-7218*
