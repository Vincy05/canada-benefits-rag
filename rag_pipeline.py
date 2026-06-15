import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from sentence_transformers import CrossEncoder
from openai import OpenAI

load_dotenv()

DOCS_DIR = "docs"


# ── LOAD ALL DOCUMENTS ──
def load_documents():
    loader = DirectoryLoader(
        DOCS_DIR,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )
    documents = loader.load()
    print(f"Loaded {len(documents)} documents")
    return documents


# ── STRATEGY A: FIXED-SIZE CHUNKING ──
def chunk_fixed_size(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    return chunks


# ── EMBEDDINGS (Nebius - Qwen3 Embedding model) ──
def get_embeddings():
    return OpenAIEmbeddings(
        model="Qwen/Qwen3-Embedding-8B",
        openai_api_base="https://api.studio.nebius.ai/v1",
        openai_api_key=os.getenv("NEBIUS_API_KEY"),
        check_embedding_ctx_length=False
    )


# ── STRATEGY B: SEMANTIC CHUNKING ──
def chunk_semantic(documents):
    embeddings = get_embeddings()

    splitter = SemanticChunker(
        embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=80
    )

    chunks = splitter.split_documents(documents)
    return chunks


# ── BUILD VECTOR STORES (run once) ──
def build_vectorstore(chunks, collection_name, persist_dir):
    embeddings = get_embeddings()

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=persist_dir
    )
    print(f"Built vectorstore '{collection_name}' "
          f"with {len(chunks)} chunks at {persist_dir}")
    return vectorstore


# ── LOAD EXISTING VECTOR STORES ──
def load_vectorstore(collection_name, persist_dir):
    embeddings = get_embeddings()
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_dir
    )


# ── ADD A SINGLE NEW DOCUMENT TO BOTH STORES ──
def add_document_to_stores(filepath, fixed_store, semantic_store):
    loader = TextLoader(filepath, encoding="utf-8")
    new_doc = loader.load()

    fixed_chunks = chunk_fixed_size(new_doc)
    fixed_store.add_documents(fixed_chunks)
    print(f"Added {len(fixed_chunks)} fixed-size chunks from {filepath}")

    semantic_chunks = chunk_semantic(new_doc)
    semantic_store.add_documents(semantic_chunks)
    print(f"Added {len(semantic_chunks)} semantic chunks from {filepath}")


# ── RETRIEVE (vector similarity only) ──
def retrieve(vectorstore, query, k=5):
    results = vectorstore.similarity_search(query, k=k)
    return results


def print_results(label, results):
    print(f"\n=== {label} ===")
    for i, doc in enumerate(results, 1):
        source = doc.metadata.get("source", "unknown")
        print(f"\n[{i}] Source: {source}")
        print(f"    Content: {doc.page_content[:200]}...")


# ── RERANKER (loads once, cached) ──
_reranker = None

def get_reranker():
    global _reranker
    if _reranker is None:
        print("Loading reranker model (first time only)...")
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker


# ── RETRIEVE WITH RERANKING ──
def retrieve_with_reranking(vectorstore, query, k_initial=10, k_final=3):
    candidates = vectorstore.similarity_search(query, k=k_initial)

    reranker = get_reranker()
    pairs = [[query, doc.page_content] for doc in candidates]
    scores = reranker.predict(pairs)

    scored = list(zip(candidates, scores))
    scored.sort(key=lambda x: x[1], reverse=True)

    return scored[:k_final]


def print_reranked_results(label, scored_results):
    print(f"\n=== {label} ===")
    for i, (doc, score) in enumerate(scored_results, 1):
        source = doc.metadata.get("source", "unknown")
        print(f"\n[{i}] Score: {score:.3f} | Source: {source}")
        print(f"    Content: {doc.page_content[:200]}...")


# ── GENERATION (OpenAI) ──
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

    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY")
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    )

    answer = response.choices[0].message.content
    return answer, sources


def print_generated_answer(question, scored_chunks):
    print(f"\nQUESTION: {question}")
    answer, sources = generate_answer(question, scored_chunks)
    print(f"\nANSWER:\n{answer}")
    print(f"\nSources used: {sources}")


# ═══════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════
if __name__ == "__main__":

    # ── ONE-TIME SETUP (already done - keep commented out) ──
    # docs = load_documents()
    # fixed_chunks = chunk_fixed_size(docs)
    # semantic_chunks = chunk_semantic(docs)
    # build_vectorstore(fixed_chunks, "fixed_chunks", "./chroma_fixed")
    # build_vectorstore(semantic_chunks, "semantic_chunks", "./chroma_semantic")

    # ── LOAD EXISTING STORES ──
    print("Loading existing vector stores...")
    fixed_store = load_vectorstore("fixed_chunks", "./chroma_fixed")
    semantic_store = load_vectorstore("semantic_chunks", "./chroma_semantic")
    print("Loaded both stores.\n")

    # ── KNOWN LIMITATION ──
    # The CCB amount/calculation page could not be scraped due to
    # repeated connection timeouts from canada.ca. CCB amount
    # questions correctly return "I don't know" rather than
    # hallucinating - documented as a corpus gap in the eval report.

    # ── FULL RAG TEST: Retrieve + Rerank + Generate ──
    print("\n\n" + "#"*60)
    print("FULL RAG PIPELINE TEST")
    print("#"*60)

    rag_questions = [
        # Normal / direct questions
        "How much will I receive from CPP at age 65?",
        "Am I eligible for Employment Insurance if I quit my job?",
        "What is the maximum CPP retirement pension amount?",
        "How do I apply for Old Age Security?",
        "What is the GST/HST credit and who is eligible?",

        # Multi-document / multi-topic questions
        "I'm 64, recently lost my job, and have two kids - "
        "what benefits might I qualify for?",
        "What's the difference between CPP and OAS?",
        "If I move abroad, what happens to my CPP and OAS payments?",
        "How do CCB and the GST/HST credit both relate to my tax return?",
        "Can I receive EI and CPP disability benefits at the same time?",

        # Edge cases - likely cannot be fully answered
        "What is the Canada Child Benefit amount for 2025?",
        "How much tax will I pay on my CPP income?",
        "What happens to my benefits if I declare bankruptcy?",
        "Can my employer opt me out of EI premiums?",
        "What is the CPP enhancement and how does it affect my pension?",

        # Ambiguous / vague questions
        "Am I eligible for benefits?",
        "How do I get more money from the government?",
    ]

    for question in rag_questions:
        print("\n" + "="*60)
        scored_chunks = retrieve_with_reranking(
            semantic_store, question, k_initial=10, k_final=3
        )
        print_generated_answer(question, scored_chunks)