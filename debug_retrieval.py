import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from sentence_transformers import CrossEncoder

load_dotenv()


def get_embeddings():
    return OpenAIEmbeddings(
        model="Qwen/Qwen3-Embedding-8B",
        openai_api_base="https://api.studio.nebius.ai/v1",
        openai_api_key=os.getenv("NEBIUS_API_KEY"),
        check_embedding_ctx_length=False
    )


def load_vectorstore(collection_name, persist_dir):
    embeddings = get_embeddings()
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_dir
    )


_reranker = None

def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker


def retrieve_with_reranking(vectorstore, query, k_initial=10, k_final=3):
    candidates = vectorstore.similarity_search(query, k=k_initial)
    reranker = get_reranker()
    pairs = [[query, doc.page_content] for doc in candidates]
    scores = reranker.predict(pairs)
    scored = list(zip(candidates, scores))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k_final]


if __name__ == "__main__":
    semantic_store = load_vectorstore("semantic_chunks", "./chroma_semantic")

    questions = [
        "What is the Canada Child Benefit amount for 2025?",
        "Can I get Old Age Security if I live outside Canada?",
        "What is the maximum salary I can earn while collecting EI?"
    ]

    for q in questions:
        print("\n" + "="*70)
        print(f"QUESTION: {q}")
        print("="*70)

        scored = retrieve_with_reranking(semantic_store, q, k_initial=10, k_final=3)

        for i, (doc, score) in enumerate(scored, 1):
            print(f"\n--- Chunk {i} (score: {score:.3f}) ---")
            print(f"Source: {doc.metadata.get('source')}")
            print(f"FULL CONTENT:\n{doc.page_content}")
            print("-"*70)