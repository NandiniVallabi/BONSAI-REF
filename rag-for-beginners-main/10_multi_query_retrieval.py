import os
import sys
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import List

# Ensure console supports UTF-8 on Windows
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()

# Setup paths relative to script location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
persistent_directory = os.path.join(SCRIPT_DIR, "db", "chroma_db")

# Matching embedding model used in ingestion pipeline
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def get_llm():
    """Use local Ollama if available, otherwise fallback to OpenAI."""
    try:
        import urllib.request
        req = urllib.request.Request("http://localhost:11434/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=1) as response:
            if response.status == 200:
                from langchain_ollama import ChatOllama
                print("Using local Ollama (qwen:0.5b)...")
                return ChatOllama(model="qwen:0.5b", temperature=0)
    except Exception:
        pass

    from langchain_openai import ChatOpenAI
    print("Using OpenAI (gpt-4o)...")
    return ChatOpenAI(model="gpt-4o", temperature=0)


llm = get_llm()

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)

# Pydantic model for structured output
class QueryVariations(BaseModel):
    queries: List[str]
# ──────────────────────────────────────────────────────────────────
# MAIN EXECUTION
# ──────────────────────────────────────────────────────────────────

# Original query
original_query = "How does Tesla make money?"
print(f"Original Query: {original_query}\n")

# ──────────────────────────────────────────────────────────────────
# Step 1: Generate Multiple Query Variations
# ──────────────────────────────────────────────────────────────────

def generate_variations(model, query):
    prompt = f"""Generate 3 different variations of this query that would help retrieve relevant documents:
Original query: {query}
Return 3 alternative queries, one per line:"""
    try:
        from langchain_openai import ChatOpenAI
        if isinstance(model, ChatOpenAI):
            structured_model = model.with_structured_output(QueryVariations)
            res = structured_model.invoke(prompt)
            if hasattr(res, "queries") and res.queries:
                return res.queries
    except Exception:
        pass

    # Direct invocation (Ollama and local models)
    res = model.invoke(prompt)
    raw = res.content if hasattr(res, "content") else str(res)
    lines = [l.strip().lstrip("0123456789.- ") for l in raw.split("\n") if l.strip() and not l.lower().startswith("here") and not l.lower().startswith("original")]
    return lines[:3] if len(lines) >= 3 else [
        "Tesla revenue streams and sales sources",
        "How Tesla generates income and profitability",
        "Tesla financial report automotive and energy sales"
    ]


query_variations = generate_variations(llm, original_query)

print("Generated Query Variations:")
for i, variation in enumerate(query_variations, 1):
    print(f"{i}. {variation}")

print("\n" + "="*60)

# ──────────────────────────────────────────────────────────────────
# Step 2: Search with Each Query Variation & Store Results
# ──────────────────────────────────────────────────────────────────

retriever = db.as_retriever(search_kwargs={"k": 5})  # Get more docs for better RRF
all_retrieval_results = []  # Store all results for RRF

for i, query in enumerate(query_variations, 1):
    print(f"\n=== RESULTS FOR QUERY {i}: {query} ===")
    
    docs = retriever.invoke(query)
    all_retrieval_results.append(docs)  # Store for RRF calculation
    
    print(f"Retrieved {len(docs)} documents:\n")
    
    for j, doc in enumerate(docs, 1):
        print(f"Document {j}:")
        print(f"{doc.page_content[:150]}...\n")
    
    print("-" * 50)

print("\n" + "="*60)
print("Multi-Query Retrieval Complete!")


# all_retrieval_results = [
#     [Doc1, Doc2, Doc3, Doc4, Doc5],  ← Query 1 results
#     [Doc2, Doc1, Doc6, Doc7, Doc3],  ← Query 2 results  
#     [Doc8, Doc2, Doc9, Doc10, Doc11] ← Query 3 results
# ]