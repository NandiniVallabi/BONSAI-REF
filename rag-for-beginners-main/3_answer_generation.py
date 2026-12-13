import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# Load environment variables (e.g. OPENAI_API_KEY)
load_dotenv()

# Robust path handling: ensures it works regardless of current working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PERSIST_DIRECTORY = os.path.join(SCRIPT_DIR, "db", "chroma_db")


def load_vectorstore():
    """Load existing Chroma vector database with matching embedding model."""
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = Chroma(
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embedding_model,
        collection_metadata={"hnsw:space": "cosine"}
    )

    return db


def get_llm():
    """Use local Ollama if running, otherwise seamlessly fall back to OpenAI."""
    # Check if local Ollama daemon is active
    try:
        import urllib.request
        req = urllib.request.Request("http://localhost:11434/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=1) as response:
            if response.status == 200:
                from langchain_community.llms import Ollama
                print("Connecting to local Ollama (qwen:0.5b)...")
                return Ollama(model="qwen:0.5b")
    except Exception:
        pass

    # Fallback to OpenAI if OPENAI_API_KEY is available
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI
        print("Ollama not running locally. Using OpenAI (gpt-4o-mini)...")
        return ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # Default to Ollama
    from langchain_community.llms import Ollama
    return Ollama(model="qwen:0.5b")


def run_rag(query):
    db = load_vectorstore()

    retriever = db.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={
            "k": 4,
            "score_threshold": 0.25
        }
    )

    docs = retriever.invoke(query)

    if not docs:
        print("No relevant documents found.")
        return

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""Answer the question using ONLY the context below.

Context:
{context}

Question:
{query}

Answer:
"""

    llm = get_llm()
    response = llm.invoke(prompt)

    # Handle both ChatModel (AIMessage) and completion LLM (str)
    answer_text = response.content if hasattr(response, "content") else str(response)

    print("\n=====================================")
    print("Question:")
    print(query)

    print("\nAnswer:")
    print(answer_text.strip())

    print("\n=====================================")


if __name__ == "__main__":
    query = "How much did Microsoft pay to acquire GitHub?"
    run_rag(query)

