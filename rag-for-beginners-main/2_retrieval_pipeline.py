# from langchain_chroma import Chroma
# from langchain_openai import OpenAIEmbeddings
# from dotenv import load_dotenv

# load_dotenv()

# persistent_directory = "db/chroma_db"

# # Load embeddings and vector store
# embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

# db = Chroma(
#     persist_directory=persistent_directory,
#     embedding_function=embedding_model,
#     collection_metadata={"hnsw:space": "cosine"}  
# )

# # Search for relevant documents
# query = "How much did Microsoft pay to acquire GitHub?"

# retriever = db.as_retriever(search_kwargs={"k": 5})

# # retriever = db.as_retriever(
# #     search_type="similarity_score_threshold",
# #     search_kwargs={
# #         "k": 5,
# #         "score_threshold": 0.3  # Only return chunks with cosine similarity ≥ 0.3
# #     }
# # )

# relevant_docs = retriever.invoke(query)

# print(f"User Query: {query}")
# # Display results
# print("--- Context ---")
# for i, doc in enumerate(relevant_docs, 1):
#     print(f"Document {i}:\n{doc.page_content}\n")


# # Synthetic Questions: 

# # 1. "What was NVIDIA's first graphics accelerator called?"
# # 2. "Which company did NVIDIA acquire to enter the mobile processor market?"
# # 3. "What was Microsoft's first hardware product release?"
# # 4. "How much did Microsoft pay to acquire GitHub?"
# # 5. "In what year did Tesla begin production of the Roadster?"
# # 6. "Who succeeded Ze'ev Drori as CEO in October 2008?"
# # 7. "What was the name of the autonomous spaceport drone ship that achieved the first successful sea landing?"
# # 8. "What was the original name of Microsoft before it became Microsoft?"
import os
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# Path to vector DB created by ingestion (resolved relative to script)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PERSIST_DIRECTORY = os.path.join(SCRIPT_DIR, "db", "chroma_db")


def load_vectorstore():
    """Load existing Chroma vector database"""

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma(
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embedding_model,
        collection_metadata={"hnsw:space": "cosine"}
    )

    return vectorstore


def run_query(query):
    """Search vector DB and return most relevant chunks"""

    db = load_vectorstore()

    # Retriever configuration
    retriever = db.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={
            "k": 4,
            "score_threshold": 0.25
        }
    )

    relevant_docs = retriever.invoke(query)

    print("\n===================================")
    print(f"User Query:\n{query}")
    print("===================================\n")

    if not relevant_docs:
        print("No relevant documents found.")
        return

    print("Retrieved Context:\n")

    for i, doc in enumerate(relevant_docs, 1):
        print(f"Document {i}")
        print(doc.page_content)
        print("\n-----------------------------------\n")


if __name__ == "__main__":

    query = "How much did Microsoft pay to acquire GitHub?"

    run_query(query)
