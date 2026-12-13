# BONSAI-REF

Hands-on Retrieval-Augmented Generation (RAG) reference project covering document ingestion, chunking strategies, retrieval techniques, multimodal RAG, hybrid search, and reranking with LangChain and ChromaDB.

## Project Structure

All runnable scripts, notebooks, and sample documents live inside [`rag-for-beginners-main/`](rag-for-beginners-main/):

### Core RAG Pipeline
| File | Description |
| --- | --- |
| `1_ingestion_pipeline.py` | Loads `.txt` documents from `docs/`, splits them into chunks, creates embeddings (`sentence-transformers/all-MiniLM-L6-v2`), and persists them to ChromaDB (`db/chroma_db`). |
| `2_retrieval_pipeline.py` | Loads the persisted ChromaDB store and retrieves top matching chunks for a query. |
| `3_answer_generation.py` | End-to-end RAG answer generation using ChromaDB context and local Ollama (`qwen:0.5b`) with automatic fallback to OpenAI (`ChatOpenAI`). |
| `4_history_aware_generation.py` | Multi-turn conversational RAG maintaining chat history across follow-up questions. |

### Chunking Strategies
| File | Description |
| --- | --- |
| `5_recursive_character_text_spliiter.py` | Demonstrates `CharacterTextSplitter` vs. `RecursiveCharacterTextSplitter`. |
| `6_semantic_chunking.py` | Splits text by semantic similarity using `SemanticChunker` (`HuggingFaceEmbeddings` by default, or `OpenAIEmbeddings` when `USE_OPENAI_EMBEDDINGS=true`). |
| `7_agentic_chunking.py` | LLM-guided chunking using local Ollama (`qwen:0.5b`) or OpenAI (`gpt-3.5-turbo`). |

### Advanced Retrieval & Multimodal RAG
| File | Description |
| --- | --- |
| `8_multi_modal_rag.ipynb` | Multimodal PDF RAG using `unstructured` (`partition_pdf`), `OpenAIEmbeddings` (`text-embedding-3-small`), `ChatOpenAI` (`gpt-4o`), and ChromaDB. |
| `9_retrieval_methods.py` | Compares basic similarity search, score-threshold filtering, and Maximum Marginal Relevance (MMR). |
| `10_multi_query_retrieval.py` | Generates multiple query variations to improve recall from ChromaDB. |
| `11_reciprocal_rank_fusion.py` | Merges and re-scores results across multiple queries using Reciprocal Rank Fusion (RRF). |
| `12_hybrid_search.ipynb` | Combines dense vector search (`Chroma` + `OpenAIEmbeddings`) with sparse keyword search (`BM25Retriever`) via `EnsembleRetriever`. |
| `13_reranker.ipynb` | Applies `CohereRerank` (`rerank-english-v3.0`) on top of hybrid retrieval before generating answers with `ChatOpenAI` (`gpt-4o`). |

### Data & Supporting Files
- `docs/` — Sample `.txt` company profiles (`Google.txt`, `Microsoft.txt`, `Nvidia.txt`, `SpaceX.txt`, `Tesla.txt`) and `attention-is-all-you-need.pdf`.
- `synthetic_questions.txt` — Sample test questions for evaluating retrieval.
- `requirements.txt` — Python package dependencies.

## Setup & Usage

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows (PowerShell)
   .\venv\Scripts\Activate.ps1
   # macOS / Linux
   source venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   cd rag-for-beginners-main
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Create a `.env` file inside `rag-for-beginners-main/` (never commit `.env`):
   ```env
   OPENAI_API_KEY=your_openai_api_key
   COHERE_API_KEY=your_cohere_api_key   # Required for 13_reranker.ipynb
   ```
   > Several scripts (`3`, `4`, `7`, `10`, `11`) automatically use a local [Ollama](https://ollama.com/) instance (`qwen:0.5b`) if running on `http://localhost:11434`, and fall back to OpenAI otherwise.

4. **Build the vector database and run the pipeline:**
   ```bash
   python 1_ingestion_pipeline.py
   python 2_retrieval_pipeline.py
   python 3_answer_generation.py
   ```
