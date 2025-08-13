import ollama
from llama_index.core import Settings
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama as LlamaIndexOllama

DEFAULT_EMBEDDING_MODEL = 'nomic-embed-text:137m-v1.5-fp16'

import subprocess

def get_ollama_models():
    """
    Returns a list of available Ollama models by calling the Ollama CLI.
    This method is more robust than using the python library.
    """
    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            check=True,
            encoding='utf-8'
        )
        lines = result.stdout.strip().split("\n")[1:]  # Skip header
        models = []
        for line in lines:
            parts = line.split()
            if parts:
                models.append(parts[0])
        return models
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"Error getting Ollama models: {e}")
        print("Please ensure the Ollama CLI is installed and in your PATH.")
        return []

def setup_llm_and_embed(llm_model_name: str, embed_model_name: str):
    """
    Sets up the LLM and embedding models in LlamaIndex Settings.
    Also unloads the old model if it exists.
    """
    print(f"Setting up models. LLM: {llm_model_name}, Embedding: {embed_model_name}")

    # In LlamaIndex, settings are global. Setting a new one overwrites the old.
    # The underlying ollama library handles loading/unloading, but we can be explicit
    # if needed in the future. For now, LlamaIndex handles this.

    Settings.llm = LlamaIndexOllama(model=llm_model_name, request_timeout=300.0)
    Settings.embed_model = OllamaEmbedding(model_name=embed_model_name)

    print("Models have been set in LlamaIndex.")

import os
import shutil
import chromadb
from llama_index.core import VectorStoreIndex, StorageContext, SimpleDirectoryReader
from llama_index.vector_stores.chroma import ChromaVectorStore
import tempfile

# --- Constants ---
DB_BASE_DIR = "./chroma_db_stores"

def ingest_document(filepath: str):
    """
    Processes and ingests a single document into a dedicated ChromaDB vector store.
    Returns the path to the persistent storage directory for the document.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Document not found at {filepath}")

    doc_filename = os.path.basename(filepath)
    persist_dir = os.path.join(DB_BASE_DIR, doc_filename.replace('.', '_'))

    print(f"--- Starting Ingestion for {doc_filename} ---")
    print(f"Vector store location: {persist_dir}")

    # 1. Wipe and recreate the specific document's vector store directory
    if os.path.exists(persist_dir):
        print(f"Wiping previous database at {persist_dir}")
        shutil.rmtree(persist_dir)
    os.makedirs(persist_dir, exist_ok=True)

    # 2. Initialize ChromaDB client for this document
    db = chromadb.PersistentClient(path=persist_dir)
    chroma_collection = db.get_or_create_collection(doc_filename)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # 3. Load the document
    # SimpleDirectoryReader needs a directory, so we create a temporary one
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_filepath = os.path.join(temp_dir, doc_filename)
        shutil.copy(filepath, temp_filepath)

        print(f"Loading document: {doc_filename}")
        documents = SimpleDirectoryReader(temp_dir).load_data()
        if not documents:
            print("Could not load any documents.")
            return None
        print(f"Loaded {len(documents)} part(s) from the document.")

    # 4. Create index and ingest the document
    print("Creating index and ingesting document into ChromaDB...")
    VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        show_progress=True
    )
    print("--- Ingestion Complete ---")
    return persist_dir

from llama_index.core import PromptTemplate
from llama_index.core.vector_stores import VectorStoreQuery, MetadataFilters, ExactMatchFilter

SYSTEM_PROMPT_RAG = """
You are a helpful study assistant. You will be provided with context from a document.
Your task is to answer the user's question based *only* on the provided context.
If the context does not contain the answer, state that you cannot answer based on the provided information.
Be concise and clear in your response. If the user asks a question in a specific language,
please respond in that same language.

Context:
{context_str}

User Question: {query_str}
"""

class ChatManager:
    """Manages the chat state and interaction with the RAG pipeline."""
    def __init__(self):
        self.query_engine = None
        self.doc_path = None
        self.db_persist_dir = None

    def setup_pipeline(self, doc_path: str, llm_model: str, embed_model: str):
        """Sets up the entire pipeline: models, ingestion, and query engine."""
        self.doc_path = doc_path
        print("--- Setting up new pipeline ---")
        setup_llm_and_embed(llm_model, embed_model)
        self.db_persist_dir = ingest_document(doc_path)
        if self.db_persist_dir:
            self.initialize_chat_engine()
        else:
            raise RuntimeError("Failed to ingest document and set up database.")
        print("--- Pipeline setup complete ---")

    def initialize_chat_engine(self):
        """Initializes the query engine from the persistent vector store."""
        if not self.db_persist_dir or not os.path.exists(self.db_persist_dir):
            raise FileNotFoundError(f"ChromaDB directory not found at {self.db_persist_dir}")

        print(f"Loading ChromaDB client from {self.db_persist_dir}...")
        doc_filename = os.path.basename(self.doc_path)
        db = chromadb.PersistentClient(path=self.db_persist_dir)
        chroma_collection = db.get_collection(doc_filename)
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

        index = VectorStoreIndex.from_vector_store(vector_store=vector_store)

        qa_template = PromptTemplate(SYSTEM_PROMPT_RAG)
        self.query_engine = index.as_query_engine(
            similarity_top_k=3,
            text_qa_template=qa_template,
            streaming=True
        )
        print("Query engine initialized.")

    def query(self, query_str: str, query_context: dict):
        """
        Queries the engine based on a query string and a context dictionary.
        Yields the response tokens.
        """
        if not self.db_persist_dir:
            raise RuntimeError("Database not initialized. Please load a document first.")

        filters = None
        mode = query_context.get('mode')

        if mode == "Single Page" and 'page' in query_context:
            try:
                page_num = str(int(query_context['page']))
                filters = MetadataFilters(filters=[ExactMatchFilter(key="page_label", value=page_num)])
                print(f"Querying on single page: {page_num}")
            except (ValueError, TypeError):
                yield "Invalid page number. Please enter a valid integer."
                return

        elif mode == "Page Range" and 'page' in query_context and 'range' in query_context:
            try:
                center_page = int(query_context['page'])
                page_range = int(query_context['range'])
                start_page = max(1, center_page - page_range)
                end_page = center_page + page_range

                page_labels = [str(p) for p in range(start_page, end_page + 1)]

                # LlamaIndex doesn't have a direct "IN" filter, so we use a list of ExactMatchFilters with OR condition
                # This is a common pattern for this use case.
                page_filters = [ExactMatchFilter(key="page_label", value=label) for label in page_labels]
                filters = MetadataFilters(filters=page_filters, condition="or")
                print(f"Querying on page range: {start_page}-{end_page}")
            except (ValueError, TypeError):
                yield "Invalid page or range. Please enter valid integers."
                return

        # Re-create query engine with filters if they exist
        # This is more reliable than trying to filter an existing engine instance
        db = chromadb.PersistentClient(path=self.db_persist_dir)
        doc_filename = os.path.basename(self.doc_path)
        chroma_collection = db.get_collection(doc_filename)
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        index = VectorStoreIndex.from_vector_store(vector_store=vector_store)

        qa_template = PromptTemplate(SYSTEM_PROMPT_RAG)

        query_engine = index.as_query_engine(
            similarity_top_k=3,
            text_qa_template=qa_template,
            filters=filters, # Apply filters here
            streaming=True
        )

        print(f"Querying with: '{query_str}'")
        response_stream = query_engine.query(query_str)

        if hasattr(response_stream, 'response_gen'):
            yield from response_stream.response_gen
        else:
            yield "Streaming not supported by this response."
