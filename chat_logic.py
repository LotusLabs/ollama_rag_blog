import subprocess
import os
import shutil
import chromadb
import ollama # Need to import ollama for the unload hack
from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    SimpleDirectoryReader,
    Settings,
    PromptTemplate
)
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama as LlamaIndexOllama
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter
import tempfile

DEFAULT_EMBEDDING_MODEL = 'nomic-embed-text:137m-v1.5-fp16'
DB_BASE_DIR = "./chroma_db_stores"

def get_ollama_models():
    """Returns a list of available Ollama models by calling the Ollama CLI."""
    try:
        result = subprocess.run(["ollama", "list"], capture_output=True, text=True, check=True, encoding='utf-8')
        lines = result.stdout.strip().split("\n")[1:]
        return [line.split()[0] for line in lines if line.split()]
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"Error getting Ollama models: {e}")
        return []

def unload_model(model_name: str):
    """
    Sends a request to Ollama to unload a model from memory.
    This uses a hack by sending a dummy generate request with keep_alive=0.
    """
    try:
        print(f"Attempting to unload model: {model_name}...")
        ollama.generate(model=model_name, prompt=".", keep_alive=0)
        print(f"Successfully sent unload instruction for {model_name}.")
    except Exception as e:
        # This might fail if the model isn't loaded, which is fine.
        print(f"Could not unload model {model_name} (it might not be loaded): {e}")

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
    """Manages the RAG pipeline state and interactions."""
    def __init__(self):
        self.vector_store = None
        self.storage_context = None
        self.index = None
        self.query_engine = None
        self.doc_path = None
        self.db_persist_dir = None
        self.active_llm_model = None

    def _get_persist_dir(self, doc_path: str, embed_model: str):
        """Generates a unique directory name based on the document and embedding model."""
        doc_name = os.path.basename(doc_path).replace('.', '_')
        model_name = embed_model.replace(':', '_').replace('/', '_')
        return os.path.join(DB_BASE_DIR, f"{doc_name}_{model_name}")

    def ingest_document(self, doc_path: str, embed_model: str):
        """
        Handles the full ingestion pipeline: creating and storing embeddings.
        This is a slow process and should only be run when necessary.
        """
        self.shutdown() # Clear previous state before starting
        self.doc_path = doc_path
        self.db_persist_dir = self._get_persist_dir(doc_path, embed_model)

        print(f"--- Starting Ingestion for {self.doc_path} ---")
        print(f"Embedding model: {embed_model}")
        print(f"Vector store: {self.db_persist_dir}")

        Settings.embed_model = OllamaEmbedding(model_name=embed_model)

        if os.path.exists(self.db_persist_dir):
            print("Found existing vector store. Loading...")
            db = chromadb.PersistentClient(path=self.db_persist_dir)
            self.vector_store = ChromaVectorStore(chroma_collection=db.get_or_create_collection("docs"))
            self.storage_context = StorageContext.from_defaults(vector_store=self.vector_store, persist_dir=self.db_persist_dir)
            self.index = VectorStoreIndex.from_vector_store(vector_store=self.vector_store)
        else:
            print("No existing vector store found. Creating new one...")
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_filepath = os.path.join(temp_dir, os.path.basename(doc_path))
                shutil.copy(doc_path, temp_filepath)
                documents = SimpleDirectoryReader(temp_dir).load_data()

            db = chromadb.PersistentClient(path=self.db_persist_dir)
            chroma_collection = db.get_or_create_collection("docs")
            self.vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            self.storage_context = StorageContext.from_defaults(vector_store=self.vector_store)

            self.index = VectorStoreIndex.from_documents(
                documents, storage_context=self.storage_context, show_progress=True
            )
            self.index.storage_context.persist(persist_dir=self.db_persist_dir)

        print("--- Ingestion and Loading Complete ---")

    def create_query_engine(self, llm_model: str):
        """
        Creates a query engine using the currently loaded index and a new LLM.
        This is a fast operation.
        """
        if not self.index:
            raise RuntimeError("Index not loaded. Please ingest a document first.")

        # Unload the old model if it's different from the new one
        if self.active_llm_model and self.active_llm_model != llm_model:
            unload_model(self.active_llm_model)

        print(f"Creating query engine with LLM: {llm_model}")
        Settings.llm = LlamaIndexOllama(model=llm_model, request_timeout=300.0)
        self.active_llm_model = llm_model

        qa_template = PromptTemplate(SYSTEM_PROMPT_RAG)
        self.query_engine = self.index.as_query_engine(
            similarity_top_k=3,
            text_qa_template=qa_template,
            streaming=True
        )
        print("Query engine created.")

    def query(self, query_str: str, query_context: dict):
        """Queries the engine with context-aware filtering."""
        if not self.query_engine:
            raise RuntimeError("Query engine not created. Please select an LLM model.")

        filters = None
        mode = query_context.get('mode')

        if mode == "Single Page" and 'page' in query_context:
            try:
                page_num = str(int(query_context['page']))
                filters = MetadataFilters(filters=[ExactMatchFilter(key="page_label", value=page_num)])
            except (ValueError, TypeError):
                yield "Invalid page number."
                return
        elif mode == "Page Range" and 'page' in query_context and 'range' in query_context:
            try:
                center_page, page_range = int(query_context['page']), int(query_context['range'])
                page_labels = [str(p) for p in range(max(1, center_page - page_range), center_page + page_range + 1)]
                page_filters = [ExactMatchFilter(key="page_label", value=label) for label in page_labels]
                filters = MetadataFilters(filters=page_filters, condition="or")
            except (ValueError, TypeError):
                yield "Invalid page or range."
                return

        # We need to create a new query engine instance to apply filters
        filtered_engine = self.index.as_query_engine(
            similarity_top_k=3,
            text_qa_template=self.query_engine.text_qa_template,
            filters=filters,
            streaming=True
        )

        response_stream = filtered_engine.query(query_str)
        yield from response_stream.response_gen

    def shutdown(self):
        """Releases resources, including unloading the active LLM."""
        if self.active_llm_model:
            unload_model(self.active_llm_model)
            self.active_llm_model = None

        self.vector_store = None
        self.storage_context = None
        self.index = None
        self.query_engine = None
        print("ChatManager resources released.")
