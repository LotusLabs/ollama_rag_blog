import subprocess
import os
import shutil
import chromadb
import ollama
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
    """Sends a request to Ollama to unload a model from memory."""
    try:
        print(f"Attempting to unload model: {model_name}...")
        ollama.generate(model=model_name, prompt=".", keep_alive=0)
        print(f"Successfully sent unload instruction for {model_name}.")
    except Exception as e:
        print(f"Could not unload model {model_name} (it might not be loaded): {e}")

SYSTEM_PROMPT_RAG = """
You are a helpful study assistant. Use the provided context to answer the user's question.
If the context does not contain the answer, state that you cannot answer based on the provided information.
Respond in the same language as the user's question.

Context:
{context_str}

User Question: {query_str}
"""

class ChatManager:
    """Manages the RAG pipeline state and interactions."""
    def __init__(self):
        self.index = None
        self.doc_path = None
        self.active_llm_model = None

    def ingest_document(self, doc_path: str, embed_model: str):
        """
        Handles the full ingestion pipeline: creating and storing embeddings.
        """
        self.shutdown()
        self.doc_path = doc_path

        doc_name = os.path.basename(doc_path).replace('.', '_')
        model_name = embed_model.replace(':', '_').replace('/', '_')
        db_persist_dir = os.path.join(DB_BASE_DIR, f"{doc_name}_{model_name}")

        Settings.embed_model = OllamaEmbedding(model_name=embed_model)

        if os.path.exists(db_persist_dir):
            db = chromadb.PersistentClient(path=db_persist_dir)
            vector_store = ChromaVectorStore(chroma_collection=db.get_or_create_collection("docs"))
            self.index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
        else:
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_filepath = os.path.join(temp_dir, os.path.basename(doc_path))
                shutil.copy(doc_path, temp_filepath)
                documents = SimpleDirectoryReader(temp_dir).load_data()

            db = chromadb.PersistentClient(path=db_persist_dir)
            chroma_collection = db.get_or_create_collection("docs")
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            storage_context = StorageContext.from_defaults(vector_store=vector_store)

            self.index = VectorStoreIndex.from_documents(
                documents, storage_context=storage_context, show_progress=True
            )
            self.index.storage_context.persist(persist_dir=db_persist_dir)

    def set_llm(self, llm_model: str):
        """Sets the LLM for the chat, unloading the previous one if necessary."""
        if self.active_llm_model and self.active_llm_model != llm_model:
            unload_model(self.active_llm_model)

        Settings.llm = LlamaIndexOllama(model=llm_model, request_timeout=300.0)
        self.active_llm_model = llm_model
        print(f"LLM set to: {llm_model}")

    def query(self, query_str: str, query_context: dict):
        """Queries the engine with context-aware filtering."""
        if not self.index or not self.active_llm_model:
            raise RuntimeError("Pipeline not ready. Ingest a document and select an LLM.")

        filters = None
        mode = query_context.get('mode')

        if mode == "Single Page" and 'page' in query_context:
            try:
                page_num = str(int(query_context['page']))
                filters = MetadataFilters(filters=[ExactMatchFilter(key="page_label", value=page_num)])
            except (ValueError, TypeError): yield "Invalid page number."; return
        elif mode == "Page Range" and 'page' in query_context and 'range' in query_context:
            try:
                center_page, page_range = int(query_context['page']), int(query_context['range'])
                page_labels = [str(p) for p in range(max(1, center_page - page_range), center_page + page_range + 1)]
                page_filters = [ExactMatchFilter(key="page_label", value=label) for label in page_labels]
                filters = MetadataFilters(filters=page_filters, condition="or")
            except (ValueError, TypeError): yield "Invalid page or range."; return

        qa_template = PromptTemplate(SYSTEM_PROMPT_RAG)
        query_engine = self.index.as_query_engine(
            similarity_top_k=3,
            text_qa_template=qa_template,
            filters=filters,
            streaming=True
        )

        response_stream = query_engine.query(query_str)
        yield from response_stream.response_gen

    def shutdown(self):
        """Releases resources."""
        if self.active_llm_model:
            unload_model(self.active_llm_model)
            self.active_llm_model = None
        self.index = None
        print("ChatManager resources released.")
