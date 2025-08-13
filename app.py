import asyncio
from pathlib import Path
import os

os.environ['ANONYMIZED_TELEMETRY'] = 'False'

from nicegui import ui, app, Client
from chat_logic import ChatManager, get_ollama_models, DEFAULT_EMBEDDING_MODEL

# --- Constants & Setup ---
UPLOADS_DIR = Path("uploads")
UPLOADS_DIR.mkdir(exist_ok=True)
app.add_static_files('/uploads', str(UPLOADS_DIR))
ui.page_title("AI Study Assistant")

def get_chat_manager(client: Client) -> ChatManager:
    return client.storage.get('chat_manager')

# --- UI Definition ---
@ui.page('/')
async def main_page(client: Client):
    client.storage['chat_manager'] = ChatManager()
    ui.dark_mode().enable()

    # --- Centralized UI State Update Function ---
    def update_ui_state(state: str, message: str = ""):
        """Updates all UI elements based on the application's state."""
        ingest_btn.disable()
        llm_select.disable()
        user_input.disable()
        send_button.disable()
        spinner.visible = False

        if state == "init":
            upload_btn.enable()
            embed_select.enable()
        elif state == "processing":
            upload_btn.disable()
            embed_select.disable()
            spinner.visible = True
        elif state == "doc_uploaded":
            upload_btn.enable()
            embed_select.enable()
            ingest_btn.enable()
        elif state == "ingestion_done":
            upload_btn.enable()
            embed_select.enable()
            llm_select.enable()
        elif state == "llm_ready":
            upload_btn.enable()
            embed_select.enable()
            llm_select.enable()
            user_input.enable()
            send_button.enable()

        if message:
            ui.notify(message, type='info', timeout=3000)

    # --- Handler Functions with Debugging ---
    async def handle_upload(e):
        ui.notify("DEBUG: handle_upload started")
        filepath = UPLOADS_DIR / e.name
        with open(filepath, 'wb') as f: f.write(e.content.read())
        client.storage['current_doc_path'] = str(filepath)
        pdf_viewer.content = f'<iframe src="/uploads/{filepath.name}" width="100%" height="100%"></iframe>'
        update_ui_state("doc_uploaded", f"DEBUG: Uploaded {e.name}. Ready to process.")

    async def handle_ingestion():
        ui.notify("DEBUG: handle_ingestion started")
        update_ui_state("processing", "DEBUG: Processing document...")
        manager = get_chat_manager(client)
        doc_path = Path(client.storage['current_doc_path'])
        embed_model = embed_select.value
        try:
            await asyncio.to_thread(manager.ingest_document, doc_path, embed_model)
            update_ui_state("ingestion_done", "DEBUG: Ingestion successful.")
        except Exception as e:
            update_ui_state("doc_uploaded", f"DEBUG: Ingestion failed: {e}")

    async def handle_llm_change():
        ui.notify("DEBUG: handle_llm_change started")
        update_ui_state("processing", f"DEBUG: Loading {llm_select.value}...")
        manager = get_chat_manager(client)
        try:
            await asyncio.to_thread(manager.set_llm, llm_select.value)
            chat_area.clear()
            with chat_area:
                ui.chat_message(f"Ready to chat using {llm_select.value}.", sent=False)
            update_ui_state("llm_ready", f"DEBUG: LLM set to {llm_select.value}")
        except Exception as e:
            update_ui_state("ingestion_done", f"DEBUG: LLM change failed: {e}")

    async def send_message():
        ui.notify("DEBUG: send_message started")
        user_msg = user_input.value
        if not user_msg.strip(): return

        manager = get_chat_manager(client)
        user_input.value = ''
        with chat_area:
            ui.chat_message(user_msg, sent=True)
            response_message = ui.chat_message(sent=False)
            with response_message: ui_spinner = ui.spinner(size='lg')

        update_ui_state("processing", "DEBUG: Querying...")
        try:
            query_context = {"mode": context_mode.value, "page": context_page_input.value, "range": context_range_slider.value}
            response_generator = await asyncio.to_thread(manager.query, user_msg, query_context)

            ui_spinner.visible = False
            response_content = ""
            for token in response_generator:
                response_content += token
                response_message.clear()
                with response_message: ui.markdown(response_content)
                await asyncio.sleep(0.01)
            ui.notify("DEBUG: Query successful")
        except Exception as e:
            response_message.clear()
            with response_message: ui.markdown(f"**Error:**\n\n```\n{e}\n```")
            ui.notify(f"DEBUG: Query failed: {e}")
        finally:
            update_ui_state("llm_ready")

    # --- Page Layout ---
    with ui.header(elevated=True).classes('bg-primary text-white'):
        ui.label("AI Study Assistant").classes('text-h5'); ui.space()
        spinner = ui.spinner(color='white', size='md'); spinner.visible = False
        ui.button(icon='info', on_click=lambda: model_info_dialog.open()).props('flat round')

    with ui.dialog() as model_info_dialog, ui.card():
        ui.markdown("""
        ### Model Recommendations
        Download models with `ollama pull <model_name>`.
        ---
        **General & Farsi:** `mistral:instruct`, `gemma:7b-it`
        **Programming:** `deepseek-coder:6.7b-instruct`, `codellama:7b-instruct`
        **Advanced Logic:** `llama3:8b-instruct-q6_K`
        """)
        ui.button("Close", on_click=model_info_dialog.close)

    model_options = get_ollama_models()
    if not model_options:
        with ui.column().classes('w-full h-screen flex items-center justify-center'):
            ui.icon('error', size='xl', color='negative'); ui.label("Could not connect to Ollama.").classes('text-h5')
        return

    with ui.row().classes('w-full no-wrap pt-16'):
        with ui.column().classes('w-2/5 p-4 border-r'):
            with ui.card().classes('w-full'):
                ui.label("1. Upload Document").classes("text-h6")
                upload_btn = ui.upload(label="Select PDF", on_upload=handle_upload, auto_upload=True).props('accept=".pdf"').classes('w-full')
            with ui.card().classes('w-full'):
                ui.label("2. Process Document").classes("text-h6")
                embed_select = ui.select(options=model_options, label="Embedding Model").classes('w-full')
                if DEFAULT_EMBEDDING_MODEL in model_options: embed_select.value = DEFAULT_EMBEDDING_MODEL
                ingest_btn = ui.button("Process Document", on_click=handle_ingestion).classes('w-full')
            with ui.card().classes('w-full'):
                ui.label("Query Context").classes("text-h6")
                context_mode = ui.radio(["Whole Document", "Single Page", "Page Range"], value="Whole Document").props('inline')
                context_page_input = ui.number(label="Page", value=1).bind_visibility_from(context_mode, 'value', lambda v: v != "Whole Document")
                with ui.row().classes('items-center w-full').bind_visibility_from(context_mode, 'value', value="Page Range"):
                    ui.label("Range(+/-):").classes('mr-2'); context_range_slider = ui.slider(min=1, max=20, value=5).classes('flex-grow'); ui.label().bind_text_from(context_range_slider, 'value')
            pdf_viewer = ui.html().classes('w-full h-[60vh] mt-4 rounded-lg bg-gray-800')

        with ui.column().classes('w-3/5 p-4'):
            with ui.card().classes('w-full'):
                ui.label("3. Select Chat Model").classes("text-h6")
                llm_select = ui.select(options=model_options, label="LLM Model", on_change=handle_llm_change).classes('w-full')
            chat_area = ui.column().classes('w-full h-[65vh] overflow-y-auto bg-gray-200 dark:bg-gray-800 p-4 rounded-lg')
            with chat_area: ui.chat_message("Welcome! Please upload a document to get started.", sent=False)
            with ui.row().classes('w-full items-center p-2'):
                user_input = ui.textarea("Your message...").props('outlined rounded autogrow').classes('flex-grow')
                send_button = ui.button(icon='send', on_click=send_message)

    update_ui_state("init", "DEBUG: App initialized.")

ui.run()
