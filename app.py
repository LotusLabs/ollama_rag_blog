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
STOP_SENTINEL = object()

def get_chat_manager(client: Client) -> ChatManager:
    return client.storage.get('chat_manager')

def get_next_token(generator):
    try:
        return next(generator)
    except StopIteration:
        return STOP_SENTINEL

# --- UI Definition ---
@ui.page('/')
async def main_page(client: Client):
    client.storage['chat_manager'] = ChatManager()
    ui.dark_mode().enable()

    # --- Handlers ---
    async def handle_upload(e):
        filepath = UPLOADS_DIR / e.name
        with open(filepath, 'wb') as f: f.write(e.content.read())
        client.storage['current_doc_path'] = str(filepath)
        pdf_viewer.set_content(f'<iframe src="/uploads/{filepath.name}" class="w-full h-full bg-white"></iframe>')
        update_ui_state("doc_uploaded", f"Uploaded {e.name}. Ready to process.")

    async def handle_ingestion():
        update_ui_state("processing", "Processing document...")
        manager = get_chat_manager(client)
        doc_path = Path(client.storage['current_doc_path'])
        embed_model = embed_select.value
        try:
            await asyncio.to_thread(manager.ingest_document, doc_path, embed_model)
            update_ui_state("ingestion_done", "Document processed. Please select a chat model.")
        except Exception as e:
            update_ui_state("doc_uploaded", f"Error: {e}")

    async def handle_llm_change():
        update_ui_state("processing", f"Loading {llm_select.value}...")
        manager = get_chat_manager(client)
        try:
            await asyncio.to_thread(manager.set_llm, llm_select.value)
            chat_area.clear()
            with chat_area: ui.chat_message(f"Ready to chat using {llm_select.value}.", sent=False)
            update_ui_state("llm_ready", f"Switched to LLM: {llm_select.value}")
        except Exception as e:
            update_ui_state("ingestion_done", f"Error: {e}")

    async def send_message():
        user_msg = user_input.value
        if not user_msg.strip(): return
        manager = get_chat_manager(client)
        with chat_area:
            ui.chat_message(user_msg, sent=True)
            response_message = ui.chat_message(sent=False)
            with response_message: ui_spinner = ui.spinner(size='lg')

        update_ui_state("processing")
        try:
            query_context = {"mode": context_mode.value, "page": context_page_input.value, "range": context_range_slider.value}
            response_generator = await asyncio.to_thread(manager.query, user_msg, query_context)
            ui_spinner.visible = False
            response_content = ""
            while True:
                token = await asyncio.to_thread(get_next_token, response_generator)
                if token is STOP_SENTINEL: break
                response_content += token
                response_message.clear()
                with response_message: ui.markdown(response_content)
        except Exception as e:
            response_message.clear()
            with response_message: ui.markdown(f"**Error:**\n\n```\n{e}\n```")
        finally:
            update_ui_state("llm_ready")

    # --- Layout ---
    with ui.header(elevated=True).classes('bg-primary text-white'):
        ui.label("AI Study Assistant").classes('text-h5'); ui.space()
        spinner = ui.spinner(color='white', size='md'); spinner.visible = False
        ui.button(icon='info', on_click=lambda: model_info_dialog.open()).props('flat round')

    with ui.dialog() as model_info_dialog, ui.card():
        ui.markdown("""..."""); ui.button("Close", on_click=model_info_dialog.close)

    model_options = get_ollama_models()
    if not model_options:
        with ui.column().classes('w-full h-screen flex items-center justify-center'):
            ui.icon('error', size='xl', color='negative'); ui.label("Could not connect to Ollama.")
        return

    with ui.column().classes('w-full p-4 gap-4 pt-20'):
        with ui.row().classes('w-full no-wrap'):
            with ui.card().classes('flex-1'):
                with ui.card_section(): ui.label("1. Document").classes("text-h6")
                with ui.card_section():
                    upload_btn = ui.upload(label="Select PDF", on_upload=handle_upload, auto_upload=True).props('accept=".pdf"').classes('w-full')
                    ui.label("Embedding Model:").classes('text-caption mt-2')
                    embed_select = ui.select(options=model_options, with_input=True).classes('w-full')
                    if DEFAULT_EMBEDDING_MODEL in model_options: embed_select.value = DEFAULT_EMBEDDING_MODEL
                    ingest_btn = ui.button("Process Document", icon="settings", on_click=handle_ingestion).classes('w-full mt-2')
            with ui.card().classes('flex-1'):
                with ui.card_section(): ui.label("2. Query Context").classes("text-h6")
                with ui.card_section():
                    context_mode = ui.radio(["Whole Document", "Single Page", "Page Range"], value="Whole Document").props('inline')
                    context_page_input = ui.number(label="Page", value=1).bind_visibility_from(context_mode, 'value', lambda v: v != "Whole Document")
                    with ui.row().classes('items-center w-full').bind_visibility_from(context_mode, 'value', value="Page Range"):
                        ui.label("Range(+/-):").classes('mr-2'); context_range_slider = ui.slider(min=1, max=20, value=5).classes('flex-grow'); ui.label().bind_text_from(context_range_slider, 'value')
            with ui.card().classes('flex-1'):
                with ui.card_section(): ui.label("3. Chat Model").classes("text-h6")
                with ui.card_section():
                    llm_select = ui.select(options=model_options, label="LLM Model", with_input=True, on_change=handle_llm_change).classes('w-full')

        with ui.card().classes('w-full min-h-[60vh]'):
            with ui.tabs().props('no-caps').classes('w-full') as tabs:
                chat_tab = ui.tab('Chat', icon='question_answer')
                pdf_tab = ui.tab('PDF Viewer', icon='picture_as_pdf')
            with ui.tab_panels(tabs, value=chat_tab, animated=False).classes('w-full h-full border-t'):
                with ui.tab_panel(chat_tab).classes('h-full'):
                    with ui.column().classes('w-full h-full justify-between no-wrap'):
                        chat_area = ui.column().classes('w-full h-full overflow-y-auto')
                        with ui.row().classes('w-full items-center p-2'):
                            user_input = ui.textarea("Your message...").props('outlined rounded autogrow').classes('flex-grow')
                            send_button = ui.button(icon='send', on_click=send_message)
                with ui.tab_panel(pdf_tab).classes('h-full p-0'):
                    pdf_viewer = ui.html()
                    with pdf_viewer:
                        with ui.column().classes('w-full h-full justify-center items-center bg-gray-200 dark:bg-gray-800 text-white'):
                            ui.icon('upload_file', size='xl'); ui.label("Upload a document to view it here")

    # --- Centralized UI State Update Function (re-defined for clarity) ---
    def update_ui_state(state: str, message: str = ""):
        ingest_btn.disable(); llm_select.disable(); user_input.disable(); send_button.disable(); spinner.visible = False
        if state == "init": upload_btn.enable(); embed_select.enable()
        elif state == "processing": upload_btn.disable(); embed_select.disable(); spinner.visible = True
        elif state == "doc_uploaded": upload_btn.enable(); embed_select.enable(); ingest_btn.enable()
        elif state == "ingestion_done": upload_btn.enable(); embed_select.enable(); llm_select.enable()
        elif state == "llm_ready": upload_btn.enable(); embed_select.enable(); llm_select.enable(); user_input.enable(); send_button.enable()
        if message: ui.notify(message, type='info')

    update_ui_state("init")

ui.run()
