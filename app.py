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
    try: return next(generator)
    except StopIteration: return STOP_SENTINEL

# --- UI Definition ---
@ui.page('/')
async def main_page(client: Client):
    client.storage['chat_manager'] = ChatManager()

    # --- Theming ---
    ui.query('body').style('background-color: #1E293B; color: #E2E8F0;')
    ui.query('.q-page').classes('p-0')

    # --- Handler Functions ---
    async def handle_upload_and_ingest(e):
        filepath = UPLOADS_DIR / e.name
        with open(filepath, 'wb') as f: f.write(e.content.read())
        client.storage['current_doc_path'] = str(filepath)
        pdf_viewer.set_content(f'<iframe src="/uploads/{filepath.name}" class="w-full h-full bg-white"></iframe>')

        update_ui_state("processing", f"Processing {e.name}...")
        manager = get_chat_manager(client)
        try:
            await asyncio.to_thread(manager.ingest_document, filepath, DEFAULT_EMBEDDING_MODEL)
            update_ui_state("ingestion_done", "Document processed. Please select a chat model.")
        except Exception as ex:
            update_ui_state("init", f"Error processing document: {ex}")

    async def handle_llm_change():
        update_ui_state("processing", f"Loading {llm_select.value}...")
        manager = get_chat_manager(client)
        try:
            await asyncio.to_thread(manager.set_llm, llm_select.value)
            chat_area.clear()
            with chat_area:
                ui.chat_message(f"Ready to chat using {llm_select.value}.", sent=False, text_color='white')
            update_ui_state("llm_ready")
        except Exception as e:
            update_ui_state("ingestion_done", f"Error setting LLM: {e}")

    async def send_message():
        user_msg = user_input.value
        if not user_msg.strip(): return

        manager = get_chat_manager(client)
        with chat_area:
            ui.chat_message(user_msg, sent=True)
            response_message = ui.chat_message(sent=False, text_color='white')
            with response_message: ui_spinner = ui.spinner(size='lg')

        update_ui_state("processing_chat")
        user_input.value = ''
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

    # --- Centralized UI State Update Function ---
    def update_ui_state(state: str, message: str = ""):
        spinner.visible = False
        llm_select.disable()
        user_input.disable()
        send_button.disable()

        if state == "init": pass
        elif state == "processing": spinner.visible = True
        elif state == "ingestion_done": llm_select.enable()
        elif state == "llm_ready": llm_select.enable(); user_input.enable(); send_button.enable()
        elif state == "processing_chat": spinner.visible = True; llm_select.disable()

        if message: ui.notify(message, type='info', multi_line=True)

    # --- Page Layout ---
    model_options = get_ollama_models()
    if not model_options:
        with ui.column().classes('w-full h-screen flex items-center justify-center'):
            ui.icon('error', size='xl', color='negative'); ui.label("Could not connect to Ollama.")
        return

    with ui.row().classes('w-full h-screen no-wrap'):
        # Left Panel
        with ui.column().classes('w-1/2 h-full p-4 gap-4'):
            pdf_card = ui.card().classes('w-full h-full').props('flat bordered')
            with pdf_card:
                with ui.card_section().classes('w-full h-full p-0'):
                    pdf_viewer = ui.html().classes('w-full h-full')
                    with pdf_viewer:
                        with ui.column().classes('w-full h-full justify-center items-center bg-slate-800 text-white'):
                            ui.icon('upload_file', size='xl'); ui.label("Upload a PDF to begin")

            with ui.card().classes('w-full').props('flat bordered'):
                with ui.card_section().classes('flex items-center'):
                    ui.label("Query Context:").classes('mr-4')
                    context_mode = ui.radio({'whole': 'Whole Document', 'single': 'Single Page', 'range': 'Page Range'}, value='whole').props('inline dense')
                    context_page_input = ui.number(label="Page", value=1).props('dense outlined').classes('w-24').bind_visibility_from(context_mode, 'value', lambda v: v != 'whole')
                    with ui.row().classes('items-center flex-grow').bind_visibility_from(context_mode, 'value', value='range'):
                        ui.label("Range(+/-):").classes('mr-2'); context_range_slider = ui.slider(min=1, max=20, value=5).classes('flex-grow'); ui.label().bind_text_from(context_range_slider, 'value').classes('text-xs')

        # Right Panel
        with ui.column().classes('w-1/2 h-full p-4 gap-4'):
            with ui.card().classes('w-full h-full').props('flat bordered'):
                with ui.card_section().classes('w-full h-full flex flex-col no-wrap p-0'):
                    with ui.row().classes('w-full items-center p-2 bg-slate-800 rounded-t-lg'):
                        ui.label("Chat Model:").classes('text-lg')
                        llm_select = ui.select(options=model_options, with_input=True, on_change=handle_llm_change).props('dense outlined bg-slate-700').classes('flex-grow')
                        spinner = ui.spinner('dots', color='white', size='md')

                    chat_area = ui.column().classes('w-full flex-grow overflow-y-auto p-4')
                    with chat_area:
                        ui.chat_message("Welcome! Upload a PDF and select a chat model to get started.", sent=False, text_color='white')

                    with ui.row().classes('w-full items-center p-2 border-t border-slate-700'):
                        upload_btn = ui.upload(on_upload=handle_upload_and_ingest, auto_upload=True).props('flat dense round icon=attach_file tooltip="Upload PDF"')
                        user_input = ui.textarea("Ask a question...").props('outlined autogrow rounded bg-slate-700').classes('flex-grow')
                        send_button = ui.button(icon='send', on_click=send_message).props('flat round')

    update_ui_state("init")

ui.run()
