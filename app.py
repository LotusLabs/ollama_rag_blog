import asyncio
from pathlib import Path
import os

# Disable telemetry before other imports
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

    # --- Handler Functions ---
    async def handle_ingestion():
        manager = get_chat_manager(client)
        if not embed_select.value:
            ui.notify("Please select an embedding model first.", type='warning')
            return
        if not client.storage.get('current_doc_path'):
            ui.notify("Please upload a document first.", type='warning')
            return

        # Shutdown old instance before starting a new one
        manager.shutdown()

        set_ingestion_processing(True)
        try:
            doc_path = Path(client.storage['current_doc_path'])
            await asyncio.to_thread(manager.ingest_document, doc_path, embed_select.value)
            pdf_viewer.content = f'<iframe src="/uploads/{doc_path.name}" width="100%" height="100%"></iframe>'
            ui.notify("Document processed. You can now select an LLM to chat.", type='positive')
            await handle_llm_change() # Try to init chat engine with current LLM
        except Exception as e:
            ui.notify(f"Error during ingestion: {e}", type='negative', multi_line=True)
        finally:
            set_ingestion_processing(False)

    async def handle_llm_change():
        manager = get_chat_manager(client)
        if not manager.index:
            ui.notify("Please upload and process a document first.", type='warning')
            return
        if not llm_select.value:
            ui.notify("Please select an LLM model.", type='warning')
            return

        set_chat_processing(True)
        try:
            await asyncio.to_thread(manager.create_query_engine, llm_select.value)
            ui.notify(f"Switched to LLM: {llm_select.value}", type='info')
            chat_area.clear()
            with chat_area:
                ui.chat_message(f"Ready to chat about {Path(manager.doc_path).name} using {llm_select.value}.", sent=False)
        except Exception as e:
            ui.notify(f"Error creating chat engine: {e}", type='negative', multi_line=True)
        finally:
            set_chat_processing(False)

    async def handle_upload(e):
        filepath = UPLOADS_DIR / e.name
        with open(filepath, 'wb') as f: f.write(e.content.read())
        client.storage['current_doc_path'] = str(filepath)
        await handle_ingestion()

    async def handle_embed_change():
        if 'current_doc_path' in client.storage:
            with ui.dialog() as dialog, ui.card():
                ui.label("Changing the embedding model requires re-processing the document. This may take time. Are you sure?")
                with ui.row().classes('justify-end w-full'):
                    ui.button("Cancel", on_click=lambda: dialog.submit(False), color='secondary')
                    ui.button("Yes, re-process", on_click=lambda: dialog.submit(True))
            if await dialog:
                await handle_ingestion()

    async def send_message():
        manager = get_chat_manager(client)
        if not manager.query_engine:
            ui.notify("Chat engine not ready. Please process a document and select an LLM.", type='warning')
            return

        user_msg = user_input.value
        if not user_msg.strip(): return

        set_chat_processing(True)
        user_input.value = ''

        with chat_area:
            ui.chat_message(user_msg, sent=True)
            response_message = ui.chat_message(sent=False)
            response_content = ""
            with response_message: spinner = ui.spinner(size='lg')

        try:
            query_context = {"mode": context_mode.value, "page": context_page_input.value, "range": context_range_slider.value}
            response_generator = await asyncio.to_thread(manager.query, user_msg, query_context)

            spinner.visible = False
            for token in response_generator:
                response_content += token
                response_message.clear()
                with response_message: ui.markdown(response_content)
                await asyncio.sleep(0.01)
        except Exception as e:
            response_message.clear()
            with response_message: ui.markdown(f"**Error:**\n\n```\n{e}\n```")
        finally:
            set_chat_processing(False)

    def set_ingestion_processing(state: bool):
        upload_btn.props(f'{"disable" if state else ""}')
        embed_select.props(f'{"disable" if state else ""}')
        set_chat_processing(state)

    def set_chat_processing(state: bool):
        llm_select.props(f'{"disable" if state else ""}')
        user_input.props(f'{"disable" if state else ""}')
        send_button.props(f'{"disable" if state else ""}')

    # --- Page Layout ---
    with ui.header(elevated=True).classes('bg-primary text-white'):
        ui.label("AI Study Assistant").classes('text-h5')
        ui.space()
        ui.button(icon='info', on_click=lambda: model_info_dialog.open()).props('flat round')

    with ui.dialog() as model_info_dialog, ui.card():
        ui.markdown("""### Model Recommendations...""").classes('text-base') # Simplified for brevity
        ui.button("Close", on_click=model_info_dialog.close)

    model_options = get_ollama_models()
    if not model_options:
        with ui.column().classes('w-full h-screen flex items-center justify-center'):
            ui.icon('error', size='xl', color='negative')
            ui.label("Could not connect to Ollama.").classes('text-h5')
        return

    with ui.row().classes('w-full no-wrap pt-16'):
        with ui.column().classes('w-2/5 p-4 border-r'):
            with ui.card().classes('w-full'):
                ui.label("1. Document").classes("text-h6")
                upload_btn = ui.upload(label="Upload PDF", on_upload=handle_upload, auto_upload=True).props('accept=".pdf"').classes('w-full')
            with ui.card().classes('w-full'):
                ui.label("2. Embedding Model").classes("text-h6")
                ui.markdown("This model understands the content of your document. Change it only if you need a specialized embedder.")
                embed_select = ui.select(options=model_options, label="Embedding Model", on_change=handle_embed_change).classes('w-full')
                if DEFAULT_EMBEDDING_MODEL in model_options:
                    embed_select.value = DEFAULT_EMBEDDING_MODEL
            with ui.card().classes('w-full'):
                ui.label("Query Context").classes("text-h6")
                context_mode = ui.radio(["Whole Document", "Single Page", "Page Range"], value="Whole Document").props('inline')
                context_page_input = ui.number(label="Page", value=1).bind_visibility_from(context_mode, 'value', lambda v: v != "Whole Document")
                with ui.row().classes('items-center w-full').bind_visibility_from(context_mode, 'value', value="Page Range"):
                    ui.label("Range(+/-):").classes('mr-2')
                    context_range_slider = ui.slider(min=1, max=20, value=5).classes('flex-grow')
                    ui.label().bind_text_from(context_range_slider, 'value')
            pdf_viewer = ui.html().classes('w-full h-[60vh] mt-4 rounded-lg bg-gray-800')

        with ui.column().classes('w-3/5 p-4'):
            with ui.card().classes('w-full'):
                ui.label("3. Chat Model").classes("text-h6")
                llm_select = ui.select(options=model_options, label="LLM Model", on_change=handle_llm_change).classes('w-full')
            chat_area = ui.column().classes('w-full h-[65vh] overflow-y-auto bg-gray-200 dark:bg-gray-800 p-4 rounded-lg')
            with chat_area:
                ui.chat_message("Welcome! Please upload a document to get started.", sent=False)
            with ui.row().classes('w-full items-center p-2'):
                user_input = ui.textarea("Your message...").props('outlined rounded autogrow').classes('flex-grow')
                send_button = ui.button(icon='send', on_click=send_message)

    set_chat_processing(True)
    set_ingestion_processing(False)

ui.run()
