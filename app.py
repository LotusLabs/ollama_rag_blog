import asyncio
from pathlib import Path
from nicegui import ui, app, Client
from chat_logic import ChatManager, get_ollama_models, DEFAULT_EMBEDDING_MODEL

# --- Constants & Setup ---
UPLOADS_DIR = Path("uploads")
UPLOADS_DIR.mkdir(exist_ok=True)
app.add_static_files('/uploads', str(UPLOADS_DIR))
ui.page_title("AI Study Assistant")

# --- Helper function to get session-specific manager ---
def get_chat_manager(client: Client) -> ChatManager:
    return client.storage.get('chat_manager')

# --- UI Definition ---
@ui.page('/')
async def main_page(client: Client):
    client.storage['chat_manager'] = ChatManager()
    client.storage['is_processing'] = False
    ui.dark_mode().enable()

    # --- UI update functions ---
    def set_processing(state: bool):
        # ... (same as before)
        upload_btn.props(f'{"disable" if state else ""}')
        llm_select.props(f'{"disable" if state else ""}')
        embed_select.props(f'{"disable" if state else ""}')
        context_mode.props(f'{"disable" if state else ""}')
        context_page_input.props(f'{"disable" if state else ""}')
        context_range_slider.props(f'{"disable" if state else ""}')
        user_input.props(f'{"disable" if state else ""}')
        send_button.props(f'{"disable" if state else ""}')

    # --- Backend interaction functions ---
    async def setup_and_ingest(filepath: Path):
        if not llm_select.value or not embed_select.value:
            ui.notify("Please select both an LLM and an Embedding model.", type='warning')
            return

        set_processing(True)
        pdf_viewer.content = ''
        ui.notify("Starting ingestion...", type='info')
        try:
            await asyncio.to_thread(
                get_chat_manager(client).setup_pipeline,
                doc_path=str(filepath),
                llm_model=llm_select.value,
                embed_model=embed_select.value
            )
            pdf_viewer.content = f'<iframe src="/uploads/{filepath.name}" width="100%" height="100%"></iframe>'
            ui.notify("Document ingested successfully!", type='positive')
            chat_area.clear()
            with chat_area:
                ui.chat_message(f"Ready to answer questions about {filepath.name}.", sent=False)
        except Exception as e:
            print(f"Error during ingestion: {e}", flush=True)
            ui.notify(f"Error: {e}", type='negative', multi_line=True)
        finally:
            set_processing(False)

    async def handle_upload(e):
        filepath = UPLOADS_DIR / e.name
        with open(filepath, 'wb') as f: f.write(e.content.read())
        client.storage['current_doc_path'] = str(filepath)
        await setup_and_ingest(filepath)

    async def on_model_change():
        if 'current_doc_path' in client.storage:
            filepath = Path(client.storage['current_doc_path'])
            if filepath.exists():
                await setup_and_ingest(filepath)

    async def send_message():
        # ... (logic is the same, just ensure manager is available)
        user_msg = user_input.value
        if not user_msg.strip() or not get_chat_manager(client).doc_path:
            ui.notify("Please upload a document and select models first.", type='warning')
            return

        set_processing(True)
        user_input.value = ''

        with chat_area:
            ui.chat_message(user_msg, sent=True)
            response_message = ui.chat_message(sent=False)
            response_content = ""
            with response_message:
                spinner = ui.spinner(size='lg')

        try:
            query_context = {"mode": context_mode.value, "page": context_page_input.value, "range": context_range_slider.value}
            response_generator = await asyncio.to_thread(get_chat_manager(client).query, user_msg, query_context)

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
            set_processing(False)

    # --- Page Layout Components ---
    with ui.header(elevated=True).classes('bg-primary text-white'):
        ui.label("AI Study Assistant").classes('text-h5')
        ui.space()
        ui.button(icon='info', on_click=lambda: model_info_dialog.open()).props('flat round')

    with ui.dialog() as model_info_dialog, ui.card():
        # ... (same dialog content)
        ui.markdown("""
        ### Model Recommendations
        ...
        """)
        ui.button("Close", on_click=model_info_dialog.close)

    # --- Main Content ---
    model_options = get_ollama_models()

    if not model_options:
        with ui.column().classes('w-full h-screen flex items-center justify-center'):
            ui.icon('error', size='xl', color='negative')
            ui.label("Could not connect to Ollama.").classes('text-h5 text-negative')
            ui.markdown("Please make sure the **Ollama service is running** and then refresh this page.")
        return

    with ui.row().classes('w-full no-wrap pt-16'):
        # Left Panel
        with ui.column().classes('w-2/5 p-4 border-r'):
            with ui.column().classes('gap-4'):
                ui.label("Document & Context").classes("text-h6")
                upload_btn = ui.upload(label="Upload PDF", on_upload=handle_upload, auto_upload=True).props('accept=".pdf"').classes('w-full')
                with ui.card().classes('w-full'):
                    ui.label("Query Context").classes("text-subtitle1")
                    context_mode = ui.radio(["Whole Document", "Single Page", "Page Range"], value="Whole Document").props('inline')
                    context_page_input = ui.number(label="Page", value=1).bind_visibility_from(context_mode, 'value', lambda v: v != "Whole Document")
                    with ui.row().classes('items-center w-full').bind_visibility_from(context_mode, 'value', value="Page Range"):
                        ui.label("Range(+/-):").classes('mr-2')
                        context_range_slider = ui.slider(min=1, max=20, value=5).classes('flex-grow')
                        ui.label().bind_text_from(context_range_slider, 'value')
            pdf_viewer = ui.html('<div class="w-full h-full bg-gray-800 flex items-center justify-center rounded-lg"><p class="text-white">Upload a PDF to view it here</p></div>').classes('w-full h-[60vh] mt-4')

        # Right Panel
        with ui.column().classes('w-3/5 p-4'):
            with ui.row().classes('w-full items-center gap-4'):
                llm_select = ui.select(options=model_options, label="LLM Model").classes('flex-grow')
                embed_select = ui.select(options=model_options, label="Embedding Model").classes('flex-grow')

                # Set a sensible default for the embedding model if it exists
                if DEFAULT_EMBEDDING_MODEL in model_options:
                    embed_select.value = DEFAULT_EMBEDDING_MODEL

            chat_area = ui.column().classes('w-full h-[65vh] overflow-y-auto bg-gray-200 dark:bg-gray-800 p-4 rounded-lg')
            with chat_area:
                ui.chat_message("Hello! Upload a PDF and select your models to get started.", sent=False)

            with ui.row().classes('w-full items-center p-2'):
                user_input = ui.textarea("Your message...").props('outlined rounded autogrow').classes('flex-grow')
                send_button = ui.button(icon='send', on_click=send_message)

ui.run()
