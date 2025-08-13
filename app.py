import asyncio
import os
from pathlib import Path
from nicegui import ui, app, Client
from chat_logic import ChatManager, get_ollama_models, DEFAULT_EMBEDDING_MODEL

# --- Constants & Setup ---
UPLOADS_DIR = Path("uploads")
UPLOADS_DIR.mkdir(exist_ok=True)
# Serve the uploads directory so that PDFs can be displayed in an iframe
app.add_static_files('/uploads', str(UPLOADS_DIR))
ui.page_title("AI Study Assistant")

# --- Application State & Logic ---
def get_chat_manager() -> ChatManager:
    return app.storage.user.get('chat_manager')

# --- UI Layout & Logic ---
@ui.page('/')
async def main_page(client: Client):
    app.storage.user['chat_manager'] = ChatManager()

    def set_processing(state: bool):
        # This function now correctly enables/disables all interactive elements
        upload_btn.props(f'{"disable" if state else ""}')
        model_select.props(f'{"disable" if state else ""}')
        context_mode.props(f'{"disable" if state else ""}')
        context_page_input.props(f'{"disable" if state else ""}')
        context_range_slider.props(f'{"disable" if state else ""}')
        user_input.props(f'{"disable" if state else ""}')
        send_button.props(f'{"disable" if state else ""}')

    async def setup_and_ingest(filepath: Path):
        set_processing(True)
        ui.notify("Starting ingestion...", type='info')
        try:
            await asyncio.to_thread(
                get_chat_manager().setup_pipeline,
                doc_path=str(filepath), llm_model=model_select.value, embed_model=DEFAULT_EMBEDDING_MODEL
            )
            # Update PDF viewer
            pdf_viewer.content = f'<iframe src="/uploads/{filepath.name}" width="100%" height="100%"></iframe>'
            ui.notify("Document ingested successfully!", type='positive')
            chat_area.clear()
            with chat_area:
                ui.chat_message(f"Ready to answer questions about {filepath.name}.", sent=False)
        except Exception as e:
            print(f"Error during ingestion: {e}", flush=True)
            ui.notify(f"Error: {e}", type='negative')
        finally:
            set_processing(False)

    async def handle_upload(e):
        filepath = UPLOADS_DIR / e.name
        with open(filepath, 'wb') as f:
            f.write(e.content.read())
        app.storage.user['current_doc_path'] = str(filepath)
        await setup_and_ingest(filepath)

    async def on_model_change():
        if 'current_doc_path' in app.storage.user:
            filepath = Path(app.storage.user['current_doc_path'])
            if filepath.exists():
                await setup_and_ingest(filepath)

    async def send_message():
        user_msg = user_input.value
        if not user_msg.strip() or not get_chat_manager().doc_path:
            ui.notify("Please upload a document and enter a message.", type='warning')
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
            # Gather context for the query
            query_context = {
                "mode": context_mode.value,
                "page": context_page_input.value,
                "range": context_range_slider.value
            }
            response_generator = await asyncio.to_thread(get_chat_manager().query, user_msg, query_context)

            spinner.visible = False
            for token in response_generator:
                response_content += token
                response_message.clear()
                with response_message:
                    ui.markdown(response_content)
                await asyncio.sleep(0.01)
        except Exception as e:
            response_message.clear()
            with response_message:
                ui.markdown(f"**Error:**\n\n```\n{e}\n```")
            print(f"Error during query: {e}", flush=True)
        finally:
            set_processing(False)

    # --- UI Components ---
    with ui.dark_mode():
        with ui.header(elevated=True).classes('bg-primary text-white'):
            ui.label("AI Study Assistant").classes('text-h5')

        with ui.row().classes('w-full no-wrap'):
            # Left Panel
            with ui.column().classes('w-2/5 p-4 border-r border-gray-200'):
                with ui.column().classes('gap-4'):
                    ui.label("Document & Context").classes("text-h6")
                    upload_btn = ui.upload(label="Upload PDF", on_upload=handle_upload, auto_upload=True).props('accept=".pdf"').classes('w-full')

                    with ui.card().classes('w-full'):
                        ui.label("Query Context").classes("text-subtitle1")
                        context_mode = ui.radio(["Whole Document", "Single Page", "Page Range"], value="Whole Document").props('inline')

                        context_page_input = ui.number(label="Page Number", value=1).bind_visibility_from(context_mode, 'value', lambda v: v != "Whole Document")

                        with ui.row().classes('items-center w-full').bind_visibility_from(context_mode, 'value', value="Page Range"):
                            ui.label("Range (+/-):").classes('mr-2')
                            context_range_slider = ui.slider(min=1, max=20, value=5).classes('flex-grow')
                            ui.label().bind_text_from(context_range_slider, 'value')

                pdf_viewer = ui.html('<div class="w-full h-full bg-gray-800 flex items-center justify-center rounded-lg"><p class="text-white">Upload a PDF to view it here</p></div>').classes('w-full h-[60vh] mt-4')

            # Right Panel
            with ui.column().classes('w-3/5 p-4'):
                with ui.row().classes('w-full items-center'):
                    ui.label("Select LLM:").classes('text-subtitle1')
                    model_options = get_ollama_models()
                    model_select = ui.select(options=model_options, value=model_options[0] if model_options else None, on_change=on_model_change).classes('flex-grow')

                    with ui.header(elevated=True).classes('bg-primary text-white'):
                        ui.label("AI Study Assistant").classes('text-h5')
                        ui.space()
                        ui.button("Model Info", on_click=lambda: model_info_dialog.open(), icon='info', round=True, flat=True)

                with ui.dialog() as model_info_dialog, ui.card():
                    ui.label("Model Recommendations").classes("text-h6")
                    info_text = """
                    Here are some recommendations for models that perform well in Farsi and are suited for different tasks.
                    You can download them using the `ollama pull <model_name>` command.

                    ---

                    **For General Chat & Farsi Fluency:**
                    *   `mistral:instruct` - A very strong, general-purpose model with good Farsi understanding. A great default choice.
                    *   `gemma:7b-it` - Google's new model, shows excellent performance in multiple languages including Farsi. The `2b-it` version is a good lightweight alternative.

                    **For Programming & Code:**
                    *   `deepseek-coder:6.7b-instruct` - A specialized coding model. It's excellent for generating code, explaining snippets, and answering programming questions. It also retains good Farsi capabilities.
                    *   `codellama:7b-instruct` - Another strong coding model, very popular and well-regarded.

                    **For Math & Engineering (Advanced Logic):**
                    *   `llama3:8b-instruct-q6_K` - The Llama 3 models have very strong reasoning capabilities, making them suitable for technical and logical problems. The 6-bit quantization (`q6_K`) is a good balance of performance and size.

                    ---

                    **Note:** Performance can vary based on your hardware. Larger models (e.g., 7B/8B) are generally more capable but require more RAM/VRAM.
                    """
                    ui.markdown(info_text)
                    ui.button("Close", on_click=model_info_dialog.close)

                chat_area = ui.column().classes('w-full h-[65vh] overflow-y-auto bg-grey-2 p-4 rounded-lg')
                with chat_area:
                    ui.chat_message("Hello! Upload a PDF and select a model to get started.", sent=False)

                ui.space()

                with ui.row().classes('w-full items-center p-2'):
                    user_input = ui.textarea("Your message...").props('outlined rounded autogrow').classes('flex-grow')
                    send_button = ui.button(icon='send', on_click=send_message)

ui.run(storage_secret='a_secret_key_for_session_storage')
