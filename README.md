# AI Study Assistant (with RAG)

This project is a desktop application that allows you to chat with your documents (PDFs) using a local Retrieval-Augmented Generation (RAG) pipeline. It provides a graphical user interface (GUI) to make the process interactive and user-friendly.

The backend is built with:
- **Ollama** (for running large language models and embeddings locally)
- **ChromaDB** (as the vector database)
- **LlamaIndex** (for building and querying the RAG pipeline)

The frontend GUI is built with **NiceGUI**.

## Table of Contents
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Model Setup](#model-setup)
- [Usage](#usage)
- [Features](#features)
- [Troubleshooting](#troubleshooting)

## Prerequisites

- **Operating System**: macOS, Linux, or Windows
- **Python**: version 3.8 or higher
- **Ollama CLI**: for hosting and running LLMs locally. See [Ollama documentation](https://docs.ollama.com/installation) for installation instructions.

## Installation

1.  Clone this repository:
    ```bash
    git clone https://github.com/yourusername/ollama_rag_blog.git
    cd ollama_rag_blog
    ```

2.  (Recommended) Create and activate a Python virtual environment:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  Install Python dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Model Setup

The application requires at least one LLM and one embedding model to be available through Ollama. You can pull any models you like, but here are some recommended defaults.

1.  Pull a default chat model (e.g., `mistral:instruct`):
    ```bash
    ollama pull mistral:instruct
    ```

2.  Pull the default embedding model (`nomic-embed-text`):
    ```bash
    ollama pull nomic-embed-text
    ```

3.  Click the "Model Info" button in the app for more recommendations for different tasks (e.g., coding, math).

## Usage

1.  Ensure the Ollama application is running in the background.
2.  Run the NiceGUI application from your terminal:
    ```bash
    python app.py
    ```
3.  Your web browser should open with the application's UI. If not, navigate to the URL shown in your terminal (usually `http://localhost:8080`).

**How to use the app:**
1.  **Upload a PDF:** Click the "Upload PDF" button to select a document from your computer. The app will process and "ingest" it.
2.  **Select a Model:** Choose a chat model from the dropdown menu.
3.  **Set Query Context (Optional):** Choose to ask questions about the "Whole Document", a "Single Page", or a "Page Range".
4.  **Chat:** Type your questions in the message box and press Enter or click the send button.

## Features

-   **Graphical User Interface:** Modern, dark-mode UI for easy interaction.
-   **Local First:** All models and data are stored and processed on your local machine.
-   **Dynamic Model Selection:** Choose from any of your installed Ollama models.
-   **PDF Viewer:** View your uploaded document directly within the app.
-   **Context-Aware Chat:** Focus your questions on specific parts of the document to get faster, more relevant answers.
-   **Streaming Responses:** Assistant responses are streamed token-by-token for a real-time feel.

## Troubleshooting

-   **Command not found: `ollama`**: Make sure the Ollama CLI is installed and available in your system's `PATH`.
-   **Connection Errors**: Ensure the main Ollama application is running before you start `app.py`.
-   **Model Not Found**: If the dropdown is empty or you get errors, make sure you have pulled models from Ollama using `ollama pull <model_name>`.
