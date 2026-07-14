#  Chat With Your Documents - Local RAG Chatbot

<p align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge\&logo=python)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green?style=for-the-badge)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black?style=for-the-badge)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Database-orange?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red?style=for-the-badge\&logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

</p>

---

##  Overview

**Chat With Your Documents** is a **Retrieval-Augmented Generation (RAG)** application that allows users to upload PDF documents and ask natural language questions about their content.

The project uses **LangChain**, **Ollama**, **ChromaDB**, and **Streamlit** to perform semantic search over document embeddings and generate context-aware answers using a locally hosted Large Language Model.

Unlike traditional chatbots, responses are grounded in the uploaded documents and include **page-level source citations**.

---

#  Features

*  Upload one or multiple PDF documents
*  Semantic document retrieval using vector embeddings
*  Local LLM inference using Ollama (Llama 3.1)
*  ChromaDB persistent vector storage
*  Automatic PDF chunking
*  Page-level source citations
*  Hallucination reduction using retrieval-first prompting
*  Relevance score threshold filtering
*  Rebuild vector index directly from the UI
*  Interactive Streamlit chat interface
*  Unit tests using PyTest

---

#  Architecture

```text
                    PDF Documents
                           │
                           ▼
              PyPDFDirectoryLoader
                           │
                           ▼
          RecursiveCharacterTextSplitter
                           │
                           ▼
           Ollama Embedding Model
         (mxbai-embed-large:latest)
                           │
                           ▼
                Chroma Vector Database
                           │
                           ▼
                    Retriever
                           │
                           ▼
              LangChain Retrieval Chain
                           │
                           ▼
             Ollama Llama 3.1 Chat Model
                           │
                           ▼
        Answer + Page Source Citations
```

---

#  Tech Stack

| Category        | Technology         |
| --------------- | ------------------ |
| Language        | Python             |
| LLM             | Ollama (Llama 3.1) |
| Embeddings      | mxbai-embed-large  |
| Framework       | LangChain          |
| Vector Database | ChromaDB           |
| Frontend        | Streamlit          |
| Testing         | PyTest             |

---

#  Project Structure

```text
chat-with-documents/

├── app.py
├── main.py
├── vector_store.py
├── test_rag.py

├── documents/
├── chroma_db/

├── requirements.txt
├── README.md
├── .gitignore


```

---


> Replace these placeholders with actual screenshots after running the application.

---

#  Installation

## Clone the repository

```bash
git clone https://github.com/<YOUR_USERNAME>/chat-with-documents-rag.git

cd chat-with-documents-rag
```

---

## Create a virtual environment

Windows

```bash
python -m venv venv

venv\Scripts\activate
```

Linux / macOS

```bash
python3 -m venv venv

source venv/bin/activate
```

---

## Install dependencies

```bash
pip install -r requirements.txt
```

---

# Install Ollama

Download and install Ollama

https://ollama.com/download

Pull the required models

```bash
ollama pull llama3.1

ollama pull mxbai-embed-large
```

Start the Ollama server

```bash
ollama serve
```

---

#  Run the Application

Streamlit UI

```bash
streamlit run app.py
```

CLI Version

```bash
python main.py
```

---

#  Add Documents

Place your PDF files inside

```text
documents/
```

Or upload them directly through the Streamlit interface.

---

#  Running Tests

```bash
pytest
```

---



# Hallucination Prevention

The application minimizes hallucinations by:

* Using semantic retrieval before generation.
* Restricting answers to retrieved context.
* Returning **[NOT_FOUND]** when relevant information is unavailable.
* Displaying page-level citations for every supported answer.
* Allowing configurable relevance-score filtering.

---

# Future Improvements

* Support DOCX and TXT files
* Streaming LLM responses
* Conversation memory
* Multi-user authentication
* Docker deployment
* Cloud deployment (AWS/Azure/GCP)
* Hybrid keyword + semantic search
* Citation highlighting within documents

---

# Skills Demonstrated

* Retrieval-Augmented Generation (RAG)
* LangChain
* Prompt Engineering
* Vector Databases
* Semantic Search
* Local LLM Deployment
* Streamlit
* Python
* Software Testing
* Modular Software Design

---

# License

This project is licensed under the MIT License.

---

# Author

**Maitry Jain**

Computer Science Engineering Student

Interested in Artificial Intelligence, Machine Learning, Generative AI, Agentic AI, and DevOps.

---

⭐ If you found this project useful, consider giving it a star!
