import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

class VectorStoreManager:
    def __init__(self, docs_dir="./documents", persist_dir="./chroma_db"):
        self.docs_dir = docs_dir
        self.persist_dir = persist_dir
        # Initialize Ollama embeddings
        self.embeddings = OllamaEmbeddings(model="mxbai-embed-large:latest")

    def load_and_chunk_docs(self):
        """Loads PDFs from directory and splits them into manageable chunks with metadata."""
        if not os.path.exists(self.docs_dir):
            os.makedirs(self.docs_dir)
            print(f" Created '{self.docs_dir}' directory. Please add your PDFs here.")
            return []

        loader = PyPDFDirectoryLoader(self.docs_dir)
        docs = loader.load()
        
        if not docs:
            print(f" No PDFs found in '{self.docs_dir}'.")
            return []

        # Split text while keeping track of source files and page numbers
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(docs)
        print(f" Successfully processed {len(docs)} documents into {len(chunks)} chunks.")
        return chunks

    def _rebuild_from_scratch(self):
        """Wipes any existing collection and rebuilds from the PDFs in docs_dir.

        Clears via Chroma's own delete_collection() API rather than deleting
        files on disk with shutil.rmtree(). On Windows especially, a previous
        Chroma client (e.g. one still alive in a Streamlit session) can hold
        an open handle to the index files, and rmtree() will raise
        PermissionError trying to delete files a live process still has open.
        Going through the API avoids bypassing chromadb's own locking.
        """
        if os.path.exists(self.persist_dir) and os.listdir(self.persist_dir):
            try:
                existing = Chroma(persist_directory=self.persist_dir, embedding_function=self.embeddings)
                existing.delete_collection()
            except Exception as e:
                print(f" Could not cleanly clear the existing collection: {e}")

        chunks = self.load_and_chunk_docs()
        if chunks:
            print(" Indexing documents into ChromaDB...")
            return Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                persist_directory=self.persist_dir
            )
        print(" No PDFs to index — creating an empty store.")
        return Chroma(persist_directory=self.persist_dir, embedding_function=self.embeddings)

    def get_retriever(self, search_kwargs=None, force_reindex=False, score_threshold=None):
        """Creates or loads the vector database and returns a retriever object.

        force_reindex=True clears and rebuilds the DB from the PDFs currently in
        docs_dir. Use this after adding/removing PDFs; otherwise the existing
        persisted DB is reused as-is.
        """
        search_kwargs = search_kwargs or {"k": 4}

        if force_reindex:
            vector_store = self._rebuild_from_scratch()
        else:
            db_already_exists = os.path.exists(self.persist_dir) and os.listdir(self.persist_dir)
            if db_already_exists:
                print(" Loading existing ChromaDB vector database...")
                vector_store = Chroma(
                    persist_directory=self.persist_dir,
                    embedding_function=self.embeddings
                )
            else:
                vector_store = self._rebuild_from_scratch()

        self.vector_store = vector_store  # kept for direct score-based queries

        if score_threshold is not None:
            return vector_store.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={**search_kwargs, "score_threshold": score_threshold},
            )
        return vector_store.as_retriever(search_kwargs=search_kwargs)

    def get_relevant_docs_with_scores(self, query, k=4):
        """Debug helper: prints each retrieved chunk's relevance score so you
        can pick a sensible score_threshold for your embedding model."""
        if not hasattr(self, "vector_store"):
            raise RuntimeError("Call get_retriever() at least once before this.")
        results = self.vector_store.similarity_search_with_relevance_scores(query, k=k)
        for doc, score in results:
            preview = doc.page_content[:80].replace("\n", " ")
            print(f"score={score:.3f}  source={doc.metadata.get('source')}  \"{preview}...\"")
        return results