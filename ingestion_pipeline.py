"""
Ingestion Pipeline - Phase 1 of a RAG (Retrieval-Augmented Generation) system.

Load text files from docs/, split them into chunks, embed with local Ollama,
and store the searchable vectors in Chroma.

Usage:
    python ingestion_pipeline.py
    python ingestion_pipeline.py --rebuild
"""

import argparse
import json
import os
import tempfile
import uuid
from datetime import datetime, timezone

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_PATH = os.path.join(PROJECT_DIR, "docs")
SOURCE_METADATA_PATH = os.path.join(DOCS_PATH, "source_metadata.json")
DB_PATH = os.path.join(PROJECT_DIR, "db", "chroma_ollama_v6")
ACTIVE_DB_PATH_FILE = os.path.join(PROJECT_DIR, "db", "active_chroma_path.txt")
STATUS_PATH = os.path.join(PROJECT_DIR, "db", "ingestion_status.json")
OLLAMA_BASE_URL = "http://localhost:11434"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
EMBEDDING_MODEL = "embeddinggemma"
TEST_QUERY = "What is machine learning?"


def load_documents(docs_path: str):
    """Read every .txt and .pdf file in docs_path."""
    print(f"[1/5] Loading documents from '{docs_path}'...")
    if not os.path.isdir(docs_path):
        raise FileNotFoundError(
            f"Folder '{docs_path}' not found. Create it and add .txt or .pdf files."
        )

    documents = []
    loaders = [
        ("*.txt", TextLoader, {"encoding": "utf-8"}),
        ("*.pdf", PyPDFLoader, {}),
    ]
    for pattern, loader_cls, loader_kwargs in loaders:
        loader = DirectoryLoader(
            path=docs_path,
            glob=pattern,
            loader_cls=loader_cls,
            loader_kwargs=loader_kwargs,
        )
        documents.extend(loader.load())

    if not documents:
        raise FileNotFoundError(f"No .txt or .pdf files found in '{docs_path}'.")

    if os.path.isfile(SOURCE_METADATA_PATH):
        with open(SOURCE_METADATA_PATH, "r", encoding="utf-8") as metadata_file:
            source_metadata = json.load(metadata_file)
    else:
        source_metadata = {}

    for document in documents:
        document.metadata["source"] = os.path.relpath(
            document.metadata["source"], PROJECT_DIR
        )
        filename = os.path.basename(document.metadata["source"])
        custom_metadata = source_metadata.get(filename, {})
        extension = os.path.splitext(filename)[1].lower()
        document.metadata.update(
            {
                "document_type": custom_metadata.get(
                    "document_type", "pdf_document" if extension == ".pdf" else "text_document"
                ),
                "career_role": custom_metadata.get("career_role", "general"),
                "institution": custom_metadata.get("institution", "unknown"),
                "source_date": custom_metadata.get("source_date", "unknown"),
                "source_version": custom_metadata.get("source_version", "unknown"),
            }
        )
        page = document.metadata.get("page")
        page_note = f", page {page + 1}" if isinstance(page, int) else ""
        print(
            f"      - {document.metadata['source']}{page_note} "
            f"({len(document.page_content)} characters)"
        )
    print(f"      Loaded {len(documents)} document page(s).\n")
    return documents


def split_documents(documents, chunk_size: int, chunk_overlap: int):
    """Split documents into smaller, slightly overlapping chunks."""
    print(f"[2/5] Splitting into chunks (size={chunk_size}, overlap={chunk_overlap})...")
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    print(f"      Created {len(chunks)} chunk(s).")
    if chunks:
        print("      Sample chunk:")
        print("      " + chunks[0].page_content[:200].replace("\n", " ") + "...")
        print(f"      Source: {chunks[0].metadata['source']}\n")
    return chunks


def create_embeddings():
    """Connect to the local Ollama embedding model."""
    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL,
    )


def create_vector_store(chunks, db_path: str):
    """Embed chunks and save their vectors to a persistent Chroma database."""
    print(f"[3/5] Creating embeddings with '{EMBEDDING_MODEL}'...")
    embeddings = create_embeddings()
    print(f"[4/5] Storing vectors in Chroma at '{db_path}'...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=db_path,
        collection_metadata={"hnsw:space": "cosine"},
    )
    print(f"      Stored {len(chunks)} chunk(s).\n")
    return vector_store


def verify_store(vector_store, query: str, k: int = 3):
    """Run a similarity search to confirm the database returns relevant chunks."""
    print(f"[5/5] Verifying with test query: '{query}'")
    results = vector_store.similarity_search(query, k=k)
    for index, document in enumerate(results, start=1):
        print(f"\n      Result {index} (from {document.metadata['source']}):")
        print("      " + document.page_content[:250].replace("\n", " ") + "...")


def write_ingestion_status(status: dict):
    """Atomically save the latest ingestion attempt for the source monitor."""
    os.makedirs(os.path.dirname(STATUS_PATH), exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=os.path.dirname(STATUS_PATH),
        prefix="ingestion_status_", suffix=".tmp", delete=False,
    ) as status_file:
        temporary_path = status_file.name
        json.dump(status, status_file, indent=2)
        status_file.write("\n")
    os.replace(temporary_path, STATUS_PATH)


def get_active_db_path():
    """Use the last completed index, falling back to the original project path."""
    try:
        with open(ACTIVE_DB_PATH_FILE, "r", encoding="utf-8") as pointer:
            candidate = pointer.read().strip()
        if candidate and os.path.isdir(candidate):
            return candidate
    except OSError:
        pass
    return DB_PATH

def main(rebuild: bool = False):
    started_at = datetime.now(timezone.utc).isoformat()
    source_files = sum(
        1
        for filename in os.listdir(DOCS_PATH)
        if filename.lower().endswith((".txt", ".pdf"))
    ) if os.path.isdir(DOCS_PATH) else 0
    document_pages = 0
    chunk_count = 0
    status_base = {
        "started_at": started_at,
        "trigger": "command_line",
        "source_files": source_files,
        "document_pages": document_pages,
        "chunks": chunk_count,
    }
    write_ingestion_status({**status_base, "status": "running", "success": None, "message": "Ingestion is running."})
    print("=== Ingestion Pipeline ===\n")

    try:
        active_db_path = get_active_db_path()
        build_db_path = (
            os.path.join(os.path.dirname(DB_PATH), f"chroma_ollama_v6_build_{uuid.uuid4().hex[:8]}")
            if rebuild else active_db_path
        )

        if not rebuild and os.path.isdir(active_db_path) and os.listdir(active_db_path):
            print(f"Vector store already exists at '{active_db_path}'. Loading it.")
            print("(Use --rebuild after changing documents.)\n")
            vector_store = Chroma(
                persist_directory=active_db_path,
                embedding_function=create_embeddings(),
                collection_metadata={"hnsw:space": "cosine"},
            )
            chunk_count = vector_store._collection.count()
        else:
            documents = load_documents(DOCS_PATH)
            document_pages = len(documents)
            chunks = split_documents(documents, CHUNK_SIZE, CHUNK_OVERLAP)
            chunk_count = len(chunks)
            vector_store = create_vector_store(chunks, build_db_path)

        verify_store(vector_store, TEST_QUERY)
        if rebuild:
            os.makedirs(os.path.dirname(ACTIVE_DB_PATH_FILE), exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=os.path.dirname(ACTIVE_DB_PATH_FILE),
                prefix="active_chroma_path_", suffix=".tmp", delete=False,
            ) as pointer:
                pointer.write(build_db_path)
                pointer_path = pointer.name
            os.replace(pointer_path, ACTIVE_DB_PATH_FILE)
        finished_at = datetime.now(timezone.utc).isoformat()
        write_ingestion_status(
            {
                **status_base,
                "status": "completed",
                "success": True,
                "return_code": 0,
                "finished_at": finished_at,
                "source_files": source_files,
                "document_pages": document_pages,
                "chunks": chunk_count,
                "message": "Index rebuild completed." if rebuild else "Index check completed.",
            }
        )
        print("\nIngestion pipeline complete.")
    except Exception as error:
        finished_at = datetime.now(timezone.utc).isoformat()
        write_ingestion_status(
            {
                **status_base,
                "status": "failed",
                "success": False,
                "return_code": 1,
                "finished_at": finished_at,
                "source_files": source_files,
                "document_pages": document_pages,
                "chunks": chunk_count,
                "message": "Ingestion failed.",
                "error": f"{type(error).__name__}: {error}",
            }
        )
        raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build or reuse the document search index.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="replace the existing Chroma index using the current docs/ files",
    )
    main(rebuild=parser.parse_args().rebuild)
