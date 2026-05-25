from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from embeddings import HashEmbeddings


POLICIES_FILE = Path("politicas.txt")
CHROMA_DIR = Path("chroma_db")


def main() -> None:
    load_dotenv()

    if not POLICIES_FILE.exists():
        raise FileNotFoundError(f"No existe {POLICIES_FILE}. Crea el archivo de politicas primero.")

    loader = TextLoader(str(POLICIES_FILE), encoding="utf-8")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    embeddings = HashEmbeddings()
    Chroma.from_documents(chunks, embeddings, persist_directory=str(CHROMA_DIR))

    print(f"Indexados {len(chunks)} chunks en {CHROMA_DIR}")


if __name__ == "__main__":
    main()
