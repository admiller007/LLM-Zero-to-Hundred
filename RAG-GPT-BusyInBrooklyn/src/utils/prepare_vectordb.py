"""
Prepares a ChromaDB vector database from scraped Busy in Brooklyn content.
Uses local HuggingFace embeddings (no API key needed for embedding).
"""

import json
import os
from typing import List

from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document

from utils.load_config import LoadConfig


class PrepareVectorDB:
    """Load scraped recipe JSON, chunk it, embed it, and store in ChromaDB."""

    def __init__(self, config: LoadConfig = None):
        self.cfg = config or LoadConfig()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.cfg.chunk_size,
            chunk_overlap=self.cfg.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        # Local HuggingFace embeddings - runs on CPU, no API key needed
        self.embedding = HuggingFaceEmbeddings(
            model_name=self.cfg.embedding_model,
        )

    def _load_scraped_data(self, path: str = None) -> List[Document]:
        """Load scraped JSON and convert to LangChain Documents."""
        data_path = path or self.cfg.scraped_data_path
        if not os.path.exists(data_path):
            raise FileNotFoundError(
                f"Scraped data not found at {data_path}. Run the scraper first."
            )

        with open(data_path, "r", encoding="utf-8") as f:
            recipes = json.load(f)

        documents = []
        for recipe in recipes:
            doc = Document(
                page_content=recipe["content"],
                metadata={
                    "source": recipe["url"],
                    "title": recipe["title"],
                    "categories": ", ".join(recipe.get("categories", [])),
                },
            )
            documents.append(doc)

        print(f"Loaded {len(documents)} pages from scraped data.")
        return documents

    def _chunk_documents(self, docs: List[Document]) -> List[Document]:
        """Split documents into chunks."""
        print("Chunking documents...")
        chunks = self.text_splitter.split_documents(docs)
        print(f"Created {len(chunks)} chunks.")
        return chunks

    def prepare_and_save_vectordb(self, scraped_data_path: str = None) -> Chroma:
        """Full pipeline: load scraped data -> chunk -> embed -> save to ChromaDB."""
        docs = self._load_scraped_data(scraped_data_path)
        chunks = self._chunk_documents(docs)

        print("Creating vector database (this may take a few minutes)...")
        os.makedirs(self.cfg.persist_directory, exist_ok=True)
        vectordb = Chroma.from_documents(
            documents=chunks,
            embedding=self.embedding,
            persist_directory=self.cfg.persist_directory,
        )
        print(f"VectorDB created and saved to {self.cfg.persist_directory}")
        print(f"Total vectors: {vectordb._collection.count()}")
        return vectordb
