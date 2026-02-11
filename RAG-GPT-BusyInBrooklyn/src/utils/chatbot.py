"""
Chatbot module: retrieves relevant recipe content from ChromaDB
and generates responses using DeepSeek.
"""

import os
from typing import List, Tuple

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from openai import OpenAI

from utils.load_config import LoadConfig

APPCFG = LoadConfig()

# DeepSeek uses an OpenAI-compatible API
client = OpenAI(
    api_key=APPCFG.deepseek_api_key,
    base_url=APPCFG.llm_base_url,
)


class ChatBot:
    """RAG chatbot that answers questions about Busy in Brooklyn recipes."""

    @staticmethod
    def respond(
        chatbot: List,
        message: str,
        temperature: float = 0.3,
    ) -> Tuple:
        """
        Generate a response using retrieved recipe content + DeepSeek.

        Returns:
            Tuple of (empty string, updated chatbot history, references markdown)
        """
        if not message.strip():
            return "", chatbot, None

        if not os.path.exists(APPCFG.persist_directory):
            chatbot.append(
                (
                    message,
                    "The recipe database has not been created yet. "
                    "Please run `python src/scrape_and_index.py` first to scrape "
                    "and index the Busy in Brooklyn content.",
                )
            )
            return "", chatbot, None

        # Load vectorDB with local HuggingFace embeddings
        embedding = HuggingFaceEmbeddings(
            model_name=APPCFG.embedding_model,
        )
        vectordb = Chroma(
            persist_directory=APPCFG.persist_directory,
            embedding_function=embedding,
        )

        docs = vectordb.similarity_search(message, k=APPCFG.k)

        # Build prompt
        retrieved_content = ChatBot._format_references(docs)
        chat_history = f"Chat history:\n{str(chatbot[-APPCFG.number_of_q_a_pairs:])}\n\n"
        question = f"# User question:\n{message}"
        prompt = f"{chat_history}{retrieved_content}\n\n{question}"

        # Call DeepSeek
        response = client.chat.completions.create(
            model=APPCFG.llm_model,
            messages=[
                {"role": "system", "content": APPCFG.llm_system_role},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=APPCFG.max_tokens,
        )

        answer = response.choices[0].message.content
        chatbot.append((message, answer))

        # Format references for sidebar
        sidebar_refs = ChatBot._format_sidebar_references(docs)

        return "", chatbot, sidebar_refs

    @staticmethod
    def _format_references(documents: List) -> str:
        """Format retrieved documents as context for the LLM prompt."""
        parts = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("source", "Unknown")
            title = doc.metadata.get("title", "Unknown")
            parts.append(
                f"# Retrieved content {i}:\n"
                f"Source: {title} ({source})\n"
                f"{doc.page_content}"
            )
        return "\n\n".join(parts)

    @staticmethod
    def _format_sidebar_references(documents: List) -> str:
        """Format references as markdown for display in the UI sidebar."""
        parts = []
        for i, doc in enumerate(documents, 1):
            source_url = doc.metadata.get("source", "#")
            title = doc.metadata.get("title", "Unknown")
            categories = doc.metadata.get("categories", "")

            # Truncate content for display
            content_preview = doc.page_content[:300]
            if len(doc.page_content) > 300:
                content_preview += "..."

            parts.append(
                f"### Reference {i}: {title}\n"
                f"**Categories:** {categories}\n\n"
                f"{content_preview}\n\n"
                f"[View on Busy in Brooklyn]({source_url})\n\n"
                f"---"
            )
        return "\n\n".join(parts)
