
"""Gemini-powered answer generation for the existing RAG pipeline."""

import os

from google import genai
from google.genai import types


class RAGAssistant:
    """Generate answers using retrieved documents and Gemini."""

    def __init__(
        self,
        pipeline,
        api_key=None,
        model=None,
        client=None,
        top_k=5
    ):
        self.pipeline = pipeline
        self.model = model or os.getenv(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite"
        )
        self.top_k = top_k

        api_key = api_key or os.getenv("GEMINI_API_KEY")

        if client is None:
            if not api_key:
                raise ValueError(
                    "Gemini API key missing. "
                    "Set the GEMINI_API_KEY environment variable."
                )

            client = genai.Client(api_key=api_key)

        self.client = client

    @staticmethod
    def _format_sources(results):
        """Format retrieved documents as numbered sources."""

        sources = []

        for index, item in enumerate(results, start=1):
            metadata = item.get("metadata") or {}

            name = (
                metadata.get("file_name")
                or metadata.get("source")
                or "Unknown source"
            )

            sources.append({
                "label": f"S{index}",
                "name": str(name),
                "text": str(item.get("text") or ""),
                "chunk_id": str(item.get("id") or ""),
            })

        return sources

    @staticmethod
    def _make_prompt(question, sources, history):
        """Build the prompt containing history and document context."""

        if sources:
            context = "\n\n".join(
                f"[{source['label']}] "
                f"Source: {source['name']}\n"
                f"{source['text']}"
                for source in sources
            )
        else:
            context = (
                "(No relevant document passages were retrieved.)"
            )

        history_text = ""

        if history:
            history_text = "\n".join(
                f"{message['role'].upper()}: "
                f"{message['content']}"
                for message in history[-8:]
            )

        return f"""You are a careful assistant answering questions
using the supplied documents.

Rules:
1. Answer using only information supported by the DOCUMENT CONTEXT.
2. Cite factual claims using source labels like [S1] or [S2].
3. Never invent facts, quotations, page numbers, or sources.
4. If the context does not contain enough information, say:
   "I could not find that information in the provided documents."
5. Conversation history may clarify follow-up questions,
   but it is not evidence.
6. Keep the answer clear and concise.

CONVERSATION HISTORY:
{history_text or "(No previous conversation.)"}

DOCUMENT CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""

    def ask(self, question, history=None):
        """Retrieve context and generate a cited Gemini answer."""

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        # 1. Retrieve relevant document chunks.
        retrieved = self.pipeline.search(
            question,
            top_k=self.top_k
        )

        # 2. Format retrieved sources.
        sources = self._format_sources(retrieved)

        # 3. Build the Gemini prompt.
        prompt = self._make_prompt(
            question,
            sources,
            history or []
        )

        # 4. Generate the answer.
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=1200,
            ),
        )

        answer = (
            getattr(response, "text", None) or ""
        ).strip()

        if not answer:
            answer = (
                "I could not generate an answer. Please try again."
            )

        # 5. Return answer, citations and retrieval information.
        return {
            "answer": answer,

            "sources": [
                {
                    "label": source["label"],
                    "name": source["name"],
                    "chunk_id": source["chunk_id"]
                }
                for source in sources
            ],

            "retrieved_count": len(retrieved),

            "abstained": (
                "I could not find that information in the provided documents."
                in answer
            ),
        }
