
"""Central configuration for the RAG application."""

import os


class Settings:
    """Application settings loaded from environment variables."""

    database_path: str = os.getenv(
        "RAG_DATABASE_PATH",
        "data/final_evaluation_db",
    )

    collection_name: str = os.getenv(
        "RAG_COLLECTION_NAME",
        "evaluation",
    )

    gemini_model: str = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite",
    )

    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY")


settings = Settings()
