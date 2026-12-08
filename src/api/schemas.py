
"""Request and response models for the RAG API."""

from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Question to ask the RAG assistant."
    )

    conversation_id: str | None = Field(
        default=None,
        max_length=100,
        description="Optional ID to continue an existing conversation."
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty.")

        return value

    @field_validator("conversation_id")
    @classmethod
    def validate_conversation_id(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()

            if not value:
                return None

        return value


class SourceItem(BaseModel):
    label: str
    name: str
    chunk_id: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    retrieved_count: int
    abstained: bool
    conversation_id: str
    request_id: str


class HealthResponse(BaseModel):
    status: str
