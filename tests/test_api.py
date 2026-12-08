
"""Tests for the FastAPI RAG application."""

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.api.main import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] in ["healthy", "not_ready"]


def test_ask_rejects_empty_question():
    response = client.post(
        "/ask",
        json={"question": "   "}
    )

    assert response.status_code == 422


def test_ask_rejects_missing_question():
    response = client.post(
        "/ask",
        json={"conversation_id": None}
    )

    assert response.status_code == 422


def test_ask_rejects_question_over_limit():
    response = client.post(
        "/ask",
        json={"question": "a" * 2001}
    )

    assert response.status_code == 422


def test_ask_rejects_invalid_request_body():
    response = client.post(
        "/ask",
        json={"question": 12345}
    )

    assert response.status_code == 422


def test_health_response_has_request_id():
    response = client.get("/health")

    assert response.status_code == 200
    assert "x-request-id" in response.headers


@patch("src.api.main.ChatSession")
def test_ask_successful_response(mock_session_class):
    """Test a successful ask request without calling Gemini."""

    mock_session = MagicMock()

    mock_session.ask.return_value = {
        "answer": "Machine learning is a subset of AI [S1].",
        "sources": [
            {
                "label": "S1",
                "name": "machine_learning.md",
                "chunk_id": "chunk-001",
            }
        ],
        "retrieved_count": 1,
        "abstained": False,
    }

    mock_session_class.return_value = mock_session

    with patch("src.api.main.assistant", MagicMock()):
        response = client.post(
            "/ask",
            json={"question": "What is machine learning?"},
        )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == (
        "Machine learning is a subset of AI [S1]."
    )
    assert data["retrieved_count"] == 1
    assert data["abstained"] is False
    assert data["sources"][0]["name"] == "machine_learning.md"
    assert data["conversation_id"]
    assert data["request_id"]


@patch("src.api.main.ChatSession")
def test_ask_reuses_conversation_id(mock_session_class):
    """Test that an existing conversation ID is accepted."""

    mock_session = MagicMock()

    mock_session.ask.return_value = {
        "answer": "It learns from data [S1].",
        "sources": [
            {
                "label": "S1",
                "name": "machine_learning.md",
                "chunk_id": "chunk-001",
            }
        ],
        "retrieved_count": 1,
        "abstained": False,
    }

    mock_session_class.return_value = mock_session

    conversation_id = "test-conversation-123"

    with patch("src.api.main.assistant", MagicMock()):
        response = client.post(
            "/ask",
            json={
                "question": "Explain it simply.",
                "conversation_id": conversation_id,
            },
        )

    assert response.status_code == 200
    assert response.json()["conversation_id"] == conversation_id
