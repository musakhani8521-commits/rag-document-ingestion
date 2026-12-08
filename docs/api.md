
# RAG Assistant API Documentation

## 1. Overview

This project provides a REST API for a Retrieval-Augmented Generation (RAG) assistant.

The API uses:
- FastAPI for REST endpoints
- ChromaDB for vector storage
- Sentence Transformers for embeddings
- Gemini for answer generation

## 2. Start the API

Activate the project virtual environment and make sure the required environment variables are configured.

Required environment variables:

- GEMINI_API_KEY
- GEMINI_MODEL
- RAG_DATABASE_PATH
- RAG_COLLECTION_NAME

Start the server:

```powershell
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

API base URL:

http://127.0.0.1:8000

## 3. Interactive API Documentation

Open the following address in your browser:

http://127.0.0.1:8000/docs

FastAPI provides an interactive Swagger interface for testing endpoints.

## 4. Health Endpoint

Method: GET

Endpoint:

/health

Example response:

```json
{
  "status": "healthy"
}
```

## 5. Ask Endpoint

Method: POST

Endpoint:

/ask

Content-Type:

application/json

Example request:

```json
{
  "question": "What is machine learning?",
  "conversation_id": null
}
```

Example response:

```json
{
  "answer": "Machine learning is a subset of artificial intelligence [S1].",
  "sources": [
    {
      "label": "S1",
      "name": "machine_learning.md",
      "chunk_id": "chunk-001"
    }
  ],
  "retrieved_count": 1,
  "abstained": false,
  "conversation_id": "generated-conversation-id",
  "request_id": "generated-request-id"
}
```

The actual answer, sources, and IDs depend on the documents and generated response.

## 6. Conversation History

The API accepts an optional conversation_id.

- Send null to start a new conversation.
- Reuse the returned conversation_id to continue an existing conversation.
- Conversation sessions are stored in application memory.

## 7. Error Handling

The API validates incoming requests.

Examples:

- 422: Invalid request data
- 400: Invalid question
- 502: RAG processing error
- 503: Assistant is not ready
- 500: Unexpected server error

## 8. Logging

The API logs:

- Request ID
- HTTP method
- Request path
- Response status
- Response latency in milliseconds

Each response includes an X-Request-ID header.

## 9. Automated Tests

Run all tests:

```powershell
python -m pytest -v
```

Current test result: 37 passed.
