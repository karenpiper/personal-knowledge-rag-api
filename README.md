# Personal Knowledge RAG API

Private retrieval API for the Supabase-backed personal knowledge system.

Required environment variables:

```text
SUPABASE_URL
SUPABASE_SECRET_KEY
OPENAI_API_KEY
RAG_API_KEY
```

Endpoints:

- `GET /health`
- `POST /search` with `X-RAG-API-Key`

The API returns both keyword and semantic results, including source document links.
