import os
from typing import Optional

import httpx
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

SUPABASE_URL = os.environ["SUPABASE_URL"].rstrip("/")
SUPABASE_KEY = os.environ["SUPABASE_SECRET_KEY"]
OPENAI_KEY = os.environ["OPENAI_API_KEY"]
RAG_API_KEY = os.environ["RAG_API_KEY"]

app = FastAPI(title="Personal Knowledge RAG API", version="0.1.0")

class SearchRequest(BaseModel):
    query: str
    limit: int = 12
    entity: Optional[str] = None
    knowledge_layer: Optional[str] = None

def auth(x_rag_api_key: Optional[str]):
    if not x_rag_api_key or x_rag_api_key != RAG_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")

async def sb_post(path: str, payload: dict):
    headers = {"apikey": SUPABASE_KEY, "Authorization": f"Bearer {SUPABASE_KEY}"}
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(f"{SUPABASE_URL}/rest/v1/rpc/{path}", json=payload, headers=headers)
    if response.status_code >= 400:
        raise HTTPException(status_code=502, detail=response.text)
    return response.json()

async def embed(query: str):
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {OPENAI_KEY}"},
            json={"model": "text-embedding-3-small", "input": query},
        )
    if response.status_code >= 400:
        raise HTTPException(status_code=502, detail=response.text)
    return response.json()["data"][0]["embedding"]

@app.get("/health")
async def health():
    return {"status": "ok", "service": "personal-knowledge-rag"}

@app.post("/search")
async def search(request: SearchRequest, x_rag_api_key: Optional[str] = Header(default=None)):
    auth(x_rag_api_key)
    limit = max(1, min(request.limit, 50))
    keyword = await sb_post("search_chunks", {"search_query": request.query, "match_count": limit})
    vector = await sb_post("match_chunks", {"query_embedding": await embed(request.query), "match_threshold": 0.35, "match_count": limit})
    return {"query": request.query, "keyword_results": keyword, "semantic_results": vector}
