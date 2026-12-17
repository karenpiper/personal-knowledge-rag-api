import os
import json
from typing import Optional

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

SUPABASE_URL = os.environ["SUPABASE_URL"].rstrip("/")
SUPABASE_KEY = os.environ["SUPABASE_SECRET_KEY"]
SUPABASE_PUBLISHABLE_KEY = os.environ.get("SUPABASE_PUBLISHABLE_KEY", "")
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

async def verify_oauth_token(token: str):
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(
            f"{SUPABASE_URL}/auth/v1/user",
            headers={"apikey": SUPABASE_PUBLISHABLE_KEY or SUPABASE_KEY, "Authorization": f"Bearer {token}"},
        )
    return response.status_code == 200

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


# Minimal remote MCP adapter for the private ChatGPT plugin.
from fastapi import Request

MCP_TOOLS = [{
    "name": "search_knowledge",
    "description": "Search broadly, but preserve relevance through category, audience, business problem, decision stakes, communication objective, and desired behavior. Separate direct precedents from adjacent analogies and contextual material. Do not transfer frameworks across materially different contexts unless the shared underlying problem is demonstrated.",
    "inputSchema": {"type": "object", "properties": {
        "query": {"type": "string"},
        "limit": {"type": "integer", "default": 12},
        "audience": {"type": "string"},
        "category": {"type": "string"},
        "business_problem": {"type": "string"},
        "decision_stakes": {"type": "string"},
        "communication_objective": {"type": "string"},
        "desired_behavior": {"type": "string"},
        "brief_context": {"type": "string", "description": "The full brief or a concise extracted brief. StratRAG should infer audience, category, business problem, decision stakes, communication objective, and desired behavior from it."},
        "mode": {"type": "string", "enum": ["where_to_start", "differentiated_pov", "precedent_search", "brief_synthesis"], "description": "The strategic job: orient the project, develop an ownable POV, find precedents, or synthesize the brief."}
    }, "required": ["query"]}
}]

@app.post("/mcp")
async def mcp(request: Request, authorization: Optional[str] = Header(default=None)):
    if authorization != f"Bearer {RAG_API_KEY}":
        raise HTTPException(status_code=401, detail="Invalid MCP authorization")
    body = await request.json()
    method = body.get("method")
    request_id = body.get("id")
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": request_id, "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}, "serverInfo": {"name": "personal-knowledge-rag", "version": "0.1.0"}}}
    if method == "notifications/initialized":
        return Response(status_code=202)
    if method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": request_id, "result": {"tools": MCP_TOOLS}}
    if method == "tools/call":
        params = body.get("params", {})
        if params.get("name") != "search_knowledge":
            raise HTTPException(status_code=404, detail="Unknown tool")
        args = params.get("arguments", {})
        context_fields = ["audience", "category", "business_problem", "decision_stakes", "communication_objective", "desired_behavior"]
        context = " ".join(f"{field.replace('_', ' ')}: {args[field]}" for field in context_fields if args.get(field))
        brief_context = args.get("brief_context", "")
        mode = args.get("mode", "brief_synthesis")
        mode_guidance = {
            "where_to_start": "Prioritize comparable discovery approaches, framing questions, research plans, strategic starting points, and examples of how to structure the first phase. Do not jump to a final answer.",
            "differentiated_pov": "Prioritize evidence about category conventions, white space, tensions, distinctive strategic roles, and proof that could support an ownable POV. Exclude generic language matches.",
            "precedent_search": "Prioritize direct precedents and label analogies separately. Do not treat similarity of wording as relevance.",
            "brief_synthesis": "Extract the brief context, retrieve relevant evidence, and separate direct precedent, analogy, context, and exclusion."
        }[mode]
        retrieval_query = args.get("query", "") + " Mode: " + mode + " Guidance: " + mode_guidance + (" Context: " + context if context else "") + (" Brief: " + brief_context if brief_context else "")
        result = await search(SearchRequest(query=retrieval_query, limit=args.get("limit", 12)), RAG_API_KEY)
        result["strategic_mode"] = mode
        result["relevance_protocol"] = {
            "transfer_rule": "A source should materially influence the POV only when it shares at least two of: audience, category, business problem, decision stakes, communication objective, desired behavior.",
            "do_not_transfer_check": "Am I transferring this because the underlying business problem is comparable, or because the language sounds similar? Would it remain relevant if shared words like trust, relationship, value, or confidence were removed?",
            "output_buckets": ["direct precedent", "adjacent analogy", "contextual material", "excluded"],
            "instruction": "Broad retrieval. Disciplined transfer. Explicit exclusions."
        }
        return {"jsonrpc": "2.0", "id": request_id, "result": {"content": [{"type": "text", "text": json.dumps(result)}], "structuredContent": result}}
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": "Method not found"}}


@app.get("/oauth/consent")
async def oauth_consent(request: Request):
    authorization_id = request.query_params.get("authorization_id", "")
    project_url = SUPABASE_URL
    publishable = SUPABASE_PUBLISHABLE_KEY
    html = f"""<!doctype html>
<html><head><meta charset='utf-8'><title>Personal Knowledge RAG</title>
<style>body{{font-family:system-ui;max-width:560px;margin:80px auto;padding:24px}}button{{padding:12px 18px;margin:8px 8px 0 0;border-radius:8px;border:0;background:#111;color:white;cursor:pointer}}button.secondary{{background:#ddd;color:#111}}.box{{border:1px solid #ddd;border-radius:12px;padding:24px}}</style></head>
<body><div class='box'><h1>Personal Knowledge RAG</h1><p>This plugin is requesting read-only access to your personal knowledge base.</p><p>It can search indexed strategy, project, and client-work excerpts and return links to source files.</p><button id='approve'>Continue with Google</button><button class='secondary' id='deny'>Deny</button><p id='status'></p></div>
<script type='module'>
import {{ createClient }} from 'https://esm.sh/@supabase/supabase-js@2';
const supabase=createClient('{project_url}','{publishable}',{{auth:{{flowType:'implicit',persistSession:true,autoRefreshToken:true,detectSessionInUrl:true}}}});
const authId={json.dumps(authorization_id)};
const status=document.getElementById('status');
const current=window.location.href;
const hashSession=window.location.hash;
if(hashSession){{history.replaceState(null,'',window.location.pathname+window.location.search);}}
async function continueAuth(){{
 const {{data}}=await supabase.auth.getSession();
 if(!data.session){{ await supabase.auth.signInWithOAuth({{provider:'google',options:{{redirectTo:current}}}}); return; }}
 status.textContent='Approving access…';
 const {{data:approved,error}}=await supabase.auth.oauth.approveAuthorization(authId);
 if(error){{status.textContent=error.message;return;}}
 window.location.href=approved.redirect_url;
}}
document.getElementById('approve').onclick=continueAuth;
document.getElementById('deny').onclick=async()=>{{const {{data,error}}=await supabase.auth.oauth.denyAuthorization(authId);if(error)status.textContent=error.message;else window.location.href=data.redirect_url;}};
</script></body></html>"""
    return HTMLResponse(html)
