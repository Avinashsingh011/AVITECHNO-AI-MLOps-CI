"""Local-only admin portal. Run separately from the public chatbot service."""
import hmac
import os
from pathlib import Path
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.concurrency import run_in_threadpool
from app.knowledge import Catalog, MAX_BYTES

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="AVITECHNO Knowledge Admin", docs_url=None, redoc_url=None, openapi_url=None)

app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost","127.0.0.1"])
app.mount("/static",StaticFiles(directory=ROOT/"app/static"),name="static")

@app.get("/favicon.ico",include_in_schema=False)
def favicon():
    return FileResponse(ROOT/"app/static/avitechno-favicon.png",media_type="image/png")

def auth(x_admin_key: str = Header(default="")):
    key = os.getenv("KB_ADMIN_KEY", "")
    if len(key) < 24 or not hmac.compare_digest(x_admin_key.encode(), key.encode()):
        raise HTTPException(401, "Admin key required")

def catalog():
    return Catalog(os.getenv("KB_CATALOG_PATH", str(ROOT/"knowledge-private/knowledge.db")))

@app.get("/", response_class=HTMLResponse)
def portal():
    return (ROOT/"app/knowledge_admin.html").read_text(encoding="utf-8")

@app.get("/api/documents", dependencies=[Depends(auth)])
def documents():
    cat = catalog()
    cat.initialize()
    return cat.list()

@app.post("/api/documents", dependencies=[Depends(auth)], status_code=201)
async def upload(request: Request, filename: str, approved: bool = False):
    if not approved:
        raise HTTPException(400, "Explicit approval is required.")
    data = bytearray()
    async for part in request.stream():
        if len(data) + len(part) > MAX_BYTES:
            raise HTTPException(413, "Maximum file size is 4 MiB.")
        data.extend(part)
    try:
        return await run_in_threadpool(catalog().add, filename, bytes(data))
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc

@app.post("/api/documents/{doc_id}/disable", dependencies=[Depends(auth)])
def disable(doc_id: str):
    cat = catalog()
    cat.initialize()
    if not cat.disable(doc_id):
        raise HTTPException(404,"Document not found.")
    return {"disabled":True,"restart_required":True}
