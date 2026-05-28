import os
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response
from dotenv import load_dotenv

load_dotenv()

from api.routes import router
from api.portfolio import router as portfolio_router, init_db

app = FastAPI(
    title="Agent API",
    description="AI agent API with code execution, web search, and file management — equivalent to Antigravity Agent.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/v1beta")
app.include_router(portfolio_router, prefix="/v1beta")


@app.on_event("startup")
async def startup():
    await init_db()


@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}


@app.get("/sw.js")
async def service_worker():
    content = (Path(__file__).parent / "static" / "sw.js").read_text()
    return Response(content=content, media_type="application/javascript",
                    headers={"Service-Worker-Allowed": "/"})


@app.get("/manifest.json")
async def manifest():
    content = (Path(__file__).parent / "static" / "manifest.json").read_text()
    return Response(content=content, media_type="application/manifest+json")


@app.get("/icon.svg")
async def icon_svg():
    content = (Path(__file__).parent / "static" / "icon.svg").read_text()
    return Response(content=content, media_type="image/svg+xml")


@app.get("/", response_class=HTMLResponse)
async def ui():
    html = (Path(__file__).parent / "static" / "index.html").read_text()
    return HTMLResponse(content=html)


@app.get("/portfolio", response_class=HTMLResponse)
async def portfolio_ui():
    html = (Path(__file__).parent / "static" / "portfolio.html").read_text()
    return HTMLResponse(content=html)
