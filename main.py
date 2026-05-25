import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

from api.routes import router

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


@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}
