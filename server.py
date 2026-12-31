"""خادم ويب سريع لنموذج نور العربي مع واجهة محادثة عربية من اليمين إلى اليسار."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
MODELS_DIR = ROOT / "models"

app = FastAPI(title="نور — نموذج ذكاء اصطناعي عربي خالص", version="1.0.0")
engine: Optional[object] = None


def get_engine():
    global engine
    if engine is None:
        try:
            import torch  # noqa: F401
            from src.engine import NoorArabicEngine

            engine = NoorArabicEngine(model_dir=MODELS_DIR)
        except ImportError:
            from src.numpy_engine import NoorNumpyEngine

            engine = NoorNumpyEngine(model_dir=MODELS_DIR)
    return engine


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    temperature: float = Field(default=0.25, ge=0.0, le=1.5)
    max_new_tokens: int = Field(default=120, ge=16, le=180)
    top_k: int = Field(default=25, ge=1, le=100)
    top_p: float = Field(default=0.88, ge=0.1, le=1.0)
    mode: str = Field(default="chat")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", media_type="text/html; charset=utf-8")


@app.get("/api/health")
def health() -> dict:
    return {"status": "جاهز", "language": "العربية فقط"}


@app.get("/api/info")
def info() -> dict:
    return get_engine().get_info()


@app.post("/api/chat")
def chat(req: ChatRequest) -> JSONResponse:
    eng = get_engine()
    if req.mode == "complete":
        result = eng.complete(
            req.message,
            max_new_tokens=req.max_new_tokens,
            temperature=max(req.temperature, 0.4),
            top_k=req.top_k,
            top_p=req.top_p,
        )
    else:
        result = eng.chat(
            req.message,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
        )
    return JSONResponse(content=result)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
