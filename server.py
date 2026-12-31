"""خادم ويب سريع لنموذج نور العربي مع واجهة محادثة عربية من اليمين إلى اليسار.

يعمل تلقائياً بدون أي مكتبات خارجية إضافية باستخدام خادم بايثون المدمج (ThreadingHTTPServer)
على Termux وأندرويد، ويمكنه أيضاً تشغيل FastAPI إن كانت مثبتة.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
MODELS_DIR = ROOT / "models"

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


def _clamp_float(val, default: float, lo: float, hi: float) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, num))


def _clamp_int(val, default: int, lo: int, hi: int) -> int:
    try:
        num = int(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, num))


def handle_chat_payload(payload: dict) -> tuple[int, dict]:
    message = str(payload.get("message", "")).strip()
    if not message:
        return 400, {"error": "الرسالة فارغة"}
    message = message[:1000]

    temperature = _clamp_float(payload.get("temperature"), 0.25, 0.0, 1.5)
    max_new_tokens = _clamp_int(payload.get("max_new_tokens"), 120, 16, 180)
    top_k = _clamp_int(payload.get("top_k"), 25, 1, 100)
    top_p = _clamp_float(payload.get("top_p"), 0.88, 0.1, 1.0)
    mode = str(payload.get("mode", "chat"))

    eng = get_engine()
    if mode == "complete":
        result = eng.complete(
            message,
            max_new_tokens=max_new_tokens,
            temperature=max(temperature, 0.4),
            top_k=top_k,
            top_p=top_p,
        )
    else:
        result = eng.chat(
            message,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
    return 200, result


class NoorHTTPHandler(BaseHTTPRequestHandler):
    """معالج HTTP مدمج لا يحتاج FastAPI أو Pydantic أو Rust — مثالي لـ Termux."""

    def _send_json(self, status: int, data: dict) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, path: Path) -> None:
        raw = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        route = urlparse(self.path).path
        if route in ("/", "/index.html"):
            self._send_html(WEB_DIR / "index.html")
        elif route == "/api/health":
            self._send_json(200, {"status": "جاهز", "language": "العربية فقط"})
        elif route == "/api/info":
            self._send_json(200, get_engine().get_info())
        else:
            self._send_json(404, {"error": "المسار غير موجود"})

    def do_POST(self) -> None:
        route = urlparse(self.path).path
        if route != "/api/chat":
            self._send_json(404, {"error": "المسار غير موجود"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 64_000:
                self._send_json(400, {"error": "حجم الطلب غير صالح"})
                return
            body = self.rfile.read(length).decode("utf-8")
            payload = json.loads(body)
            if not isinstance(payload, dict):
                self._send_json(400, {"error": "صيغة الطلب غير صالحة"})
                return
        except (ValueError, UnicodeDecodeError):
            self._send_json(400, {"error": "تعذر قراءة بيانات الطلب"})
            return

        status, result = handle_chat_payload(payload)
        self._send_json(status, result)

    def log_message(self, fmt: str, *args) -> None:
        print(f"[خادم نور] {self.address_string()} - {fmt % args}", flush=True)


# توفير كائن FastAPI اختيارياً لمن لديه FastAPI مثبتة مسبقاً
app = None
try:
    from fastapi import FastAPI
    from fastapi.responses import FileResponse, JSONResponse
    from pydantic import BaseModel, Field

    app = FastAPI(title="نور — نموذج ذكاء اصطناعي عربي خالص", version="1.0.0")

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
        _, result = handle_chat_payload(req.model_dump())
        return JSONResponse(content=result)
except ImportError:
    app = None


def run_stdlib_server(host: str = "0.0.0.0", port: int = 8000) -> None:
    eng = get_engine()
    info = eng.get_info()
    print("=" * 56)
    print(f"  تم تشغيل واجهة الويب لنموذج {info['name']}")
    print(f"  المحرك: {info['device']} | اللغة: {info['language']}")
    print(f"  افتح المتصفح على: http://localhost:{port}")
    print("  لإيقاف الخادم اضغط Ctrl + C")
    print("=" * 56, flush=True)
    server = ThreadingHTTPServer((host, port), NoorHTTPHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nتم إيقاف خادم نور.")
    finally:
        server.server_close()


if __name__ == "__main__":
    import os

    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "0.0.0.0")
    run_stdlib_server(host=host, port=port)
