"""حزمة نموذج نور العربي للذكاء الاصطناعي."""

from .arabic_guard import (
    DEFAULT_ARABIC_ONLY_REPLY,
    enforce_arabic_only,
    has_arabic,
    has_foreign_script,
    is_pure_arabic_text,
    normalize_arabic_text,
    sanitize_user_input,
)
from .config import MODEL_PRESETS, ModelConfig
from .tokenizer import ArabicBPETokenizer

__all__ = [
    "ArabicBPETokenizer",
    "DEFAULT_ARABIC_ONLY_REPLY",
    "MODEL_PRESETS",
    "ModelConfig",
    "enforce_arabic_only",
    "has_arabic",
    "has_foreign_script",
    "is_pure_arabic_text",
    "normalize_arabic_text",
    "sanitize_user_input",
]
