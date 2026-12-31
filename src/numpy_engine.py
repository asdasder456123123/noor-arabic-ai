"""محرك استدلال خفيف يعمل بـ NumPy فقط (مثالي لـ Termux على أندرويد بدون الحاجة لتثبيت PyTorch)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

import numpy as np

from .arabic_guard import (
    DEFAULT_ARABIC_ONLY_REPLY,
    enforce_arabic_only,
    has_arabic,
    normalize_arabic_text,
    sanitize_user_input,
)
from .config import ModelConfig
from .tokenizer import BOS_TOKEN, ArabicBPETokenizer

FOREIGN_MIXED_NOTICE = "ملاحظة: أنا أتحدث باللغة العربية فقط، لذا سأجيبك بالعربية. "


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x * (1.0 / np.sqrt(ms + eps)) * weight


def _silu(x: np.ndarray) -> np.ndarray:
    # تثبيت عددي لتجنب التحذير مع القيم السالبة الكبيرة
    x_clip = np.clip(x, -60.0, 60.0)
    return x * (1.0 / (1.0 + np.exp(-x_clip)))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def _precompute_rope(seq_len: int, head_dim: int, theta: float = 10000.0) -> tuple[np.ndarray, np.ndarray]:
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    pos = np.arange(seq_len, dtype=np.float32)
    freqs = np.outer(pos, inv_freq)
    return np.cos(freqs), np.sin(freqs)


def _apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    # x shape: (n_heads, seq_len, head_dim)
    seq_len = x.shape[1]
    c = cos[:seq_len][None, :, :]
    s = sin[:seq_len][None, :, :]
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    even = x1 * c - x2 * s
    odd = x1 * s + x2 * c
    out = np.empty_like(x)
    out[..., ::2] = even
    out[..., 1::2] = odd
    return out


class NoorNumpyEngine:
    """نفس معمارية وأوزان نموذج نور العربي ولكن تعمل بـ NumPy فقط وبسرعة عالية على الهاتف."""

    def __init__(self, model_dir: str | Path = "models") -> None:
        self.model_dir = Path(model_dir)
        tok_path = self.model_dir / "tokenizer.json"
        npz_path = self.model_dir / "noor_weights.npz"
        cfg_path = self.model_dir / "model_config.json"
        log_path = self.model_dir / "training_log.json"

        if not tok_path.exists() or not npz_path.exists() or not cfg_path.exists():
            raise FileNotFoundError(
                f"لم يتم العثور على ملفات NumPy للنموذج داخل: {self.model_dir}"
            )

        self.tokenizer = ArabicBPETokenizer.load(tok_path)
        self.tokenizer.assert_arabic_only_vocab()
        self.config = ModelConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
        self.weights = np.load(npz_path)

        self.emb = self.weights["token_embedding.weight"].astype(np.float32)
        self.final_norm_w = self.weights["final_norm.weight"].astype(np.float32)
        self.n_heads = self.config.n_heads
        self.head_dim = self.config.d_model // self.config.n_heads
        self.scale = 1.0 / np.sqrt(self.head_dim)
        self.rope_cos, self.rope_sin = _precompute_rope(
            self.config.context_length, self.head_dim, self.config.rope_theta
        )

        self.blocks = []
        for i in range(self.config.n_layers):
            p = f"blocks.{i}"
            self.blocks.append(
                {
                    "norm1": self.weights[f"{p}.norm1.weight"].astype(np.float32),
                    "qkv": self.weights[f"{p}.attn.qkv_proj.weight"].astype(np.float32).T,
                    "out": self.weights[f"{p}.attn.out_proj.weight"].astype(np.float32).T,
                    "norm2": self.weights[f"{p}.norm2.weight"].astype(np.float32),
                    "gate": self.weights[f"{p}.ffn.gate_proj.weight"].astype(np.float32).T,
                    "up": self.weights[f"{p}.ffn.up_proj.weight"].astype(np.float32).T,
                    "down": self.weights[f"{p}.ffn.down_proj.weight"].astype(np.float32).T,
                }
            )

        self.training_meta: dict = {}
        if log_path.exists():
            try:
                self.training_meta = json.loads(log_path.read_text(encoding="utf-8"))
            except Exception:
                self.training_meta = {}

        self.forbidden_ids = [
            self.tokenizer.pad_id,
            self.tokenizer.unk_id,
            self.tokenizer.bos_id,
            self.tokenizer.user_id,
            self.tokenizer.assistant_id,
            self.tokenizer.system_id,
        ]

        # عدد المعاملات الفعلية (مع مشاركة أوزان التضمين ورأس التنبؤ)
        self._param_count = int(sum(self.weights[k].size for k in self.weights.files if k != "lm_head.weight"))

    def get_info(self) -> dict:
        return {
            "name": self.config.model_name,
            "language": "العربية فقط",
            "parameters": self._param_count,
            "vocab_size": self.tokenizer.vocab_size,
            "context_length": self.config.context_length,
            "d_model": self.config.d_model,
            "n_heads": self.config.n_heads,
            "n_layers": self.config.n_layers,
            "device": "معالج خفيف (NumPy)",
            "training_summary": self.training_meta,
        }

    def _forward_last_logits(self, token_ids: list[int]) -> np.ndarray:
        idx = np.asarray(token_ids[-self.config.context_length :], dtype=np.int64)
        x = self.emb[idx]  # (T, D)
        seq_len, d_model = x.shape
        causal_mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)

        for blk in self.blocks:
            h = _rms_norm(x, blk["norm1"], self.config.norm_eps)
            qkv = h @ blk["qkv"]  # (T, 3D)
            q, k, v = np.split(qkv, 3, axis=-1)
            q = q.reshape(seq_len, self.n_heads, self.head_dim).transpose(1, 0, 2)
            k = k.reshape(seq_len, self.n_heads, self.head_dim).transpose(1, 0, 2)
            v = v.reshape(seq_len, self.n_heads, self.head_dim).transpose(1, 0, 2)

            q = _apply_rope(q, self.rope_cos, self.rope_sin)
            k = _apply_rope(k, self.rope_cos, self.rope_sin)

            scores = (q @ np.transpose(k, (0, 2, 1))) * self.scale
            scores = np.where(causal_mask[None, :, :], -1e9, scores)
            attn = _softmax(scores, axis=-1)
            out = (attn @ v).transpose(1, 0, 2).reshape(seq_len, d_model)
            x = x + (out @ blk["out"])

            h2 = _rms_norm(x, blk["norm2"], self.config.norm_eps)
            ffn = _silu(h2 @ blk["gate"]) * (h2 @ blk["up"])
            x = x + (ffn @ blk["down"])

        last = _rms_norm(x[-1], self.final_norm_w, self.config.norm_eps)
        return last @ self.emb.T  # (vocab_size,)

    def _generate_tokens(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
    ) -> list[int]:
        ids = list(prompt_ids)
        prompt_len = len(prompt_ids)
        eos_id = self.tokenizer.eos_id

        for _ in range(max_new_tokens):
            logits = self._forward_last_logits(ids).astype(np.float64)

            for tid in self.forbidden_ids:
                if 0 <= tid < logits.shape[0]:
                    logits[tid] = -np.inf

            if repetition_penalty != 1.0 and len(ids) > prompt_len:
                recent = set(ids[max(0, len(ids) - 64) :])
                for tid in recent:
                    if logits[tid] > 0:
                        logits[tid] /= repetition_penalty
                    else:
                        logits[tid] *= repetition_penalty

            if temperature <= 0.0:
                next_tok = int(np.argmax(logits))
            else:
                logits = logits / max(temperature, 1e-5)
                if 0 < top_k < logits.shape[0]:
                    kth = np.partition(logits, -top_k)[-top_k]
                    logits = np.where(logits < kth, -np.inf, logits)
                if 0.0 < top_p < 1.0:
                    order = np.argsort(logits)[::-1]
                    sorted_logits = logits[order]
                    probs_sorted = _softmax(np.where(np.isfinite(sorted_logits), sorted_logits, -1e9))
                    cum = np.cumsum(probs_sorted)
                    remove = cum > top_p
                    remove[1:] = remove[:-1].copy()
                    remove[0] = False
                    logits[order[remove]] = -np.inf
                finite = np.isfinite(logits)
                if not np.any(finite):
                    next_tok = int(np.argmax(self._forward_last_logits(ids)))
                else:
                    probs = _softmax(np.where(finite, logits, -1e9))
                    next_tok = int(np.random.choice(len(probs), p=probs))

            ids.append(next_tok)
            if next_tok == eos_id:
                break

        return ids[prompt_len:]

    def chat(
        self,
        user_message: str,
        max_new_tokens: int = 120,
        temperature: float = 0.25,
        top_k: int = 25,
        top_p: float = 0.88,
        repetition_penalty: float = 1.15,
        seed: Optional[int] = None,
    ) -> dict:
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

        cleaned_input, has_foreign, no_arabic = sanitize_user_input(user_message)
        cleaned_input_norm = normalize_arabic_text(cleaned_input, strip_diacritics=True)

        if no_arabic:
            return {
                "reply": DEFAULT_ARABIC_ONLY_REPLY,
                "mode": "chat",
                "arabic_only_triggered": True,
                "cleaned_input": "",
            }

        prompt_text = self.tokenizer.format_chat(
            user_message=cleaned_input_norm,
            assistant_message=None,
            include_eos=False,
        )
        prompt_ids = self.tokenizer.encode(prompt_text)
        max_prompt_len = max(8, self.config.context_length - min(max_new_tokens, 64))
        if len(prompt_ids) > max_prompt_len:
            prompt_ids = prompt_ids[:2] + prompt_ids[-(max_prompt_len - 2) :]

        actual_max_new = min(max_new_tokens, max(16, self.config.context_length - len(prompt_ids)))
        new_tokens = self._generate_tokens(
            prompt_ids,
            max_new_tokens=actual_max_new,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        if self.tokenizer.eos_id in new_tokens:
            new_tokens = new_tokens[: new_tokens.index(self.tokenizer.eos_id)]

        final_reply = enforce_arabic_only(self.tokenizer.decode(new_tokens, skip_special=True).strip())
        if has_foreign and has_arabic(cleaned_input):
            final_reply = FOREIGN_MIXED_NOTICE + final_reply

        return {
            "reply": final_reply,
            "mode": "chat",
            "arabic_only_triggered": has_foreign,
            "cleaned_input": cleaned_input,
            "tokens_generated": len(new_tokens),
        }

    def complete(
        self,
        prompt: str,
        max_new_tokens: int = 80,
        temperature: float = 0.6,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        seed: Optional[int] = None,
    ) -> dict:
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

        cleaned_input, has_foreign, no_arabic = sanitize_user_input(prompt)
        if no_arabic:
            return {
                "reply": DEFAULT_ARABIC_ONLY_REPLY,
                "mode": "complete",
                "arabic_only_triggered": True,
                "cleaned_input": "",
            }

        cleaned_input_norm = normalize_arabic_text(cleaned_input, strip_diacritics=True)
        prompt_ids = self.tokenizer.encode(BOS_TOKEN + cleaned_input_norm)
        max_prompt_len = max(8, self.config.context_length - min(max_new_tokens, 64))
        if len(prompt_ids) > max_prompt_len:
            prompt_ids = prompt_ids[-max_prompt_len:]

        actual_max_new = min(max_new_tokens, max(16, self.config.context_length - len(prompt_ids)))
        new_tokens = self._generate_tokens(
            prompt_ids,
            max_new_tokens=actual_max_new,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        if self.tokenizer.eos_id in new_tokens:
            new_tokens = new_tokens[: new_tokens.index(self.tokenizer.eos_id)]

        completion = enforce_arabic_only(self.tokenizer.decode(new_tokens, skip_special=True))
        return {
            "reply": completion,
            "full_text": enforce_arabic_only(cleaned_input + " " + completion),
            "mode": "complete",
            "arabic_only_triggered": has_foreign,
            "cleaned_input": cleaned_input,
            "tokens_generated": len(new_tokens),
        }
