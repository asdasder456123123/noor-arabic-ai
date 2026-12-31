"""معمارية نموذج نور العربي (Decoder-Only Transformer) مبنية من الصفر باستخدام PyTorch."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    """تطبيع الجذر التربيعي لمتوسط المربعات (RMSNorm)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(norm + self.eps) * self.weight


def precompute_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """حساب جداول التضمين الموضعي الدوراني (RoPE)."""
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    )
    positions = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(positions, inv_freq)
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)
    return cos, sin


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """تطبيق التضمين الموضعي الدوراني على الاستعلامات والمفاتيح."""
    seq_len = x.size(2)
    cos = cos[:seq_len].unsqueeze(0).unsqueeze(0).to(x.dtype)
    sin = sin[:seq_len].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    rotated_even = x1 * cos - x2 * sin
    rotated_odd = x1 * sin + x2 * cos
    return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    """انتباه ذاتي سببي متعدد الرؤوس مع RoPE."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError("يجب أن يقبل d_model القسمة على n_heads بدون باقٍ")
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.dropout = config.dropout

        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if hasattr(F, "scaled_dot_product_attention"):
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            mask = torch.triu(
                torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
                diagonal=1,
            )
            scores = scores.masked_fill(mask, float("-inf"))
            probs = F.softmax(scores, dim=-1)
            probs = self.attn_dropout(probs)
            out = torch.matmul(probs, v)

        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        return self.resid_dropout(self.out_proj(out))


class SwiGLUFFN(nn.Module):
    """شبكة أمامية ببوابة SwiGLU الحديثة."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.ffn_hidden_dim, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.ffn_hidden_dim, bias=False)
        self.down_proj = nn.Linear(config.ffn_hidden_dim, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class TransformerBlock(nn.Module):
    """طبقة محوّل كاملة: تطبيع + انتباه سببي + شبكة أمامية."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = SwiGLUFFN(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x


class NoorArabicLM(nn.Module):
    """النموذج اللغوي العربي التوليدي (نور) المبني من الصفر."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.d_model,
            padding_idx=config.pad_token_id,
        )
        self.emb_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # مشاركة الأوزان بين طبقة التضمين ورأس التنبؤ لتقليل الحجم وتحسين التعميم
        self.lm_head.weight = self.token_embedding.weight

        head_dim = config.d_model // config.n_heads
        cos, sin = precompute_rope_cache(
            config.context_length,
            head_dim,
            theta=config.rope_theta,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        _, seq_len = input_ids.shape
        if seq_len > self.config.context_length:
            raise ValueError(
                f"طول التسلسل ({seq_len}) يتجاوز السياق الأقصى ({self.config.context_length})"
            )

        x = self.emb_dropout(self.token_embedding(input_ids))
        cos = self.rope_cos[:seq_len]
        sin = self.rope_sin[:seq_len]

        for block in self.blocks:
            x = block(x, cos, sin)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=ignore_index,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 96,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        eos_token_id: Optional[int] = None,
        forbidden_token_ids: Optional[list[int]] = None,
    ) -> torch.Tensor:
        """توليد نص عربي جديد توكيناً بتوكين مع التحكم في الإبداع ومنع التكرار."""
        self.eval()
        generated = input_ids.clone()
        prompt_len = input_ids.size(1)

        for _ in range(max_new_tokens):
            idx_cond = generated[:, -self.config.context_length :]
            logits, _ = self.forward(idx_cond)
            next_logits = logits[:, -1, :].float()

            # حظر أي توكين غير مرغوب فيه (مثل رمز الحشو أو المجهول)
            if forbidden_token_ids:
                for tid in forbidden_token_ids:
                    if 0 <= tid < next_logits.size(-1):
                        next_logits[:, tid] = float("-inf")

            # عقوبة التكرار لتوليد جمل عربية أكثر تنوعاً وسلاسة
            if repetition_penalty != 1.0 and generated.size(1) > prompt_len:
                recent_tokens = generated[0, max(0, generated.size(1) - 64) :].unique()
                for tid in recent_tokens:
                    score = next_logits[0, tid]
                    if score > 0:
                        next_logits[0, tid] = score / repetition_penalty
                    else:
                        next_logits[0, tid] = score * repetition_penalty

            if temperature <= 0.0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / max(temperature, 1e-5)

                if top_k > 0 and top_k < next_logits.size(-1):
                    top_vals, _ = torch.topk(next_logits, top_k)
                    min_val = top_vals[:, -1].unsqueeze(-1)
                    next_logits = next_logits.masked_fill(next_logits < min_val, float("-inf"))

                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                    sorted_probs = F.softmax(sorted_logits, dim=-1)
                    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                    sorted_mask = cumulative_probs > top_p
                    sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
                    sorted_mask[..., 0] = False
                    indices_to_remove = sorted_mask.scatter(
                        dim=1, index=sorted_indices, src=sorted_mask
                    )
                    next_logits = next_logits.masked_fill(indices_to_remove, float("-inf"))

                probs = F.softmax(next_logits, dim=-1)
                if torch.isnan(probs).any() or probs.sum() == 0:
                    next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                else:
                    next_token = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, next_token], dim=1)

            if eos_token_id is not None and int(next_token[0, 0].item()) == eos_token_id:
                break

        return generated
