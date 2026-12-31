"""إعدادات معمارية نموذج نور العربي."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class ModelConfig:
    """معاملات معمارية المحوّل اللغوي (Transformer) العربي."""

    vocab_size: int = 1600
    context_length: int = 192
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 5
    ffn_hidden_dim: int = 640
    dropout: float = 0.1
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    pad_token_id: int = 0
    model_name: str = "نور-عربي-صغير"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        valid_keys = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


# قوالب جاهزة للتدريب المحلي أو التوسع على بطاقات الرسوميات (GPU)
MODEL_PRESETS: dict[str, dict] = {
    "cpu_fast": {
        "d_model": 192,
        "n_heads": 6,
        "n_layers": 4,
        "ffn_hidden_dim": 512,
        "context_length": 192,
        "dropout": 0.1,
        "model_name": "نور-عربي-نواة",
    },
    "cpu_balanced": {
        "d_model": 256,
        "n_heads": 8,
        "n_layers": 5,
        "ffn_hidden_dim": 640,
        "context_length": 192,
        "dropout": 0.1,
        "model_name": "نور-عربي-متوازن",
    },
    "gpu_small": {
        "d_model": 512,
        "n_heads": 8,
        "n_layers": 8,
        "ffn_hidden_dim": 1408,
        "context_length": 512,
        "dropout": 0.1,
        "model_name": "نور-عربي-موسع",
    },
    "gpu_medium": {
        "d_model": 768,
        "n_heads": 12,
        "n_layers": 12,
        "ffn_hidden_dim": 2048,
        "context_length": 1024,
        "dropout": 0.05,
        "model_name": "نور-عربي-متقدم",
    },
}
