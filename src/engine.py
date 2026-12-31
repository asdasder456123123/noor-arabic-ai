"""محرك تشغيل واستدلال نموذج نور العربي مع فرض اللغة العربية فقط."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

import torch

from .arabic_guard import (
    DEFAULT_ARABIC_ONLY_REPLY,
    enforce_arabic_only,
    has_arabic,
    normalize_arabic_text,
    sanitize_user_input,
)
from .config import ModelConfig
from .model import NoorArabicLM
from .tokenizer import (
    ASSISTANT_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    ArabicBPETokenizer,
)

FOREIGN_MIXED_NOTICE = "ملاحظة: أنا أتحدث باللغة العربية فقط، لذا سأجيبك بالعربية. "


class NoorArabicEngine:
    """واجهة تشغيل سهلة وآمنة للنموذج اللغوي العربي."""

    def __init__(
        self,
        model_dir: str | Path = "models",
        device: str | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        tok_path = self.model_dir / "tokenizer.json"
        ckpt_path = self.model_dir / "noor_arabic_lm.pt"
        log_path = self.model_dir / "training_log.json"

        if not tok_path.exists() or not ckpt_path.exists():
            raise FileNotFoundError(
                "لم يتم العثور على ملفات النموذج المدرب داخل المجلد: "
                f"{self.model_dir}"
            )

        self.tokenizer = ArabicBPETokenizer.load(tok_path)
        self.tokenizer.assert_arabic_only_vocab()

        checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.config = ModelConfig.from_dict(checkpoint["config"])
        self.model = NoorArabicLM(self.config).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.training_meta: dict = {}
        if log_path.exists():
            try:
                self.training_meta = json.loads(log_path.read_text(encoding="utf-8"))
            except Exception:
                self.training_meta = {}

        # حظر توليد رموز الحشو أو المجهول أثناء الاستدلال
        self.forbidden_ids = [
            self.tokenizer.pad_id,
            self.tokenizer.unk_id,
            self.tokenizer.bos_id,
            self.tokenizer.user_id,
            self.tokenizer.assistant_id,
            self.tokenizer.system_id,
        ]

    def get_info(self) -> dict:
        """معلومات تفصيلية عن النموذج بالعربية."""
        return {
            "name": self.config.model_name,
            "language": "العربية فقط",
            "parameters": self.model.count_parameters(),
            "vocab_size": self.tokenizer.vocab_size,
            "context_length": self.config.context_length,
            "d_model": self.config.d_model,
            "n_heads": self.config.n_heads,
            "n_layers": self.config.n_layers,
            "device": str(self.device),
            "training_summary": self.training_meta,
        }

    def chat(
        self,
        user_message: str,
        max_new_tokens: int = 96,
        temperature: float = 0.35,
        top_k: int = 30,
        top_p: float = 0.88,
        repetition_penalty: float = 1.15,
        seed: Optional[int] = None,
    ) -> dict:
        """توليد رد عربي خالص على سؤال المستخدم."""
        if seed is not None:
            torch.manual_seed(seed)
            random.seed(seed)

        cleaned_input, has_foreign, no_arabic = sanitize_user_input(user_message)
        cleaned_input_norm = normalize_arabic_text(cleaned_input, strip_diacritics=True)

        # إذا كتب المستخدم بلغة أجنبية فقط بدون عربية، نرد فوراً بالعربية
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
        # ترك مساحة كافية لتوليد الرد داخل طول السياق
        max_prompt_len = max(8, self.config.context_length - min(max_new_tokens, 64))
        if len(prompt_ids) > max_prompt_len:
            # نحتفظ برمز البداية والمستخدم ونهاية السؤال
            prompt_ids = prompt_ids[:2] + prompt_ids[-(max_prompt_len - 2) :]

        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        actual_max_new = min(
            max_new_tokens,
            max(16, self.config.context_length - input_tensor.size(1)),
        )

        output_ids = self.model.generate(
            input_tensor,
            max_new_tokens=actual_max_new,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=self.tokenizer.eos_id,
            forbidden_token_ids=self.forbidden_ids,
        )

        new_tokens = output_ids[0, input_tensor.size(1) :].tolist()
        # قصّ عند رمز النهاية إن وُجد
        if self.tokenizer.eos_id in new_tokens:
            new_tokens = new_tokens[: new_tokens.index(self.tokenizer.eos_id)]

        raw_reply = self.tokenizer.decode(new_tokens, skip_special=True).strip()
        final_reply = enforce_arabic_only(raw_reply)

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
        """إكمال نص عربي من بداية يعطيها المستخدم."""
        if seed is not None:
            torch.manual_seed(seed)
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

        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        actual_max_new = min(
            max_new_tokens,
            max(16, self.config.context_length - input_tensor.size(1)),
        )

        output_ids = self.model.generate(
            input_tensor,
            max_new_tokens=actual_max_new,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=self.tokenizer.eos_id,
            forbidden_token_ids=self.forbidden_ids,
        )

        new_tokens = output_ids[0, input_tensor.size(1) :].tolist()
        if self.tokenizer.eos_id in new_tokens:
            new_tokens = new_tokens[: new_tokens.index(self.tokenizer.eos_id)]

        completion = enforce_arabic_only(
            self.tokenizer.decode(new_tokens, skip_special=True)
        )
        return {
            "reply": completion,
            "full_text": enforce_arabic_only(cleaned_input + " " + completion),
            "mode": "complete",
            "arabic_only_triggered": has_foreign,
            "cleaned_input": cleaned_input,
            "tokens_generated": len(new_tokens),
        }
