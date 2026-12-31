"""مجزّئ نصوص (Tokenizer) عربي خالص بتقنية الدمج الثنائي (BPE) مبني من الصفر."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

from .arabic_guard import ALLOWED_CHARS_RE, has_foreign_script, normalize_arabic_text

# رموز التحكم الخاصة — كلها مكتوبة بالعربية لضمان خلو المفردات من أي حرف أجنبي
PAD_TOKEN = "<|حشو|>"
UNK_TOKEN = "<|مجهول|>"
BOS_TOKEN = "<|بداية|>"
EOS_TOKEN = "<|نهاية|>"
USER_TOKEN = "<|مستخدم|>"
ASSISTANT_TOKEN = "<|مساعد|>"
SYSTEM_TOKEN = "<|نظام|>"

SPECIAL_TOKENS = [
    PAD_TOKEN,
    UNK_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    USER_TOKEN,
    ASSISTANT_TOKEN,
    SYSTEM_TOKEN,
]

# تقسيم مبدئي يحافظ على الكلمات العربية وعلامات الترقيم والمسافات
PRE_TOKEN_RE = re.compile(
    r"[\u0621-\u064A\u064B-\u065F\u066E-\u06D3\u06FA-\u06FC]+|[٠-٩0-9]+|\n+|[^\S\n]+|."
)
SPECIAL_SPLIT_RE = re.compile(
    "(" + "|".join(re.escape(tok) for tok in SPECIAL_TOKENS) + ")"
)


class ArabicBPETokenizer:
    """مجزئ BPE عربي خالص بدون أي مكتبات خارجية وبدون أي حروف لاتينية."""

    def __init__(
        self,
        vocab: dict[str, int] | None = None,
        merges: list[tuple[str, str]] | None = None,
    ) -> None:
        self.vocab: dict[str, int] = vocab or {}
        self.id_to_token: dict[int, str] = {i: t for t, i in self.vocab.items()}
        self.merges: list[tuple[str, str]] = merges or []
        self.merge_ranks: dict[tuple[str, str], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self._bpe_cache: dict[str, list[str]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def pad_id(self) -> int:
        return self.vocab[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.vocab[UNK_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.vocab[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.vocab[EOS_TOKEN]

    @property
    def user_id(self) -> int:
        return self.vocab[USER_TOKEN]

    @property
    def assistant_id(self) -> int:
        return self.vocab[ASSISTANT_TOKEN]

    @property
    def system_id(self) -> int:
        return self.vocab[SYSTEM_TOKEN]

    def train(
        self,
        texts: Iterable[str],
        target_vocab_size: int = 1600,
        min_pair_freq: int = 2,
    ) -> None:
        """تدريب مجزئ BPE على نصوص عربية نظيفة فقط."""
        word_freqs: Counter[tuple[str, ...]] = Counter()
        base_chars: set[str] = set()

        for raw_text in texts:
            clean = ALLOWED_CHARS_RE.sub("", normalize_arabic_text(raw_text))
            if not clean:
                continue
            for piece in PRE_TOKEN_RE.findall(clean):
                if not piece or has_foreign_script(piece):
                    continue
                if piece in SPECIAL_TOKENS:
                    continue
                # نحتفظ بالمسافة كبداية متوقعة عبر الرمز نفسه دون تشويه
                chars = tuple(piece)
                base_chars.update(chars)
                # لا ندمج المسافات الخالصة أو أسطر النهاية داخل كلمات
                if piece.strip() == "":
                    continue
                word_freqs[chars] += 1

        # بناء المفردات الأساسية: الرموز الخاصة + كل الأحرف العربية والترقيم
        tokens: list[str] = list(SPECIAL_TOKENS)
        sorted_chars = sorted(base_chars)
        for ch in sorted_chars:
            if ch not in tokens and not has_foreign_script(ch):
                tokens.append(ch)
        # نضمن وجود المسافة والسطر الجديد دائماً
        for essential in (" ", "\n"):
            if essential not in tokens:
                tokens.append(essential)

        merges: list[tuple[str, str]] = []
        current_freqs = dict(word_freqs)

        while len(tokens) < target_vocab_size:
            pair_freqs: Counter[tuple[str, str]] = Counter()
            for word, freq in current_freqs.items():
                if len(word) < 2:
                    continue
                for i in range(len(word) - 1):
                    pair_freqs[(word[i], word[i + 1])] += freq

            if not pair_freqs:
                break

            best_pair, best_freq = pair_freqs.most_common(1)[0]
            if best_freq < min_pair_freq:
                break

            merged = best_pair[0] + best_pair[1]
            if has_foreign_script(merged):
                break

            merges.append(best_pair)
            if merged not in tokens:
                tokens.append(merged)

            # تحديث الكلمات بعد دمج أفضل زوج
            new_freqs: dict[tuple[str, ...], int] = {}
            a, b = best_pair
            for word, freq in current_freqs.items():
                if len(word) < 2:
                    new_freqs[word] = new_freqs.get(word, 0) + freq
                    continue
                new_word: list[str] = []
                i = 0
                while i < len(word):
                    if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                        new_word.append(merged)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                tw = tuple(new_word)
                new_freqs[tw] = new_freqs.get(tw, 0) + freq
            current_freqs = new_freqs

        self.vocab = {tok: idx for idx, tok in enumerate(tokens)}
        self.id_to_token = {idx: tok for idx, tok in enumerate(tokens)}
        self.merges = merges
        self.merge_ranks = {pair: rank for rank, pair in enumerate(merges)}
        self._bpe_cache.clear()

    def _bpe(self, piece: str) -> list[str]:
        if piece in self._bpe_cache:
            return self._bpe_cache[piece]
        if len(piece) <= 1 or piece.strip() == "":
            res = list(piece)
            self._bpe_cache[piece] = res
            return res

        symbols = list(piece)
        while len(symbols) >= 2:
            best_rank = None
            best_idx = -1
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_idx = i
            if best_idx == -1:
                break
            merged = symbols[best_idx] + symbols[best_idx + 1]
            symbols[best_idx : best_idx + 2] = [merged]

        self._bpe_cache[piece] = symbols
        return symbols

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """تحويل نص عربي إلى قائمة أرقام توكينات."""
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)

        parts = SPECIAL_SPLIT_RE.split(text)
        for part in parts:
            if not part:
                continue
            if part in SPECIAL_TOKENS:
                ids.append(self.vocab[part])
                continue
            clean = ALLOWED_CHARS_RE.sub("", part)
            clean = clean.replace("?", "؟").replace(",", "،").replace(";", "؛")
            for piece in PRE_TOKEN_RE.findall(clean):
                if not piece or has_foreign_script(piece):
                    continue
                for tok in self._bpe(piece):
                    ids.append(self.vocab.get(tok, self.unk_id))

        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        """تحويل قائمة أرقام توكينات إلى نص عربي."""
        pieces: list[str] = []
        special_set = set(SPECIAL_TOKENS)
        for idx in ids:
            tok = self.id_to_token.get(int(idx), "")
            if not tok:
                continue
            if skip_special and tok in special_set:
                continue
            pieces.append(tok)
        return "".join(pieces)

    def format_chat(
        self,
        user_message: str,
        assistant_message: str | None = None,
        system_prompt: str | None = None,
        include_eos: bool = True,
    ) -> str:
        """تنسيق محادثة عربية برموز التحكم الخاصة."""
        parts = [BOS_TOKEN]
        if system_prompt:
            parts.append(f"{SYSTEM_TOKEN}{normalize_arabic_text(system_prompt)}")
        parts.append(f"{USER_TOKEN}{normalize_arabic_text(user_message)}")
        parts.append(ASSISTANT_TOKEN)
        if assistant_message is not None:
            parts.append(normalize_arabic_text(assistant_message))
            if include_eos:
                parts.append(EOS_TOKEN)
        return "".join(parts)

    def save(self, path: str | Path) -> None:
        """حفظ المفردات وقواعد الدمج في ملف."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "arabic_bpe",
            "version": 1,
            "special_tokens": SPECIAL_TOKENS,
            "vocab": self.vocab,
            "merges": [list(pair) for pair in self.merges],
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "ArabicBPETokenizer":
        """تحميل المجزئ من ملف."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        vocab = {str(k): int(v) for k, v in payload["vocab"].items()}
        merges = [(str(a), str(b)) for a, b in payload["merges"]]
        return cls(vocab=vocab, merges=merges)

    def assert_arabic_only_vocab(self) -> None:
        """التحقق من عدم وجود أي حرف لاتيني أو أجنبي في المفردات."""
        bad = [tok for tok in self.vocab if has_foreign_script(tok)]
        if bad:
            raise ValueError(f"تم العثور على رموز غير عربية في المفردات: {bad[:10]}")
