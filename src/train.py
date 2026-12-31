"""خط أنابيب تدريب نموذج نور العربي على مرحلتين: تدريب لغوي أساسي ثم ضبط دقيق للمحادثة."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from .arabic_guard import has_arabic, has_foreign_script, normalize_arabic_text
from .config import MODEL_PRESETS, ModelConfig
from .model import NoorArabicLM
from .tokenizer import (
    ASSISTANT_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    ArabicBPETokenizer,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_corpus_paragraphs(path: Path) -> list[str]:
    """قراءة فقرات النص العربي النظيف للتدريب الأساسي."""
    text = path.read_text(encoding="utf-8")
    paragraphs: list[str] = []
    for block in text.split("\n\n"):
        clean = normalize_arabic_text(block, strip_diacritics=True)
        if len(clean) >= 15 and has_arabic(clean) and not has_foreign_script(clean):
            paragraphs.append(clean)
    return paragraphs


def load_chat_pairs(path: Path) -> list[dict[str, str]]:
    """قراءة أزواج الأسئلة والأجوبة العربية للتدريب على المحادثة."""
    pairs: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        q = normalize_arabic_text(item.get("سؤال") or item.get("question", ""), strip_diacritics=True)
        a = normalize_arabic_text(item.get("جواب") or item.get("answer", ""), strip_diacritics=True)
        if not q or not a:
            continue
        if not has_arabic(q) or not has_arabic(a):
            continue
        if has_foreign_script(q) or has_foreign_script(a):
            continue
        pairs.append({"question": q, "answer": a})
    return pairs


class PackedLMDataset(Dataset):
    """مجموعة بيانات لتدريب التنبؤ بالتوكين التالي (Pretraining)."""

    def __init__(self, token_ids: list[int], context_length: int, stride: int) -> None:
        self.samples: list[tuple[torch.Tensor, torch.Tensor]] = []
        if len(token_ids) <= context_length:
            padded = token_ids + [0] * (context_length + 1 - len(token_ids))
            x = torch.tensor(padded[:context_length], dtype=torch.long)
            y = torch.tensor(padded[1 : context_length + 1], dtype=torch.long)
            self.samples.append((x, y))
        else:
            for start in range(0, len(token_ids) - context_length, stride):
                chunk = token_ids[start : start + context_length + 1]
                x = torch.tensor(chunk[:context_length], dtype=torch.long)
                y = torch.tensor(chunk[1 : context_length + 1], dtype=torch.long)
                self.samples.append((x, y))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx]


class ChatSFTDataset(Dataset):
    """مجموعة بيانات الضبط الدقيق للمحادثة مع حساب الخسارة على رد المساعد فقط (حشو ديناميكي)."""

    def __init__(
        self,
        pairs: list[dict[str, str]],
        tokenizer: ArabicBPETokenizer,
        context_length: int,
    ) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []

        for item in pairs:
            prompt_str = tokenizer.format_chat(
                user_message=item["question"],
                assistant_message=None,
                include_eos=False,
            )
            answer_str = item["answer"] + EOS_TOKEN

            prompt_ids = tokenizer.encode(prompt_str)
            answer_ids = tokenizer.encode(answer_str)

            full_ids = prompt_ids + answer_ids
            if len(full_ids) > context_length + 1:
                max_ans = max(8, context_length + 1 - len(prompt_ids))
                if max_ans < 8:
                    continue
                answer_ids = answer_ids[:max_ans]
                full_ids = prompt_ids + answer_ids

            x = full_ids[:-1]
            # نحجب الخسارة عن رسالة المستخدم حتى يركز النموذج بالكامل على صياغة الجواب العربي
            labels = [-100] * (len(prompt_ids) - 1) + answer_ids
            self.samples.append((x, labels))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.samples[idx]


def make_sft_collate_fn(pad_id: int):
    """تجميع كل دفعة مع حشوها فقط إلى طول أطول مثال داخل الدفعة لتسريع التدريب بشكل كبير."""

    def collate_fn(batch: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(len(x) for x, _ in batch)
        xs = []
        ys = []
        for x, y in batch:
            pad_len = max_len - len(x)
            xs.append(x + [pad_id] * pad_len)
            ys.append(y + [-100] * pad_len)
        return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)

    return collate_fn


def get_cosine_lr(
    step: int,
    total_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_loss(
    model: NoorArabicLM,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        _, loss = model(x, targets=y, ignore_index=-100)
        if loss is not None and not torch.isnan(loss):
            total_loss += float(loss.item())
            total_batches += 1
    model.train()
    return total_loss / max(1, total_batches)


def train_model(
    data_dir: Path,
    output_dir: Path,
    preset: str = "cpu_fast",
    vocab_size: int = 1200,
    pretrain_epochs: int = 16,
    sft_epochs: int = 40,
    batch_size: int = 16,
    pretrain_lr: float = 1.5e-3,
    sft_lr: float = 6e-4,
    seed: int = 42,
) -> dict:
    """تنفيذ التدريب الكامل وحفظ النموذج والمجزئ وتقرير التدريب."""
    set_seed(seed)
    start_time = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== بدء تدريب نموذج نور العربي على الجهاز: {device} ===")

    corpus_path = data_dir / "arabic_corpus.txt"
    chat_path = data_dir / "arabic_chat.jsonl"

    paragraphs = load_corpus_paragraphs(corpus_path)
    chat_pairs = load_chat_pairs(chat_path)

    print(f"عدد فقرات الموسوعة العربية: {len(paragraphs)}")
    print(f"عدد أزواج المحادثة العربية: {len(chat_pairs)}")

    # 1) تدريب مجزئ BPE العربي من الصفر
    tokenizer_texts = list(paragraphs)
    for pair in chat_pairs:
        tokenizer_texts.append(pair["question"])
        tokenizer_texts.append(pair["answer"])

    tokenizer = ArabicBPETokenizer()
    tokenizer.train(tokenizer_texts, target_vocab_size=vocab_size, min_pair_freq=2)
    tokenizer.assert_arabic_only_vocab()
    tok_path = output_dir / "tokenizer.json"
    tokenizer.save(tok_path)
    print(f"تم بناء وحفظ المجزئ العربي الخالص — حجم المفردات: {tokenizer.vocab_size}")

    # 2) بناء معمارية المحوّل اللغوي (Transformer)
    preset_cfg = MODEL_PRESETS[preset].copy()
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        pad_token_id=tokenizer.pad_id,
        **preset_cfg,
    )
    model = NoorArabicLM(config).to(device)
    param_count = model.count_parameters()
    print(f"اسم النموذج: {config.model_name} | عدد المعاملات: {param_count:,}")

    # 3) المرحلة الأولى: التدريب الأساسي (Pretraining)
    pretrain_texts = list(paragraphs)
    random.shuffle(pretrain_texts)
    split_idx = max(1, int(len(pretrain_texts) * 0.9))
    train_paras = pretrain_texts[:split_idx]
    val_paras = pretrain_texts[split_idx:] if split_idx < len(pretrain_texts) else pretrain_texts[:4]

    def encode_docs(docs: list[str]) -> list[int]:
        ids: list[int] = []
        for doc in docs:
            ids.extend(tokenizer.encode(BOS_TOKEN + doc + EOS_TOKEN))
        return ids

    train_tokens = encode_docs(train_paras)
    val_tokens = encode_docs(val_paras)
    print(f"عدد التوكينات للتدريب الأساسي: {len(train_tokens):,} (التحقق: {len(val_tokens):,})")

    pt_stride = max(24, config.context_length // 3)
    pt_train_ds = PackedLMDataset(train_tokens, config.context_length, stride=pt_stride)
    pt_val_ds = PackedLMDataset(val_tokens, config.context_length, stride=pt_stride)
    pt_train_loader = DataLoader(pt_train_ds, batch_size=batch_size, shuffle=True)
    pt_val_loader = DataLoader(pt_val_ds, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=pretrain_lr,
        betas=(0.9, 0.95),
        weight_decay=0.05,
    )

    total_pt_steps = pretrain_epochs * max(1, len(pt_train_loader))
    pt_warmup = max(5, int(total_pt_steps * 0.08))
    pt_history: list[dict] = []
    step = 0

    print("\n--- المرحلة 1: التدريب اللغوي الأساسي (Pretraining) ---")
    for epoch in range(1, pretrain_epochs + 1):
        model.train()
        running_loss = 0.0
        batches = 0
        for x, y in pt_train_loader:
            lr = get_cosine_lr(step, total_pt_steps, pretrain_lr, pretrain_lr * 0.1, pt_warmup)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(x, targets=y, ignore_index=tokenizer.pad_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss += float(loss.item())
            batches += 1
            step += 1

        train_loss = running_loss / max(1, batches)
        val_loss = evaluate_loss(model, pt_val_loader, device)
        pt_history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
            }
        )
        if epoch == 1 or epoch % max(1, pretrain_epochs // 5) == 0 or epoch == pretrain_epochs:
            print(
                f"[أساسي {epoch:02d}/{pretrain_epochs}] "
                f"خسارة التدريب: {train_loss:.4f} | خسارة التحقق: {val_loss:.4f}"
            )

    # 4) المرحلة الثانية: الضبط الدقيق للمحادثة (SFT)
    shuffled_pairs = list(chat_pairs)
    random.shuffle(shuffled_pairs)
    sft_split = max(1, int(len(shuffled_pairs) * 0.92))
    sft_train_pairs = shuffled_pairs[:sft_split]
    sft_val_pairs = (
        shuffled_pairs[sft_split:]
        if sft_split < len(shuffled_pairs)
        else shuffled_pairs[:16]
    )

    sft_val_ds = ChatSFTDataset(sft_val_pairs, tokenizer, config.context_length)
    # تنويع ذكي لصياغة أسئلة المستخدم (حذف علامة الاستفهام أو توحيد الهمزات) ليفهم النموذج أساليب الكتابة المختلفة
    def expand_arabic_variants(pairs: list[dict[str, str]]) -> list[dict[str, str]]:
        expanded = list(pairs)
        seen_q = {p["question"] for p in pairs}
        for p in pairs:
            q = p["question"]
            no_qmark = q.rstrip("؟?!. ").strip()
            if no_qmark and no_qmark not in seen_q:
                seen_q.add(no_qmark)
                expanded.append({"question": no_qmark, "answer": p["answer"]})
            plain_hamza = no_qmark.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
            if plain_hamza and plain_hamza not in seen_q:
                seen_q.add(plain_hamza)
                expanded.append({"question": plain_hamza, "answer": p["answer"]})
        return expanded

    augmented_pairs = expand_arabic_variants(shuffled_pairs)
    print(f"عدد أمثلة المحادثة بعد تنويع صياغة الأسئلة: {len(augmented_pairs)}")

    collate_fn = make_sft_collate_fn(tokenizer.pad_id)
    all_sft_ds = ChatSFTDataset(augmented_pairs, tokenizer, config.context_length)
    sft_val_ds = ChatSFTDataset(sft_val_pairs, tokenizer, config.context_length)
    sft_train_loader = DataLoader(
        all_sft_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn
    )
    sft_val_loader = DataLoader(
        sft_val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )

    sft_optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=sft_lr,
        betas=(0.9, 0.95),
        weight_decay=0.02,
    )
    total_sft_steps = sft_epochs * max(1, len(sft_train_loader))
    sft_warmup = max(5, int(total_sft_steps * 0.08))
    sft_history: list[dict] = []
    step = 0

    print("\n--- المرحلة 2: الضبط الدقيق للمحادثة العربية (SFT) ---")
    for epoch in range(1, sft_epochs + 1):
        model.train()
        running_loss = 0.0
        batches = 0
        for x, y in sft_train_loader:
            lr = get_cosine_lr(step, total_sft_steps, sft_lr, sft_lr * 0.05, sft_warmup)
            for pg in sft_optimizer.param_groups:
                pg["lr"] = lr

            x = x.to(device)
            y = y.to(device)
            sft_optimizer.zero_grad(set_to_none=True)
            _, loss = model(x, targets=y, ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            sft_optimizer.step()

            running_loss += float(loss.item())
            batches += 1
            step += 1

        train_loss = running_loss / max(1, batches)
        val_loss = evaluate_loss(model, sft_val_loader, device)
        sft_history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
            }
        )
        if epoch == 1 or epoch % max(1, sft_epochs // 8) == 0 or epoch == sft_epochs:
            print(
                f"[محادثة {epoch:02d}/{sft_epochs}] "
                f"خسارة التدريب: {train_loss:.4f} | خسارة العينة: {val_loss:.4f}"
            )

    # حفظ أوزان النموذج النهائي
    ckpt_path = output_dir / "noor_arabic_lm.pt"
    torch.save(
        {
            "config": config.to_dict(),
            "model_state_dict": model.state_dict(),
            "vocab_size": tokenizer.vocab_size,
            "parameters": param_count,
        },
        ckpt_path,
    )

    elapsed = round(time.time() - start_time, 1)
    report = {
        "model_name": config.model_name,
        "preset": preset,
        "language": "العربية فقط",
        "parameters": param_count,
        "vocab_size": tokenizer.vocab_size,
        "corpus_paragraphs": len(paragraphs),
        "corpus_tokens": len(train_tokens) + len(val_tokens),
        "chat_pairs": len(chat_pairs),
        "pretrain_epochs": pretrain_epochs,
        "pretrain_final_train_loss": pt_history[-1]["train_loss"],
        "pretrain_final_val_loss": pt_history[-1]["val_loss"],
        "sft_epochs": sft_epochs,
        "sft_final_train_loss": sft_history[-1]["train_loss"],
        "sft_final_sample_loss": sft_history[-1]["val_loss"],
        "training_seconds": elapsed,
        "device": str(device),
        "pretrain_history": pt_history,
        "sft_history": sft_history,
    }
    log_path = output_dir / "training_log.json"
    log_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nتم حفظ النموذج بنجاح في: {ckpt_path}")
    print(f"الزمن الكلي للتدريب: {elapsed} ثانية")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="تدريب نموذج نور اللغوي العربي من الصفر")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--preset", choices=list(MODEL_PRESETS.keys()), default="cpu_fast")
    parser.add_argument("--vocab-size", type=int, default=1200)
    parser.add_argument("--pretrain-epochs", type=int, default=18)
    parser.add_argument("--sft-epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pretrain-lr", type=float, default=1.5e-3)
    parser.add_argument("--sft-lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        preset=args.preset,
        vocab_size=args.vocab_size,
        pretrain_epochs=args.pretrain_epochs,
        sft_epochs=args.sft_epochs,
        batch_size=args.batch_size,
        pretrain_lr=args.pretrain_lr,
        sft_lr=args.sft_lr,
        seed=args.seed,
    )
