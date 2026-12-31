"""استكمال الضبط الدقيق للمحادثة العربية (SFT) لخفض الخسارة وتحسين طلاقة الردود العربية."""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import ModelConfig
from src.model import NoorArabicLM
from src.tokenizer import ArabicBPETokenizer
from src.train import (
    ChatSFTDataset,
    load_chat_pairs,
    make_sft_collate_fn,
    set_seed,
)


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


def polish_sft(
    epochs: int = 85,
    batch_size: int = 64,
    max_lr: float = 1.6e-3,
    min_lr: float = 8e-5,
    seed: int = 42,
) -> None:
    set_seed(seed)
    start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models_dir = ROOT / "models"
    data_dir = ROOT / "data"
    tok_path = models_dir / "tokenizer.json"
    ckpt_path = models_dir / "noor_arabic_lm.pt"
    log_path = models_dir / "training_log.json"

    tokenizer = ArabicBPETokenizer.load(tok_path)
    tokenizer.assert_arabic_only_vocab()

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = ModelConfig.from_dict(ckpt["config"])
    # إيقاف الإسقاط (dropout) أثناء الصقل النهائي لإنتاج ردود عربية واضحة ومتماسكة
    model = NoorArabicLM(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    # نضبط كل طبقات dropout إلى صفر للتقارب السريع والواضح على أزواج المحادثة
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
        if hasattr(m, "dropout") and isinstance(m.dropout, float):
            m.dropout = 0.0

    raw_pairs = load_chat_pairs(data_dir / "arabic_chat.jsonl")
    # ترتيب البيانات لتقليل الحشو داخل كل دفعة (تسريع إضافي)
    pairs = expand_arabic_variants(raw_pairs)
    pairs.sort(key=lambda x: len(x["question"]) + len(x["answer"]))
    print(f"=== صقل المحادثة العربية على {len(pairs)} مثال | دفعة: {batch_size} | دورات: {epochs} ===", flush=True)

    dataset = ChatSFTDataset(pairs, tokenizer, cfg.context_length)
    collate_fn = make_sft_collate_fn(tokenizer.pad_id)

    # تقسيم إلى دفعات متقاربة الطول ثم خلط ترتيب الدفعات كل دورة
    all_indices = list(range(len(dataset)))
    static_batches = [
        all_indices[i : i + batch_size] for i in range(0, len(all_indices), batch_size)
    ]

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=max_lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )

    total_steps = epochs * len(static_batches)
    warmup = max(5, int(total_steps * 0.05))
    step = 0
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        batch_order = list(static_batches)
        random.shuffle(batch_order)
        running_loss = 0.0

        for idx_batch in batch_order:
            if step < warmup:
                lr = max_lr * (step + 1) / warmup
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                lr = min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            batch_items = [dataset[i] for i in idx_batch]
            x, y = collate_fn(batch_items)
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            _, loss = model(x, targets=y, ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss += float(loss.item())
            step += 1

        avg_loss = running_loss / len(batch_order)
        history.append({"epoch": epoch, "loss": round(avg_loss, 4)})
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs or avg_loss < 0.12:
            print(f"[صقل {epoch:02d}/{epochs}] خسارة المحادثة: {avg_loss:.4f} | معدل التعلم: {lr:.6f}", flush=True)
        if avg_loss < 0.12 and epoch >= 45:
            print("تم الوصول إلى خسارة منخفضة وممتازة — إيقاف مبكر!", flush=True)
            break

    torch.save(
        {
            "config": cfg.to_dict(),
            "model_state_dict": model.state_dict(),
            "vocab_size": tokenizer.vocab_size,
            "parameters": model.count_parameters(),
        },
        ckpt_path,
    )

    elapsed = round(time.time() - start, 1)
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}
    log["sft_polish_epochs"] = history[-1]["epoch"]
    log["sft_final_train_loss"] = history[-1]["loss"]
    log["sft_polish_seconds"] = elapsed
    log["total_training_seconds"] = round(float(log.get("training_seconds", 0.0)) + elapsed, 1)
    log["sft_polish_history"] = history
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"اكتمل الصقل وحُفظ النموذج في {elapsed} ثانية! الخسارة النهائية: {history[-1]['loss']}", flush=True)


if __name__ == "__main__":
    polish_sft()
