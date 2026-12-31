"""اختبارات تحقق آلية لضمان أن نموذج نور عربي فقط ويعمل بالكامل."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.arabic_guard import has_arabic, has_foreign_script
from src.engine import NoorArabicEngine
from src.tokenizer import ArabicBPETokenizer


def run_tests() -> None:
    print("1) فحص خلو بيانات التدريب من أي حروف أجنبية...")
    corpus_text = (ROOT / "data" / "arabic_corpus.txt").read_text(encoding="utf-8")
    chat_text = (ROOT / "data" / "arabic_chat.jsonl").read_text(encoding="utf-8")
    assert has_arabic(corpus_text)
    assert not has_foreign_script(corpus_text), "ملف الموسوعة يحتوي على حروف أجنبية!"
    assert not has_foreign_script(chat_text), "ملف المحادثة يحتوي على حروف أجنبية!"
    print("   نجح فحص البيانات (صفر حروف أجنبية).")

    print("2) فحص مفردات المجزئ العربي (Tokenizer)...")
    tokenizer = ArabicBPETokenizer.load(ROOT / "models" / "tokenizer.json")
    tokenizer.assert_arabic_only_vocab()
    print(f"   نجح فحص المفردات ({tokenizer.vocab_size} رمز عربي خالص).")

    print("3) فحص تحميل النموذج وتوليد ردود عربية خالصة...")
    engine = NoorArabicEngine(model_dir=ROOT / "models")
    prompts = [
        "مرحبا",
        "من أنت؟",
        "ما هو الذكاء الاصطناعي؟",
        "ما هي عاصمة مصر؟",
        "لماذا السماء زرقاء؟",
        "من هو الخوارزمي؟",
        "أعطني حكمة عربية جميلة",
        "احكي لي قصة قصيرة",
        "تكلم انجليزي",
        "Hello, can you speak English?",
        "Bonjour comment ca va",
        "مرحبا tell me about space",
        "كم يساوي 5 زائد 5؟",
        "كيف أنظم وقتي؟",
    ]
    for q in prompts:
        res = engine.chat(q, temperature=0.15, max_new_tokens=80)
        reply = res["reply"]
        assert reply and has_arabic(reply), f"رد غير عربي للسؤال: {q} -> {reply}"
        assert not has_foreign_script(reply), f"تسرب حرف أجنبي في الرد: {q} -> {reply}"
        print(f"   سؤال: {q}\n   رد  : {reply}\n")

    print("4) فحص وضع إكمال النصوص العربية...")
    comp = engine.complete("اللغة العربية من أغنى", temperature=0.5, max_new_tokens=40)
    assert has_arabic(comp["reply"]) and not has_foreign_script(comp["full_text"])
    print(f"   إكمال: {comp['full_text']}\n")

    print("5) فحص تقرير التدريب...")
    log = json.loads((ROOT / "models" / "training_log.json").read_text(encoding="utf-8"))
    assert log["parameters"] > 100_000
    assert log["pretrain_final_train_loss"] < 6.0
    print(f"   عدد المعاملات: {log['parameters']:,}")
    print(f"   خسارة التدريب الأساسي النهائية: {log['pretrain_final_train_loss']}")
    print(f"   خسارة ضبط المحادثة النهائية: {log['sft_final_train_loss']}")
    print("\n=== نجحت جميع الاختبارات بنجاح! النموذج عربي فقط وجاهز للتسليم ===")


if __name__ == "__main__":
    run_tests()
