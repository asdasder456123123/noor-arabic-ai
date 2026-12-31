"""واجهة محادثة طرفية (CLI) لنموذج نور — يتحدث العربية فقط ويعمل على Termux بـ NumPy أو PyTorch."""

from __future__ import annotations

import argparse
from pathlib import Path


def load_engine(model_dir: Path):
    """تحميل محرك PyTorch إن توفر، أو التحويل تلقائياً لمحرك NumPy الخفيف (مثالي لـ Termux)."""
    try:
        import torch  # noqa: F401
        from src.engine import NoorArabicEngine

        return NoorArabicEngine(model_dir=model_dir)
    except ImportError:
        from src.numpy_engine import NoorNumpyEngine

        return NoorNumpyEngine(model_dir=model_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="محادثة مباشرة مع نموذج نور العربي")
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--mode", choices=["chat", "complete"], default="chat")
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--top-p", type=float, default=0.88)
    parser.add_argument("--ask", type=str, default=None, help="طرح سؤال واحد والخروج")
    args = parser.parse_args()

    engine = load_engine(args.model_dir)
    info = engine.get_info()

    if args.ask:
        if args.mode == "chat":
            res = engine.chat(
                args.ask,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
            )
        else:
            res = engine.complete(
                args.ask,
                max_new_tokens=args.max_new_tokens,
                temperature=max(args.temperature, 0.5),
                top_k=args.top_k,
                top_p=args.top_p,
            )
        print(res["reply"])
        return

    print("=" * 60)
    print(f"  مرحباً بك في {info['name']} — اللغة: {info['language']}")
    print(f"  المحرك: {info['device']} | المعاملات: {info['parameters']:,} | المفردات: {info['vocab_size']}")
    print("  اكتب «خروج» لإنهاء المحادثة أو «إكمال» للتبديل إلى وضع إكمال النص.")
    print("=" * 60)

    mode = args.mode
    while True:
        try:
            prompt_label = "\nأنت: " if mode == "chat" else "\nبداية النص: "
            user_text = input(prompt_label).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nفي أمان الله!")
            break

        if not user_text:
            continue
        if user_text in ("خروج", "انهاء", "إنهاء", "مع السلامة"):
            print("نور: في أمان الله وحفظه! إلى لقاء قريب.")
            break
        if user_text == "إكمال":
            mode = "complete"
            print("نور: تم التبديل إلى وضع إكمال النصوص العربية.")
            continue
        if user_text == "محادثة":
            mode = "chat"
            print("نور: تم التبديل إلى وضع المحادثة العربية.")
            continue

        if mode == "chat":
            res = engine.chat(
                user_text,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
            )
            print(f"نور: {res['reply']}")
        else:
            res = engine.complete(
                user_text,
                max_new_tokens=args.max_new_tokens,
                temperature=max(args.temperature, 0.5),
                top_k=args.top_k,
                top_p=args.top_p,
            )
            print(f"نور: {res['full_text']}")


if __name__ == "__main__":
    main()
