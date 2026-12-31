"""أدوات الحماية وضمان التحدث باللغة العربية فقط."""

from __future__ import annotations

import re

# نطاقات الحروف العربية المعتمدة (بما فيها التشكيل والتطويل والأرقام العربية والهندية)
ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A\u066E-\u06D3\u06FA-\u06FC]")
LATIN_LETTER_RE = re.compile(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]")
OTHER_FOREIGN_SCRIPT_RE = re.compile(
    r"["
    r"\u0370-\u03FF"  # يونانية
    r"\u0400-\u04FF"  # سيريلية
    r"\u0590-\u05FF"  # عبرية
    r"\u0900-\u097F"  # ديفاناغاري
    r"\u3040-\u30FF"  # يابانية
    r"\u4E00-\u9FFF"  # صينية
    r"\uAC00-\uD7AF"  # كورية
    r"]"
)

# الأحرف المسموح بها في النصوص العربية النظيفة (حروف عربية + تشكيل + أرقام + ترقيم عربي)
ALLOWED_CHARS_RE = re.compile(
    r"[^\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF"
    r"0-9\s\.\،\؛\؟\!\:\-\–\—\(\)\[\]\{\}\«\»\"\'\/\\\%\+\=\×\÷\<\>\|\*\#\n\r\t]"
)

# توحيد خفيف للمحافظة على اتساق التوكينات العربية
MULTI_SPACE_RE = re.compile(r"[ \t]+")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

DEFAULT_ARABIC_ONLY_REPLY = (
    "عذراً، أنا نموذج ذكاء اصطناعي عربي فقط وأتحدث باللغة العربية فحسب. "
    "من فضلك اكتب سؤالك باللغة العربية وسأكون سعيداً بمساعدتك."
)

WESTERN_TO_ARABIC_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
ARABIC_TO_WESTERN_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def has_arabic(text: str) -> bool:
    """هل يحتوي النص على حرف عربي واحد على الأقل؟"""
    return bool(ARABIC_LETTER_RE.search(text))


def has_foreign_script(text: str) -> bool:
    """هل يحتوي النص على حروف لاتينية أو أبجديات أجنبية؟"""
    return bool(LATIN_LETTER_RE.search(text) or OTHER_FOREIGN_SCRIPT_RE.search(text))


def normalize_arabic_text(text: str, strip_diacritics: bool = False) -> str:
    """تنظيف وتوحيد النص العربي مع إزالة أي رموز غير عربية."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # تحويل بعض علامات الترقيم الأجنبية الشائعة إلى نظيراتها العربية
    text = text.replace("?", "؟").replace(",", "،").replace(";", "؛")
    if strip_diacritics:
        text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    # حذف أي حروف غير عربية أو غير مسموح بها
    text = ALLOWED_CHARS_RE.sub("", text)
    text = MULTI_SPACE_RE.sub(" ", text)
    text = MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def sanitize_user_input(text: str) -> tuple[str, bool, bool]:
    """
    فحص وتنظيف رسالة المستخدم.

    المخرجات:
        (النص المنظف, هل يحتوي على لغة أجنبية, هل الرسالة فارغة من العربية تماماً)
    """
    raw = (text or "").strip()
    foreign = has_foreign_script(raw)
    cleaned = normalize_arabic_text(raw)
    no_arabic = not has_arabic(cleaned)
    return cleaned, foreign, no_arabic


def enforce_arabic_only(text: str) -> str:
    """ضمان أن مخرج النموذج عربي خالص تماماً دون أي حرف أجنبي."""
    cleaned = normalize_arabic_text(text)
    if not cleaned or not has_arabic(cleaned):
        return DEFAULT_ARABIC_ONLY_REPLY
    # حذف أي أثر متبقٍ لأحرف لاتينية أو أجنبية (حماية مضاعفة)
    cleaned = LATIN_LETTER_RE.sub("", cleaned)
    cleaned = OTHER_FOREIGN_SCRIPT_RE.sub("", cleaned)
    cleaned = MULTI_SPACE_RE.sub(" ", cleaned).strip()
    if not has_arabic(cleaned):
        return DEFAULT_ARABIC_ONLY_REPLY
    return cleaned


def is_pure_arabic_text(text: str) -> bool:
    """التحقق الصارم من خلو النص من أي حروف أجنبية."""
    return not has_foreign_script(text)


def strip_arabic_for_matching(text: str) -> str:
    """تبسيط النص العربي للتطابق والبحث الداخلي عند الحاجة."""
    text = normalize_arabic_text(text, strip_diacritics=True)
    text = re.sub(r"[إأآا]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    text = re.sub(r"ـ+", "", text)
    return text.strip()
