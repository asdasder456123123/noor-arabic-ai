# نور — نموذج ذكاء اصطناعي لغوي عربي مبني من الصفر

**نور** هو مشروع نموذج ذكاء اصطناعي لغوي عربي **مبني ومُدرَّب بالكامل من الصفر** باستخدام PyTorch، ومصمَّم ليتحدث **باللغة العربية فقط** على مستوى البيانات، والمجزّئ اللغوي (Tokenizer)، والتدريب، وطبقة الحماية أثناء التشغيل.

---

## ماذا يوجد داخل الملف؟

```text
noor_arabic_ai/
├── models/
│   ├── noor_arabic_lm.pt      # أوزان النموذج المدرَّب فعلياً
│   ├── tokenizer.json         # مجزّئ BPE عربي خالص (صفر حروف لاتينية)
│   └── training_log.json      # سجل الخسائر والإحصائيات أثناء التدريب
├── src/
│   ├── model.py               # معمارية Transformer حديثة (RMSNorm + RoPE + SwiGLU)
│   ├── tokenizer.py           # مجزّئ نصوص عربي BPE مبني من الصفر بدون مكتبات خارجية
│   ├── arabic_guard.py        # طبقة الحماية الصارمة لفرض العربية فقط
│   ├── config.py              # إعدادات النموذج وقوالب التوسع على GPU
│   ├── train.py               # خط أنابيب التدريب على مرحلتين (أساسي + محادثة SFT)
│   └── engine.py              # محرك الاستدلال والمحادثة وإكمال النصوص
├── data/
│   ├── arabic_corpus.txt      # موسوعة عربية خالصة للتدريب الأساسي
│   └── arabic_chat.jsonl      # محادثات وأسئلة وأجوبة عربية (بمفاتيح سؤال/جواب)
├── web/
│   └── index.html             # واجهة ويب عربية كاملة من اليمين إلى اليسار
├── scripts/
│   └── build_dataset.py       # سكربت إعادة بناء أو توسيع البيانات العربية
├── tests/
│   └── test_arabic_only.py    # اختبارات آلية للتأكد من خلو البيانات والمفردات والمخرجات من أي لغة أجنبية
├── chat.py                    # محادثة مباشرة من الطرفية (CLI)
├── server.py                  # خادم ويب محلي (FastAPI)
├── requirements.txt           # المكتبات المطلوبة
├── run_chat.bat               # تشغيل سريع للمحادثة على ويندوز
├── run_web.bat                # تشغيل سريع لواجهة الويب على ويندوز
└── run_web.sh                 # تشغيل سريع لواجهة الويب على لينكس / ماك
```

---

## طريقة التشغيل في خطوتين

### ١) تثبيت المتطلبات
```bash
pip install -r requirements.txt
```

### ٢) تشغيل النموذج

- **واجهة الويب العربية (الأسهل):**
  ```bash
  python server.py
  ```
  ثم افتح المتصفح على: `http://localhost:8000`  
  (أو اضغط مرتين على `run_web.bat` في ويندوز)

- **المحادثة من الطرفية (CLI):**
  ```bash
  python chat.py
  ```
  أو لسؤال مباشر واحد:
  ```bash
  python chat.py --ask "ما هي عاصمة مصر؟"
  ```

### ٣) التشغيل الفوري على Termux (أندرويد) بدون الحاجة لـ PyTorch
يحتوي المشروع على محرك استدلال خفيف يعمل بـ **NumPy فقط** (`src/numpy_engine.py` + `models/noor_weights.npz`) ويعطي نفس ردود PyTorch حرفياً:

**الطريقة الأولى (تحميل ملف ZIP مباشرة وتشغيله في أمر واحد):**
```bash
pkg install -y python python-numpy unzip curl && curl -L -o noor_arabic_ai_termux.zip https://github.com/asdasder456123123/noor-arabic-ai/raw/main/releases/noor_arabic_ai_termux.zip && unzip -o noor_arabic_ai_termux.zip -d ~ && cd ~/noor_arabic_ai && python chat.py
```

**الطريقة الثانية (عبر `git clone`):**
```bash
pkg install -y git python python-numpy && git clone https://github.com/asdasder456123123/noor-arabic-ai.git && cd noor-arabic-ai && python chat.py
```

**تشغيل واجهة الويب على Termux بدون أي `pip install`:**
```bash
cd ~/noor_arabic_ai && python server.py
```
ثم افتح المتصفح على `http://localhost:8000` (يعمل بخادم بايثون المدمج مباشرة بدون الحاجة لـ FastAPI أو Pydantic أو Rust).

**روابط التحميل المباشرة لملفات الأرشيف (ZIP):**
- [noor_arabic_ai_termux.zip](https://github.com/asdasder456123123/noor-arabic-ai/raw/main/releases/noor_arabic_ai_termux.zip) — النسخة الخفيفة لتيرماكس / أندرويد (3.55 ميجابايت، تعمل بـ NumPy فقط).
- [noor_arabic_ai.zip](https://github.com/asdasder456123123/noor-arabic-ai/raw/main/releases/noor_arabic_ai.zip) — النسخة الكاملة بأوزان PyTorch (7.05 ميجابايت، للحاسوب أو إعادة التدريب).

---

## كيف نضمن أنه يتكلم عربي فقط؟

تم فرض اللغة العربية فقط على **٤ طبقات متتالية**:
1. **البيانات (`data/`):** لا تحتوي على أي حرف لاتيني أو أجنبي إطلاقاً (حتى مفاتيح ملف JSONL مكتوبة بالعربية: `سؤال` / `جواب`).
2. **المجزّئ (`models/tokenizer.json`):** تم تدريبه من الصفر على العربية فقط، وحتى رموز التحكم الخاصة مكتوبة بالعربية (`<|بداية|>`، `<|مستخدم|>`، `<|مساعد|>`، `<|نهاية|>`).
3. **التدريب:** يتضمن أمثلة صريحة لرفض التحدث بأي لغة غير العربية والرد بلطف بالعربية.
4. **طبقة الحماية (`src/arabic_guard.py`):** تفحص كل مدخل ومخرج وتمنع ظهور أي حرف أجنبي، وإذا أرسل المستخدم رسالة أجنبية يرد النموذج فوراً بالعربية.

---

## إعادة التدريب أو التوسع لبيانات أكبر

لإعادة تدريب النموذج بنفسك محلياً:
```bash
python -m src.train --preset cpu_fast --vocab-size 1000 --pretrain-epochs 18 --sft-epochs 30
```

وللتوسع على بطاقة رسوميات (GPU) أو Google Colab بعد إضافة بيانات عربية أكبر في مجلد `data/`:
```bash
python -m src.train --preset gpu_small --vocab-size 8000 --pretrain-epochs 10 --sft-epochs 6 --batch-size 32
```

---

## ملاحظة تقنية صريحة

تم تدريب النسخة المرفقة **فعلياً من الصفر على معالج مركزي (CPU)** لتعمل فوراً بخفة وسرعة على أي جهاز دون الحاجة لكرت شاشة، وهي مثالية للتعلم والتجربة والمحادثات العربية في النطاقات التي دُرّبت عليها — وليست بديلاً عن النماذج اللغوية العملاقة (مليارات المعاملات) التي تتطلب آلاف البطاقات الرسومية وشهوراً من التدريب، لكنها مصممة ببنية حقيقية قابلة للتوسع متى توفرت بيانات وعتاد أكبر.

---

## تشغيل الاختبارات الآلية

```bash
python tests/test_arabic_only.py
```
