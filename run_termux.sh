#!/usr/bin/env bash
set -e
echo "=== تجهيز وتشغيل نموذج نور العربي على Termux (بدون الحاجة لـ PyTorch) ==="
pkg install -y python python-numpy >/dev/null 2>&1 || true
python chat.py
