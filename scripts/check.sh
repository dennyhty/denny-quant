#!/bin/bash
# 一個指令檢查全部：PR 開之前、CI 都跑這支。任何一項失敗就以非 0 結束。
# 用法：bash scripts/check.sh      （缺套件會自動裝 requirements-dev.txt；本機建議先進 venv）
set -euo pipefail
cd "$(dirname "$0")/.."

# 為什麼檢查 numba：requirements-dev 有它，沒裝會讓 test_time_cv.py 載入失敗，
# 全部測試就不能信。這裡先補裝，不要略過那個測試。
if ! python -c "import numba, sklearn, bottleneck, pytest, pandas, numpy, requests, websocket" 2>/dev/null; then
  echo "== 安裝相依套件 =="
  python -m pip install -q -r requirements-dev.txt
fi

echo "== 網站資料檔必須是合法 JSON =="
# 為什麼：網站回測壞掉不會報錯，只會顯示舊的或空白。
for f in web/perf/*.json web/skip_backfill.json; do
  # 為什麼擋 NaN/Infinity：Python 讀得進去，但瀏覽器的 JSON.parse 會失敗，網站就空白。
  python -c "
import json,sys
def bad(c): raise ValueError('不合法的數值: '+c)
json.load(open(sys.argv[1]), parse_constant=bad)" "$f"
done

echo "== 測試 =="
python -m pytest -q
echo "check.sh 全部通過"
