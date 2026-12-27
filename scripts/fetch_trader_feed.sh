#!/bin/bash
# 幣安自動交易（VPS 上的 deploy/trader_feed.py）的紀錄，給網站的「績效」頁。
# 沒設 TRADER_FEED_URL（環境變數 FEED）或 VPS 連不上，就沿用目前網站上的那一份，不影響部署。
# 部署出去的檔案一定先過 sanitize_trader_feed.py：網站只公開實盤、只顯示 R（Denny 2026-12-27）。
# 完整掃描和快速部署（只換網頁）都走這一支，所以兩條路徑公開的內容一樣。
# 用法：bash scripts/fetch_trader_feed.sh <輸出路徑，例如 site/data/trader.json>
set -uo pipefail
dest="$1"
cd "$(dirname "$0")/.."
owner="${GITHUB_REPOSITORY%/*}"; repo="${GITHUB_REPOSITORY#*/}"
ok() { python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert isinstance(d.get('books'), dict)" "$1" 2>/dev/null; }
if [ -n "${FEED:-}" ] && curl -sS --max-time 20 --retry 2 -o trader_new.json "$FEED" && ok trader_new.json; then
  echo "已從 VPS 更新"
elif curl -sS --retry 3 -H 'Cache-Control: no-cache' -o trader_new.json \
    "https://${owner}.github.io/${repo}/data/trader.json?t=$(date +%s)" && ok trader_new.json; then
  echo "VPS 沒回應或沒設定，沿用網站上的上一份"
else
  echo '{"books":{}}' > trader_new.json; echo "還沒有自動交易紀錄"
fi
python3 scripts/sanitize_trader_feed.py trader_new.json || { echo "清理失敗，不部署"; exit 1; }
mv trader_new.json "$dest"
