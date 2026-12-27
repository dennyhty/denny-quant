#!/bin/bash
# 快速部署用：把目前線上網站的資料（最近幾次部署的產物裡，data/state.json 的 updated 最新、且不比線上舊的那一份）還原到指定資料夾。
# 找不到、解不開、或比線上舊就以非 0 結束，pages.yml 會改跑完整掃描（不會拿舊資料蓋掉新資料）。
# 用法：bash scripts/fetch_prev_site.sh <資料夾>        還原
#       bash scripts/fetch_prev_site.sh --check <資料夾>  部署前再確認一次資料不比線上舊
# 需要 GH_TOKEN、GITHUB_REPOSITORY。
set -euo pipefail
owner="${GITHUB_REPOSITORY%/*}"; repo="${GITHUB_REPOSITORY#*/}"

live_updated() {  # 線上 state.json 的 updated（抓不到就失敗，不冒險）
  curl -sS --retry 3 -H 'Cache-Control: no-cache' "https://${owner}.github.io/${repo}/data/state.json?t=$(date +%s)" |
    python3 -c "import json,sys; print(json.load(sys.stdin)['updated'])"
}
site_updated() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['updated'])" "$1/data/state.json"; }

if [ "$1" = "--check" ]; then
  mine=$(site_updated "$2"); live=$(live_updated)
  [ "$mine" -ge "$live" ] || { echo "資料（$mine）比線上（$live）舊，不部署"; exit 1; }
  echo "資料不比線上舊（$mine ≥ $live）"; exit 0
fi

dest="$1"
live=$(live_updated)
# 最近幾次不論成功或失敗的執行（完整掃描接手後整個執行會標成失敗，但網站其實部署了）都看，挑資料夠新的
ids=$(gh run list --repo "$GITHUB_REPOSITORY" --workflow pages.yml --limit 10 --json databaseId,conclusion \
        --jq '.[]|select(.conclusion=="success" or .conclusion=="failure")|.databaseId')
for id in $ids; do
  tmp=$(mktemp -d)
  for name in site-full site-fast github-pages; do
    gh run download "$id" --repo "$GITHUB_REPOSITORY" -n "$name" -D "$tmp" 2>/dev/null && break || true
  done
  [ -f "$tmp/artifact.tar" ] || continue
  rm -rf "$dest"; mkdir -p "$dest"
  tar -xf "$tmp/artifact.tar" -C "$dest"
  [ -f "$dest/data/state.json" ] || continue
  mine=$(site_updated "$dest")
  if [ "$mine" -ge "$live" ]; then echo "沿用第 $id 次部署的資料（$mine ≥ 線上 $live）"; exit 0; fi
done
echo "找不到不比線上舊的網站產物，改跑完整掃描"; exit 1
