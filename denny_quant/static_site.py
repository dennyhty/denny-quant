"""網站網頁本身（web/、reports/）的輸出。只用標準函式庫，快速部署不用裝掃描要的套件。"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


def write_static(web: Path, out: Path) -> None:
    """把網頁原始檔（web/、reports/）寫進 out，data/ 以外的舊檔先清掉；data/version.json 依網頁內容更新。
    完整掃描和 --static-only（快速部署）共用這一支，兩條路徑的網頁一定一樣。"""
    data = out / "data"
    out.mkdir(parents=True, exist_ok=True)
    for child in out.iterdir():
        if child.name != "data":
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    shutil.copytree(web, out, dirs_exist_ok=True)
    # 策略研究頁讀的報告原文（reports/*.md）
    if Path("reports").is_dir():
        shutil.copytree("reports", out / "reports")
    # 每次部署給 app.js、style.css 加上版本號，瀏覽器才不會拿舊的頁面配新的程式（或反過來）
    # 版本號用網頁原始檔的內容算，網頁沒改就不變（一直開著的分頁只在真的改版時才重新載入）
    digest = hashlib.sha256()
    for f in sorted(web.rglob("*")):
        if f.is_file():
            digest.update(str(f.relative_to(web)).encode() + f.read_bytes())
    version = digest.hexdigest()[:12]
    index = out / "index.html"
    index.write_text(index.read_text().replace('src="app.js"', f'src="app.js?v={version}"')
                     .replace('src="perf.js"', f'src="perf.js?v={version}"')
                     .replace('href="style.css"', f'href="style.css?v={version}"'))
    data.mkdir(parents=True, exist_ok=True)
    # 一直開著的分頁會用 data/version.json 發現網站改版，自己重新載入，不會繼續跑舊程式
    (data / "version.json").write_text(json.dumps({"version": version}))
    (out / ".nojekyll").write_text("")


if __name__ == "__main__":
    # 快速部署用：python -m denny_quant.static_site --out site（data/ 必須已經有上一次部署的資料）
    import argparse
    import sys

    p = argparse.ArgumentParser(description="只更新網頁，資料沿用 --out/data")
    p.add_argument("--out", default="site")
    p.add_argument("--web", default="web")
    a = p.parse_args()
    if not (Path(a.out) / "data").is_dir():
        print(f"{a.out}/data 不存在：沒有上一次的資料可以沿用", file=sys.stderr)
        sys.exit(1)
    write_static(Path(a.web), Path(a.out))
    print(f"只更新網頁，資料沿用 {a.out}/data", file=sys.stderr)
