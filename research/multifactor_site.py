"""多因子頁面的資料：每個資產最新一週的因子分數（只輸出研究結果，不追蹤持倉）。

    python -m research.papers_xsec_data     # 先準備資料
    python -m research.multifactor_site     # 寫 web/perf/factors.json

結構（之後其他資產類別、新因子只要往同一個檔案加）：
  assets[]: {sym, cls, name, tier, side, composite, rank, n, groups{因子類別: 分數}, hist[最近週的總分]}
  classes[]: {id, label, status, note}   # status: tested / pending
分數是橫向名次，範圍 -0.5（最弱）到 +0.5（最強）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import research.candidates_xsec as cx
import research.multifactor as mf
import research.papers_xsec as px

OUT = Path(__file__).resolve().parent.parent / "web" / "perf" / "factors.json"
TAIL = 0.2          # 和回測一致：總分前 20% 看多、後 20% 看空
HIST = 12


def tier(rank: float) -> str:
    if not np.isfinite(rank):
        return "未知"
    return "前 20" if rank <= 20 else "21-50" if rank <= 50 else "51-100" if rank <= 100 else "100 名外"


def build() -> dict:
    from research import papers_xsec_data as pd_

    inp = pd_.load_inputs()
    m = px.prepare(inp)
    s, groups, _ics, _y = mf.build_scores(m, inp.supply, mf.load_oi(m.p))
    comp = s["eq"]
    n_ok = np.isfinite(comp).sum(axis=1)
    k = int(np.flatnonzero(n_ok >= cx.MIN_ELIG)[-1])          # 最後一個夠寬的一週
    week = (m.p.days[m.reb[k]] + __import__("pandas").Timedelta(days=1)).strftime("%Y-%m-%d")
    row = comp[k]
    ok = np.isfinite(row)
    order = np.argsort(np.where(ok, -row, np.inf))
    rank_of = np.empty(len(row), int)
    rank_of[order] = np.arange(len(row)) + 1
    top_n = int(np.ceil(ok.sum() * TAIL))
    assets = []
    for i, sym in enumerate(m.p.syms):
        if not ok[i]:
            continue
        r = rank_of[i]
        side = "多" if r <= top_n else "空" if r > ok.sum() - top_n else "中性"
        hist = [round(float(comp[j, i]), 3) if np.isfinite(comp[j, i]) else None for j in range(k - HIST + 1, k + 1)]
        assets.append({
            "sym": sym.replace("USDT", ""), "cls": "crypto", "tier": tier(float(m.rank[k, i])),
            "side": side, "composite": round(float(row[i]), 3), "rank": int(r), "n": int(ok.sum()),
            "groups": {g: (round(float(groups[gi][k, i]), 3) if np.isfinite(groups[gi][k, i]) else None)
                       for gi, g in enumerate(mf.GROUPS)},
            "hist": hist,
        })
    assets.sort(key=lambda a: a["rank"])
    return {
        "week": week, "factor_groups": list(mf.GROUPS), "hist_weeks": HIST,
        "classes": [
            {"id": "crypto", "label": "加密貨幣", "status": "tested",
             "note": "6 組因子等權投票；回測全部沒過門檻，最好一組每筆 +0.031R。"},
            {"id": "stock", "label": "美股合約", "status": "pending", "note": "尚未測試"},
            {"id": "commodity", "label": "商品（黃金、白銀、原油）", "status": "pending", "note": "尚未測試"},
            {"id": "index", "label": "指數與 ETF", "status": "pending", "note": "尚未測試"},
        ],
        "assets": assets,
    }


if __name__ == "__main__":
    d = build()
    OUT.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{OUT} week={d['week']} assets={len(d['assets'])}")
