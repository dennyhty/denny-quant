"""變差提醒（research/trader_report.py 的 other_strategy_note）會多常誤報、多快抓到（只做分析）。

python -m research.alert_sim

從網站回測的每筆 R 分布抽單，每平倉一筆就檢查一次，共 3 年。真實平均有三種：和回測一樣（加上回測本身的誤差）、0、和回測相反。
每筆當成互相獨立（波動已按日分群放大），平倉日數的門檻沒模擬，只是大概。
"""
import json

import numpy as np

from research.trader_report import OTHERS, PERF, other_baseline

SIMS, YEARS = 4000, 3


def main() -> None:
    rng = np.random.default_rng(1)
    for name, (fname, book, min_trades, _) in OTHERS.items():
        b = json.loads((PERF / fname).read_text(encoding="utf-8"))["books"][book]
        base, per_year = other_baseline(name), b["metrics"]["trades_per_year"]
        h = np.array(b["histogram"], float)
        v = np.repeat(h[:, 0], h[:, 1].astype(int))
        v = (v - v.mean()) / v.std() * base["sd"]
        n = np.arange(1, int(per_year * YEARS) + 1)
        for label, mu in (("沒變差", base["mean_r"] + rng.normal(0, base["se"], (SIMS, 1))), ("失效（0R）", 0.0), ("反過來賠", -base["mean_r"])):
            x = rng.choice(v, (SIMS, len(n))) + mu
            mean = x.cumsum(1) / n
            sd = np.sqrt(np.maximum((x ** 2).cumsum(1) / n - mean ** 2, 0))
            se = np.sqrt(np.maximum(sd, base["sd"]) ** 2 / n + base["se"] ** 2)
            hit = (mean < base["mean_r"] - 2 * se) & (n >= min_trades)
            print(f"{name:14s} {label}：1 年內提醒 {hit[:, :max(int(per_year), min_trades)].any(1).mean():.1%}，{YEARS} 年內 {hit.any(1).mean():.1%}")


if __name__ == "__main__":
    main()
