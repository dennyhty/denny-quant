"""部署前清掉 trader.json 裡的金額欄位，網站是公開的，只留 R。
只留實盤；每張持倉的 qty / risk_usdt / base_usdt / pnl_est 和每筆平倉的 pnl 都拿掉
（risk_usdt 除以風險比例就是帳戶資金，qty 乘價格就是倉位大小）。
用法：python3 scripts/sanitize_trader_feed.py 檔案路徑（原地改寫）"""
import json
import sys

POS_DROP = ("qty", "risk_usdt", "base_usdt", "pnl_est")
LEDGER_DROP = ("pnl",)
# 成本明細（cost）只放以 R 計的欄位，其他一律不留：以後有人在 cost 裡加了 USDT 金額，也不會被公開
COST_KEEP = ("ideal", "slip_entry", "slip_exit", "fee", "funding", "funding_shared", "entry_maker", "exit_maker", "source")


def sanitize(d: dict) -> dict:
    books = {k: v for k, v in d.get("books", {}).items() if k == "live"}
    for b in books.values():
        b["positions"] = [{k: v for k, v in p.items() if k not in POS_DROP} for p in b.get("positions", [])]
        b["ledger"] = [{k: v for k, v in x.items() if k not in LEDGER_DROP} for x in b.get("ledger", [])]
        for x in b["ledger"]:
            if isinstance(x.get("cost"), dict):
                x["cost"] = {k: v for k, v in x["cost"].items() if k in COST_KEEP}
    return {**d, "books": books}


if __name__ == "__main__":
    path = sys.argv[1]
    with open(path) as f:
        out = sanitize(json.load(f))
    with open(path, "w") as f:
        json.dump(out, f, ensure_ascii=False)
