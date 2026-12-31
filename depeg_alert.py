"""穩定幣脫鉤 Telegram 通知（只通知、不下單、不需要交易金鑰）：python depeg_alert.py [--once] [--dry-run]

Bot Token 和 Chat ID 從環境變數 TELEGRAM_BOT_TOKEN、TELEGRAM_CHAT_ID 讀。--dry-run 只印目前價格和會不會通知，不送 Telegram。
"""
import argparse
import os
import sys
import time
from pathlib import Path

from denny_quant.alerts import depeg


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state-dir", type=Path, default=Path("trader_state"))
    ap.add_argument("--poll", type=float, default=60.0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="只印價格和會送的訊息，不送 Telegram")
    a = ap.parse_args(argv)
    if a.dry_run:
        prices = depeg.fetch_prices()
        print({c: round(p, 4) for c, p in prices.items()})
        now = int(time.time() * 1000)
        mon = depeg.Monitor()
        mon.step(prices, now)  # 要連續兩次低於門檻才通知，所以看第二次
        for _, text, _ in mon.step(prices, now, lambda: depeg.fetch_news(now), depeg.fetch_btc_24h):
            print(text)
        return 0
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN", ""), os.environ.get("TELEGRAM_CHAT_ID", "")
    if not token or not chat:
        print("缺 TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID，無法推播", file=sys.stderr)
        return 2
    depeg.run(token, chat, a.state_dir / "depeg.json", a.poll, a.once)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
