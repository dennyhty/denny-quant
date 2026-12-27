import json
import subprocess
import sys

from scripts.sanitize_trader_feed import sanitize

FEED = {"generated": 1, "books": {
    "live": {"positions": [{"symbol": "BTCUSDT", "r_est": 1.5, "qty": 2, "risk_usdt": 1.5, "base_usdt": 1.5, "pnl_est": 2.2, "entry": 10}],
             "ledger": [{"symbol": "BTCUSDT", "r": 1.0, "pnl": 1.5}]},
    "testnet": {"positions": [], "ledger": []}}}


def test_only_live_and_no_usdt_amounts():
    out = sanitize(json.loads(json.dumps(FEED)))
    assert list(out["books"]) == ["live"]
    p = out["books"]["live"]["positions"][0]
    assert p == {"symbol": "BTCUSDT", "r_est": 1.5, "entry": 10}
    assert out["books"]["live"]["ledger"] == [{"symbol": "BTCUSDT", "r": 1.0}]
    assert "pnl" not in json.dumps(out) and "usdt" not in json.dumps(out).lower().replace("btcusdt", "")


def test_cli_rewrites_file(tmp_path):
    f = tmp_path / "t.json"
    f.write_text(json.dumps(FEED))
    subprocess.run([sys.executable, "scripts/sanitize_trader_feed.py", str(f)], check=True)
    assert "risk_usdt" not in f.read_text()
