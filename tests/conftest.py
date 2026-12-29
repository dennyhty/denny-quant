"""壓力測試找到、還沒修的問題：列在 stress_known_bugs.txt，這裡標成「預期失敗」。
strict：哪天修好了，該測試會變成通過而讓檢查失敗，提醒把它從清單拿掉。清單只能因為修好而變短，不能為了過檢查而加長。
已知限制：預期失敗不分原因，清單上的測試若因為別的新問題而失敗看不出來。"""
from pathlib import Path

import pytest

KNOWN = set(Path(__file__).with_name("stress_known_bugs.txt").read_text(encoding="utf-8").split("\n")) - {""}


def pytest_collection_modifyitems(items):
    seen, files = set(), set()
    for item in items:
        name = item.nodeid.split("tests/")[-1]  # 從 repo 根目錄或 tests/ 裡跑都對得上
        files.add(name.split("::")[0])
        if name in KNOWN:
            seen.add(name)
            item.add_marker(pytest.mark.xfail(strict=True, reason="壓力測試找到、還沒修的問題（docs/stress_test_20261229.md）"))
    stale = sorted(k for k in KNOWN - seen if k.split("::")[0] in files and len(items) > 500)  # 整套跑時：清單裡有、測試卻不存在
    if stale:
        raise pytest.UsageError(f"stress_known_bugs.txt 有對不到測試的項目（改名了？）：{stale[:5]}")
