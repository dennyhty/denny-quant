"""快速部署（只換網頁）的驗收：舊網頁要清掉、data/ 要原樣保留、版本號要跟著網頁走。"""
import json

import pytest

from denny_quant import static_site


def make_web(tmp_path, css="a"):
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text('<script src="app.js"></script><script src="perf.js"></script><link href="style.css">')
    (web / "app.js").write_text("1")
    (web / "perf.js").write_text("2")
    (web / "style.css").write_text(css)
    return web


def make_site(tmp_path):
    out = tmp_path / "site"
    (out / "data" / "chart").mkdir(parents=True)
    (out / "data" / "state.json").write_text('{"signals": []}')
    (out / "data" / "chart" / "BTC_4H.json").write_text("{}")
    (out / "old_page.html").write_text("removed from web/")
    return out


def test_swaps_web_keeps_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    web, out = make_web(tmp_path), make_site(tmp_path)
    static_site.write_static(web, out)
    assert not (out / "old_page.html").exists()  # web/ 已經刪掉的頁面不能留在網站上
    assert (out / "data" / "state.json").read_text() == '{"signals": []}'  # 掃描資料不能動
    assert (out / "data" / "chart" / "BTC_4H.json").exists()
    v = json.loads((out / "data" / "version.json").read_text())["version"]
    assert f"app.js?v={v}" in (out / "index.html").read_text()
    assert (out / ".nojekyll").exists()


def test_version_follows_web_content(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = make_site(tmp_path)
    v = []
    for css in ("a", "a", "b"):
        static_site.write_static(make_web_again(tmp_path, css), out)
        v.append(json.loads((out / "data" / "version.json").read_text())["version"])
    assert v[0] == v[1] != v[2]  # 網頁沒改版本號不變，改了才變


def make_web_again(tmp_path, css):
    web = tmp_path / "web"
    if web.exists():
        (web / "style.css").write_text(css)
        return web
    return make_web(tmp_path, css)


def test_cli_refuses_without_previous_data(tmp_path, monkeypatch, capsys):
    # 沒有上一次的 data/ 就不能快速部署：不然會部署出一個沒有資料的空網站
    monkeypatch.chdir(tmp_path)
    make_web(tmp_path)
    monkeypatch.setattr("sys.argv", ["static_site", "--out", str(tmp_path / "empty"), "--web", str(tmp_path / "web")])
    with pytest.raises(SystemExit) as e:
        import runpy
        runpy.run_module("denny_quant.static_site", run_name="__main__")
    assert e.value.code == 1


def test_live_groups_keeps_only_live_crypto():
    """網站部署的跟單統計只留實盤策略 × 加密貨幣；觀察組、美股、商品不能跟著上網站。"""
    import signal_snapshot

    groups = {"vegas_trend|crypto|4H": {"all": {}}, "engulf_1d|crypto|1D": {"all": {}}, "smc_sweep|crypto|4H": {"all": {}},
              "vegas_trend|stock|2H": {"all": {}}, "oi_build|commodity|4H": {"all": {}}}
    out = signal_snapshot.live_groups(groups, {"vegas_trend": {}, "engulf_1d": {}})
    assert set(out) == {"vegas_trend|crypto|4H", "engulf_1d|crypto|1D"}


def test_live_rows_drops_only_observation_rows_and_keeps_live_numbers():
    """清掉觀察組 / 美股 / 商品的跟單紀錄後，實盤策略那幾組的統計一筆都不能變。"""
    import signal_snapshot
    from denny_quant.signals import ledger as ledger_mod

    def row(i, strategy, market, r):
        return {"id": f"{i}", "strategy": strategy, "market": market, "interval": "4H", "time": i,
                "status": "CLOSED" if r is not None else "OPEN", "r": r}

    book = [row(1, "vegas_trend", "crypto", 1.0), row(2, "vegas_trend", "crypto", -1.0), row(3, "vegas_trend", "crypto", None),
            row(4, "engulf_1d", "crypto", 0.5), row(5, "smc_sweep", "crypto", 2.0), row(6, "vegas_trend", "stock", 3.0),
            row(7, "oi_build", "commodity", None)]
    kept = signal_snapshot.live_rows(book)
    assert [e["id"] for e in kept] == ["1", "2", "3", "4"]
    before, after = ledger_mod.summary(book)["groups"], ledger_mod.summary(kept)["groups"]
    assert set(after) == {"vegas_trend|crypto|4H", "engulf_1d|crypto|4H"}
    assert all(after[k] == before[k] for k in after)
    assert signal_snapshot.live_rows([]) == []
    # 不在舊觀察組名單裡的策略（例如以後的新策略）不能被洗掉
    assert signal_snapshot.live_rows([row(9, "new_strategy", "crypto", 1.0)])
