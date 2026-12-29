# 給 Claude 的規則（只寫程式看不出來的事）

## 完成前
- 跑 `bash scripts/check.sh`，要通過才開 PR；CI 跑同一支。把真實輸出貼進 PR。
- 不要為了通過而刪或放寬測試。測試看起來錯，就說出來。
- 改行為要真的跑過（含一個應該失敗的情況），不只單元測試。

## 不能自己做（原因：實盤是真錢，做了收不回）
- 讀、印、寫入任何金鑰或 `.env`；金鑰絕不進 git。
- 部署 VPS、重啟交易程式、開實盤、刪資料：都要 Denny 在聊天明確同意。合併 PR 只會更新網站，不會動 VPS 上的交易程式。
- 交易程式的下單邏輯（`binance_trader.py`、`denny_quant/trader/`）改動要附測試，PR 寫清楚怎麼還原。

## 這個專案的規則
- 策略有改或新增實盤策略時，同一個 PR 要更新網站回測數字（`web/perf/`）。順序和前置步驟看 `docs/website.md`「更新回測數字」：先跑 `research.exit_unify`，再跑 `research.site_performance`，最後跑 `site_performance_engulf`、`site_performance_new_listing`、`site_performance_delist`。`site_performance` 會覆寫 `summary.json`，只剩維加斯三組，其他策略要靠後面三支補回來；check.sh 看不出來。原因：網站是 Denny 判斷策略的依據，數字舊了會誤導。
- 網站回測用每筆 0.3% 風險，和實盤一致。
- 程式、文件、路徑、服務名稱不可出現舊的網格專案名稱（Denny 2026-12-04 規定；詳見專案記憶），外部訊號群不寫人名。
- 新策略要預先登記設定再回測，過 `research` 的驗證門檻才能上實盤，除非 Denny 明確決定例外（engulf_1d、new_listing、delist_short 就是），例外要記在 docs；n_trials 要累加。門檻看 `docs/validation.md`：事先登記時就要寫明「家族」和累計組數（含以前試過的同類），看到結果後不能改小。
- 專案用繁體中文溝通。

## 指令
- 檢查：`bash scripts/check.sh`（缺套件會自動裝 `requirements-dev.txt`，建議先進 venv；少了 numba 會讓 `test_time_cv.py` 載入失敗）

## 卡住時
說出卡在哪，不要繞過檢查或權限。
