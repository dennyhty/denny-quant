# 幣安自動交易：VPS 安裝與使用

程式：`binance_trader.py`（`denny_quant/trader/`）。照實盤維加斯 4H + 2H 的規則自動開倉，止損和三個止盈掛在幣安上，
程式只負責移動止損。2026-11-23 起多一個策略「日線吞沒」（見下面「日線吞沒 engulf_1d」一節），預設開、`--no-engulf` 關；2026-12-23 起再加「新幣做空」和「下架做空」（各有一節）。網站和 Telegram 推播照舊在 GitHub 上跑，這個程式是另外一個服務，兩邊互不影響。

上線順序：**紙上交易（不用金鑰）2 週 → 測試網 2 週 → 小額實盤**。每一段沒問題才進下一段。

## 0. 先把 VPS 弄安全

- 改 root 密碼：`passwd`
- 改用 SSH 金鑰登入（在自己電腦上 `ssh-keygen -t ed25519`，再 `ssh-copy-id root@你的IP`），確定能用金鑰登入後，
  在 `/etc/ssh/sshd_config` 設 `PasswordAuthentication no`，然後 `systemctl restart ssh`。
- 密碼、API 金鑰都不要貼到聊天、GitHub 或任何文件裡。

## 1. 安裝（一次就好）

```bash
apt update && apt install -y git python3 python3-venv
useradd -m -s /bin/bash trader          # 用一般帳號跑，不用 root
su - trader
git clone https://github.com/dennyhty/denny-quant.git denny-quant
cd denny-quant
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
curl https://fapi.binance.com/fapi/v1/time   # 有回時間數字才繼續
```

## 2. 紙上交易（不用金鑰）

```bash
.venv/bin/python binance_trader.py --mode paper --once   # 先跑一輪看有沒有錯
```

沒錯的話裝成背景服務（回到 root 執行）：

```bash
cp /home/trader/denny-quant/deploy/binance-trader.service /etc/systemd/system/binance-trader@.service
systemctl daemon-reload
systemctl enable --now binance-trader@paper
journalctl -u binance-trader@paper -f      # 看即時紀錄，Ctrl+C 離開
```

要推 Telegram 的話，把 Bot Token 和 Chat ID 寫進 `/home/trader/trader.env`（見第 3 步，同一個檔案）。2026-12-27 起測試網停用（Denny：只專注實盤）：`--mode testnet` 啟動後只閒置，不送單、不連幣安、不推 Telegram；測試網既有持倉和掛單不動。要恢復在 trader.env 設 `TRADER_TESTNET=1` 再重啟。實盤照舊。

**通知連到那張單（2026-12-27 起）**：和某一張單有關的通知（開倉、掛單、止盈、移止損、平倉、不做的原因、管理失敗），結尾的網址是 `https://dennyhty.github.io/denny-quant/#t=<持倉 id>`（持倉 id 例如 `LTCUSDT|2H|LONG|1798365600`，日線吞沒、新幣做空、下架做空後面多一段策略名）。網站打開時：訊號還在列表上就開那張訊號的圖表；訊號已經過期就顯示一張說明（已平倉結果只放 R、持倉中、不做的原因）；通知比網站早到、找不到時顯示「資料還沒更新」，每 30 秒重試。網址裡只有持倉 id，沒有金額。沒有特定一張單的通知（警報、啟動、幣種名單）仍連首頁。交易程式要更新並重啟才會用新網址；網站頁面的部分合併後就生效。
紀錄在 `/home/trader/denny-quant/trader_state/paper.json`。

## 3. 測試網

1. 到幣安合約測試網（testnet.binancefuture.com）登入，在 API Key 頁面建一組測試金鑰。這是假錢，和正式帳戶無關。
2. 在 VPS 上寫環境變數檔（只有 trader 帳號讀得到）：

```bash
cat > /home/trader/trader.env <<'EOF'
BINANCE_API_KEY=貼上測試網金鑰
BINANCE_API_SECRET=貼上測試網密鑰
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
EOF
chmod 600 /home/trader/trader.env && chown trader /home/trader/trader.env
systemctl stop binance-trader@paper
systemctl enable --now binance-trader@testnet
```

程式第一次下單時會自動把帳戶設成雙向持倉，每個幣設成逐倉。槓桿最多 5 倍，止損越遠越低（強平價至少在止損距離的 2 倍外），
而且不會高過這個幣其他還開著的單允許的倍數（槓桿是整個幣共用的）。逐倉有倉位時幣安不准調低槓桿（-4161），
這時沿用目前的槓桿照樣開倉，並推播警告。

強平價保護：進場成交後、以及每小時倉位比對時，程式會查每個倉位的強平價；若比這個幣這個方向最遠的止損還近（或不到止損價外 1%），
就用 `/fapi/v1/positionMargin` 補逐倉保證金，把強平價推到止損外 1%（多算 10% 抵消維持保證金），每次最多補 5 USDT
（`Config.margin_topup_cap`），補不夠會推播提醒；同一批單補到上限後不再重複補，同幣同向開了新的單才重新檢查。`--no-margin-topup` 可關掉。

## 4. 正式帳戶（測試網跑過再做）

1. 用專用的合約帳戶（可以的話開子帳戶），帳戶裡**不要有手動倉位**（不是程式開的倉位只提醒、不管理）。
2. 轉 300U 進合約帳戶（先小額，穩了再加）。
3. 查 VPS 的 IP（IPv4 和 IPv6 都查）：
   ```
   curl -4 -s ifconfig.me; echo; curl -6 -s ifconfig.me; echo
   ```
4. 建 API 金鑰：只勾「讀取」和「合約」，**不要勾提幣、萬能劃轉、現貨**；IP 限制填上一步的 IP。
5. 更新程式並重開測試網（測試網照舊讀 `trader.env`）：
   ```
   sudo -u trader bash -c 'cd /home/trader/denny-quant && git pull'
   sudo cp /home/trader/denny-quant/deploy/binance-trader.service /etc/systemd/system/binance-trader@.service
   sudo systemctl daemon-reload && sudo systemctl restart binance-trader@testnet
   ```
6. 實盤的金鑰另放一個檔（服務會在 `trader.env` 之後再讀 `trader-<模式>.env`，後面的蓋掉前面的）：
   ```
   sudo -u trader nano /home/trader/trader-live.env
   ```
   內容：`BINANCE_API_KEY=...`、`BINANCE_API_SECRET=...`、`TRADER_ALLOW_LIVE=1`，想限制動用的資金再加 `TRADER_MAX_EQUITY=300`
   （算倉位的權益最多當 300U；命令列 `--max-equity` 優先）。存檔後 `sudo chmod 600 /home/trader/trader-live.env`。
7. 上線前檢查（唯讀，不下單、不改設定、不推 Telegram）：
   ```
   sudo -u trader bash -c 'cd /home/trader/denny-quant && set -a && . ../trader.env && . ../trader-live.env && set +a && .venv/bin/python binance_trader.py --mode live --check'
   ```
   會列出權益、雙向持倉狀態、現有持倉和掛單、金鑰權限（能提幣或沒限制 IP 會大聲警告）、每筆風險約幾 U。有 `[警告]` 先處理再往下。
8. 啟動：`sudo systemctl enable --now binance-trader@live`。啟動時 Telegram 會推一則「幣安實盤啟動，權益…」。
9. 第一張單成交後，到幣安 App 確認這張單有 1 個止損 + 3 個止盈。

## 日常操作

| 要做的事 | 指令 |
| --- | --- |
| 暫停開新倉（已開的照常管理） | `touch /home/trader/denny-quant/trader_state/pause` |
| 只暫停實盤開新倉 | `touch /home/trader/denny-quant/trader_state/pause-live`（測試網用 `pause-testnet`；`pause` 則全部模式一起暫停） |
| 恢復 | `rm /home/trader/denny-quant/trader_state/pause`（或 `pause-live`） |
| 看紀錄 | `journalctl -u binance-trader@testnet -f`（實盤：`journalctl -u binance-trader@live -f`） |
| 更新程式 | `su - trader -c 'cd denny-quant && git pull'`，再 `systemctl restart binance-trader@testnet` |
| 檢查某個幣在程式和幣安上對不對得上（唯讀） | `su - trader -c 'cd denny-quant && set -a && . /home/trader/trader.env && set +a && .venv/bin/python deploy/trader_diag.py APTUSDT'` |
| 完全停止 | `systemctl stop binance-trader@testnet`（交易所上的止損止盈還在，倉位不會沒保護） |

## 規則

- （下面是維加斯的規則；日線吞沒見上一節。）進場：只做剛收盤那根的訊號，停機期間錯過的不補。同一個幣同一個週期一次一張；2H、4H 可以同時各一張（同方向也可以），
  在幣安上會合成同一個倉位，但每張單的止損、止盈各用自己的數量掛、各自管理。
- 每筆風險 0.3%（`--risk` 的預設，2026-11-20 起；VPS 上 systemd 另外寫的 `--risk` 會蓋掉預設）。最小下單量讓實際風險超過 1%（`--max-risk`）的訊號不做並推播原因。
- 流動性門檻（2026-11-17 起）：訊號當下近 30 天日均成交額（成交量 × 收盤價）低於 5,000 萬 U 的幣不做，推播原因（`--min-adv`，0 = 不設）。
  研究見 `reports/signals/report_vegas_improve_20261115.md`：這些幣扣成本後幾乎不賺，2026 年的虧損大多在這裡。網站的訊號照舊全部顯示。
- 掛單（2026-11-17 起，`--taker` 改回市價）：
  - 進場先在訊號收盤價掛只掛單（GTX）的限價單；10 分鐘內（`--entry-wait 600`）沒成交完就取消，剩下的改市價補上。
    價格已經比訊號價好、幣安拒絕只掛單時直接市價進場。限價單成交前沒有倉位，也還沒掛止損；成交後才照實際成交均價掛止損和止盈。
    部分成交時最多再等 60 秒（這段倉位還沒有止損），之後剩下的改市價、馬上掛止損。
    完全沒成交、市價又下不了（例如剩下的不到最小名目金額）就放棄這張，不記帳本。
  - 三個止盈改成掛在 TP 價的一般限價單（GTC）。全部成交才算觸及；部分成交時，等止損、超時平倉或出場時撤單，已成交的那部分照實際價格記帳。
  - 止損照舊是條件市價單（STOP_MARKET，標記價格觸發），一定會出場。
- 出場：止損 1.5 ATR；TP 1R / 3R / 5R 各平 1/4；TP1 後移到保本、TP2 後移到 TP1；TP3 後最後 1/4 用 3 ATR 追蹤
  （TP3 成交當下就從 TP3 價往回 3 ATR 起算，之後每根 K 線收盤更新，只往有利方向移，和回測一樣）；
  沒有時間上限：止損、止盈、追蹤止損之外不會因為持倉太久而平倉。價位以實際成交價為準，止損距離照訊號的比例。
- 回撤控制（預設關，Denny 2026-10-20 決定不限張數）：`--max-open 15` 同時最多 15 張；`--dd-half-r 20` 回撤 20R 後風險減半，回到新高才恢復。
  要開就改 `deploy/binance-trader.service` 的 `ExecStart` 加上這兩個參數。
- 止損掛不上就立刻市價平倉；連平倉都沒成功時，這張單留在記錄裡，幾秒後重試：先查上一張平倉單的結果，再補掛止損（補上就照原計畫繼續）或平掉；止損單不見了會自動補掛；不是這個程式開的倉位只提醒、不碰。
- 要移止損但價格已越過新價位時改市價平倉：平倉成功才撤舊止損（時間、EMA 出場也一樣）。平倉被拒（例如盤口太薄的 -4131）或只成交一部分時，止損留著或掛回去，
  約 5、10、20、40 秒後重試，之後每 60 秒一次；推播會寫明目前有沒有止損（2026-12-24 起，起因是測試網 UNI 有 5 分鐘沒止損）。
  這是照計畫出場，推播寫「價格已越過要移到的止損」；只有真的異常，或沒平完又沒有止損時，才寫「管理失敗」。
  測試網常見（成交價會瞬間跳動、標記價沒跟著動：限價止盈成交了，用標記價觸發的止損卻掛不上）。
- 撤舊止損失敗時，新止損已經記錄好，舊的列入待撤、幾秒後再撤，沒撤乾淨不結案。掛止損、止盈結果不明時先查單，不會重複掛。
- 止盈單不見、價格又已越過時市價平那一份：只成交一部分的話，沒平掉的併入剩下的倉位、止損一起保護（要全平的策略則繼續平完）；結果不明先查單。
- 進場只成交幾個最小單位、分不出止盈時市價平掉不做：沒平完的留在記錄裡、掛上止損，幾秒後繼續平，平完才放掉（不記帳本，推播會寫損益）。
- 限價止盈成交一部分後被取消，那部分只記一次再補掛剩下的。被幣安限流（418 / 429）不算止損被拒，舊止損留著下一輪再移。
- 要平倉時交易所上的倉位比記錄少（例如手動平過）：只平真正剩下的，少的照目前價格估算並推播；同幣同向另一張單的份不會動。
- 同幣同向兩張單時有個小縫：某張的 TP 成交到程式把止損數量改小之間（最多約 1～2 分鐘），若剛好打到止損，
  可能多平到另一張的一點點數量；止損成交後到程式取消它剩下的止盈之間也一樣。程式發現時會先記 TP 再記止損，
  比對交易所的合併倉位，真的多平了就從另一張單扣掉（照止損成交價記帳）、把它的止損數量改小，並推播。
  改小止損幾秒內就做，不等一般輪詢。剩下的數量不夠掛全部止盈時，先撤最遠的止盈，輪到它時再補掛。
- 下單不盲目重送：逾時或幣安 5xx 時先用 client id 查單，查得到就當作已下單，查無此單才重送。
  進場單查也查不出結果時推播「下單結果不明」（含幣名、方向、client id），之後每輪用 client id 繼續查：
  查到就接手（已成交的補止損和止盈，還掛著的照限價進場繼續等），確定沒下成才放掉。進場的市價單結果不明時只查不重送
  （成交過的 client id 幣安允許再用，重送會買兩次）。
- 下單回 HTTP 200 但內容讀不出來（空的、HTML、被截斷）也算結果不明：先用 client id 查單；市價單、限價單查無此單也不重送，
  只有條件單（止損）會馬上重送（重複的 id 幣安會擋）。查單、撤單的 200 讀不出來當成沒有回應，下一輪再查。
- 進場單送出 10 分鐘還查不出結果就推播（含幣名、client id），之後每小時一次，只提醒不動作；結果不明的進場單也占 `--max-open` 的名額。
- 限價進場單查無此單（-2013），已經超過 3 天、不在掛單清單、交易所倉位和其他單的記錄剛好對得上時，當作「已取消、沒成交」放掉；對不上就留著並推播。
- 進場單送出前先在狀態檔記一筆「進場中」（`entering`），結果確定後拿掉。程式在進場途中被停掉（例如更新重啟），
  重啟後用 client id 查回來接手，不會把同一個訊號再買一次。剛送出 30 秒內查無此單先不下結論。
- 每個下單、撤單請求送出前先存檔：「要平倉」「要掛新止損」的記號重啟後還在，會先查上一張的結果，不重送。
- 止損觸發後查它送出的市價單實際成交多少：盤口太薄沒平完、交易所上還有這張單的數量時，只記成交的部分，
  剩下的重新掛止損（價格已越過就市價平）。
- 撤止損（出場、移止損）後看它的最後狀態：撤之前剛好成交的話是多平，下一輪對合併倉位、從同方向另一張單扣。
- 每小時比對也會提醒「交易所比記錄少」（手動平過、被多平），只提醒、不自動改記錄。
- 每小時比對一次幣安倉位（一個請求），比程式記錄多就提醒，同一個差異只提醒一次。
- 帳本（狀態檔的 ledger）：平倉時用這張單自己的訂單成交明細算損益、扣實際手續費（`pnl_source: fills`，另存估算值 `pnl_est`）；
  對不上（例如多平到另一張單、手續費用 BNB 付、查詢失敗、舊的單沒有訂單 id）就用觸發價和 0.05% 手續費估算（`pnl_source: estimate`）。
  兩種都沒算資金費。
- 打幣安 API 的頻率：持倉管理每 60 秒一輪（`--poll`），掛單一輪只用一個請求列出所有幣的條件單；紙上交易每張單每 5 分鐘才重算一次，
  收盤後的掃描比測試網晚 75 秒（`--scan-delay`），兩個服務不會在同一秒一起抓 K 線。要更省就把 `--poll` 調大，止損、止盈都掛在交易所上，不受影響。

## 日線吞沒 engulf_1d（2026-11-23 起）

第二個策略，和維加斯同一個程式、同一組幣（市值前 100 名）、同樣的 `--risk`（每筆風險）、倉位大小、槓桿規則（≤ min(5, 1/(2×止損%))）、
`--max-risk`、`--max-equity`、pause 檔。規則和 `research/threads_strategies.py` 的 `engulf_1D_cross5_half_atr|tp1|all` 一致：

- **訊號**：幣安日線（UTC 00:00 開盤），收盤後 15 秒掃描。EMA8、EMA20、ATR(14) 用日線收盤算。做空：EMA8 < EMA20、前 5 根（i-5..i-1）
  至少有一根 EMA8 ≥ EMA20、剛收盤是看跌吞沒（前紅後黑、開 ≥ 前收 ×0.9995、收 < 前開）；做多反過來。ATR 算不出來不做。
- **進場**：**GTC 限價單掛在吞沒 K 實體中點** `(開+收)/2`，有效到訊號收盤後 3 天（之後 3 根日線）。**沒成交就取消，不追市價**；
  成交前沒有倉位、沒有止損。成交（整張或部分）後才掛止損和止盈。部分成交時，最多再等 60 秒（這段沒有止損），之後取消剩下的、
  只留已成交的部分（數量太少就平掉不做）；到期時有部分成交也一樣只留已成交的。
- **止損**：從掛單價算 1.5 × ATR（訊號那根的 ATR），條件市價單（STOP_MARKET）。**止盈**：一個，1R 全平（限價單，`--taker` 時是條件市價單）。
  沒有保本移動、沒有追蹤止損。
- **時間出場**：成交那根日線之後第 60 根收盤（成交日 + 61 天的 00:00 UTC）還沒出場，撤掉止損止盈、市價平倉。
- **一幣一張**：同一個幣已有日線吞沒的單或掛單，新的日線吞沒訊號不做（推播原因）。和維加斯互不影響：同幣同向可以兩邊都有單，
  在幣安上合成同一個倉位，止損、止盈各用自己的數量，每小時的倉位比對把兩邊加總。
- **沒有成交額門檻**：`--min-adv`（預設 3,000 萬 U）只管維加斯；日線吞沒用 `--engulf-min-adv`（預設 0 = 不設）。
- **開關**：`--no-engulf` 關掉（已掛的單、已開的倉照常管理到結束）。
- **狀態檔**：單的 id 是 `幣|1D|方向|訊號時間|engulf_1d`、client id 開頭是 `g1D…`（維加斯是 `v2H…`／`v4H…`），單裡有 `strategy` 欄；
  `processed` 多一個 `engulf_1d|1D`。舊狀態檔（沒有 `strategy` 欄）照常讀，那些單都是維加斯。平倉紀錄（ledger）、
  `deploy/trader_feed.py` 的輸出、`research/trader_report.py` 都帶 `strategy`（舊紀錄預設 `vegas_trend`），報告會分策略列；
  降級提醒（比回測基準低）只看維加斯。
- **Telegram**：訊息用「日線吞沒」取代週期，例如「X/USDT 日線吞沒 做空訊號 @ 100，已掛限價單 …，3 天內沒成交就取消」、
  「X/USDT 日線吞沒 做空：進場 … @ …」、「…：持倉已滿 60 根 K 線，已市價平倉」。
- **紙上交易**：PaperBroker 用同一個 tracker 模擬：3 根內價格碰到掛單價才成交（成交那根只算止損）→ 1R / 止損 / 60 根收盤平倉。
- **網站**：訊號頁策略名「日線 EMA8/20 吞沒」；卡片顯示掛單價、止損、1R 止盈和「掛單在吞沒 K 實體一半，3 天內沒成交就取消」。
  掛單中算「進行中」（狀態「掛單中（未成交）」，沒有損益），3 天沒成交變「未成交，已取消」（不算交易、不進勝率）。
  績效和研究分頁沒有日線吞沒的回測頁，績效頁的持倉和平倉表會多一個「日線吞沒」標籤。

更新方式和維加斯一樣（見下面「日常操作」）；沒有新的環境變數。想只在測試網跑、實盤先不做，在 `deploy/binance-trader.service` 的
`ExecStart` 後面加 `--no-engulf`（要分模式的話，可以另外放 `/etc/systemd/system/binance-trader@live.service.d/override.conf`）。

## 新幣做空 new_listing（2026-12-23 起）

第三個策略，用同樣的 `--risk`、`--max-risk`、`--max-equity`、pause 檔。程式在 `denny_quant/signals/new_listing.py`：

- **訊號**：每根 4H 收盤後看正式站 exchangeInfo，4 天內上架、`contractType=PERPETUAL`、`underlyingType=COIN`、交易中的 USDT 合約，
  K 線剛好收完第 6 根（滿 1 天）就做空。不看市值前 100 名、成交額、資金費率。美股、ETF、商品合約不做；欄位缺了也不做。
- **進場**：市價（不掛限價單，和回測一樣收盤就進）。收盤後超過 30 分鐘才掃到（重啟、斷線）就不追，推播原因。
- **出場**：止損 = 成交價 +30%（條件市價單）；止盈 = 成交價 −30% 全部平倉（限價單）；兩張都在成交後馬上掛在幣安。
  止損掛不上就立刻平倉。進場後 7 天整還沒出場，撤單、市價平倉。
- **槓桿**：現有規則「槓桿 ≤ 1/(2×止損%)」算出來是 1 倍逐倉，保證金約等於整張名目金額。
- **倉位**：500 U、0.3% 風險時名目約 5 U，剛好在最小名目金額，所以最小名目金額多留 5%（約 5.3 U，風險約 0.31%）；超過 `--max-risk` 就不做。
- **下單規格**：新幣是程式啟動後才上架的，開倉前會重抓一次下單交易所的規格。測試網常常沒有新幣，會推播「沒有這個合約」。
- **開關**：`--no-new-listing`（已開的倉照常管理到結束）。
- **狀態檔**：id 結尾是 `|new_listing`、client id 開頭 `n4H…`、`processed` 多一個 `new_listing|4H`。第一次啟動只記時間，下一根 4H 收盤才開始做。
- **看目前有哪些新幣**（只讀公開行情、不下單）：`.venv/bin/python -m denny_quant.signals.new_listing`。
- **影子紀錄**：網站部署時 `new_listing_shadow.py` 用同一套規則和估計成本記帳（`data/shadow/new_listing.json`），用來對照實盤成交。

## 下架做空 delist_short（2026-12-23 起）

第四個策略，用同樣的 `--risk`、`--max-risk`、`--max-equity`、pause 檔。規則在 `denny_quant/signals/delist_short.py`（影子紀錄也用這份）：

- **訊號**：每 60 秒讀一次幣安公告清單（`www.binance.com` 公開資料，不用金鑰；VPS 2026-12-23 確認讀得到）。只認標題完全符合
  「Binance Will Delist A, B on 日期」的現貨下架公告，內文也要有每個幣的「(代號)」和「停止所有交易對」那句。對不上就不猜、不開倉，推播請你自己看。
- **只做新公告、每個幣一次**：第一次啟動的時間記在狀態檔 `delist.since`，更早的公告一律不做；處理過的公告和幣記在 `delist.done`、`delist.seen`，
  **下單前就先存檔**，重啟、重發公告都不會再做一次（開倉失敗也不重試，會推播）。公告後超過 60 分鐘才處理到就不追。
- **不做**：公告支援換幣／改名、合約 30 天內已先公告下架、公告寫明已禁止開新倉、合約不是交易中的加密幣永續、下單的交易所沒有這個合約（測試網常見）、
  離最晚平倉時間不到 1 小時。不看市值前 100 名、成交額、資金費率。
- **進場**：公告滿 5 分鐘市價做空。1 倍逐倉，最小名目金額多留 5%（和新幣做空一樣，500 U、0.3% 風險時名目約 5 U）。
- **出場**：止損 = 成交價 +30%（成交後馬上掛在幣安，掛不上就立刻平倉）；**沒有止盈**（和回測一樣）；最晚在進場後 7 天或合約結算前 1 小時市價平倉，取早的。
  結算時間看公告內文和 exchangeInfo 的 `deliveryDate`，持倉期間每 10 分鐘重查，只會往前改。
- **同一個幣已經有別的單**：各自獨立，用自己的數量和止損；同方向在幣安上會合成一個倉位（和維加斯 2H、4H 一樣）。
- **公告讀不到或格式變了**：不開倉，持續超過 10 分鐘推播警報，恢復時再推一次；其他策略和已開的倉位不受影響。
- **開關**：`--no-delist-short`（已開的倉照常管理到結束，結算時間也照常重查）。紙上交易不做。
- **狀態檔**：id 結尾是 `|delist_short`、client id 開頭 `d4H…`（4H 只是紀錄用的欄位）。
- **部署後確認**：`journalctl -u binance-trader@live | grep 下架公告讀取正常`，啟動後約一分鐘內會印一行。
- **看最近的公告和程式會怎麼判讀**（只讀公開資料、不下單）：`.venv/bin/python -m denny_quant.signals.delist_short`。
- **影子紀錄**：`delist_shadow.py`（`data/shadow/delist.json`）照樣每次網站部署時更新，用來對照實盤成交。

## Upbit 開盤做空 upbit_listing（2026-12-29 寫好，部署由 Denny 決定）

第五個策略，用同樣的 `--risk`、`--max-risk`、`--max-equity`、pause 檔。規則在 `denny_quant/signals/upbit_listing.py`，來自事先登記的 K1
（`prereg_upbit_listing_20261229.md`，結果 `reports/signals/report_events_xsec_20261229.md`）。照事先登記的舊門檻**沒有通過**（t 2.62，門檻 2.69，14 組裡最好的）。Denny 2026-12-29 把過關門檻改成新規則（放錯機率上限 2.5%）；照新規則 K1 勉強過關（照舊規則 t 2.62 < 2.69 不過），所以不算例外；`n_trials` 照回測已記，這裡不再加。

- **訊號**：每 60 秒讀一次 Upbit `api.upbit.com/v1/market/all`（公開資料，不用金鑰）。**第一次啟動時已經存在的市場一律不做**（記在狀態檔 `upbit.known`），
  之後新出現的韓元（KRW）市場才算事件。事件時間 T0 = 該市場第一根 1 分 K（`/v1/candles/minutes/1` 往前翻頁）。
- **進場**：T0 + 60 分鐘市價做空（程式準時醒來）。超過 T0 + 90 分鐘才處理到（例如程式剛好掛掉）就不追。1 倍逐倉，最小名目金額多留 5%。
- **出場**：止損 = 成交價 +30%；沒有止盈；進場後 7 天，或合約結算前 1 小時，取早的市價平倉（持倉期間每 10 分鐘重查結算時間，和下架做空共用）。
- **條件**（和回測一樣）：幣安有該幣的加密幣 USDT 永續（X、1000X、1000000X）且上架滿 14 天、不是穩定幣或包裝幣、T0 前 30 天內沒有幣安現貨下架公告、
  離最晚平倉時間至少 2 小時、每個合約只做一次。
- **Upbit 讀不到或格式不對**：不開倉，超過 10 分鐘推播警報，恢復再推一次；其他策略和已開的倉位不受影響。事件落在中斷期間、之後才讀到的，過了追單期限就放棄（不補單）。
- **幣安下架公告讀不到**（要靠它檢查「前 30 天有沒有下架公告」）：不開倉，追單期限內每分鐘重試；清單沒有涵蓋到 T0 前 30 天也不做。
- **同一個幣已經有別的單**（維加斯、新幣做空、下架做空）：各自獨立，用自己的數量和止損；同方向在幣安上會合成一個倉位。
- **已知限制**：Upbit 偶爾會先把市場列在清單上、過一陣子才開始成交，T0 以第一根 K 線為準；Upbit 若對 VPS 的 IP 擋掉（HTTP 403／451），整個策略就不會動，只會有警報。
  市場被下架又重新上架的幣，第一根 K 線很舊，算「太晚」不做。
- **開關**：`--no-upbit-short`（已開的倉照常管理到結束）。紙上交易不做。
- **狀態檔**：id 結尾是 `|upbit_listing`、client id 開頭 `u4H…`。
- **部署前確認**（只讀、不下單）：在 VPS 跑 `.venv/bin/python -m denny_quant.signals.upbit_listing`，要印出「Upbit 讀得到：N 個韓元市場」。
  部署後：`journalctl -u binance-trader@live | grep "Upbit 市場清單讀取正常"`。
- **還原**：給服務加 `--no-upbit-short` 後重啟；或 revert 這個 PR 再 pull + 重啟。已開的倉不會被動到。

## 止盈單被幣安縮小（2026-12-23 修正）

同幣同向有兩張單時，平倉掛單加起來會超過合併倉位，幣安可能把止盈單自動取消或縮小。縮小後成交的單狀態一樣是 `FILLED`，
但成交量比原本掛的少。程式現在用實際成交量（`executedQty`）記帳：差額在價格已越過止盈價時市價補平，否則用原價補掛，並推播「TP… 只成交 …」。

## 警報、心跳、狀態檔備份

- **警報（Telegram）**：持倉管理（被幣安 418 封鎖、或連續失敗）或整個迴圈連續失敗超過 10 分鐘，推**一次**警報，
  內容有原因，被封時有解封時間（UTC）；恢復時推一次「已恢復」和中斷多久。同一段中斷不重複推，10 分鐘內恢復不推。
  Telegram 不在幣安上，被封期間照樣送得出去。掃描時有幣抓不到 K 線（補抓一次後仍失敗）也會推一次，列出數量和最多 5 個幣名；
  這根照樣記成已處理，不會重掃。
- **推播不擋交易**：訊息先放進佇列，由背景執行緒照順序送；程式結束（`--once`、systemd 停止）前最多等 30 秒送完。
- **心跳**：每輪寫 `trader_state/<mode>.heartbeat.json`（`last_loop`、`last_manage_ok`、`problem`，毫秒時間戳；
  `stream` 是即時推送的狀態、`stream_last_event` 是最後一個推播事件的時間，見下一節）。
  `deploy/trader_feed.py` 把它放進每個 book 的 `heartbeat`（沒有檔案就是 `null`），績效頁顯示「交易程式最後回報」，
  比 feed 產生時間晚 10 分鐘以上或有問題時變警示色。
- **狀態檔備份**：每天（UTC）第一次存檔時寫 `<mode>.json.bak-YYYYMMDD`，留最近 7 份。存檔前先 fsync 暫存檔再改名；內容沒變就不重寫。
- **狀態檔壞了怎麼辦**：
  - 啟動時程式會把壞檔改名成 `<mode>.json.corrupt-時間`（留著查原因），改用最新能讀的備份，並推播告訴你。
    備份是那天第一次存檔的內容，之後開、平的倉可能不在裡面：**馬上到幣安核對倉位**，缺的手動補進狀態檔（先停服務）。
  - 正式檔不見了、但備份還在：同樣改用備份並推播。**真的要清空重來，備份 `<mode>.json.bak-*` 要一起移走。**
  - 用備份開始之後，還原時間以前的訊號再出現時先問交易所：進場單還掛著就接手；已經送過，或倉位比記錄多，就不開倉並推播；
    查不到結果就先不開，下一輪再查。
  - 存檔失敗（磁碟滿）時照樣管理每一張持倉，不開新倉；連續超過 10 分鐘推警報。
  - 壞檔又沒有能用的備份時，程式推播一次後結束（原檔不動），不會用空狀態開始（否則已開的倉位沒人管，只剩交易所上的止損止盈）。
    處理：停服務 → 從別處還原或手動修好 JSON → 刪掉 `<mode>.json.alerted` → 重開。

## 即時推送（帳戶 websocket）

測試網和實盤會連幣安的 user data stream。成交、止損止盈觸發、倉位變動時幣安會推事件，程式收到就**馬上跑一輪平常的持倉管理**
（等 1 秒把同一批事件合成一輪，兩輪之間至少隔 3 秒）。推播只決定「什麼時候查」：成交、數量、損益照舊全部用 REST 查，
所以推播漏了、晚了、格式改了都不會記錯帳。

- **輪詢照樣是保險**：推送正常時每 300 秒（`--poll-stream`）還是會輪詢一次；推送不正常時照舊每 60 秒（`--poll`）。
  收盤掃描照樣準時（收盤 + `--scan-delay`）。
- **怎樣才算正常**：連著，而且這個網址**收過**訂單 / 條件單 / 帳戶事件（ORDER_TRADE_UPDATE、ALGO_UPDATE、ACCOUNT_UPDATE）。
  只連上不算：舊網址可能連得上卻什麼都不推，和「帳戶剛好沒事」分不出來。所以剛啟動、還沒有任何成交或掛單前都是 60 秒輪詢，
  程式第一次開倉、掛單之後才會切到 300 秒。
- **關掉**：加 `--no-stream`（改 `deploy/binance-trader.service` 的 `ExecStart`），就和以前一樣只輪詢。
- **網址**：幣安 2026 年改了網址格式，細節沒能確認，預設依序試
  `wss://fstream.binance.com/private/ws?listenKey={listenKey}&events=ORDER_TRADE_UPDATE/ACCOUNT_UPDATE/ALGO_UPDATE`
  和舊的 `wss://fstream.binance.com/ws/{listenKey}`（測試網是 `fstream.binancefuture.com`）。連不上或一連上就斷會換下一個。
  要換網址就在 `trader.env` 加 `BINANCE_WS_URL=範本1,範本2`（逗號分隔，每個都要有 `{listenKey}`）。
- **安裝**：要 `websocket-client` 套件。更新程式後在 venv 裡跑一次
  `su - trader -c 'cd denny-quant && .venv/bin/pip install -r requirements.txt'` 再重開服務。
  沒裝也不會當掉：紀錄印一行「沒有安裝 websocket-client，即時推送關閉」，照舊輪詢。
- **listenKey**：程式自己申請、每 30 分鐘延長，被幣安 418 封鎖期間不送；連滿 23 小時主動重連（幣安 24 小時會切斷）；
  斷線後重連（等 1、2、4…最多 60 秒）。listenKey 等於帳戶推播的鑰匙，紀錄裡一律顯示成 `***`。

**怎麼看有沒有在動**：

- 紀錄（`journalctl -u binance-trader@testnet -f`）：`即時推送已連線（範本 #0：…）` → 第一次有事件時
  `即時推送確認可用：範本 #0 收到 ORDER_TRADE_UPDATE`；斷線時 `即時推送斷線：…原因`（同樣的原因只印一次）。
- 心跳檔的 `stream`：`healthy`（正常，300 秒輪詢）、`connected`（連著但還沒收過事件，60 秒輪詢）、
  `down`（斷線重連中，60 秒輪詢）、`off`（`--no-stream`、紙上交易或沒裝套件）。
- Telegram：啟動後第一次確認可用推一次「即時推送已啟用…」；確認過之後斷超過 10 分鐘推一次警報、恢復推一次，重連不洗版。
