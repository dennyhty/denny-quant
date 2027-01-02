/* 「績效」和「策略研究」兩個分頁。訊號分頁在 app.js，這裡只負責切換分頁和這兩頁的內容。
 * 績效：幣安自動交易的實際紀錄（data/trader.json，VPS 每 15 分鐘經由網站更新帶過來）
 *       + 維加斯實盤規則回測（perf/vegas_backtest.json，research/site_performance.py 產生）。
 * 研究：perf/research.json 的報告索引，點進去讀 reports/*.md 原文。 */
"use strict";

(function () {
  const $id = (id) => document.getElementById(id);
  const h = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const num = (x, d = 2) => (x == null || !isFinite(x) ? "—" : Number(x).toFixed(d));
  const sgn = (x, d = 2, unit = "") => (x == null || !isFinite(x) ? "—" : `${x >= 0 ? "+" : ""}${Number(x).toFixed(d)}${unit}`);
  /** 價格：6 位有效數字（止損是算出來的，原樣印會像 1544.267367）。 */
  const px = (x) => (x == null || !isFinite(x) ? "—" : String(Number(Number(x).toPrecision(6))));
  const pctOf = (x, d = 1) => (x == null ? "—" : `${(x * 100).toFixed(d)}%`);
  const cls = (x) => (x == null ? "" : x > 0 ? "up" : x < 0 ? "down" : "");
  const TZ = Intl.DateTimeFormat().resolvedOptions().timeZone || "Asia/Taipei";   // 依瀏覽器時區
  const tw = (ms) => new Intl.DateTimeFormat("zh-TW", { timeZone: TZ, month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit", hour12: false }).format(new Date(ms));
  const twDate = (ms) => new Intl.DateTimeFormat("sv-SE", { timeZone: TZ }).format(new Date(ms));
  const coin = (sym) => String(sym).replace(/USDT$/, "");
  const sideTag = (s) => `<span class="side ${s}">${s === "LONG" ? "做多" : "做空"}</span>`;
  const store = (k, v) => { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch { return null; } };

  const MODE_LABEL = { live: "實盤" };
  const STATUS_CLASS = { live: "st-live", observe: "st-observe", keep: "st-keep", pending: "st-pending", rejected: "st-rejected", info: "st-info" };

  let page = "signals";
  let bt = null, bt2 = null, bt3 = null, bt4 = null, bt5 = null, trader = null, research = null;
  let book = store("perf-book") || "4H+2H";
  let curveMode = store("perf-curve") || "simple";
  let mode = store("perf-mode") || null;
  let charts = [];

  async function getJson(path) {
    const r = await fetch(`${path}${path.includes("?") ? "&" : "?"}t=${Date.now()}`, { cache: "no-store" });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.json();
  }

  // ---------- 分頁 ----------
  function route() {
    const hs = location.hash;
    const next = hs.startsWith("#perf") ? "perf" : hs.startsWith("#research") ? "research" : hs.startsWith("#factors") ? "factors" : "signals";
    page = next;
    document.body.classList.toggle("page-other", next !== "signals");
    $id("perf-view").classList.toggle("hidden", next !== "perf");
    $id("research-view").classList.toggle("hidden", next !== "research");
    $id("factors-view").classList.toggle("hidden", next !== "factors");
    document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.page === next));
    if (next === "perf") { $id("subtitle").textContent = "績效"; renderPerf(); }
    else if (next === "factors") { $id("subtitle").textContent = "多因子"; renderFactors(); }
    else if (next === "research") {
      const m = hs.match(/^#research\/(.+)$/);
      $id("subtitle").textContent = "策略研究";
      if (m) renderReport(decodeURIComponent(m[1])); else renderResearch();
    } else if (!document.getElementById("detail-view").classList.contains("hidden")) {
      $id("subtitle").textContent = "訊號圖表";
    } else {
      $id("subtitle").textContent = "訊號列表";
    }
  }

  // ---------- 圖表工具 ----------
  function dropCharts() { charts.forEach((c) => c.remove()); charts = []; }
  function lineChart(el, opts = {}) {
    const c = LightweightCharts.createChart(el, {
      height: el.clientHeight || opts.height || 240,
      layout: { background: { color: "#171a21" }, textColor: "#8a91a0", fontSize: 11 },
      grid: { vertLines: { color: "#1e222b" }, horzLines: { color: "#1e222b" } },
      rightPriceScale: { borderColor: "#262b36", mode: opts.log ? LightweightCharts.PriceScaleMode.Logarithmic : 0 },
      timeScale: { borderColor: "#262b36", minBarSpacing: 0.01 },
      crosshair: { mode: 0 },
      handleScroll: { vertTouchDrag: false }, handleScale: { axisPressedMouseMove: { price: false } },
      localization: { locale: "zh-TW", priceFormatter: opts.fmt || ((v) => v.toFixed(1)) },
    });
    charts.push(c);
    return c;
  }
  const fit = (c) => c.timeScale().fitContent();
  window.addEventListener("resize", () => charts.forEach((c) => {
    const el = c.chartElement().parentElement;
    if (el) c.applyOptions({ width: el.clientWidth });
  }));

  function tiles(list) {
    return `<div class="kpis">${list.map(([k, v, c, sub]) =>
      `<div><span>${h(k)}</span><b class="num ${c || ""}">${v}</b>${sub ? `<i>${sub}</i>` : ""}</div>`).join("")}</div>`;
  }

  // ---------- 績效 ----------
  async function renderPerf() {
    const el = $id("perf-view");
    if (!bt || !trader) {
      el.innerHTML = `<div class="empty">讀取中…</div>`;
      const [b, t, g, n, dl, ub] = await Promise.allSettled([getJson("perf/vegas_backtest.json"), getJson("data/trader.json"),
        getJson("perf/engulf_backtest.json"), getJson("perf/new_listing_backtest.json"), getJson("perf/delist_backtest.json"), getJson("perf/upbit_backtest.json")]);
      bt = b.status === "fulfilled" ? b.value : { error: b.reason?.message };
      bt2 = g.status === "fulfilled" ? g.value : { error: g.reason?.message };
      bt3 = n.status === "fulfilled" ? n.value : { error: n.reason?.message };
      bt4 = dl.status === "fulfilled" ? dl.value : { error: dl.reason?.message };
      bt5 = ub.status === "fulfilled" ? ub.value : { error: ub.reason?.message };
      trader = t.status === "fulfilled" ? t.value : { books: {} };
      if (page !== "perf") return;
    }
    dropCharts();
    const hs = location.hash;
    el.innerHTML = `
      <div class="seg" id="perf-sec">
        <a href="#perf" class="${hs.startsWith("#perf/bt") ? "" : "on"}">幣安自動交易</a>
        <a href="#perf/bt" class="${hs === "#perf/bt" ? "on" : ""}">維加斯回測</a>
        <a href="#perf/bt-engulf" class="${hs === "#perf/bt-engulf" ? "on" : ""}">日線吞沒回測</a>
        <a href="#perf/bt-new" class="${hs === "#perf/bt-new" ? "on" : ""}">新幣做空回測</a>
        <a href="#perf/bt-delist" class="${hs === "#perf/bt-delist" ? "on" : ""}">下架做空回測</a>
        <a href="#perf/bt-upbit" class="${hs === "#perf/bt-upbit" ? "on" : ""}">Upbit 開盤做空回測</a>
      </div>
      <div id="perf-body"></div>`;
    if (hs === "#perf/bt") renderBacktest($id("perf-body"), bt);
    else if (hs === "#perf/bt-engulf") renderBacktest($id("perf-body"), bt2, "engulf");
    else if (hs === "#perf/bt-new") renderBacktest($id("perf-body"), bt3, "new");
    else if (hs === "#perf/bt-delist") renderBacktest($id("perf-body"), bt4, "delist");
    else if (hs === "#perf/bt-upbit") renderBacktest($id("perf-body"), bt5, "upbit");
    else renderTrader($id("perf-body"));
  }

  // 幣安自動交易
  function traderStats(ledger) {
    const r = ledger.map((x) => x.r || 0);
    const wins = r.filter((x) => x > 0), losses = r.filter((x) => x <= 0);
    let cum = 0, peak = 0, dd = 0;
    for (const x of r) { cum += x; peak = Math.max(peak, cum); dd = Math.min(dd, cum - peak); }
    const sl = losses.reduce((a, b) => a + b, 0);
    return {
      n: r.length, win: r.length ? wins.length / r.length : null, avg: r.length ? cum / r.length : null, total: cum,
      pf: sl < 0 ? wins.reduce((a, b) => a + b, 0) / -sl : null, dd,
    };
  }

  function renderTrader(el) {
    const books = trader.books || {};
    // 網站只顯示實盤（Denny 2026-12-27：測試網、紙上交易的紀錄 VPS 上照樣保留，網站不顯示）
    const modes = ["live"].filter((m) => books[m]);
    if (!modes.length) {
      el.innerHTML = `<div class="panel">
        <h3>還沒有自動交易紀錄</h3>
        <p class="muted">VPS 上的自動交易程式（binance-trader@live）把紀錄存在 VPS 上，網站要經由
        <code>deploy/trader_feed.py</code> 才拿得到。照 <code>docs/website.md</code> 在 VPS 開好 feed、把網址存成
        GitHub secret <code>TRADER_FEED_URL</code> 後，下一次網站更新（每 15 分鐘）這裡就會出現實際成交、持倉和資金曲線。</p>
      </div>`;
      return;
    }
    if (!modes.includes(mode)) mode = modes[0];
    const b = books[mode];
    const ledger = [...(b.ledger || [])].sort((x, y) => x.closed - y.closed);
    const st = traderStats(ledger);
    const open = b.positions || [];
    const openR = open.reduce((a, p) => a + (p.r_est || 0), 0);
    // 各策略分開和自己的回測比：全部混在一起和維加斯回測比會誤導（日線吞沒、新幣做空、下架做空的回測數字都不一樣）
    const refOf = (d, k) => (d && d.books && d.books[k] ? d.books[k].metrics : null);
    const STRATS = [["vegas_trend", "維加斯 2H + 4H", refOf(bt, "4H+2H"), "#perf/bt"], ["engulf_1d", "日線吞沒", refOf(bt2, "1D"), "#perf/bt-engulf"],
      ["new_listing", "新幣做空", refOf(bt3, "new_listing"), "#perf/bt-new"], ["delist_short", "下架做空", refOf(bt4, "delist_short"), "#perf/bt-delist"], ["upbit_listing", "Upbit 開盤做空", refOf(bt5, "upbit_listing"), "#perf/bt-upbit"]];
    const of = (list, name) => list.filter((x) => (x.strategy || "vegas_trend") === name);
    const stratRows = STRATS.map(([name, title, ref, link]) => {
      const s2 = traderStats(of(ledger, name)), held = of(open, name);
      return `<tr><td><a href="${link}">${h(title)}</a></td><td class="num">${s2.n}</td><td class="num">${s2.n ? pctOf(s2.win, 0) : "—"}</td>
        <td class="num ${s2.n ? cls(s2.avg) : ""}">${s2.n ? sgn(s2.avg, 3, "R") : "—"}</td><td class="num hide-sm ${s2.n ? cls(s2.total) : ""}">${s2.n ? sgn(s2.total, 2, "R") : "—"}</td>
        <td class="num">${held.length}</td><td class="num muted hide-sm">${ref ? pctOf(ref.win_rate, 0) : "—"}</td><td class="num muted">${ref ? sgn(ref.avg_r, 3, "R") : "—"}</td></tr>`;
    }).join("");
    const lastScan = Math.max(0, ...Object.values(b.processed || {}));
    const stale = Date.now() - (b.updated || 0) > 3 * 3600e3;
    // 心跳：和 feed 產生的時間比（網站資料每 15 分鐘才更新，和現在比一定過期）；超過 10 分鐘或程式回報有問題就警示
    const hb = b.heartbeat;
    const hbBad = hb && (!hb.last_loop || (trader.generated || Date.now()) - hb.last_loop > 600e3 || hb.problem);
    const hbText = hb ? `<span class="${hbBad ? "chip warn-chip" : ""}">交易程式最後回報：${hb.last_loop ? tw(hb.last_loop) : "—"}${hb.problem ? "（" + h(hb.problem) + "）" : ""}</span>` : "";
    el.innerHTML = `
      <div class="panel">
        <div class="row-between"><h3>幣安${MODE_LABEL[mode]}</h3>
          <span class="chip ${stale ? "warn-chip" : ""}">${stale ? "紀錄超過 3 小時沒更新" : "運作中"}${b.paused ? "・已暫停開新倉" : ""}</span></div>
        <p class="muted">紀錄更新 ${b.updated ? tw(b.updated) : "—"}・最後掃描的 K 線收盤 ${lastScan ? tw(lastScan) : "—"}（你的時區）${hbText ? "・" + hbText : ""}</p>
        ${tiles([
          ["已平倉", `${st.n} 筆`],
          ["勝率", pctOf(st.win)],
          ["平均每筆", sgn(st.avg, 3, "R"), cls(st.avg)],
          ["累計", sgn(st.total, 2, "R"), cls(st.total)],
          ["獲利因子", num(st.pf)],
          ["最大回撤", sgn(st.dd, 2, "R"), cls(st.dd)],
          ["持倉", `${open.length} 張`],
          ["持倉浮動（估）", sgn(openR, 2, "R"), cls(openR)],
        ])}
        ${st.n < 30 ? `<p class="warn">只有 ${st.n} 筆，勝率和平均 R 的誤差很大（100 筆時平均 R 的誤差約 ±0.15R），先看有沒有照規則執行，不要急著和回測比高低。</p>` : ""}
      </div>
      <div class="panel"><h3>各策略：實盤對回測</h3>
        <div class="tbl"><table><thead><tr><th>策略</th><th class="num">已平倉</th><th class="num">勝率</th><th class="num">每筆</th><th class="num hide-sm">累計</th>
          <th class="num">持倉</th><th class="num hide-sm">回測勝率</th><th class="num">回測每筆</th></tr></thead><tbody>${stratRows}</tbody></table></div>
        <p class="muted">上面的總計是所有策略合在一起。每個策略的筆數都還少，和回測差一些是正常的；點策略名稱看它的回測。</p></div>
      <div class="panel"><h3>累計 R（已平倉）</h3><div id="tr-curve" class="chart-box"></div>
        ${ledger.length ? "" : `<p class="muted">還沒有平倉的單。</p>`}</div>
      <div class="panel"><h3>目前持倉</h3>${openTable(open)}</div>
      <div class="panel"><h3>最近平倉</h3>${closedTable(ledger.slice(-30).reverse())}</div>
      ${costPanel(ledger)}`;
    el.querySelectorAll("[data-mode]").forEach((x) => x.addEventListener("click", () => { mode = x.dataset.mode; store("perf-mode", mode); renderPerf(); }));
    if (ledger.length) {
      const c = lineChart($id("tr-curve"), { height: 200, fmt: (v) => v.toFixed(2) });
      let cum = 0;
      const pts = [];
      for (const x of ledger) {
        cum += x.r || 0;
        const t = Math.floor(x.closed / 1000);
        if (pts.length && pts[pts.length - 1].time >= t) pts[pts.length - 1].value = cum; else pts.push({ time: t, value: cum });
      }
      c.addBaselineSeries({ baseValue: { type: "price", price: 0 }, lineWidth: 2, priceLineVisible: false,
        topLineColor: "#22c58b", topFillColor1: "rgba(34,197,139,.25)", topFillColor2: "rgba(34,197,139,0)",
        bottomLineColor: "#f0697a", bottomFillColor1: "rgba(240,105,122,0)", bottomFillColor2: "rgba(240,105,122,.25)" }).setData(pts);
      c.applyOptions({ timeScale: { timeVisible: true } });
      fit(c);
    }
  }

  /** 非維加斯的單（日線吞沒、新幣做空、下架做空）加一個策略標籤；舊紀錄沒有 strategy 欄，都是維加斯。 */
  const STRAT_NAME = { engulf_1d: "日線吞沒", new_listing: "新幣做空", delist_short: "下架做空", upbit_listing: "Upbit 開盤做空" };
  const stratChip = (x) => (STRAT_NAME[x.strategy] ? ` <span class="chip tag-chip">${h(STRAT_NAME[x.strategy])}</span>` : "");

  function openTable(open) {
    if (!open.length) return `<p class="muted">沒有持倉。</p>`;
    // 手機只看得到前幾欄：浮動和已到的止盈最常看，排在進場價、止損價前面
    const rows = [...open].sort((a, b) => (b.opened || 0) - (a.opened || 0)).map((p) => `<tr>
      <td><b>${h(coin(p.symbol))}</b> <span class="chip">${h(p.interval)}</span>${stratChip(p)}</td><td>${sideTag(p.side)}</td>
      <td class="num ${cls(p.r_est)}">${p.pending ? `<span class="muted">掛單中</span>` : sgn(p.r_est, 2, "R")}</td>
      <td>${p.tps_hit ? `TP${p.tps_hit}` : "—"}</td>
      <td class="num">${px(p.entry)}</td><td class="num">${px(p.stop)}</td>
      <td class="muted">${p.opened ? tw(p.opened) : ""}</td></tr>`).join("");
    return `<div class="tbl"><table><thead><tr><th>幣</th><th>方向</th><th class="num">浮動</th><th>已到</th><th class="num">進場</th><th class="num">止損</th><th>開倉</th></tr></thead>
      <tbody>${rows}</tbody></table></div>`;
  }

  /** 每筆實盤的成本明細（只用 R）：回測樣子的結果、進場滑價、出場滑價、手續費，加起來等於實際 R；資金費用另列（實際 R 不含它）。
   *  沒有成本明細的舊單（2026-12-29 之前平倉的）不列。 */
  const COST_KEYS = ["ideal", "slip_entry", "slip_exit", "fee"];
  function costPanel(ledger) {
    const rows = ledger.filter((x) => x.cost);
    if (!rows.length) {
      return `<div class="panel"><h3>成本明細（實盤和回測差在哪）</h3>
        <p class="muted">交易程式更新後平倉的單才有明細；還沒有。</p></div>`;
    }
    const sum = (k) => rows.reduce((a, x) => a + (x.cost[k] || 0), 0);
    const fr = rows.filter((x) => x.cost.funding != null);
    const fsum = fr.reduce((a, x) => a + x.cost.funding, 0);
    const n = rows.length;
    const cell = (v) => (v == null ? `<span class="muted">—</span>` : sgn(v, 3, "R"));
    const avgRow = `<tr><td><b>平均每筆（${n} 筆）</b></td>${COST_KEYS.map((k) => `<td class="num ${cls(sum(k))}">${sgn(sum(k) / n, 3, "R")}</td>`).join("")}
      <td class="num ${cls(fsum)}">${fr.length ? sgn(fsum / fr.length, 3, "R") : "—"}</td><td class="num ${cls(sum("ideal") + sum("slip_entry") + sum("slip_exit") + sum("fee"))}">${sgn((sum("ideal") + sum("slip_entry") + sum("slip_exit") + sum("fee")) / n, 3, "R")}</td></tr>`;
    const body = rows.slice(-30).reverse().map((x) => {
      const c = x.cost, est = c.source === "estimate";
      return `<tr><td><b>${h(coin(x.symbol))}</b> <span class="chip">${h(x.interval)}</span>${stratChip(x)}</td>
        <td class="num hide-sm">${cell(c.ideal)}</td><td class="num">${cell(c.slip_entry)}</td><td class="num">${cell(c.slip_exit)}</td>
        <td class="num">${cell(c.fee)}${est ? ` <span class="muted" title="沒有成交明細，手續費是估的">估</span>` : ""}</td>
        <td class="num hide-sm">${c.funding == null ? `<span class="muted" title="${c.funding_shared ? "同一個幣同時有別的單，資金費用分不開" : "查不到"}">${c.funding_shared ? "共用" : "—"}</span>` : sgn(c.funding, 3, "R")}</td>
        <td class="num ${cls(x.r)}">${sgn(x.r, 2, "R")}</td></tr>`;
    }).join("");
    return `<div class="panel"><h3>成本明細（實盤和回測差在哪）</h3>
      <p class="muted">每一欄都用 R 表示，負的是成本。「理想」是照訊號價進場、照觸發價出場、不計費用的結果（回測的樣子）；
      理想 + 進場滑價 + 出場滑價 + 手續費 = 實際 R。資金費用另外列，實際 R 不含它（正的是收到）。
      出場滑價是下限：只有止損量得到（成交價比止損價差多少）；止盈是掛單成交、市價平倉沒有觸發價可比，都算 0。同一個幣同時有別的單時，資金費用分不開，標「共用」。</p>
      <div class="tbl"><table><thead><tr><th>幣</th><th class="num hide-sm">理想</th><th class="num">進場滑價</th><th class="num">出場滑價</th><th class="num">手續費</th>
        <th class="num hide-sm">資金費</th><th class="num">實際</th></tr></thead><tbody>${avgRow}${body}</tbody></table></div></div>`;
  }

  function closedTable(list) {
    if (!list.length) return `<p class="muted">還沒有平倉的單。</p>`;
    const rows = list.map((x) => `<tr><td><b>${h(coin(x.symbol))}</b> <span class="chip">${h(x.interval)}</span>${stratChip(x)}</td><td>${sideTag(x.side)}</td>
      <td class="num ${cls(x.r)}">${sgn(x.r, 2, "R")}</td>
      <td class="muted">${x.closed ? tw(x.closed) : ""}</td></tr>`).join("");
    return `<div class="tbl"><table><thead><tr><th>幣</th><th>方向</th><th>R</th><th>平倉</th></tr></thead>
      <tbody>${rows}</tbody></table></div>`;
  }

  // 維加斯回測
  function renderBacktest(el, data, kind = "vegas") {
    const engulf = kind === "engulf", isNew = kind === "new", isDelist = kind === "delist", isUpbit = kind === "upbit";
    if (!data || data.error || !data.books) { el.innerHTML = `<div class="panel">回測資料讀不到：${h(data && data.error)}</div>`; return; }
    const B = isUpbit ? data.books.upbit_listing : isDelist ? data.books.delist_short : isNew ? data.books.new_listing : engulf ? data.books["1D"] : (data.books[book] || data.books["4H+2H"]);
    const m = B.metrics;
    const head = isUpbit
      ? `<div class="row-between"><h3>Upbit 開盤做空 <span class="chip tag-chip">實盤規則回測</span></h3></div>
        <p class="muted">${m.start} ~ ${m.end}，${m.events} 個在 Upbit 開韓元市場、當時幣安已有滿 14 天永續合約的幣，每個幣只做一次。
          每筆風險 ${(data.risk * 100).toFixed(2)}%，<b>已扣</b>手續費每邊 0.05%、滑價（進場 0.25%、出場 0.25%、止損 1%）和資金費率。規則：Upbit 韓元市場第一根 1 分 K
          之後 60 分鐘市價做空，止損 +30%、沒有止盈，最多抱 7 天，合約結算前 1 小時平倉，1 倍槓桿。這是用現在的規則回頭算，不是實際成交。</p>`
      : isDelist
      ? `<div class="row-between"><h3>下架做空 <span class="chip tag-chip">實盤規則回測</span></h3></div>
        <p class="muted">${m.start} ~ ${m.end}，${m.announcements} 則幣安現貨下架公告、${m.coins} 個當時有永續合約可以做空的幣，每個幣只做一次。
          每筆風險 ${(data.risk * 100).toFixed(2)}%，<b>已扣</b>手續費每邊 0.05%、滑價（進場 0.5%、出場 0.25%、止損 1%）和資金費率。規則：公告「Binance Will Delist」
          發布 5 分鐘後市價做空，止損 +30%、沒有止盈，最多抱 7 天，合約結算前 1 小時平倉，1 倍槓桿。這是用現在的規則回頭算，不是實際成交。</p>`
      : isNew
      ? `<div class="row-between"><h3>新幣做空 <span class="chip tag-chip">實盤規則回測</span></h3></div>
        <p class="muted">${m.start} ~ ${m.end}，${m.coins} 個新上架的加密幣（含後來下市的，不含美股、商品合約），每個幣只做一次。
          每筆風險 ${(data.risk * 100).toFixed(2)}%，<b>已扣</b>手續費每邊 0.05%、滑價每邊 0.15% 和資金費率。規則：在幣安合約上架滿 1 天時做空，
          止損 +30%、止盈 −30% 全部平倉，7 天都沒碰到就收盤平倉，1 倍槓桿。這是用現在的規則回頭算，不是實際成交。</p>`
      : engulf
      ? `<div class="row-between"><h3>日線 EMA8/20 吞沒 <span class="chip tag-chip">實盤規則回測</span></h3></div>
        <p class="muted">${m.start} ~ ${m.end}，${m.coins} 個幣，幣安 USDT 永續（每月用上個月成交額前 100 名，含後來下市的幣）。
          每筆風險 ${(data.risk * 100).toFixed(2)}%，<b>已扣</b>手續費每邊 0.05%、滑價和資金費率。規則：日線 EMA8/20 5 根內剛交叉＋同向吞沒 K，
          掛單在吞沒 K 實體一半、3 天內沒成交取消，止損 1.5 ATR，1R 平一半、止損移到保本，另一半等日線收盤跌回（空單漲回）EMA20 才平倉，60 天到期平倉。這是用現在的規則回頭算，不是實際成交。</p>`
      : `<div class="row-between"><h3>維加斯順勢 <span class="chip tag-chip">實盤規則回測</span></h3>
          <div class="seg small">${Object.keys(data.books).map((k) => `<button data-book="${k}" class="${k === book ? "on" : ""}">${k === "4H+2H" ? "4H+2H 實盤" : k}</button>`).join("")}</div></div>
        <p class="muted">${m.start} ~ ${m.end}，${m.coins} 個幣，幣安 USDT 永續（每月 CMC 前 100 名，含後來下市的幣；近 30 天日均成交額低於 3000 萬 U 的不做）。每筆風險 ${(data.risk * 100).toFixed(2)}%，
          <b>已扣</b>手續費每邊 0.05%、滑價和資金費率。${data.skip_neg_funding_short ? "2026-12-01 起和實盤一樣：資金費率為負時不做空" + (data.market_neg_funding_max ? `，全市場 ${Math.round(data.market_neg_funding_max * 100)}% 以上的幣資金費率為負時也不做空` : "") + "。" : ""}這是用現在的規則回頭算，不是實際成交。</p>`;
    const name = isUpbit ? "Upbit 開盤做空" : isDelist ? "下架做空" : isNew ? "新幣做空" : engulf ? "日線吞沒" : `維加斯 ${book}`;
    const caveats = isUpbit ? `
        <li><b>證據在邊緣</b>：同一批 14 組策略裡這組最好，分群 t 2.62。照舊門檻（2.69）不過，照 Denny 2026-12-29 選的新門檻（放錯機率上限 2.5%）勉強過；挑最好的一組，真實的優勢通常比數字小。</li>
        <li>樣本很小：一年約 13 個事件，實盤要累積到 20 個以上才看得出來。</li>
        <li>只含「現在還在 Upbit 交易」的幣；後來被 Upbit 下架的幣沒算進去（多半是跌的，漏掉它們讓做空結果偏保守）。</li>
        <li>資金費率很貴：拉盤後的幣資金費率常為負，空方要付費，平均吃掉約 0.12R。行情不同時這個成本會變。</li>
        <li>價格資料到 2026-10-31，之後的事件還沒納入；暴漲時止損可能成交在 +30% 以外，單筆可能虧超過 1R。</li>`
      : isDelist ? `
        <li>樣本很小：只有 ${m.announcements} 則公告。同一則公告的幣會一起漲跌，實際上比較像 ${m.announcements} 次下注，不是 ${m.trades} 次。</li>
        <li>沒過原本的驗證門檻（筆數不到 300 筆，t ${num(m.t_cluster, 1)}，門檻約 4.1）；另外用 2018 ~ 2023 年的現貨價格驗證是成立的，但那些幣當時不能做空，沒算在這頁。</li>
        <li>各年差很多：2024 年幾乎打平，獲利集中在 2025 年和 2026 年上半年；2026 年 7 ~ 9 月 7 筆平均 −0.72R。</li>
        <li>大約四分之一的單會碰到止損。下架的幣流動性差，暴漲時止損可能成交在 +30% 以外，單筆可能虧超過 1R。</li>
        <li>一年大約只有 11 則公告，對整體獲利的貢獻不大。</li>`
      : isNew ? `
        <li>原始版本（沒有止盈、抱 7 天）的 t 是 3.5，沒過驗證門檻 4.05。加了止盈是 4.6，但止盈是從 6 種裡挑出來的，不能算通過。</li>
        <li>止盈比「只抱 7 天」每筆多 +0.025R，但差距的 t 只有 1.6，可能是運氣；2026 年加了止盈反而比較差。</li>
        <li>新幣流動性差，暴漲時止損可能成交在 +30% 以外，單筆可能虧超過 1R。</li>
        <li>大約三分之一的月份是虧的，每年筆數看幣安上架多少新幣。</li>`
      : engulf ? `
        <li>這個策略沒有通過驗證門檻（嚴格 t 2.8，門檻 4.05），吞沒 K 本身也沒有明顯贏過「剛交叉後隨機進場」。</li>
        <li>2024 年以後每筆只剩約 +0.05R；多單幾乎不賺，主要靠空單。</li>
        <li>和維加斯的日報酬相關約 0.27，一起做有分散效果。詳見「策略研究」裡的日線吞沒報告。</li>`
      : `
        <li>多單扣掉資金費率後幾乎沒有優勢（約 +0.03R），賺錢的主要是空單。</li>
        <li>最近 1 年、最近 6 個月每筆約 +0.09 ~ +0.10R，只有全期的一半；2026 年約 +0.07R。</li>
        <li>同一天很多幣同方向出訊號，其實是同一個賭注；t 值已經用「同日同向算一群」算過。</li>
        <li>規則是看過 2020 ~ 2026 的資料後定的（RSI 範圍、出場、ADX），全期數字偏樂觀；2024 年後和最近一年比較接近實際。</li>
        <li>三個濾網（成交額、單幣費率、全市場費率）是看過資料才選的，全期數字有樣本內的成分。資金費率用「已結算」的；實盤目前讀的是當期預估，兩者會差一些。</li>
        <li>「全市場負費率比例」那條有事先登記並通過；「單幣資金費率為負不做空」是看過資料後才發現的（事後發現，2026-12-01 加進實盤），全期數字因此再偏樂觀一點。</li>`;
    el.innerHTML = `
      <div class="panel">
        ${head}
        ${tiles([
          ["年化（複利 CAGR）", sgn(m.cagr_pct, 1, "%"), cls(m.cagr_pct)],
          ["年化（單利）", sgn(m.simple_per_year_pct, 1, "%"), cls(m.simple_per_year_pct), "每筆都用起始資金的 0.3%"],
          ["最大回撤", `${num(m.max_dd_pct, 1)}%`, "down", `已平倉；${num(m.max_dd_r, 0)}R`],
          ["Sharpe", num(m.sharpe), "", "日報酬 × √365"],
          ["Sortino", num(m.sortino)],
          ["Calmar", num(m.calmar), "", "CAGR ÷ 最大回撤"],
          ["勝率", pctOf(m.win_rate)],
          ["平均每筆", sgn(m.avg_r, 3, "R"), cls(m.avg_r), `t ${num(m.t_cluster, 1)}（同日同向算一群）`],
          ["獲利因子", num(m.profit_factor)],
          ["平均賺 / 賠", `${num(m.avg_win_r, 2)} / ${num(-m.avg_loss_r, 2)}`, "", "R，賺的單 / 賠的單"],
          ["交易筆數", `${m.trades}`, "", `每年約 ${num(m.trades_per_year, 0)} 筆`],
          ["最長連虧", `${m.max_losing_streak} 筆`, "", `最久回撤 ${m.longest_dd_days} 天`],
        ])}
      </div>
      <div class="panel">
        <div class="row-between"><h3>資金曲線</h3>
          <div class="seg small"><button data-curve="simple" class="${curveMode === "simple" ? "on" : ""}">單利 %</button>
          <button data-curve="compound" class="${curveMode === "compound" ? "on" : ""}">複利（對數）</button></div></div>
        <div id="bt-curve" class="chart-box tall"></div>
        <div class="legend-row"><span style="--c:#d9b45a">${h(name)}</span>${curveMode === "compound" ? `<span style="--c:#6b7385">BTC 持有</span>` : ""}</div>
        <h3 class="mt">回撤（複利資金，已平倉）</h3>
        <div id="bt-dd" class="chart-box short"></div>
        <p class="muted">這裡只看已平倉的單。把未平倉的浮動損益也算進去，回撤會再深幾個百分點${engulf || isNew || isDelist || isUpbit ? "" : "（舊的「同幣只做一張」規則下，最深一次已平倉 −35.7%、含浮動約 −39%）"}。</p>
      </div>
      <div class="panel">
        <h3>滾動期望值（最近 ${isDelist || isUpbit ? 20 : isNew ? 100 : engulf ? 300 : 500} 筆的平均 R）</h3>
        <div id="bt-roll" class="chart-box"></div>
        <p class="muted">${isDelist || isUpbit ? "低於 0 代表最近 20 筆是虧的。筆數少，線會跳得比較大。" : isNew ? "低於 0 代表最近 100 筆（約 5 個月）是虧的。" : engulf ? "低於 0 代表最近 300 筆（約 7 個月）是虧的。" : "低於 0 代表最近 500 筆（約 5 個月）是虧的。線越往下，優勢越弱；2026 年明顯變弱。"}</p>
      </div>
      <div class="panel"><h3>各期間</h3>${recentTable(B.recent)}</div>
      <div class="panel"><h3>逐年</h3>${yearTable(B.yearly)}</div>
      <div class="panel"><h3>每月報酬（單利 %）</h3>${monthGrid(B.monthly)}</div>
      <div class="panel"><h3>多空、週期拆開</h3>${splitTable(B)}</div>
      <div class="panel"><h3>每筆 R 的分布</h3>${histSvg(B.histogram)}
        <p class="muted">${isUpbit ? "−1R 附近是止損（含滑價），其他都是抱到 7 天才平倉；沒有止盈。" : isDelist ? "−1R 附近是止損（含滑價），其他都是抱到 7 天或合約結算前才平倉；沒有止盈，賺最多的一筆約 2R。" : isNew ? "−1R 附近是止損，+1R 附近是止盈，中間是抱滿 7 天平倉。" : engulf ? "−1R 附近是止損，0 附近多是 1R 平一半後保本出場，右邊是另一半等到 EMA20 跌回才出場的獲利，另有 60 天到期平倉。" : "−1R 附近是止損，0 附近是保本出場，右邊的長尾是追蹤止損抓到的大行情。勝率主要由出場規則決定。"}</p></div>
      <div class="panel caveat"><h3>要打折看的地方</h3><ul>${caveats}
      </ul></div>`;
    el.querySelectorAll("[data-book]").forEach((x) => x.addEventListener("click", () => { book = x.dataset.book; store("perf-book", book); renderPerf(); }));
    el.querySelectorAll("[data-curve]").forEach((x) => x.addEventListener("click", () => { curveMode = x.dataset.curve; store("perf-curve", curveMode); renderPerf(); }));
    drawBacktestCharts(B, data);
  }

  function drawBacktestCharts(B, data) {
    const dates = data.dates;
    const series = (arr, f = (v) => v) => {
      const out = [];
      arr.forEach((v, i) => { if (v != null) out.push({ time: dates[i], value: f(v) }); });
      return out;
    };
    const log = curveMode === "compound";
    const c1 = lineChart($id("bt-curve"), { height: 300, log, fmt: log ? (v) => `${v >= 10 ? v.toFixed(0) : v.toFixed(2)}x` : (v) => `${v.toFixed(0)}%` });
    if (log) {
      c1.addLineSeries({ color: "#6b7385", lineWidth: 1, priceLineVisible: false, lastValueVisible: false })
        .setData(series(data.btc_pct, (v) => 1 + v / 100));
      c1.addLineSeries({ color: "#d9b45a", lineWidth: 2, priceLineVisible: false }).setData(series(B.curve.compound_pct, (v) => 1 + v / 100));
    } else {
      c1.addLineSeries({ color: "#d9b45a", lineWidth: 2, priceLineVisible: false }).setData(series(B.curve.simple_pct));
    }
    fit(c1);
    const c2 = lineChart($id("bt-dd"), { height: 150, fmt: (v) => `${v.toFixed(0)}%` });
    c2.addBaselineSeries({ baseValue: { type: "price", price: 0 }, lineWidth: 1, priceLineVisible: false,
      bottomLineColor: "#f0697a", bottomFillColor1: "rgba(240,105,122,.05)", bottomFillColor2: "rgba(240,105,122,.4)",
      topLineColor: "#f0697a", topFillColor1: "rgba(0,0,0,0)", topFillColor2: "rgba(0,0,0,0)" }).setData(series(B.curve.dd_pct));
    fit(c2);
    const c3 = lineChart($id("bt-roll"), { height: 170, fmt: (v) => `${v.toFixed(2)}R` });
    const roll = B.rolling_avg_r.map(([t, v]) => ({ time: t, value: v }));
    const dedup = roll.filter((p, i) => i === roll.length - 1 || roll[i + 1].time !== p.time);
    c3.addBaselineSeries({ baseValue: { type: "price", price: 0 }, lineWidth: 2, priceLineVisible: false,
      topLineColor: "#22c58b", topFillColor1: "rgba(34,197,139,.2)", topFillColor2: "rgba(34,197,139,0)",
      bottomLineColor: "#f0697a", bottomFillColor1: "rgba(240,105,122,0)", bottomFillColor2: "rgba(240,105,122,.25)" }).setData(dedup);
    fit(c3);
  }

  function recentTable(rows) {
    return `<div class="tbl"><table><thead><tr><th>期間</th><th>筆數</th><th>勝率</th><th>每筆</th><th>單利/年</th><th>回撤</th><th>Sharpe</th><th>t</th></tr></thead><tbody>
      ${rows.map((r) => `<tr><td>${h(r.name)}</td><td class="num">${r.trades}</td><td class="num">${pctOf(r.win_rate, 0)}</td>
        <td class="num ${cls(r.avg_r)}">${sgn(r.avg_r, 3)}</td><td class="num ${cls(r.simple_per_year_pct)}">${sgn(r.simple_per_year_pct, 1, "%")}</td>
        <td class="num">${num(r.max_dd_pct, 1)}%</td><td class="num">${num(r.sharpe)}</td><td class="num">${num(r.t_cluster, 1)}</td></tr>`).join("")}
      </tbody></table></div><p class="muted">t 值大於 2 才算統計上分得出和 0 不一樣；「最近 6 個月」「今年」樣本少，只能看方向。年化用該期間天數換算。</p>`;
  }

  function yearTable(rows) {
    const max = Math.max(...rows.map((r) => Math.abs(r.simple_pct || 0)), 1);
    return `<div class="tbl"><table><thead><tr><th>年</th><th>筆數</th><th>勝率</th><th>每筆</th><th>單利</th><th></th><th>複利</th><th>當年回撤</th><th>BTC</th></tr></thead><tbody>
      ${rows.map((r) => `<tr><td>${r.year}</td><td class="num">${r.trades}</td><td class="num">${pctOf(r.win_rate, 0)}</td>
        <td class="num ${cls(r.avg_r)}">${sgn(r.avg_r, 3)}</td><td class="num ${cls(r.simple_pct)}">${sgn(r.simple_pct, 1, "%")}</td>
        <td class="barcell"><i class="${r.simple_pct >= 0 ? "pos" : "neg"}" style="width:${Math.abs(r.simple_pct) / max * 100}%"></i></td>
        <td class="num ${cls(r.compound_pct)}">${sgn(r.compound_pct, 1, "%")}</td><td class="num">${num(r.max_dd_pct, 1)}%</td>
        <td class="num muted">${sgn(r.btc_pct, 0, "%")}</td></tr>`).join("")}
      </tbody></table></div><p class="muted">損益記在出場那年。第一年和今年都不滿 12 個月。</p>`;
  }

  function monthGrid(rows) {
    const byYear = {};
    for (const [ym, v] of rows) { const [y, mo] = ym.split("-"); (byYear[y] = byYear[y] || {})[+mo] = v; }
    const color = (v) => {
      if (v == null) return "";
      const a = Math.min(1, Math.abs(v) / 15);
      return v >= 0 ? `background:rgba(34,197,139,${0.12 + a * 0.6})` : `background:rgba(240,105,122,${0.12 + a * 0.6})`;
    };
    const years = Object.keys(byYear).sort();
    return `<div class="tbl"><table class="heat"><thead><tr><th></th>${[...Array(12)].map((_, i) => `<th>${i + 1}</th>`).join("")}<th>全年</th></tr></thead><tbody>
      ${years.map((y) => {
        const tot = Object.values(byYear[y]).reduce((a, b) => a + b, 0);
        return `<tr><td>${y}</td>${[...Array(12)].map((_, i) => { const v = byYear[y][i + 1];
          return `<td class="num" style="${color(v)}">${v == null ? "" : (Math.round(v) || 0)}</td>`; }).join("")}
          <td class="num ${cls(tot)}"><b>${sgn(tot, 0)}</b></td></tr>`; }).join("")}
      </tbody></table></div>`;
  }

  function splitTable(B) {
    const m = B.metrics;
    const rows = [["做多", m.long], ["做空", m.short]];
    if (B.by_interval) for (const [k, v] of Object.entries(B.by_interval)) rows.push([`${k} 訊號`, v]);
    return `<div class="tbl"><table><thead><tr><th></th><th>筆數</th><th>勝率</th><th>每筆</th><th>合計</th></tr></thead><tbody>
      ${rows.map(([k, v]) => `<tr><td>${k}</td><td class="num">${v.trades}</td><td class="num">${pctOf(v.win_rate, 0)}</td>
        <td class="num ${cls(v.avg_r)}">${sgn(v.avg_r, 3)}</td><td class="num ${cls(v.total_r)}">${sgn(v.total_r, 0, "R")}</td></tr>`).join("")}
      </tbody></table></div>`;
  }

  function histSvg(bins) {
    const W = 640, H = 160, pad = 18;
    const max = Math.max(...bins.map((b) => b[1]), 1);
    const bw = (W - pad) / bins.length;
    const bars = bins.map(([x, n], i) => {
      const bh = (n / max) * (H - 30);
      const color = x < -0.01 ? "#f0697a" : x < 0.24 ? "#8a91a0" : "#22c58b";
      return `<rect x="${pad + i * bw + 1}" y="${H - 18 - bh}" width="${bw - 2}" height="${bh}" fill="${color}" opacity=".8"><title>${x}R ~ ${(x + 0.25).toFixed(2)}R：${n} 筆</title></rect>`;
    }).join("");
    const labels = bins.map(([x], i) => (Math.abs(x % 1) < 1e-6 ? `<text x="${pad + i * bw}" y="${H - 4}" class="ax">${x}R</text>` : "")).join("");
    return `<svg viewBox="0 0 ${W} ${H}" class="hist" role="img" aria-label="每筆 R 分布">${bars}${labels}</svg>`;
  }

  // ---------- 多因子：研究結果（不是持倉，不下單） ----------
  let fac = null, facRes = null;
  const fs = { view: "asset", cat: "all", strat: "", q: "", sort: "total_r", fmk: "all", fconf: false, smk: "all", side: "all", tier: "all" };
  const fmtS = (v) => v == null ? "–" : (v > 0 ? "+" : "") + v.toFixed(2);
  const fmtR = (v, d = 3) => v == null ? "–" : (v > 0 ? "+" : "") + v.toFixed(d);
  const sCls = (v, th = 0) => v == null ? "" : v > th ? "pos" : v < -th ? "neg" : "";
  const MK = { crypto: "加密幣", stock: "美股", macro: "指數／商品／外匯／債券" };
  function sparkSvg(a, lo = -0.5, hi = 0.5) {
    const v = a.filter((x) => x != null);
    if (v.length < 2) return "";
    const w = 60, ht = 16;
    const pts = a.map((x, i) => x == null ? null : `${(i / (a.length - 1) * w).toFixed(1)},${((hi - x) / (hi - lo) * ht).toFixed(1)}`).filter(Boolean);
    return `<svg width="${w}" height="${ht}" viewBox="0 0 ${w} ${ht}"><polyline fill="none" stroke="#8a91a0" stroke-width="1.5" points="${pts.join(" ")}"/></svg>`;
  }
  function curveSvg(c) {
    const y = c.cum_r.filter((x) => x != null);
    if (y.length < 2) return "";
    const lo = Math.min(0, ...y), hi = Math.max(0, ...y), w = 80, ht = 20;
    const pts = c.cum_r.map((x, i) => `${(i / (c.cum_r.length - 1) * w).toFixed(1)},${((hi - (x ?? 0)) / (hi - lo || 1) * ht).toFixed(1)}`);
    return `<svg width="${w}" height="${ht}" viewBox="0 0 ${w} ${ht}"><polyline fill="none" stroke="#8a91a0" stroke-width="1.5" points="${pts.join(" ")}"/></svg>`;
  }
  async function renderFactors() {
    dropCharts();
    const el = $id("factors-view");
    try {
      if (!facRes) facRes = await getJson("perf/factor_results.json");
      if (!fac) fac = await getJson("perf/factors.json");
    } catch (e) { el.innerHTML = `<div class="panel">多因子資料讀不到：${h(e.message)}</div>`; return; }
    const R = facRes;
    if (!fs.strat) fs.strat = "crypto_F1";
    const views = [["asset", "各資產結果"], ["strat", "策略總覽"], ["factor", "因子"], ["score", "最新分數（加密幣）"]];
    el.innerHTML = `
      <div class="panel">
        <h3>多因子</h3>
        <p class="muted">這是研究結果，不是持倉，也不會下單。<b>全部 ${R.strategies.length} 組策略都沒過上線門檻（未過關）</b>，數字是回測貢獻，不是該交易什麼的建議。1R = 帳戶 ${R.risk_pct}% 風險的一週倉位，資料到 ${h(R.asof)}。</p>
        <div class="chips" id="f-view">${views.map(([k, t]) => `<button data-v="${k}" class="${fs.view === k ? "on" : ""}">${t}</button>`).join("")}</div>
      </div>
      <div class="panel" id="f-body"></div>`;
    el.querySelectorAll("#f-view [data-v]").forEach((b) => b.addEventListener("click", () => { fs.view = b.dataset.v; fs.q = ""; renderFactors(); }));
    const body = $id("f-body");
    const chips = (id, attr, items, cur) => `<div class="chips" id="${id}">${items.map(([k, t]) => `<button data-${attr}="${h(k)}" class="${cur === k ? "on" : ""}">${h(t)}</button>`).join("")}</div>`;
    const bind = (id, attr, key, draw) => body.querySelectorAll(`#${id} [data-${attr}]`).forEach((b) => b.addEventListener("click", () => {
      fs[key] = b.dataset[attr]; body.querySelectorAll(`#${id} button`).forEach((x) => x.classList.toggle("on", x === b)); draw();
    }));
    const sortTh = (k, t, cls = "num") => `<th class="${cls}" data-k="${k}" style="cursor:pointer">${h(t)}${fs.sort === k ? " ▾" : ""}</th>`;

    if (fs.view === "asset") {
      const cats = [...new Set(R.assets.map((a) => a.category))];
      const sts = R.strategies;
      body.innerHTML = `
        <input id="f-q" class="search" placeholder="搜尋資產（例如 BTC、黃金、AAPL）" value="${h(fs.q)}">
        ${chips("f-cat", "c", [["all", `全部 ${R.assets.length}`], ...cats.map((c) => [c, `${c} ${R.assets.filter((a) => a.category === c).length}`])], fs.cat)}
        <label class="muted">看哪一組策略：<select id="f-st">${sts.map((s) => `<option value="${h(s.id)}" ${s.id === fs.strat ? "selected" : ""}>${h(s.id)} ${h(s.name)}</option>`).join("")}</select></label>
        <div id="f-tbl"></div>`;
      const draw = () => {
        const q = fs.q.trim().toLowerCase(), sid = fs.strat;
        const rows = R.assets.filter((a) => a.strategies[sid] && (fs.cat === "all" || a.category === fs.cat) &&
          (!q || `${a.symbol} ${a.name}`.toLowerCase().includes(q))).map((a) => ({ a, s: a.strategies[sid] }));
        const key = fs.sort === "sym" ? null : fs.sort;
        rows.sort(key ? (x, y) => (y.s[key] ?? -1e9) - (x.s[key] ?? -1e9) : (x, y) => x.a.symbol.localeCompare(y.a.symbol));
        const st = sts.find((s) => s.id === sid);
        $id("f-tbl").innerHTML = rows.length ? `<p class="muted">${h(st.name)}（${h(st.period)}）：<span class="neg">未過關</span>，${h((st.fail_reasons || []).join("、"))}。各資產是它對這組策略的貢獻：合計 R 是整段期間加總，每週 R 是持有週的平均（扣成本）。</p>
          <div class="tbl"><table><thead><tr>${sortTh("sym", "資產", "")}${sortTh("weeks", "持有週")}${sortTh("total_r", "合計 R")}${sortTh("net_r", "每週 R", "num hide-sm")}${sortTh("long_r", "多單", "num hide-sm")}${sortTh("short_r", "空單", "num hide-sm")}</tr></thead><tbody>${rows.map(({ a, s }) => `<tr>
          <td><b>${h(a.name === a.symbol ? a.symbol.replace("USDT", "") : a.name)}</b> <span class="muted">${h(a.name === a.symbol ? "" : a.symbol)} ${h(a.category)}</span></td>
          <td class="num">${s.weeks ?? "–"}</td><td class="num ${sCls(s.total_r)}">${fmtR(s.total_r, 1)}</td><td class="num hide-sm ${sCls(s.net_r)}">${fmtR(s.net_r)}</td>
          <td class="num hide-sm ${sCls(s.long_r)}">${fmtR(s.long_r)}</td><td class="num hide-sm ${sCls(s.short_r)}">${fmtR(s.short_r)}</td></tr>`).join("")}</tbody></table></div>
          <p class="muted">${rows.length} 個資產。點欄位標題排序。</p>` : `<div class="empty">這組策略沒有符合的資產${q && R.assets.some((a) => `${a.symbol} ${a.name}`.toLowerCase().includes(q)) ? "。這個資產屬於別的市場，請把上面的分類改成它的類別，或換一組策略" : ""}</div>`;
        $id("f-tbl").querySelectorAll("th[data-k]").forEach((t) => t.addEventListener("click", () => { fs.sort = t.dataset.k; draw(); }));
      };
      draw();
      $id("f-q").addEventListener("input", (e) => { fs.q = e.target.value; draw(); });
      $id("f-st").addEventListener("change", (e) => { fs.strat = e.target.value; draw(); });
      const catMk = (c) => { const a = R.assets.find((x) => x.category === c); return a ? a.market : null; };
      const fillSel = () => {
        const mk = fs.cat === "all" ? null : catMk(fs.cat);
        const list = sts.filter((s) => !mk || s.market === mk);
        if (!list.some((s) => s.id === fs.strat)) fs.strat = (list.find((s) => s.id.endsWith("_W2")) || list[0]).id;
        $id("f-st").innerHTML = list.map((s) => `<option value="${h(s.id)}" ${s.id === fs.strat ? "selected" : ""}>${h(s.id)} ${h(s.name)}</option>`).join("");
      };
      fillSel();
      bind("f-cat", "c", "cat", () => { fillSel(); draw(); });
    } else if (fs.view === "strat") {
      const draw = () => {
        const rows = R.strategies.filter((s) => fs.smk === "all" || s.market === fs.smk);
        $id("f-tbl").innerHTML = `<div class="tbl"><table><thead><tr><th>策略</th><th class="num">每週 R</th><th class="num hide-sm">年化</th><th class="num hide-sm">Sharpe</th><th class="num hide-sm">最大回撤</th><th class="hide-sm">累計</th><th>結果</th></tr></thead><tbody>${rows.map((s) => `<tr>
          <td><b>${h(s.id)}</b> ${h(s.name)}<br><span class="muted">${h(s.period)}，平均 ${s.positions ?? "–"} 個倉位</span></td>
          <td class="num ${sCls(s.net_r)}">${fmtR(s.net_r)}</td><td class="num hide-sm ${sCls(s.ann_pct)}">${s.ann_pct == null ? "–" : s.ann_pct.toFixed(1) + "%"}</td>
          <td class="num hide-sm">${s.sharpe == null ? "–" : s.sharpe.toFixed(2)}</td><td class="num hide-sm neg">${s.max_dd_pct == null ? "–" : s.max_dd_pct.toFixed(1) + "%"}</td>
          <td class="hide-sm">${curveSvg(s.curve)}</td><td><span class="neg">${s.passed ? "過關" : "未過關"}</span><br><span class="muted">${h((s.fail_reasons || []).join("、"))}</span></td></tr>`).join("")}</tbody></table></div>
          <p class="muted">加密幣的 crypto_T1（主動買單占比）是最接近的線索，但賺的主要是空單，而且是看過結果才挑出來的，所以不算數。</p>`;
      };
      body.innerHTML = `${chips("f-smk", "m", [["all", "全部"], ...Object.entries(MK)], fs.smk)}<div id="f-tbl"></div>`;
      draw(); bind("f-smk", "m", "smk", draw);
    } else if (fs.view === "factor") {
      const cats = [...new Set(R.factors.map((f) => f.category))];
      body.innerHTML = `<input id="f-q" class="search" placeholder="搜尋因子名稱" value="${h(fs.q)}">
        ${chips("f-fmk", "m", [["all", "全部市場"], ...Object.entries(MK)], fs.fmk)}
        <label class="muted"><input type="checkbox" id="f-conf" ${fs.fconf ? "checked" : ""}> 只看確認有預測力的</label>
        <div id="f-tbl"></div>`;
      const draw = () => {
        const q = fs.q.trim().toLowerCase();
        const rows = R.factors.filter((f) => (fs.fmk === "all" || f.market === fs.fmk) && (!fs.fconf || f.confirmed) && (!q || `${f.name} ${f.category}`.toLowerCase().includes(q)));
        rows.sort((a, b) => (b.ic_confirm ?? -9) - (a.ic_confirm ?? -9));
        $id("f-tbl").innerHTML = rows.length ? `<p class="muted">IC 是因子分數和下週報酬的相關（越大越有預測力，0.02 以上才算有點東西）。「確認」= 換一批期間也成立，只代表排名有預測力，不代表扣成本後會賺錢。</p>
          <div class="tbl"><table><thead><tr><th>因子</th><th class="hide-sm">市場</th><th class="num">找到時 IC</th><th class="num">確認 IC</th><th class="num hide-sm">其他幣 IC</th><th class="num hide-sm">單獨 R</th><th>確認</th></tr></thead><tbody>${rows.slice(0, 300).map((f) => `<tr>
          <td><b>${h(f.name)}</b> <span class="muted">${h(f.category)}</span></td><td class="hide-sm">${h(MK[f.market] || f.market)}</td>
          <td class="num ${sCls(f.ic_discovery, 0.01)}">${fmtR(f.ic_discovery)}</td><td class="num ${sCls(f.ic_confirm, 0.01)}">${fmtR(f.ic_confirm)}</td>
          <td class="num hide-sm ${sCls(f.ic_other, 0.01)}">${fmtR(f.ic_other)}</td><td class="num hide-sm ${sCls(f.net_r)}">${fmtR(f.net_r)}</td>
          <td>${f.confirmed ? `<span class="pos">✓</span>` : f.same_as_confirmed ? `<span class="muted">重複</span>` : "–"}</td></tr>`).join("")}</tbody></table></div>
          <p class="muted">${rows.length} 個因子${rows.length > 300 ? "，只列前 300 個" : ""}，依確認 IC 排序。</p>` : `<div class="empty">沒有符合的因子</div>`;
      };
      draw();
      $id("f-q").addEventListener("input", (e) => { fs.q = e.target.value; draw(); });
      $id("f-conf").addEventListener("change", (e) => { fs.fconf = e.target.checked; draw(); });
      bind("f-fmk", "m", "fmk", draw);
    } else {
      const F = fac, inCls = F.assets;
      const tiers = [...new Set(inCls.map((a) => a.tier))];
      body.innerHTML = `<p class="muted">加密幣各資產最新一週（${h(F.week)}）的 6 類因子分數，橫向名次，+0.5 最強、-0.5 最弱，總分前 20% 標「多」、後 20% 標「空」。</p>
        <input id="f-q" class="search" placeholder="搜尋資產（例如 BTC、SOL）" value="${h(fs.q)}">
        ${chips("f-side", "s", [["all", "全部"], ["多", "看多"], ["空", "看空"], ["中性", "中性"]], fs.side)}
        ${chips("f-tier", "t", [["all", "所有市值"], ...tiers.map((k) => [k, "市值" + k])], fs.tier)}<div id="f-tbl"></div>`;
      if (fs.sort === "total_r") fs.sort = "rank";
      const draw = () => {
        const q = fs.q.trim().toLowerCase();
        const rows = inCls.filter((a) => (fs.side === "all" || a.side === fs.side) && (fs.tier === "all" || a.tier === fs.tier) && (!q || a.sym.toLowerCase().includes(q)));
        const key = fs.sort;
        rows.sort(key === "rank" ? (a, b) => a.rank - b.rank : key === "sym" ? (a, b) => a.sym.localeCompare(b.sym) : (a, b) => (b.groups[key] ?? -9) - (a.groups[key] ?? -9));
        $id("f-tbl").innerHTML = rows.length ? `<div class="tbl"><table><thead><tr>${sortTh("sym", "資產", "")}${sortTh("rank", "總分")}<th class="hide-sm">方向</th><th class="hide-sm">近 12 週</th>${F.factor_groups.map((g) => sortTh(g, g, "num hide-sm")).join("")}</tr></thead><tbody>${rows.map((a) => `<tr>
          <td><b>${h(a.sym)}</b> <span class="muted">${h(a.tier)}</span></td><td class="num ${sCls(a.composite, 0.2)}">${fmtS(a.composite)} <span class="muted">#${a.rank}</span></td>
          <td class="hide-sm">${a.side === "中性" ? "–" : a.side === "多" ? `<span class="pos">多</span>` : `<span class="neg">空</span>`}</td><td class="hide-sm">${sparkSvg(a.hist)}</td>
          ${F.factor_groups.map((g) => `<td class="num hide-sm ${sCls(a.groups[g], 0.2)}">${fmtS(a.groups[g])}</td>`).join("")}</tr>`).join("")}</tbody></table></div>
          <p class="muted">${rows.length} / ${inCls.length} 個資產。手機上只顯示總分。</p>` : `<div class="empty">沒有符合的資產</div>`;
        $id("f-tbl").querySelectorAll("th[data-k]").forEach((t) => t.addEventListener("click", () => { fs.sort = t.dataset.k; draw(); }));
      };
      draw();
      $id("f-q").addEventListener("input", (e) => { fs.q = e.target.value; draw(); });
      bind("f-side", "s", "side", draw); bind("f-tier", "t", "tier", draw);
    }
  }

  // ---------- 策略研究 ----------
  let filter = "all", query = "";
  async function loadResearch() {
    if (!research) research = await getJson("perf/research.json");
    return research;
  }

  async function renderResearch() {
    dropCharts();
    const el = $id("research-view");
    let R;
    try { R = await loadResearch(); } catch (e) { el.innerHTML = `<div class="panel">報告索引讀不到：${h(e.message)}</div>`; return; }
    const all = R.groups.flatMap((g) => g.items);
    const count = (s) => all.filter((x) => s === "all" || x.status === s).length;
    const stats = ["all", "live", "observe", "pending", "keep", "rejected", "info"].filter((s) => s === "all" || count(s));
    el.innerHTML = `
      <div class="panel">
        <h3>策略研究</h3>
        <p class="muted">每個想法都用幣安 2020 年起（部分 2017 年起）的資料回測，前後兩段互相驗證。
        上線條件：兩段時期都賺、同日同向合併後 t ≥ 2、贏過隨機進場。共 ${all.length} 份報告。</p>
        <div class="funnel">${["live", "observe", "pending", "rejected"].map((s) => `<div class="${STATUS_CLASS[s]}"><b>${count(s)}</b><span>${R.status[s]}</span></div>`).join("")}</div>
        <input id="rs-q" class="search" placeholder="搜尋報告（例如 止損、SMC、回撤）" value="${h(query)}">
        <div class="chips">${stats.map((s) => `<button data-f="${s}" class="${filter === s ? "on" : ""}">${s === "all" ? "全部" : R.status[s]} ${count(s)}</button>`).join("")}</div>
      </div>
      <div id="rs-list"></div>`;
    const draw = () => {
      const q = query.trim().toLowerCase();
      const html = R.groups.map((g) => {
        const items = g.items.filter((x) => (filter === "all" || x.status === filter) &&
          (!q || `${x.title} ${x.summary}`.toLowerCase().includes(q)));
        if (!items.length) return "";
        return `<h4 class="grp">${h(g.name)}</h4>${items.map((x) => `
          <a class="panel rcard" href="#research/${encodeURIComponent(x.file)}">
            <div class="row-between"><b>${h(x.title)}</b><span class="st ${STATUS_CLASS[x.status]}">${h(R.status[x.status])}</span></div>
            <p>${h(x.summary)}</p><span class="muted">${h(x.date)}</span></a>`).join("")}`;
      }).join("");
      $id("rs-list").innerHTML = html || `<div class="empty">沒有符合的報告</div>`;
    };
    draw();
    $id("rs-q").addEventListener("input", (e) => { query = e.target.value; draw(); });
    el.querySelectorAll("[data-f]").forEach((b) => b.addEventListener("click", () => {
      filter = b.dataset.f; el.querySelectorAll("[data-f]").forEach((x) => x.classList.toggle("on", x === b)); draw();
    }));
  }

  async function renderReport(file) {
    dropCharts();
    const el = $id("research-view");
    if (!/^[\w\-/]+\.md$/.test(file) || file.includes("..")) { el.innerHTML = `<div class="panel">找不到這份報告</div>`; return; }
    el.innerHTML = `<div class="empty">讀取中…</div>`;
    let meta = null;
    try { meta = (await loadResearch()).groups.flatMap((g) => g.items).find((x) => x.file === file); } catch { /* 沒有索引也能讀全文 */ }
    let text;
    try {
      const r = await fetch(`reports/${file}`, { cache: "no-store" });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      text = await r.text();
    } catch (e) { el.innerHTML = `<div class="panel"><a href="#research">‹ 所有報告</a><p>報告讀不到：${h(e.message)}</p></div>`; return; }
    const dir = file.includes("/") ? file.slice(0, file.lastIndexOf("/") + 1) : "";
    el.innerHTML = `<div class="panel report">
      <div class="row-between"><a href="#research">‹ 所有報告</a>${meta ? `<span class="st ${STATUS_CLASS[meta.status]}">${h(research.status[meta.status])}</span>` : ""}</div>
      <article class="md">${markdown(text, dir)}</article></div>`;
    window.scrollTo(0, 0);
  }

  // 精簡版 Markdown：標題、段落、清單（含縮排）、表格、程式碼、引用、粗體、連結
  function inline(s, dir) {
    return h(s)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
      .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<i>$2</i>")
      .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, t, u) => {
        const url = u.replace(/&amp;/g, "&");
        if (/^https?:\/\//.test(url)) return `<a href="${h(url)}" target="_blank" rel="noopener">${t}</a>`;
        if (/\.md(#.*)?$/.test(url)) {
          const parts = (dir + url.replace(/#.*$/, "")).split("/");
          const out = [];
          for (const p of parts) { if (p === "..") out.pop(); else if (p && p !== ".") out.push(p); }
          return `<a href="#research/${encodeURIComponent(out.join("/"))}">${t}</a>`;
        }
        return t;
      });
  }

  function markdown(src, dir) {
    const lines = src.replace(/\r/g, "").split("\n");
    const out = [];
    let i = 0;
    const isTable = (k) => /^\s*\|/.test(lines[k] || "") && /^\s*\|?\s*:?-{2,}/.test(lines[k + 1] || "");
    const cells = (l) => l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
    while (i < lines.length) {
      const l = lines[i];
      if (/^```/.test(l)) {
        const buf = [];
        for (i++; i < lines.length && !/^```/.test(lines[i]); i++) buf.push(lines[i]);
        i++;
        out.push(`<pre><code>${h(buf.join("\n"))}</code></pre>`);
      } else if (/^#{1,6}\s/.test(l)) {
        const n = l.match(/^#+/)[0].length;
        out.push(`<h${n}>${inline(l.replace(/^#+\s*/, ""), dir)}</h${n}>`);
        i++;
      } else if (isTable(i)) {
        const head = cells(l);
        i += 2;
        const body = [];
        for (; i < lines.length && /^\s*\|/.test(lines[i]); i++) body.push(cells(lines[i]));
        out.push(`<div class="tbl"><table><thead><tr>${head.map((c) => `<th>${inline(c, dir)}</th>`).join("")}</tr></thead><tbody>
          ${body.map((r) => `<tr>${r.map((c) => `<td>${inline(c, dir)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`);
      } else if (/^\s*([-*+]|\d+\.)\s/.test(l)) {
        // 清單：用縮排決定層級
        const stack = [];
        let html = "";
        for (; i < lines.length && (/^\s*([-*+]|\d+\.)\s/.test(lines[i]) || (/^\s{2,}\S/.test(lines[i]) && stack.length)); i++) {
          const li = lines[i];
          const m = li.match(/^(\s*)([-*+]|\d+\.)\s+(.*)$/);
          if (!m) { html += " " + inline(li.trim(), dir); continue; }
          const ind = m[1].length, tag = /\d/.test(m[2]) ? "ol" : "ul";
          while (stack.length && ind < stack[stack.length - 1].ind) html += `</li></${stack.pop().tag}>`;
          if (!stack.length || ind > stack[stack.length - 1].ind) { html += `<${tag}>`; stack.push({ ind, tag }); }
          else html += "</li>";
          html += `<li>${inline(m[3], dir)}`;
        }
        while (stack.length) html += `</li></${stack.pop().tag}>`;
        out.push(html);
      } else if (/^>\s?/.test(l)) {
        const buf = [];
        for (; i < lines.length && /^>\s?/.test(lines[i]); i++) buf.push(lines[i].replace(/^>\s?/, ""));
        out.push(`<blockquote>${inline(buf.join(" "), dir)}</blockquote>`);
      } else if (/^\s*(-{3,}|\*{3,})\s*$/.test(l)) {
        out.push("<hr>");
        i++;
      } else if (!l.trim()) {
        i++;
      } else {
        const buf = [];
        for (; i < lines.length && lines[i].trim() && !/^(#{1,6}\s|```|>|\s*([-*+]|\d+\.)\s)/.test(lines[i]) && !isTable(i); i++) buf.push(lines[i]);
        out.push(`<p>${buf.map((x) => inline(x, dir)).join("<br>")}</p>`);
      }
    }
    return out.join("\n");
  }

  window.addEventListener("hashchange", route);
  // 自動交易紀錄每 5 分鐘重讀一次（網站本身每 15 分鐘更新）
  setInterval(async () => {
    try { trader = await getJson("data/trader.json"); if (page === "perf" && !location.hash.startsWith("#perf/bt")) renderPerf(); } catch { /* 下次再試 */ }
  }, 300000);
  route();
})();
