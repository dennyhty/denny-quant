/* 交易訊號網頁：幣安 USDT 永續合約的實盤維加斯 4H / 2H。資料來自 data/*.json（GitHub 排程更新）或本機 signal_server.py 的 /api/*。 */
"use strict";

// 依瀏覽器的時區顯示（Denny 在 UTC+7；原本寫死台北時間會差一小時）
const TZ = Intl.DateTimeFormat().resolvedOptions().timeZone || "Asia/Taipei";
const TZ_SHIFT = -new Date().getTimezoneOffset() * 60; // 圖表和其他時間一樣用瀏覽器時區（秒）
const INTERVAL_SEC = { "15M": 900, "30M": 1800, "60M": 3600, "2H": 7200, "4H": 14400, "8H": 28800, "12H": 43200, "1D": 86400 };
const LABEL = { "60M": "1H" };
const KIND_TEXT = { TP1: "TP1 觸及", TP2: "TP2 觸及", TP3: "TP3 觸及", STOP_MOVED: "保護止損移動",
  SL: "止損出場", BE_EXIT: "保本出場", PROTECT_EXIT: "保護止損出場", TRAIL_MOVED: "追蹤止損上移", TRAIL_EXIT: "追蹤止損出場", TIMEOUT: "逾時平倉", NEW: "新訊號", FILLED: "掛單成交", EXPIRED: "未成交取消" };

/** 出場規則的文字。訊號的 exit 沒寫就是舊的預設：TP1/2/3 各平 1/3。 */
function exitRuleText(s) {
  const e = s.exit || {};
  const n = s.tps.length;
  if (e.limit) {  // 日線吞沒：掛單進場、1R 平一半、其餘等 EMA20
    const rr = +(Math.abs(s.tps[0] - s.price) / Math.abs(s.price - s.sl)).toFixed(2);
    return `掛單在吞沒 K 實體一半（${fp(s.price)}），${e.fill_bars || 3} 天內沒成交就取消；成交後止損 1.5 倍 ATR（從掛單價算），TP1（${rr}R）平一半、止損移到保本，另一半等日線收盤跌回（空單漲回）EMA20 才平倉；${e.max_bars || 60} 根日線到期`;
  }
  const parts = (e.portions || [1 / 3, 1 / 3, 1 / 3]).slice(0, n);
  const fr = (p) => Math.abs(p - 0.5) < 1e-6 ? "一半" : Math.abs(p - 1 / 3) < 1e-6 ? "1/3" : Math.abs(p - 0.25) < 1e-6 ? "1/4" : `${Math.round(p * 100)}%`;
  const risk = Math.abs(s.price - s.sl);
  const rs = s.tps.map((t) => `${+(Math.abs(t - s.price) / risk).toFixed(2)}R`);
  let text = s.tps.map((_, k) => `TP${k + 1}（${rs[k]}）平${fr(parts[k])}`).join("、") + "；TP1 後止損移到 BE";
  if (n >= 3) text += "，TP2 後移到 TP1";
  if (e.trail) text += `；剩下的倉位用追蹤止損：進場後最${dir(s) > 0 ? "高" : "低"}價往回 ${e.trail_atr || ""} 倍 ATR（${fp(e.trail, s.price)}，約 ${(e.trail / s.price * 100).toFixed(2)}%）`;
  return text;
}

let state = null;
let tab = "OPEN";
// 週期篩選：ALL 或 state.intervals 裡的一個（"4H"、"2H"）
let ivFilter = (() => { try { return localStorage.getItem("iv") || "ALL"; } catch { return "ALL"; } })();
const ivOf = (label) => (label === "1H" ? "60M" : label);
const usedIvs = () => state.intervals.map(ivOf);
/** 網站只放實盤策略（沒有觀察組標籤的）在加密貨幣上的訊號；舊資料裡的觀察組、美股/商品一律不顯示。 */
const isLive = (name, m = "crypto") => {
  const st = state.strategies[name];
  return !!st && m === "crypto" && !st.tag && !(st.market_tags || {})[m];
};
/** 週期篩選列。瀏覽器快取了舊版 index.html 時沒有這個元素，就自己補在統計上面，免得整頁的程式停住。 */
function ivTabsEl() {
  let el = document.getElementById("ivtabs");
  if (!el) {
    el = document.createElement("div");
    el.id = "ivtabs";
    el.className = "tabs ivtabs hidden";
    const row = document.getElementById("stats");
    if (row) row.before(el); else document.body.prepend(el);
  }
  return el;
}
let current = null;          // 目前打開的訊號
let chart = null, candleSeries = null, emaSeries = {}, priceLines = [];
let ind = null; // RSI / MACD 副圖的 series
let chartData = null;
let live = false;
let notified = null;         // 已經跳過瀏覽器通知的 id
const $ = (id) => document.getElementById(id);

// ---------- 格式 ----------
const pair = (sym) => sym.replace("_USDT_PERP", "/USDT");
const lbl = (iv) => LABEL[iv] || iv;
function fmtTime(ms, withSec = true) {
  const d = new Date(ms);
  const p = new Intl.DateTimeFormat("zh-TW", { timeZone: TZ, year: "numeric", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit", second: withSec ? "2-digit" : undefined, hour12: false }).formatToParts(d);
  const g = (t) => (p.find((x) => x.type === t) || {}).value;
  return `${g("year")}/${g("month")}/${g("day")} ${g("hour")}:${g("minute")}${withSec ? ":" + g("second") : ""}`;
}
function fmtShort(ms) { return fmtTime(ms, false).slice(5); }
// 訊號的 time 已經是訊號 K 線的「收盤」時間（= 確認、推播的時間），直接顯示；
// TP / 止損事件的 time 是事件那根 K 線的「開盤」時間，事件發生在那根 K 線裡某個時刻，顯示成時間區間。
const barMs = (iv) => (INTERVAL_SEC[iv] || 0) * 1000;
const ivOfId = (id) => String(id).split("|")[1];
const closeTime = (ms, iv) => ms + barMs(iv);
function hhmm(ms) { return fmtTime(ms, false).slice(11); }
/** 事件發生在哪根 K 線：「10/13 10:00–12:00」。 */
function barRange(ms, iv) { return `${fmtShort(ms)}–${hhmm(closeTime(ms, iv))}`; }
/** 事件實際被偵測到的時間（瀏覽器時區）。網站每 15 分鐘掃一次，所以和真正觸價最多差 15 分鐘左右；
 * 第一次上線補記的舊事件沒有偵測時間，改顯示它發生在哪根 K 線。 */
function eventTime(sid, kind, t) {
  const iv = ivOfId(sid);
  const n = ((state && state.notifications) || []).find((x) => x.id === `${sid}|${kind}|${t}`);
  if (n && !n.initial && n.created) return fmtTime(n.created, false);
  return kind === "NEW" ? `${fmtTime(t, false)} 收盤確認` : `${barRange(t, iv)} 之間`;
}
function decimals(p) {
  if (!p) return 2;
  const a = Math.abs(p);
  return a >= 1000 ? 2 : a >= 10 ? 3 : a >= 1 ? 4 : Math.min(8, Math.ceil(-Math.log10(a)) + 3);
}
const fp = (p, ref) => (p == null ? "—" : Number(p).toFixed(decimals(ref ?? p)));
const pct = (x) => (x == null ? "—" : `${x >= 0 ? "+" : ""}${x.toFixed(2)}%`);
function ago(ms) {
  const m = (Date.now() - ms) / 60000;
  if (m < 60) return `${Math.max(1, Math.round(m))} 分鐘前觸發`;
  if (m < 1440) return `${Math.round(m / 60)} 小時前觸發`;
  return `${Math.round(m / 1440)} 天前觸發`;
}
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const mk = (s) => s.market || "crypto";
const coinHtml = (s) => `${pair(s.symbol).split("/")[0]}<small>/USDT</small>`;
/** 實盤規則回測摘要（web/perf/summary.json，research/site_performance.py 產生），key 是 4H+2H / 4H / 2H。 */
let btSummary = {};
const btFor = (iv) => btSummary[iv === "ALL" ? "4H+2H" : lbl(iv)];

// ---------- 計算 ----------
function dir(s) { return s.side === "LONG" ? 1 : -1; }
function priceMove(s, price) { return price == null ? null : (dir(s) * (price - s.price) / s.price) * 100; }
/** 還在進行中（持倉中，或限價單掛著還沒成交）。 */
const isActive = (s) => s.track.status === "OPEN" || s.track.status === "PENDING";
/** 1 倍槓桿下的倉位盈虧 %：已平倉部分（扣手續費）+ 剩餘倉位的浮動。限價單還沒成交（或沒成交取消）沒有倉位，是 0。 */
function positionPnl(s, price) {
  const t = s.track;
  if (t.status === "PENDING" || t.status === "EXPIRED") return 0;
  if (t.status === "CLOSED" || price == null) return t.realized_pct;
  return t.realized_pct + t.remaining * priceMove(s, price);
}

// ---------- 資料 ----------
async function api(path) {
  const r = await fetch(path, { cache: "no-store" });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.status);
  return r.json();
}
// 兩種模式：本機 signal_server.py（有 /api），或 GitHub Pages 靜態網站（讀 data/*.json，由排程更新）
let STATIC = null;
// 這一版程式的版本號（部署時加在 app.js?v= 上）；網站改版後，一直開著的分頁會自己重新載入
const APP_VERSION = new URL(document.currentScript.src).searchParams.get("v");
let livePrices = {};   // 靜態模式下，瀏覽器直接向 Binance 合約抓的即時價
let livePricesAt = 0;

async function loadState() {
  if (STATIC !== true) {
    try { const st = await api("api/state"); STATIC = false; return st; } catch (e) { if (STATIC === false) throw e; }
  }
  STATIC = true;
  return api(`data/state.json?t=${Date.now()}`);
}

/** 靜態網站在瀏覽器直接抓幣安 U 本位合約的即時價（快照之後的價格變化）。 */
async function loadLivePrices() {
  try {
    const rows = await (await fetch("https://fapi.binance.com/fapi/v1/ticker/price", { cache: "no-store" })).json();
    livePrices = Object.fromEntries(rows.map((r) => [r.symbol, Number(r.price)]));
    livePricesAt = Date.now();
  } catch { /* 抓不到就用快照價 */ }
}

function applyLivePrices() {
  for (const s of state.signals) {
    s.liveSource = "snapshot";
    const p = livePrices[s.symbol.replace("_USDT_PERP", "USDT")];
    // 和掃描時的價格差太多就不用（保險，避免代號對錯）
    if (p && s.live && Math.abs(p / s.live - 1) < 0.2) { s.live = p; s.liveSource = "binance"; }
  }
}

let firstPaint = true;
async function refresh() {
  // 靜態網站（非本機）一次把要用的檔案同時抓，不要一個接一個等；即時價不擋第一次畫面，抓到再更新
  const staticHost = !/^(localhost|127\.|\[::1\])/.test(location.hostname);
  if (staticHost) STATIC = true;
  const needSummary = !btSummary["4H+2H"];
  const pending = {
    version: staticHost && APP_VERSION ? api(`data/version.json?t=${Date.now()}`).catch(() => null) : null,
    summary: needSummary ? api(`perf/summary.json?v=${APP_VERSION || ""}`).catch(() => null) : null,
    skip: staticHost ? loadSkipInfo() : null,
    live: staticHost ? loadLivePrices() : null,
  };
  try {
    state = await loadState();
  } catch (e) {
    $("foot").textContent = `無法讀取資料：${e.message}`;
    return;
  }
  const ver = pending.version && (await pending.version);
  if (ver && ver.version && ver.version !== APP_VERSION) { location.reload(); return; }
  if (STATIC && !pending.live) { pending.skip = loadSkipInfo(); pending.live = loadLivePrices(); }
  if (needSummary) btSummary = (await pending.summary) || btSummary;
  if (pending.skip) await pending.skip;
  const paint = () => {
    handleNotifications();
    renderList();
    if (current) {
      const s = state.signals.find((x) => x.id === current.id);
      if (s) { current = s; renderDetailHead(); renderLevels(); }
    }
    openTrade();
  };
  if (STATIC && !firstPaint) { await pending.live; applyLivePrices(); paint(); return; }
  paint();
  if (STATIC) { firstPaint = false; pending.live.then(() => { applyLivePrices(); paint(); }); }
}

// ---------- 列表 ----------
const fmtR = (x) => (x == null ? "—" : `${x >= 0 ? "+" : ""}${x.toFixed(3)}R`);
/** 列表上方一塊小摘要：實盤規則回測 + 幣安實盤，詳細的在「績效」分頁。 */
function renderStats() {
  const bt = btFor(ivFilter);
  // 只顯示實盤（Denny 2026-12-27）：原本這格是「每個訊號都跟」的假設結果，和實盤差很多，容易看錯
  // 選了週期就和左邊同一個策略比（4H/2H = 維加斯、1D = 日線吞沒；新幣、下架做空的單也記成 4H，要排掉）；全部週期 = 全部策略
  const wantStrat = ivFilter === "1D" ? "engulf_1d" : "vegas_trend";
  const ivOk = (x) => ivFilter === "ALL" || (x.interval === ivFilter && (x.strategy || "vegas_trend") === wantStrat);
  const led = liveBook ? (liveBook.ledger || []).filter(ivOk) : null;
  const lv = led && { n: led.length, wins: led.filter((x) => x.r > 0).length, sum: led.reduce((t, x) => t + (x.r || 0), 0),
    open: (liveBook.positions || []).filter(ivOk).length };   // 含掛單，和績效頁的「持倉」同一個數
  const name = ivFilter === "ALL" ? "4H + 2H" : lbl(ivFilter);
  $("stats").innerHTML = `<div class="sum-row">
      <div><span class="muted">實盤規則回測 · ${name}</span>${bt ? `<b>${bt.trades.toLocaleString()} 筆 · 勝率 ${(bt.win_rate * 100).toFixed(0)}% · 每筆 ${fmtR(bt.avg_r)}</b>
        <span class="muted">${bt.start.slice(0, 7)} ~ ${bt.end.slice(0, 7)}，最大回撤 ${bt.max_dd_pct.toFixed(0)}%（每筆風險 0.3%）</span>` : "<b>—</b>"}</div>
      <div><span class="muted">幣安實盤（已平倉）${ivFilter === "ALL" ? " · 全部策略" : ""}</span>
        <b>${lv ? `${lv.n} 筆${lv.n ? ` · 勝率 ${(lv.wins / lv.n * 100).toFixed(0)}% · 每筆 ${fmtR(lv.sum / lv.n)}` : ""}` : "—"}</b>
        <span class="muted">${lv ? `持倉 ${lv.open} 張` : "還沒拿到交易程式的紀錄"}</span></div>
    </div>
    <a class="sum-link" href="#perf">幣安自動交易和完整回測 →</a>`;
}

function ladderHtml(s, price) {
  const t = s.track, d = dir(s);
  const kinds = new Set(t.events.map((e) => e.kind));
  // 網站訊號資料約 15 分鐘才更新一次。持倉中的單，價格（即時價，或進場後 K 線的最高/最低）已經碰到的 TP 先標成已到
  let best = price;
  if (t.status === "OPEN" && chartData && chartData.symbol === s.symbol && chartData.interval === s.interval) {
    for (const c of chartData.candles) {
      if (c.time >= s.time / 1000) best = best == null ? (d > 0 ? c.high : c.low) : d > 0 ? Math.max(best, c.high) : Math.min(best, c.low);
    }
  }
  const reached = (p) => t.status === "OPEN" && best != null && d * (best - p) >= 0;
  const rows = s.tps.map((p, k) => [`TP${k + 1}`, p, kinds.has(`TP${k + 1}`) || reached(p), "tp"]).reverse();
  if (t.trailing) rows.unshift(["追蹤止損", t.stop, kinds.has("TRAIL_EXIT"), "be"]);
  const lim = !!(s.exit && s.exit.limit);
  if (s.tps.length > 1 || !lim) rows.push(["BE", t.be, kinds.has("BE_EXIT"), "be"]);
  rows.push([lim ? "掛單價" : "進場", s.price, true, "entry"], ["SL", s.sl, kinds.has("SL"), "sl"]);
  return `<div class="ladder">${rows.map(([name, p, hit, cls]) => {
    const dist = d * (p - s.price) / s.price * 100;
    return `<div class="lv ${cls} ${hit && cls !== "entry" ? "hit" : ""}">
      <span>${name}</span><span class="bar"></span><span class="num">${fp(p, s.price)}</span>
      <span class="pct num">${cls === "entry" ? "" : pct(dist)}</span></div>`;
  }).join("")}</div>`;
}

function timelineHtml(s) {
  const ev = s.track.events;
  if (!ev.length) return "";
  return `<ul class="timeline">${ev.map((e) => {
    const bad = e.kind === "SL";
    return `<li class="${bad ? "bad" : ""}"><div>${esc(e.text)}</div>
      <div class="t num">${eventTime(s.id, e.kind, e.time)} · ${fp(e.price, s.price)} · ${KIND_TEXT[e.kind] || e.kind}</div></li>`;
  }).join("")}</ul>`;
}

function statusText(s) {
  const t = s.track;
  if (t.status === "OPEN") return { cls: "", text: "● 持倉中" };
  if (t.status === "PENDING") return { cls: "", text: "◌ 掛單中（未成交）" };
  if (t.status === "EXPIRED") return { cls: "closed", text: "未成交，已取消" };
  const last = t.events[t.events.length - 1];
  return { cls: "closed", text: `已結束 · ${KIND_TEXT[last.kind] || last.kind}` };
}

/** 交易程式的流動性門檻（近 30 天日均成交額 3,000 萬 U，2026-11-21 起）：低於門檻的訊號實盤不開倉。 */
const LIVE_MIN_ADV = 3e7;
function advChip(s) {
  const adv = (s.info || {}).adv_usdt;
  // 只有維加斯有成交額門檻；日線吞沒（engulf_1d）實盤不設門檻（Denny 2026-11-23）
  if (adv == null || adv >= LIVE_MIN_ADV || s.strategy === "engulf_1d") return "";
  return `<span class="chip warn-chip" title="近 30 天日均成交額 ${Math.round(adv / 1e4).toLocaleString()} 萬 U，低於 3,000 萬，實盤不做">成交額不足・實盤不做</span>`;
}

/** 交易程式沒開單的原因：記在 trader.json 的 skipped（依訊號 id 對上），加上實盤幣池（pool，不在裡面的幣不掃描）。
 *  成交額不足由 advChip 另外標（不用等交易程式回報）。 */
let skipInfo = {};
let livePool = null;
let takenIds = new Set();
let liveBook = null;   // trader.json 的實盤那本帳，通知網址（#t=）找不到訊號時用它說明那張單
const SKIP_LABEL = {
  funding: ["資金費率過濾・實盤不做", "維加斯空單規則：該幣最近一次資金費率為負，或幣池資金費率為負的比例過高（2026-12-01 起）"],
  breadth: ["全市場資金費率過濾・實盤不做", "維加斯空單規則：幣池 40% 以上的幣資金費率為負（2026-12-04 起，原 30%）"],
  dup: ["已有同向持倉・實盤不做", "同幣、同週期、同策略已經有一張單"],
  paused: ["暫停開倉・實盤不做", "實盤暫停開新倉"],
  cap: ["持倉已達上限・實盤不做", "同時持倉數已達上限"],
  size: ["下單量不足・實盤不做", "算出來的下單量太小，或最小下單量造成的風險超過上限"],
  balance: ["讀不到餘額・實盤不做", "當時讀不到帳戶餘額"],
};
function skipKey(s) {
  const base = `${s.symbol.replace("_USDT_PERP", "USDT")}|${s.interval}|${s.side}|${Math.round(s.time / 1000)}`;
  return s.strategy === "vegas_trend" ? base : `${base}|${s.strategy}`;
}
function skipChip(s) {
  const k = skipInfo[skipKey(s)];
  const lab = k && SKIP_LABEL[k.kind];
  if (lab) return `<span class="chip warn-chip" title="${esc(k.text)}。${lab[1]}">${lab[0]}</span>`;
  // 幣不在實盤掃描的名單裡（市值前 100 ∩ 幣安永續），交易程式根本不會看到這個訊號
  // 名單每月更新：只看本月（UTC）的訊號；已經開了單的不標
  const d = new Date(), monthStart = Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), 1);
  if (livePool && s.time >= monthStart && !takenIds.has(skipKey(s)) && !livePool.has(s.symbol.replace("_USDT_PERP", "USDT")))
    return `<span class="chip warn-chip" title="這個幣不在實盤掃描的名單（當月市值前 100 且幣安有永續）">不在實盤幣池・實盤不做</span>`;
  return "";
}
async function loadSkipInfo() {
  try {
    const t = await api(`data/trader.json?t=${Date.now()}`);
    skipInfo = {};
    const bk = (t.books || {});
    const book = bk.live || {};   // 只看實盤（Denny 2026-12-27 不要測試網資訊）
    // 補記（skip_backfill.json）：交易程式 12/4 前還不會記原因，從 VPS 日誌的「不做」那行補回來；程式自己的紀錄優先
    let back = {};
    try { back = await api(`skip_backfill.json?v=${APP_VERSION || ""}`); } catch { /* 沒有補記檔 */ }
    skipInfo = { ...back, ...(book.skipped || {}) };
    liveBook = book;
    takenIds = new Set([...(book.positions || []), ...(book.ledger || [])].map((x) => x.id));
    livePool = (book.pool || []).length ? new Set(book.pool) : null;
  } catch { /* 本機模式或還沒有資料 */ }
}

/** 盈虧數字旁的說明：持倉中是未實現，結束是已實現，限價單還沒成交（或取消）沒有倉位。 */
function pnlLabel(s) {
  const st = s.track.status;
  return st === "OPEN" ? "未實現盈虧" : st === "PENDING" ? "尚未成交" : st === "EXPIRED" ? "未成交" : "已實現盈虧";
}

function cardHtml(s) {
  const price = s.live;
  const pnl = positionPnl(s, price);
  const mv = priceMove(s, price);
  const st = statusText(s);
  const title = (state.strategies[s.strategy] || {}).title || s.strategy;
  return `<div class="panel card" data-id="${esc(s.id)}">
    <div class="row1"><span class="side ${s.side}">${s.side === "LONG" ? "做多" : "做空"}</span>
      <span class="pair">${coinHtml(s)}</span>
      <span class="chip">${s.label}</span>${advChip(s)}${skipChip(s)}
      <span class="status ${st.cls}">${st.text}</span></div>
    <div class="meta">${esc(title)} · ${ago(s.time)} · ${s.exit && s.exit.limit ? "掛單價" : "訊號價"} ${fp(s.price)}</div>
    ${s.exit && s.exit.limit ? `<div class="meta">掛單在吞沒 K 實體一半，${s.exit.fill_bars || 3} 天內沒成交就取消</div>` : ""}
    <div class="pnl"><div class="big num ${pnl >= 0 ? "up" : "down"}">${pct(pnl)}<small>${pnlLabel(s)}（1x）</small></div>
      <div class="right num">價格 ${pct(mv)}<br>現價 ${fp(price, s.price)}</div></div>
    ${ladderHtml(s, price)}
    ${timelineHtml(s)}
  </div>`;
}

/** 選了單一週期而且清單是空的時候，提醒其他週期還有幾筆。 */
function hiddenNote(inMarket) {
  if (ivFilter === "ALL") return "";
  const n = inMarket.filter((s) => s.interval !== ivFilter && (tab === "OPEN") === isActive(s)).length;
  return n ? `<br><span class="muted">其他週期還有 ${n} 筆，點上方「全部週期」查看</span>` : "";
}

function renderList() {
  const ivs = usedIvs();
  if (ivFilter !== "ALL" && !ivs.includes(ivFilter)) ivFilter = "ALL";
  renderStats();
  const inMarket = state.signals.filter((s) => isLive(s.strategy, mk(s)));
  ivTabsEl().classList.toggle("hidden", ivs.length < 2);
  ivTabsEl().innerHTML = ["ALL", ...ivs].map((iv) => {
    const n = inMarket.filter((s) => (iv === "ALL" || s.interval === iv) && isActive(s)).length;
    return `<button class="ivtab ${iv === ivFilter ? "active" : ""}" data-iv="${iv}">${iv === "ALL" ? "全部週期" : lbl(iv)} <span>${n || ""}</span></button>`;
  }).join("");
  const mine = inMarket.filter((s) => ivFilter === "ALL" || s.interval === ivFilter);
  const open = mine.filter(isActive);
  const closed = mine.filter((s) => !isActive(s));
  $("n-open").textContent = open.length;
  $("n-closed").textContent = closed.length;
  const shown = tab === "OPEN" ? open : closed;
  $("cards").innerHTML = shown.map(cardHtml).join("") ||
    `<div class="empty">${ivFilter === "ALL" ? "" : lbl(ivFilter) + " "}${tab === "OPEN" ? "目前沒有進行中的訊號" : "最近沒有已結束的訊號"}${
      tab === "OPEN" && closed.length ? `<br><small>最近 ${state.keep_days || 7} 天有 ${closed.length} 筆已經結束，點「已結束」查看</small>` : ""}${hiddenNote(inMarket)}</div>`;
  const n = state.markets && state.markets.crypto ? state.markets.crypto.symbols : state.symbols;
  $("foot").textContent = `監看幣安 USDT 永續合約 ${n} 個（市值前 100 名）· 週期 ${state.intervals.join("/")} · ` +
    `最後掃描 ${state.updated ? fmtTime(state.updated) : "—"}` +
    (STATIC ? ` · 每 15 分鐘更新（K 線收盤後約 1 分鐘推播新訊號）${livePricesAt ? " · 現價為幣安合約即時價" : ""}`
      : " · 每 30 秒更新頁面");
}

// ---------- 單一訊號 ----------
function renderDetailHead() {
  const s = current;
  const price = s.live;
  const i = s.info || {};
  const a = btFor(s.interval);
  $("detail-head").innerHTML = `<div class="dh">
    <div class="row1"><span class="pair">${pair(s.symbol)}</span><span class="chip">${s.label}</span>${advChip(s)}${skipChip(s)}
      <span class="dir ${s.side === "LONG" ? "up" : "down"}">${s.side}</span></div>
    <div class="muted">訊號時間 ${fmtTime(s.time)}（${s.label} K 線收盤確認）</div>
    <div class="prices"><div><span class="muted">${s.exit && s.exit.limit ? "掛單價" : "訊號價格"}</span><b class="num">${fp(s.price)}</b></div>
      <div><span class="muted">現價</span><b class="num ${priceMove(s, price) >= 0 ? "up" : "down"}">${fp(price, s.price)}</b></div></div>
    <details><summary>RSI 與策略資訊</summary><div class="kv num">
      <span>策略</span><span>${esc((state.strategies[s.strategy] || {}).title || s.strategy)}</span>
      <span>觸發原因</span><span>${esc(i.reason || "—")}</span>
      ${i.details ? i.details.map(([k, v]) => `<span>${esc(k)}</span><span>${esc(v)}</span>`).join("") + `<span>ATR</span><span>${fp(i.atr, s.price)}</span>`
        : `<span>訊號 RSI</span><span>${i.rsi ?? "—"}</span>
      <span>MACD DIF / DEA</span><span>${fp(i.macd, s.price)} / ${fp(i.macd_signal, s.price)}</span>
      <span>MACD 柱</span><span>${fp(i.hist, s.price)}</span>
      <span>ATR</span><span>${fp(i.atr, s.price)}</span>
      ${i.adv_usdt != null ? `<span>近 30 天日均成交額</span><span>${Math.round(i.adv_usdt / 1e4).toLocaleString()} 萬 U${i.adv_usdt < LIVE_MIN_ADV && s.strategy !== "engulf_1d" ? "（低於 3,000 萬，實盤不做）" : ""}</span>` : ""}
      ${i.adx != null ? `<span>ADX(14)</span><span>${i.adx}</span>` : ""}
      <span>EMA144 / 169</span><span>${fp(i.ema144)} / ${fp(i.ema169)}</span>`}
      ${a ? `<span>實盤規則回測</span><span>${s.label}：勝率 ${(a.win_rate * 100).toFixed(1)}%、每筆 ${fmtR(a.avg_r)}（${a.trades} 筆）</span>` : ""}
      <span>出場規則</span><span>${esc(exitRuleText(s))}</span>
      ${s.track.trailing && s.track.status === "OPEN" ? `<span>目前追蹤止損</span><span>${fp(s.track.stop, s.price)}</span>` : ""}
    </div></details>
    <div class="muted">現價更新 ${fmtTime(Date.now())} · 資訊每 30 秒更新</div></div>`;
}

function renderLevels() {
  const s = current;
  const pnl = positionPnl(s, s.live);
  $("detail-levels").innerHTML = `<div class="pnl"><div class="big num ${pnl >= 0 ? "up" : "down"}">${pct(pnl)}
      <small>${s.track.status === "OPEN" ? "未實現" : s.track.status === "PENDING" || s.track.status === "EXPIRED" ? "未成交" : "已實現"}（1x 含費）</small></div>
      <div class="right">${statusText(s).text}</div></div>
    ${ladderHtml(s, s.live)}${timelineHtml(s)}`;
}

function openDetail(id) {
  const s = state && state.signals.find((x) => x.id === id);
  if (!s) return;
  current = s;
  if (chart) setLive(false);
  $("list-view").classList.add("hidden");
  $("detail-view").classList.remove("hidden");
  $("back").classList.remove("hidden");
  $("subtitle").textContent = "訊號圖表";
  const sel = $("interval");
  const ivs = [s.interval, ...["15M", "60M", "4H", "1D"].filter((x) => x !== s.interval)];
  sel.innerHTML = ivs.map((iv, k) => `<option value="${iv}">${lbl(iv)}${k === 0 ? " · 原訊號" : ""}</option>`).join("");
  renderDetailHead();
  renderLevels();
  loadChart(s.interval, true);
  window.scrollTo(0, 0);
}

function closeDetail() {
  current = null;
  setLive(false);
  $("chart-panel").classList.remove("fs");
  $("detail-view").classList.add("hidden");
  $("list-view").classList.remove("hidden");
  $("back").classList.add("hidden");
  $("subtitle").textContent = "訊號列表";
  if (/^#[st]=/.test(location.hash)) history.replaceState(null, "", location.pathname);
}

// ---------- 圖表 ----------
function ensureChart() {
  if (chart) return;
  const el = $("chart");
  chart = LightweightCharts.createChart(el, {
    autoSize: true,
    layout: { background: { color: "#171a21" }, textColor: "#8a91a0" },
    grid: { vertLines: { color: "#1f2430" }, horzLines: { color: "#1f2430" } },
    rightPriceScale: { borderColor: "#262b36" },
    timeScale: { borderColor: "#262b36", timeVisible: true, secondsVisible: false },
    crosshair: { mode: 0 },
  });
  candleSeries = chart.addCandlestickSeries({
    upColor: "#22c58b", downColor: "#f0697a", borderVisible: false, wickUpColor: "#22c58b", wickDownColor: "#f0697a",
  });
  // RSI 與 MACD 各一張小圖，放在 K 線圖下方，左右捲動和縮放跟著 K 線圖同步
  const sub = (id) => LightweightCharts.createChart($(id), {
    autoSize: true,
    layout: { background: { color: "#171a21" }, textColor: "#8a91a0" },
    grid: { vertLines: { color: "#1f2430" }, horzLines: { color: "#1f2430" } },
    rightPriceScale: { borderColor: "#262b36", minimumWidth: 80, scaleMargins: { top: 0.12, bottom: 0.08 } },
    timeScale: { borderColor: "#262b36", visible: false },
    crosshair: { mode: 0 },
    handleScroll: false, handleScale: false,
  });
  chart.priceScale("right").applyOptions({ minimumWidth: 80 });
  if (!$("panes")) {
    $("chart").insertAdjacentHTML("afterend", `<div id="panes" class="panes">
      <div class="pane-tag">RSI(14)</div><div id="rsi-chart" class="sub-chart" style="height:130px"></div>
      <div class="pane-tag">MACD(12,26,9)</div><div id="macd-chart" class="sub-chart" style="height:120px"></div></div>`);
  }
  const rsiChart = sub("rsi-chart"), macdChart = sub("macd-chart");
  const line = (c, color, w = 1) => c.addLineSeries({ color, lineWidth: w, priceLineVisible: false,
    lastValueVisible: true, crosshairMarkerVisible: false, priceFormat: { type: "price", precision: 2, minMove: 0.01 } });
  ind = {
    charts: [rsiChart, macdChart],
    rsi: rsiChart.addLineSeries({ color: "#b07cff", lineWidth: 1.5, priceLineVisible: false, crosshairMarkerVisible: false,
      priceFormat: { type: "price", precision: 1, minMove: 0.1 },
      autoscaleInfoProvider: () => ({ priceRange: { minValue: 15, maxValue: 85 } }) }),
    hist: macdChart.addHistogramSeries({ priceLineVisible: false, lastValueVisible: false }),
    dif: line(macdChart, "#4fb3d9"),
    dea: line(macdChart, "#e6c35c"),
  };
  // vegas_trend 的 RSI 區間：做多 54–70、做空 30–46
  for (const [v, c] of [[70, "#f0697a"], [54, "#22c58b"], [46, "#f0697a"], [30, "#22c58b"]]) {
    ind.rsi.createPriceLine({ price: v, color: c, lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: "" });
  }
  chart.timeScale().subscribeVisibleLogicalRangeChange((r) => {
    if (r) for (const c of ind.charts) c.timeScale().setVisibleLogicalRange(r);
  });
  layoutPanes();
}

/** 「顯示 RSI / MACD」開關。舊版 index.html 快取裡沒有這些元素時不做事。 */
function layoutPanes() {
  const opt = $("opt-ind"), panes = $("panes");
  if (panes) panes.classList.toggle("hidden", !(opt ? opt.checked : true));
  if (ind && chart) {
    const r = chart.timeScale().getVisibleLogicalRange();
    if (r) for (const c of ind.charts) c.timeScale().setVisibleLogicalRange(r);
  }
}

/** Wilder RSI(14)，和後端 denny_quant/indicators.py 同算法。 */
function calcRsi(closes, n = 14) {
  const out = new Array(closes.length).fill(null);
  let g = 0, l = 0;
  for (let k = 1; k < closes.length; k++) {
    const d = closes[k] - closes[k - 1];
    const up = Math.max(d, 0), dn = Math.max(-d, 0);
    if (k === 1) { g = up; l = dn; } else { g += (up - g) / n; l += (dn - l) / n; }
    if (k >= n) out[k] = l === 0 ? 100 : 100 - 100 / (1 + g / l);
  }
  return out;
}

function calcEma(xs, n) {
  const a = 2 / (n + 1), out = [];
  xs.forEach((x, k) => out.push(k === 0 ? x : out[k - 1] + a * (x - out[k - 1])));
  return out;
}

/** MACD(12,26,9)：DIF、DEA、柱狀體。 */
function calcMacd(closes) {
  const f = calcEma(closes, 12), sl = calcEma(closes, 26);
  const dif = closes.map((_, k) => f[k] - sl[k]);
  const dea = calcEma(dif, 9);
  return { dif, dea, hist: dif.map((v, k) => v - dea[k]) };
}

function drawIndicators(candles) {
  const closes = candles.map((c) => c.close);
  const t = candles.map((c) => c.time + TZ_SHIFT);
  const r = calcRsi(closes), m = calcMacd(closes);
  const skip = 30; // 前幾根還在暖機，不畫
  // 每張圖都放滿同樣的 K 線時間（暖機段只放時間不放值），三張圖的邏輯位置才會一一對齊
  const pts = (arr) => arr.map((v, k) => (k < skip || v == null ? { time: t[k] } : { time: t[k], value: v }));
  ind.rsi.setData(pts(r));
  ind.dif.setData(pts(m.dif));
  ind.dea.setData(pts(m.dea));
  ind.hist.setData(m.hist.map((v, k) => ({ time: t[k], value: v,
    color: v >= 0 ? (v >= (m.hist[k - 1] ?? 0) ? "#22c58b" : "#1d7a5a") : (v <= (m.hist[k - 1] ?? 0) ? "#f0697a" : "#93404b") }))
    .map((p, k) => (k < skip ? { time: p.time } : p)));
  const r0 = chart.timeScale().getVisibleLogicalRange();
  if (r0) for (const c of ind.charts) c.timeScale().setVisibleLogicalRange(r0);
}

const EMA_COLORS = ["#e6c35c", "#4fb3d9", "#6f8cff", "#b07cff", "#d27cc0", "#9aa3b2"];

async function loadChart(interval, focusSignal) {
  ensureChart();
  $("interval-note").textContent = interval === current.interval ? "原訊號週期" : `原訊號為 ${current.label}`;
  let data;
  try {
    data = STATIC
      ? await api(`data/chart/${current.symbol}_${interval}.json?t=${state.updated}`)
      : await api(`api/chart?symbol=${encodeURIComponent(current.symbol)}&interval=${interval}&strategy=${current.strategy}`);
  } catch (e) {
    $("kinfo").textContent = `圖表載入失敗：${e.message}`;
    return;
  }
  chartData = data;
  if (interval === current.interval) renderLevels();
  const prec = decimals(current.price);
  candleSeries.applyOptions({ priceFormat: { type: "price", precision: prec, minMove: Math.pow(10, -prec) } });
  candleSeries.setData(data.candles.map((c) => ({ ...c, time: c.time + TZ_SHIFT })));
  const lastC = data.candles[data.candles.length - 1];
  if (STATIC && lastC && current.liveSource === "binance") {
    // 快照之後的價格變化：用即時價更新最後一根 K 線
    const p = current.live;
    candleSeries.update({ ...lastC, time: lastC.time + TZ_SHIFT, close: p, high: Math.max(lastC.high, p), low: Math.min(lastC.low, p) });
  }
  drawIndicators(STATIC && lastC && current.liveSource === "binance"
    ? [...data.candles.slice(0, -1), { ...lastC, close: current.live }] : data.candles);

  for (const s of Object.values(emaSeries)) chart.removeSeries(s);
  emaSeries = {};
  const showEmas = $("opt-emas").checked;
  Object.entries(data.emas).forEach(([name, pts], k) => {
    const s = chart.addLineSeries({ color: EMA_COLORS[k % EMA_COLORS.length], lineWidth: 1, priceLineVisible: false,
      lastValueVisible: false, crosshairMarkerVisible: false, visible: showEmas });
    s.setData(pts.map((p) => ({ time: p.time + TZ_SHIFT, value: p.value })));
    emaSeries[name] = s;
  });
  $("legend").innerHTML = Object.keys(data.emas).map((n, k) =>
    `<span style="--c:${EMA_COLORS[k % EMA_COLORS.length]}">${n}</span>`).join("");

  // 訊號標記：放在包含訊號收盤時間（前一秒）的那根 K 線
  const sigSec = current.time / 1000 - 1;
  let idx = -1;
  for (let k = 0; k < data.candles.length; k++) if (data.candles[k].time <= sigSec) idx = k;
  if (idx >= 0) {
    const long = current.side === "LONG";
    candleSeries.setMarkers([{ time: data.candles[idx].time + TZ_SHIFT, position: long ? "belowBar" : "aboveBar",
      color: long ? "#22c58b" : "#f0697a", shape: long ? "arrowUp" : "arrowDown",
      text: `${current.side} ${fp(current.price)}` }]);
  } else {
    candleSeries.setMarkers([]);
  }
  drawLevels();

  const l = data.last;
  if (l && l.time) {
    $("kinfo").innerHTML = `訊號 RSI ${current.info.rsi ?? "—"} · RSI・MACD<br>最新 K 棒 · ${fmtTime(l.time)}　開 ${fp(l.open)}　高 ${fp(l.high)}　低 ${fp(l.low)}　收 ${fp(l.close)}　RSI ${l.rsi.toFixed(2)}　MACD 柱 ${fp(l.hist, l.close)}`;
  }
  if (focusSignal) focusOnSignal(idx);
  else if (live) chart.timeScale().scrollToRealTime();
}

function drawLevels() {
  for (const pl of priceLines) candleSeries.removePriceLine(pl);
  priceLines = [];
  if (!$("opt-levels").checked) return;
  const s = current;
  const lines = [["進場", s.price, "#e6e8ee", 0], ["SL", s.sl, "#f0697a", 2],
    ...s.tps.map((p, k) => [`TP${k + 1}`, p, "#22c58b", 2])];
  if (s.track.stop !== s.sl) lines.push([s.track.trailing ? "追蹤止損" : "保護止損", s.track.stop, "#d9b45a", 1]);
  for (const [title, price, color, style] of lines) {
    priceLines.push(candleSeries.createPriceLine({ price, color, lineWidth: 1, lineStyle: style, axisLabelVisible: true, title }));
  }
}

function focusOnSignal(idx) {
  if (idx < 0) return chart.timeScale().fitContent();
  chart.timeScale().setVisibleLogicalRange({ from: idx - 90, to: idx + 30 });
}

let liveTimer = null;
function setLive(on) {
  live = on;
  $("btn-live").classList.toggle("on", on);
  $("live-dot").classList.toggle("on", on);
  $("live-hint").textContent = on ? "每 30 秒更新 K 線" : "點「最新價格」開啟即時更新";
  clearInterval(liveTimer);
  if (on && chart) {
    chart.timeScale().scrollToRealTime();
    liveTimer = setInterval(() => current && loadChart($("interval").value, false), 30000);
  }
}

// ---------- 通知 ----------
function lastSeen() { try { return Number(localStorage.getItem("lastSeenNote") || 0); } catch { return 0; } }
function setLastSeen(v) { try { localStorage.setItem("lastSeenNote", String(v)); } catch { /* 私密模式 */ } }

// 鈴鐺只放實盤策略在加密貨幣上的通知；舊資料裡的觀察組、美股/商品通知不顯示
const liveNotes = () => state.notifications.filter((n) =>
  !n.observe && String(n.text).includes("/USDT") && isLive(String(n.signal_id).split("|")[2]));

function handleNotifications() {
  const notes = liveNotes();
  const seen = lastSeen();
  const unread = notes.filter((n) => !n.initial && n.created > seen).length;
  $("badge").textContent = unread > 99 ? "99+" : unread;
  $("badge").classList.toggle("hidden", unread === 0);
  if (notified === null) { notified = new Set(notes.map((n) => n.id)); return; }
  for (const n of notes) {
    if (notified.has(n.id)) continue;
    notified.add(n.id);
    if (!n.initial && "Notification" in window && Notification.permission === "granted") {
      try { new Notification(KIND_TEXT[n.kind] || "訊號", { body: n.text, tag: n.id }); } catch { /* iOS 非安裝模式不支援 */ }
    }
  }
  if (!$("notif").classList.contains("hidden")) renderNotes();
}

function renderNotes() {
  const seen = lastSeen();
  $("notif-list").innerHTML = liveNotes().map((n) => `
    <div class="note ${!n.initial && n.created > seen ? "new" : ""}" data-id="${esc(n.signal_id)}">
      <div>${esc(n.text)}</div><div class="t num">${eventTime(n.signal_id, n.kind, n.time)} · ${KIND_TEXT[n.kind] || n.kind}</div></div>`).join("") ||
    `<div class="empty">還沒有通知</div>`;
  $("notif-list").insertAdjacentHTML("afterbegin", `<div class="muted" style="padding:4px 0 8px">時間是你這台裝置的時區，網站偵測到事件的時間；每 15 分鐘掃一次（:00、:15、:30、:45 後 15 秒），止盈止損和實際觸價最多差 15 分鐘左右；新訊號在 K 線收盤後約 1 分鐘推播，網站晚幾分鐘出現。</div>`);
  const perm = "Notification" in window ? Notification.permission : "unsupported";
  $("notif-perm").classList.toggle("hidden", perm === "granted" || perm === "unsupported");
}

function openNotes() {
  renderNotes();
  $("notif").classList.remove("hidden");
  setLastSeen(Date.now());
  $("badge").classList.add("hidden");
}

// ---------- 事件 ----------
$("cards").addEventListener("click", (e) => {
  const c = e.target.closest(".card");
  if (c) { location.hash = "s=" + encodeURIComponent(c.dataset.id); }
});
document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
  tab = b.dataset.tab;
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
  renderList();
}));
ivTabsEl().addEventListener("click", (e) => {
  const b = e.target.closest(".ivtab");
  if (!b) return;
  ivFilter = b.dataset.iv;
  try { localStorage.setItem("iv", ivFilter); } catch { /* 私密模式 */ }
  renderList();
});
$("back").addEventListener("click", closeDetail);
$("bell").addEventListener("click", openNotes);
$("notif-close").addEventListener("click", () => $("notif").classList.add("hidden"));
$("notif-list").addEventListener("click", (e) => {
  const n = e.target.closest(".note");
  if (!n) return;
  $("notif").classList.add("hidden");
  location.hash = "s=" + encodeURIComponent(n.dataset.id);
});
$("notif-perm").addEventListener("click", async () => {
  if ("Notification" in window) await Notification.requestPermission();
  renderNotes();
});
$("interval").addEventListener("change", (e) => loadChart(e.target.value, true));
$("btn-signal").addEventListener("click", () => {
  setLive(false);
  const sel = $("interval");
  if (sel.value !== current.interval) { sel.value = current.interval; loadChart(current.interval, true); }
  else {
    const sigSec = current.time / 1000 - 1;
    let idx = -1;
    chartData.candles.forEach((c, k) => { if (c.time <= sigSec) idx = k; });
    focusOnSignal(idx);
  }
});
$("btn-live").addEventListener("click", () => setLive(!live));
$("btn-full").addEventListener("click", () => {
  const el = $("chart-panel");
  if (document.fullscreenElement) document.exitFullscreen();
  else if (el.requestFullscreen) el.requestFullscreen();
  else el.classList.toggle("fs");
});
$("btn-more").addEventListener("click", () => $("more").classList.toggle("hidden"));
$("opt-levels").addEventListener("change", drawLevels);
$("opt-ind")?.addEventListener("change", () => chart && layoutPanes());
$("opt-emas").addEventListener("change", (e) => Object.values(emaSeries).forEach((s) => s.applyOptions({ visible: e.target.checked })));

/** Telegram 通知的網址 #t=<持倉 id>（LTCUSDT|2H|LONG|1798365600，非維加斯後面多一段策略名）：打開那張單。
 *  訊號還在列表就開訊號圖表；不在了（已結束太久）就用交易程式的紀錄說明這張單（只放 R）；
 *  通知比網站早到、資料還沒更新時顯示提示，下次重新抓資料（每 30 秒）再試。 */
function tradeNoteEl() {
  let el = $("trade-note");
  if (!el) {
    el = document.createElement("div");
    el.id = "trade-note";
    el.className = "panel hidden";
    $("list-view").prepend(el);
  }
  return el;
}
function openTrade() {
  const m = location.hash.match(/^#t=(.+)$/);
  const el = tradeNoteEl();
  if (!m || !state) { el.classList.add("hidden"); return; }
  let id;
  try { id = decodeURIComponent(m[1]); } catch { id = m[1]; }
  const s = state.signals.find((x) => isLive(x.strategy) && skipKey(x) === id);
  if (s) {
    el.classList.add("hidden");
    if (!current || current.id !== s.id) openDetail(s.id);
    return;
  }
  if (current) closeDetailKeepHash();
  const [sym, iv, side, sec, strat] = id.split("|");
  const strategy = strat || "vegas_trend";
  // 新幣做空、下架做空不在訊號列表上（只有交易程式看得到），這兩種永遠走這張說明
  const OFF_LIST = { new_listing: "新幣做空", delist_short: "下架做空", upbit_listing: "Upbit 開盤做空" };
  const title = OFF_LIST[strategy] || ((state.strategies || {})[strategy] || {}).title || strategy;
  const gone = OFF_LIST[strategy] ? "這個策略的單不會出現在訊號列表上" : "這張單的訊號已經不在列表上（列表只留近期訊號）";
  const head = sym && sec ? `${esc(sym.replace("USDT", "/USDT"))} ${esc(lbl(iv))} ${side === "LONG" ? "做多" : "做空"}（${esc(title)}）` : "這張單";
  const book = liveBook || {};
  const done = (book.ledger || []).find((x) => x.id === id);
  const held = (book.positions || []).find((x) => x.id === id);
  const skipped = (book.skipped || {})[id] || skipInfo[id];
  let body;
  const costNote = (c) => {
    if (!c) return "";
    const f = (v) => (v == null ? "—" : fmtR(v));
    const fund = c.funding == null ? (c.funding_shared ? "共用（分不開）" : "—") : fmtR(c.funding);
    return `成本明細：理想 ${f(c.ideal)}，進場滑價 ${f(c.slip_entry)}，出場滑價 ${f(c.slip_exit)}，手續費 ${f(c.fee)}${c.source === "estimate" ? "（估）" : ""}；資金費用 ${fund}（不含在結果裡）。`;
  };
  if (done) body = `已平倉，結果 ${fmtR(done.r)}，${esc(fmtTime(done.closed, false))} 結束。${costNote(done.cost)}${gone}，完整紀錄在<a href="#perf">績效</a>。`;
  else if (held) body = `持倉中${held.pending ? "（限價單還沒成交）" : ""}。${gone}，目前持倉在<a href="#perf">績效</a>。`;
  else if (skipped) body = `交易程式沒有開這張單：${esc(skipped.text || skipped.kind)}。`;
  else if (liveBook && liveBook.updated > Number(sec) * 1000 + 30 * 60000)
    body = `交易程式的紀錄裡沒有這張單：可能開倉失敗、限價單沒成交就取消，或結果不明。請看 Telegram 通知，必要時到幣安確認。`;
  else body = `網站資料還沒更新到這張單（通知比網站早到，網站約每 15 分鐘更新一次）。這頁會自動重試，也可以稍後再點一次通知的連結。`;
  el.innerHTML = `<div class="row1"><b>${head}</b></div><p class="meta">${body}</p>`;
  el.classList.remove("hidden");
}
function closeDetailKeepHash() {
  const h = location.hash;
  closeDetail();
  history.replaceState(null, "", location.pathname + h);
}

function route() {
  const m = location.hash.match(/^#s=(.+)$/);
  if (/^#t=/.test(location.hash)) openTrade();
  else if (m && state) { tradeNoteEl().classList.add("hidden"); openDetail(decodeURIComponent(m[1])); }
  else if (!m && current) closeDetail();
  else tradeNoteEl().classList.add("hidden");
}
window.addEventListener("hashchange", route);

(async function init() {
  await refresh();
  route();
  setInterval(refresh, 30000);
})();
