"""
Flash Strike AI - V50 Intelligent Scalping System (MetaApi / Render edition)
Deriv MT5 Volatility indices. M15 bias -> M5 setup -> M1 candle-close trigger.
No martingale. Stops never widened. DRY_RUN=true by default: signals are logged, no orders sent.
No profit guarantee: validate on demo (100+ trades per market) before any live use.
"""
import asyncio, csv, logging, math, os, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

# ----------------------------------------------------------------- config
def _f(k, d): return float(os.getenv(k, d))
def _i(k, d): return int(os.getenv(k, d))
def _b(k, d): return os.getenv(k, str(d)).strip().lower() in ("1", "true", "yes")

class Cfg:
    token        = os.getenv("METAAPI_TOKEN", "")
    account_id   = os.getenv("METAAPI_ACCOUNT_ID", "")
    symbol       = os.getenv("SYMBOL", "Volatility 50 Index")
    magic        = _i("MAGIC", 50050)
    dry_run      = _b("DRY_RUN", True)
    journal_dir  = os.getenv("JOURNAL_DIR", ".")
    # risk
    risk_pct     = _f("RISK_PERCENT", 0.5)
    rr           = _f("RR", 2.0)
    min_rr       = _f("MIN_ACCEPT_RR", 1.5)
    max_pos      = _i("MAX_POSITIONS", 2)
    max_losses   = _i("MAX_CONSEC_LOSSES", 3)
    daily_dd     = _f("DAILY_DD_PERCENT", 2.0)
    close_on_dd  = _b("CLOSE_ON_DAILY_DD", True)
    max_margin   = _f("MAX_MARGIN_USE_PCT", 50.0)
    max_overrun  = _f("MAX_RISK_OVERRUN", 1.5)
    value_per_lot = _f("PRICE_VALUE_PER_LOT", 0)   # P/L in account currency per 1.0 price unit per 1 lot; 0 = use contractSize
    # strategy
    atr_n        = _i("ATR_PERIOD", 14)
    ema_f        = _i("EMA_FAST", 50)
    ema_s        = _i("EMA_SLOW", 200)
    rsi_n        = _i("RSI_PERIOD", 14)
    swing_k      = _i("SWING_K", 3)
    use_pb       = _b("USE_PULLBACK", True)
    use_brk      = _b("USE_BREAKOUT", True)
    use_sr       = _b("USE_SR_REACTION", True)
    sl_buf       = _f("SL_BUFFER_ATR", 0.2)
    min_sl       = _f("MIN_SL_ATR", 0.8)
    max_sl       = _f("MAX_SL_ATR", 3.0)
    max_candle   = _f("MAX_CANDLE_ATR", 1.8)
    max_ext      = _f("MAX_EXTENSION_ATR", 2.5)
    ratio_min    = _f("ATR_RATIO_MIN", 0.70)
    ratio_max    = _f("ATR_RATIO_MAX", 1.80)
    rsi_buy      = (_f("RSI_BUY_MIN", 40), _f("RSI_BUY_MAX", 68))
    rsi_sell     = (_f("RSI_SELL_MIN", 32), _f("RSI_SELL_MAX", 60))
    max_spread_atr = _f("MAX_SPREAD_ATR", 0.12)
    cooldown_min = _i("COOLDOWN_MIN", 5)

C = Cfg
log = logging.getLogger("flashstrike")
logging.basicConfig(level=logging.WARNING, stream=sys.stdout,
                    format="%(asctime)s %(levelname)s %(message)s")
log.setLevel(logging.INFO)   # our messages only; hides noisy SDK HTTP lines

HEADER = ["time", "event", "position_id", "symbol", "direction", "setup", "entry_reason", "entry_price",
          "sl", "tp", "lots", "risk_money", "atr_m5", "spread", "m15_dir", "m5_dir", "m1_confirm", "rsi",
          "regime", "followed_rules", "exit_price", "pnl", "exit_reason"]

# ----------------------------------------------------------------- indicators
def ema(s, n): return s.ewm(span=n, adjust=False).mean()

def atr(df, n):
    pc = df.close.shift(1)
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()

def rsi(s, n):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn)).fillna(50)

def rev(a):  # MT5-style series: index 0 = forming bar (dummy), 1 = last closed, 2 = one before...
    return np.concatenate([[np.nan], np.asarray(a, float)[::-1]])

class Bars:
    def __init__(self, df, with_ema=False, with_rsi=False):
        self.o, self.h, self.l, self.c = rev(df.open), rev(df.high), rev(df.low), rev(df.close)
        self.atr = rev(atr(df, C.atr_n))
        self.n = len(self.c)
        if with_ema:
            self.e50, self.e200 = rev(ema(df.close, C.ema_f)), rev(ema(df.close, C.ema_s))
        if with_rsi:
            self.rsi = rev(rsi(df.close, C.rsi_n))

def swings(b: Bars, price):
    """Returns (dir, nearest_resistance, nearest_support) or None."""
    k, hs, ls, res, sup = C.swing_k, [], [], 0.0, 0.0
    for i in range(k + 1, b.n - k):
        if np.sum(b.h[i - k:i + k + 1] >= b.h[i]) == 1:
            hs.append(b.h[i])
            if b.h[i] > price and (res == 0 or b.h[i] < res): res = b.h[i]
        if np.sum(b.l[i - k:i + k + 1] <= b.l[i]) == 1:
            ls.append(b.l[i])
            if b.l[i] < price and (sup == 0 or b.l[i] > sup): sup = b.l[i]
    if len(hs) < 2 or len(ls) < 2: return None
    d = 1 if (hs[0] > hs[1] and ls[0] > ls[1]) else (-1 if (hs[0] < hs[1] and ls[0] < ls[1]) else 0)
    return d, res, sup

# ----------------------------------------------------------------- setups (M5 bars)
def pullback(d, b, a):
    if d > 0:
        return any(b.l[s] <= b.e50[s] + .3 * a for s in range(1, 5)) and b.c[1] > b.e50[1]
    return any(b.h[s] >= b.e50[s] - .3 * a for s in range(1, 5)) and b.c[1] < b.e50[1]

def breakout_retest(d, b, a):
    if d > 0:
        lv = np.max(b.h[8:31])
        br = next((s for s in range(3, 8) if b.c[s] > lv + .1 * a), None)
        if br is None or any(b.c[s] <= lv for s in range(1, br)): return None
        mn = min(b.l[1], b.l[2])
        return lv if (lv - .6 * a <= mn <= lv + .25 * a) else None
    lv = np.min(b.l[8:31])
    br = next((s for s in range(3, 8) if b.c[s] < lv - .1 * a), None)
    if br is None or any(b.c[s] >= lv for s in range(1, br)): return None
    mx = max(b.h[1], b.h[2])
    return lv if (lv - .25 * a <= mx <= lv + .6 * a) else None

def sr_reaction(d, b, a, sup, res):
    rng = b.h[1] - b.l[1]
    if d > 0:
        if sup <= 0: return None
        mn = min(b.l[1], b.l[2], b.l[3])
        if mn > sup + .3 * a or mn < sup - .6 * a or b.c[1] <= sup: return None
        rej = b.c[1] > b.o[1] or (rng > 0 and (min(b.o[1], b.c[1]) - b.l[1]) / rng >= .4)
        return sup if rej else None
    if res <= 0: return None
    mx = max(b.h[1], b.h[2], b.h[3])
    if mx < res - .3 * a or mx > res + .6 * a or b.c[1] >= res: return None
    rej = b.c[1] < b.o[1] or (rng > 0 and (b.h[1] - max(b.o[1], b.c[1])) / rng >= .4)
    return res if rej else None

def m1_confirm(d, b, a1):
    if abs(b.c[1] - b.o[1]) < .2 * a1: return False
    if d > 0:
        return b.c[1] > b.o[1] and (b.c[1] > b.h[2] or (b.c[2] < b.o[2] and b.c[1] > b.o[2] and b.o[1] <= b.c[2]))
    return b.c[1] < b.o[1] and (b.c[1] < b.l[2] or (b.c[2] > b.o[2] and b.c[1] < b.o[2] and b.o[1] >= b.c[2]))

# ----------------------------------------------------------------- evaluation
@dataclass
class Signal:
    dir: int; setup: str; entry: float; sl: float; tp: float; atr5: float; rsi: float; spread: float
    m15: int; m5: int; m1: str; regime: str; reason: str; key: str

def evaluate(b15: Bars, b5: Bars, b1: Bars, bid, ask, digits) -> (Optional[Signal], str):
    if b5.n < 250 or b15.n < 250 or b1.n < 30:
        return None, "Not enough history"
    mid, spread = (bid + ask) / 2, ask - bid
    a5, a15, a1 = b5.atr[1], b15.atr[1], b1.atr[1]
    avg = np.nanmean(b5.atr[1:51])
    if not (a5 > 0 and a1 > 0 and avg > 0): return None, "ATR not ready"
    ratio = a5 / avg
    if spread > C.max_spread_atr * a5: return None, "Spread unfavorable vs ATR"
    if ratio < C.ratio_min: return None, "Volatility too low"
    if ratio > C.ratio_max: return None, "Volatility spike"

    s15, s5 = swings(b15, mid), swings(b5, mid)
    if not s15 or not s5: return None, "Insufficient structure"
    d15, res15, sup15 = s15
    d5 = s5[0]
    m15 = 1 if (d15 == 1 and b15.e50[1] > b15.e200[1] and b15.c[1] > b15.e200[1]) else \
         (-1 if (d15 == -1 and b15.e50[1] < b15.e200[1] and b15.c[1] < b15.e200[1]) else 0)
    m5 = 1 if (d5 == 1 and b5.e50[1] > b5.e200[1]) else (-1 if (d5 == -1 and b5.e50[1] < b5.e200[1]) else 0)
    if m15 == 0: return None, "Ranging / unclear M15 structure"
    d = m15
    if m5 == -d: return None, "M5 structure opposes M15"

    if b5.h[1] - b5.l[1] > C.max_candle * a5: return None, "Large M5 candle (no chasing)"
    if b1.h[1] - b1.l[1] > C.max_candle * a1: return None, "Large M1 candle (no chasing)"
    if abs(b5.c[1] - b5.e50[1]) > C.max_ext * a5: return None, "Price extended from EMA50"

    setup, level, detail = "", 0.0, ""
    lv = breakout_retest(d, b5, a5) if C.use_brk else None
    if lv is not None: setup, level, detail = "BRK_RETEST", lv, "Breakout+retest of M5 level"
    elif C.use_pb and m5 == d and pullback(d, b5, a5): setup, detail = "PULLBACK", "Pullback to M5 EMA50 in trend"
    elif C.use_sr and m5 == d:
        lv = sr_reaction(d, b5, a5, sup15, res15)
        if lv is not None: setup, level, detail = "SR_REACT", lv, "Reaction at M15 S/R"
    if not setup: return None, "No valid setup (pullback/retest/SR)"

    if not m1_confirm(d, b1, a1): return None, "Waiting for M1 candle-close confirmation"
    rs = b5.rsi[1]
    lo, hi = C.rsi_buy if d > 0 else C.rsi_sell
    if not (lo <= rs <= hi) or (d > 0 and rs < b5.rsi[3]) or (d < 0 and rs > b5.rsi[3]):
        return None, "RSI does not support entry"

    buf = C.sl_buf * a5
    if d > 0:
        entry = ask
        base = min(np.min(b5.l[1:7]), level) if level > 0 else np.min(b5.l[1:7])
        sl = base - buf; dist = entry - sl
        if dist < C.min_sl * a5: sl = entry - C.min_sl * a5; dist = entry - sl
        if dist > C.max_sl * a5: return None, "Logical stop too far"
        tp = entry + C.rr * dist
        if res15 > 0 and tp > res15 - .1 * a5: tp = res15 - .1 * a5
    else:
        entry = bid
        base = max(np.max(b5.h[1:7]), level) if level > 0 else np.max(b5.h[1:7])
        sl = base + buf; dist = sl - entry
        if dist < C.min_sl * a5: sl = entry + C.min_sl * a5; dist = sl - entry
        if dist > C.max_sl * a5: return None, "Logical stop too far"
        tp = entry - C.rr * dist
        if sup15 > 0 and tp < sup15 + .1 * a5: tp = sup15 + .1 * a5
    rew = (tp - entry) * d
    if rew <= 0: return None, "No room to target"
    if rew / dist < C.min_rr: return None, "Reward:risk too low (S/R in the way)"

    return Signal(d, setup, entry, round(sl, digits), round(tp, digits), a5, rs, spread, m15, m5,
                  "BULL_CLOSE" if d > 0 else "BEAR_CLOSE",
                  f"TREND_{'UP' if d > 0 else 'DOWN'}|ATRx{ratio:.2f}",
                  f"M15 {'HH/HL' if d > 0 else 'LH/LL'} struct+EMA; M5 {['bear','neutral','bull'][m5+1]}; "
                  f"{detail}; M1 confirm; RSI {rs:.1f}; RR {rew/dist:.2f}".replace(",", ";"),
                  f"{setup}{d}{b5.c[1]:.5f}{b5.h[1]:.5f}"), "OK"

# ----------------------------------------------------------------- bot
class Bot:
    def __init__(self):
        self.last_min = None; self.last_entry = None; self.last_key = ""
        self.tracked = {}            # position_id -> open info (for journal close rows)
        self.halt_date = None; self.start_bal = None; self.ours_realized = 0.0; self.status = ""
        self.journal = os.path.join(C.journal_dir, f"FlashStrike_{C.symbol.replace(' ', '_')}_{C.magic}.csv")

    # ---- journal
    def jwrite(self, row):
        new = not os.path.exists(self.journal) or os.path.getsize(self.journal) == 0
        with open(self.journal, "a", newline="") as f:
            w = csv.writer(f)
            if new: w.writerow(HEADER)
            w.writerow([row.get(h, "") for h in HEADER])
        log.info("JOURNAL %s", {k: v for k, v in row.items() if v != ""})

    @staticmethod
    def now_s(): return datetime.now(timezone.utc).strftime("%Y.%m.%d %H:%M:%S")

    def say(self, s):
        if s != self.status: log.info(s); self.status = s

    # ---- data
    async def bars(self, tf, limit, price_time, tf_sec, **kw):
        raw = await self.acct.get_historical_candles(C.symbol, tf, None, limit)
        df = pd.DataFrame(raw)
        if df.empty: return None
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = df.sort_values("time").reset_index(drop=True)
        if price_time is not None:
            df = df[df["time"] + pd.Timedelta(seconds=tf_sec) <= price_time]   # closed bars only
        else:
            df = df.iloc[:-1]
        return Bars(df, **kw) if len(df) else None

    async def our_deals_today(self):
        start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        res = await self.conn.get_deals_by_time_range(start, datetime.now(timezone.utc), 0, 1000)
        deals = sorted(res.get("deals", []), key=lambda d: str(d.get("time")))
        ours_ids = {d.get("positionId") for d in deals
                    if str(d.get("comment", "")).startswith("FS|") or d.get("magic") == C.magic}
        ours_out = []
        for d in deals:
            if d.get("type") not in ("DEAL_TYPE_BUY", "DEAL_TYPE_SELL"): continue
            if d.get("entryType") not in ("DEAL_ENTRY_OUT", "DEAL_ENTRY_INOUT"): continue
            if d.get("positionId") in ours_ids or d.get("magic") == C.magic:
                ours_out.append(d.get("profit", 0) + d.get("swap", 0) + d.get("commission", 0))
        realized = sum(ours_out)
        streak = 0
        for p in reversed(ours_out):
            if p < 0: streak += 1
            else: break
        return realized, streak

    async def my_positions(self):
        pos = await self.conn.get_positions()
        return [p for p in pos if p.get("symbol") == C.symbol and
                (str(p.get("comment", "")).startswith("FS|") or p.get("magic") == C.magic)]

    # ---- sizing
    async def calc_lot(self, sg, acct, spec):
        equity = min(acct["equity"], acct["balance"])
        risk = equity * C.risk_pct / 100
        per_unit = C.value_per_lot or float(spec.get("contractSize", 1) or 1)
        loss_lot = abs(sg.entry - sg.sl) * per_unit
        if loss_lot <= 0: return 0, risk
        vmin, vmax, step = spec.get("minVolume", 0.01), spec.get("maxVolume", 100), spec.get("volumeStep", 0.01)
        lot = math.floor(risk / loss_lot / step + 1e-9) * step
        if lot < vmin:
            if vmin * loss_lot > risk * C.max_overrun: return 0, risk
            lot = vmin
        lot = min(lot, vmax)
        try:
            m = await self.conn.calculate_margin({"symbol": C.symbol, "volume": lot, "openPrice": sg.entry,
                          "type": "ORDER_TYPE_BUY" if sg.dir > 0 else "ORDER_TYPE_SELL"})
            cap = acct.get("freeMargin", 0) * C.max_margin / 100
            if m.get("margin", 0) > cap:
                lot = math.floor(lot * cap / m["margin"] / step) * step
                if lot < vmin: return 0, risk
        except Exception as e:
            log.warning("margin check unavailable: %s", e)
        return round(lot, max(0, round(-math.log10(step)))), risk

    # ---- journal close detection
    async def reconcile(self, positions):
        open_ids = {p["id"] for p in positions}
        for pid in list(self.tracked):
            if pid in open_ids: continue
            info = self.tracked[pid]
            try:
                deals = (await self.conn.get_deals_by_position(pid)).get("deals", [])
            except Exception:
                deals = []
            outs = [d for d in deals if d.get("entryType") in ("DEAL_ENTRY_OUT", "DEAL_ENTRY_INOUT")]
            info["tries"] = info.get("tries", 0) + 1
            if not outs and info["tries"] < 10: continue
            pnl = sum(d.get("profit", 0) + d.get("swap", 0) + d.get("commission", 0) for d in outs)
            row = dict(time=self.now_s(), event="CLOSE", position_id=pid, symbol=C.symbol,
                       exit_price=outs[-1].get("price", "") if outs else "", pnl=round(pnl, 2),
                       exit_reason=outs[-1].get("reason", "UNKNOWN") if outs else "UNKNOWN")
            self.jwrite(row); del self.tracked[pid]

    # ---- main step
    async def step(self):
        acct = await self.conn.get_account_information()
        positions = await self.my_positions()
        await self.reconcile(positions)
        price = await self.conn.get_symbol_price(C.symbol)
        ptime = pd.to_datetime(price.get("time"), utc=True) if price.get("time") else None
        today = datetime.now(timezone.utc).date()

        # daily drawdown guard (every poll): this bot's realized + floating P/L only
        if self.start_bal and self.halt_date != today:
            bot_pnl = self.ours_realized + sum(p.get("profit", 0) for p in positions)
            limit = -self.start_bal * C.daily_dd / 100
            if bot_pnl <= limit:
                self.halt_date = today
                log.warning("DAILY DRAWDOWN LIMIT HIT: bot P/L today %.2f <= limit %.2f. Halted until next UTC day",
                            bot_pnl, limit)
                if C.close_on_dd and not C.dry_run:
                    for p in positions:
                        try: await self.conn.close_position(p["id"])
                        except Exception as e: log.error("close failed: %s", e)

        # act once per newly closed M1 bar
        now = ptime if ptime is not None else pd.Timestamp.now(tz="UTC")
        key_min = now.floor("min")
        if key_min == self.last_min or now.second < 2: return
        self.last_min = key_min

        realized, streak = await self.our_deals_today()
        self.ours_realized = realized
        self.start_bal = acct["balance"] - realized
        if self.halt_date == today: return self.say("HALTED: daily drawdown limit")
        if streak >= C.max_losses: return self.say(f"HALTED: {streak} consecutive losses (resumes next UTC day)")
        if acct.get("tradeAllowed") is False: return self.say("NO TRADE: trading not allowed on account")
        max_pos = 1 if "NETTING" in str(acct.get("marginMode", "")) else C.max_pos
        if len(positions) >= max_pos: return self.say("NO TRADE: max positions open")
        if self.last_entry and (now - self.last_entry).total_seconds() < C.cooldown_min * 60:
            return self.say("NO TRADE: cooldown after last entry")

        b1 = await self.bars("1m", 80, ptime, 60, with_ema=False)
        b5 = await self.bars("5m", 320, ptime, 300, with_ema=True, with_rsi=True)
        b15 = await self.bars("15m", 320, ptime, 900, with_ema=True)
        if not (b1 and b5 and b15): return self.say("NO TRADE: candle data unavailable")

        spec = await self.conn.get_symbol_specification(C.symbol)
        digits = spec.get("digits") or max(0, round(-math.log10(spec.get("tickSize", 0.01))))
        sg, why = evaluate(b15, b5, b1, price["bid"], price["ask"], digits)
        if not sg: return self.say("NO TRADE: " + why)
        buys = sum(1 for p in positions if p["type"] == "POSITION_TYPE_BUY")
        if (sg.dir > 0 and len(positions) - buys > 0) or (sg.dir < 0 and buys > 0):
            return self.say("NO TRADE: would conflict with open position")
        if sg.key == self.last_key: return self.say("NO TRADE: duplicate signal")
        self.last_key = sg.key

        lot, risk = await self.calc_lot(sg, acct, spec)
        if lot <= 0: return self.say("NO TRADE: lot invalid / risk or margin limit")
        tag = f"{'BUY' if sg.dir > 0 else 'SELL'} {sg.setup} lot={lot} sl={sg.sl} tp={sg.tp} | {sg.reason}"
        if C.dry_run: return log.info("DRY_RUN signal: %s", tag)

        opts = {"comment": f"FS|{sg.setup}", "magic": C.magic}
        try:
            fn = self.conn.create_market_buy_order if sg.dir > 0 else self.conn.create_market_sell_order
            res = await fn(C.symbol, lot, sg.sl, sg.tp, opts)
        except Exception as e:
            return log.error("ORDER FAILED: %s", e)
        self.last_entry = now
        pid = res.get("positionId") or res.get("orderId")
        log.info("ENTRY %s -> %s", tag, res.get("stringCode"))
        fill = sg.entry
        await asyncio.sleep(1)
        for p in await self.my_positions():
            if p["id"] == pid: fill = p.get("openPrice", fill)
        self.tracked[pid] = {}
        self.jwrite(dict(time=self.now_s(), event="OPEN", position_id=pid, symbol=C.symbol,
                         direction="BUY" if sg.dir > 0 else "SELL", setup=sg.setup, entry_reason=sg.reason,
                         entry_price=fill, sl=sg.sl, tp=sg.tp, lots=lot, risk_money=round(risk, 2),
                         atr_m5=round(sg.atr5, digits), spread=round(sg.spread, digits), m15_dir=sg.m15,
                         m5_dir=sg.m5, m1_confirm=sg.m1, rsi=round(sg.rsi, 1), regime=sg.regime,
                         followed_rules="YES"))

    async def run(self):
        from metaapi_cloud_sdk import MetaApi
        if not C.token or not C.account_id: sys.exit("Set METAAPI_TOKEN and METAAPI_ACCOUNT_ID")
        api = MetaApi(C.token)
        self.acct = await api.metatrader_account_api.get_account(C.account_id)
        if self.acct.state != "DEPLOYED": await self.acct.deploy()
        await self.acct.wait_connected()
        self.conn = self.acct.get_rpc_connection()
        await self.conn.connect()
        await self.conn.wait_synchronized()
        log.info("Connected. symbol=%s dry_run=%s risk=%.2f%%", C.symbol, C.dry_run, C.risk_pct)
        for p in await self.my_positions(): self.tracked[p["id"]] = {}   # resume journaling after restart
        while True:
            try:
                await self.step()
            except Exception as e:
                log.exception("loop error: %s", e)
                await asyncio.sleep(15)
            await asyncio.sleep(3)

def start_health():
    """Tiny web endpoint so Render web services (and uptime pingers) stay happy."""
    port = os.getenv("PORT")
    if not port: return
    class H(BaseHTTPRequestHandler):
        def _ok(self): self.send_response(200); self.end_headers()
        def do_GET(self): self._ok(); self.wfile.write(b"flash strike ok")
        def do_HEAD(self): self._ok()
        def log_message(self, *a): pass
    threading.Thread(target=lambda: HTTPServer(("0.0.0.0", int(port)), H).serve_forever(), daemon=True).start()

if __name__ == "__main__":
    start_health()
    asyncio.run(Bot().run())
