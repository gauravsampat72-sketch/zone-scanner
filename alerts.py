"""Instant zone-touch alerts for the watchlist (used by live.py).

- Watchlist: watch.json in the repo. Change it by messaging the scanner's Telegram bot:
    watch RELIANCE INFY      add stocks
    unwatch INFY             remove stocks
    watch clear              empty the list
    list                     show the list
  (the app's "Send watchlist to Telegram" button pre-fills such a message).
- Zones: the fresh zones in site/data/<STOCK>/<tf>.json, re-read after every 15-minute build.
- Alert: the first live price inside (or beyond) a fresh zone sends one Telegram message,
  once per zone.
"""
import json
import os
import queue
import subprocess
import threading
import time
from datetime import datetime
from urllib.parse import quote

import requests

WATCH_FILE = "watch.json"
TRADES_FILE = "trades.json"
SITE_DATA = os.path.join("site", "data")
TFS = ["15m", "25m", "60m", "75m", "125m", "D"]


class Alerts:
    def __init__(self, stocks, now_fn, app_url=""):
        self.stocks = stocks                      # name -> token
        self.now = now_fn
        self.url = app_url
        self.token = os.environ.get("TG_BOT_TOKEN", "")
        self.chat = str(os.environ.get("TG_CHAT_ID", ""))
        self.lock = threading.Lock()
        self.zones = {}                           # name -> list of (tf, kind, bottom, top, key)
        self.sent = set()
        self.out = queue.Queue()
        self.data_stamp = None
        self.footprint = None                     # set by live.py
        # the morning and afternoon sessions overlap 14:32-14:52: only one of them sends
        part = os.environ.get("PART", "")
        self.hand_over = None
        if part in ("1", "2"):
            n = now_fn()
            self.hand_over = n.replace(hour=14, minute=50, second=0, microsecond=0)
        self.part = part
        self.was_active = self.active()
        w = self._read_watch()
        self.watch = [s for s in w.get("stocks", []) if s in stocks]
        self.offset = w.get("offset", 0)
        try:
            with open(TRADES_FILE) as f:
                self.trades = json.load(f)        # stock -> {side, entry, sl, tgt, status, at}
        except Exception:
            self.trades = {}

    def active(self):
        if self.hand_over is None:
            return True
        return (self.now() < self.hand_over) if self.part == "1" else (self.now() >= self.hand_over)

    def _take_over(self):
        """Afternoon session takes over at 14:50: pick up watchlist/trades changed since it started."""
        subprocess.run(["git", "pull", "-q", "--rebase", "origin", "main"], capture_output=True, timeout=60)
        w = self._read_watch()
        try:
            with open(TRADES_FILE) as f:
                trades = json.load(f)
        except Exception:
            trades = self.trades
        with self.lock:
            self.watch = [s for s in w.get("stocks", []) if s in self.stocks]
            self.offset = max(self.offset, w.get("offset", 0))
            self.trades = trades
        self.reload_zones(force=True)
        print(f"{self.now():%H:%M:%S} alerts taken over from the morning session", flush=True)

    # ---------- watchlist ----------
    def _read_watch(self):
        try:
            with open(WATCH_FILE) as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_watch(self):
        with open(WATCH_FILE, "w") as f:
            json.dump({"stocks": self.watch, "offset": self.offset}, f)
        threading.Thread(target=self._commit, daemon=True).start()

    def _save_trades(self):
        with open(TRADES_FILE, "w") as f:
            json.dump(self.trades, f, indent=1)
        threading.Thread(target=self._commit, daemon=True).start()

    def _commit(self):
        try:
            for cmd in (["git", "add", WATCH_FILE, TRADES_FILE],
                        ["git", "-c", "user.name=zone-scanner", "-c", "user.email=zone-scanner@users.noreply.github.com",
                         "commit", "-q", "-m", "update watchlist"]):
                subprocess.run(cmd, check=False, capture_output=True, timeout=60)
            for _ in range(3):
                if subprocess.run(["git", "push", "-q"], capture_output=True, timeout=60).returncode == 0:
                    return
                subprocess.run(["git", "pull", "-q", "--rebase", "origin", "main"], capture_output=True, timeout=60)
        except Exception as e:
            print("watchlist commit failed:", e, flush=True)

    def handle_text(self, text):
        words = text.replace(",", " ").split()
        if not words:
            return None
        cmd = words[0].lower().lstrip("/")
        args = [w.upper() for w in words[1:]]
        if cmd in ("list", "watchlist"):
            return "Watchlist: " + (", ".join(self.watch) if self.watch else "(empty)")
        if cmd == "watch" and args == ["CLEAR"]:
            self.watch = []
            self._save_watch()
            self.reload_zones(force=True)
            return "Watchlist cleared. No touch alerts until you add stocks."
        if cmd in ("watch", "unwatch"):
            unknown = [a for a in args if a not in self.stocks]
            ok = [a for a in args if a in self.stocks]
            if cmd == "watch":
                for a in ok:
                    if a not in self.watch:
                        self.watch.append(a)
            else:
                self.watch = [s for s in self.watch if s not in ok]
            self._save_watch()
            self.reload_zones(force=True)
            msg = "Touch alerts for: " + (", ".join(self.watch) if self.watch else "(none)")
            if unknown:
                msg += "\nNot F&O stocks / not found: " + ", ".join(unknown)
            return msg
        if cmd == "trade":
            return self._trade_cmd(args)
        if cmd in ("close", "exit"):
            closed = [a for a in args if a in self.trades]
            for a in closed:
                del self.trades[a]
            self._save_trades()
            return ("Removed: " + ", ".join(closed)) if closed else "No open trade for: " + " ".join(args)
        if cmd == "trades":
            return self._trades_text()
        if cmd == "setwatch":                      # replace the whole list (sent by the app)
            self.watch = [a for a in args if a in self.stocks]
            self._save_watch()
            self.reload_zones(force=True)
            return "Watchlist updated. Touch alerts for: " + (", ".join(self.watch) if self.watch else "(none)")
        return None

    def _trade_cmd(self, args):
        """trade STOCK BUY|SELL <entry> SL <price> [TGT <price>]"""
        if len(args) < 2 or args[0] not in self.stocks or args[1] not in ("BUY", "SELL"):
            return "Format: trade STOCK BUY|SELL <entry> SL <price> TGT <price>"
        nums, key, vals = {}, "ENTRY", args[2:]
        for v in vals:
            if v in ("SL", "STOP", "TGT", "TARGET", "ENTRY", "@"):
                key = {"STOP": "SL", "TARGET": "TGT", "@": "ENTRY"}.get(v, v)
                continue
            try:
                nums[key] = float(v)
            except ValueError:
                pass
        if "SL" not in nums:
            return "Please include the stop loss: ... SL <price>"
        side, sl, tgt, entry = args[1], nums["SL"], nums.get("TGT"), nums.get("ENTRY")
        tgt_ = nums.get("TGT")
        if tgt_ is not None and ((side == "BUY" and sl >= tgt_) or (side == "SELL" and sl <= tgt_)):
            return f"Check the SL: for a {side} the stop must be {'below' if side == 'BUY' else 'above'} the target."
        if entry is not None and tgt_ is None and ((side == "BUY" and sl >= entry) or (side == "SELL" and sl <= entry)):
            pass                                    # trailed stop past the entry: allowed
        modified = args[0] in self.trades and self.trades[args[0]].get("status") == "open"
        self.trades[args[0]] = {"side": side, "entry": entry, "sl": sl, "tgt": tgt, "status": "open",
                                "at": self.now().strftime("%d-%b %H:%M")}
        self._save_trades()
        return (("Trade updated: " if modified else "Trade saved: ") + self._trade_line(args[0], self.trades[args[0]]) +
                "\nYou'll get a message when SL" + (" or target" if tgt else "") + " is hit.")

    def _trade_line(self, name, t):
        e = f" @ {t['entry']:,.2f}" if t.get("entry") else ""
        g = f", TGT {t['tgt']:,.2f}" if t.get("tgt") else ""
        st = "" if t.get("status") == "open" else f" [{t['status'].upper()}]"
        return f"{name} {t['side']}{e}, SL {t['sl']:,.2f}{g}{st}"

    def _trades_text(self):
        if not self.trades:
            return "No trades saved."
        return "Trades:\n" + "\n".join(self._trade_line(n, t) for n, t in self.trades.items())

    def check_trade(self, name, ltp):
        t = self.trades.get(name)
        if not t or t.get("status") != "open":
            return
        buy = t["side"] == "BUY"
        hit = None
        if (buy and ltp <= t["sl"]) or (not buy and ltp >= t["sl"]):
            hit = "sl"
        elif t.get("tgt") and ((buy and ltp >= t["tgt"]) or (not buy and ltp <= t["tgt"])):
            hit = "target"
        if not hit:
            return
        with self.lock:
            if t.get("status") != "open":
                return
            t["status"] = hit
            t["hit_at"] = self.now().strftime("%d-%b %H:%M:%S")
            t["hit_price"] = ltp
        pts = (ltp - t["entry"]) * (1 if buy else -1) if t.get("entry") else None
        res = f" · {pts:+,.2f} pts" if pts is not None else ""
        head = "🛑 STOP LOSS HIT" if hit == "sl" else "🎯 TARGET HIT"
        self.out.put(f"{head}: {name} {t['side']}\nprice {ltp:,.2f} at {self.now():%H:%M:%S}"
                     f" (SL {t['sl']:,.2f}{', TGT ' + format(t['tgt'], ',.2f') if t.get('tgt') else ''}){res}")
        self._save_trades()

    def poll_telegram(self):
        """Read new messages to the bot (only from the owner's chat)."""
        if not self.token:
            return
        try:
            r = requests.get(f"https://api.telegram.org/bot{self.token}/getUpdates",
                             params={"offset": self.offset + 1, "timeout": 0}, timeout=20).json()
        except Exception:
            return
        changed = False
        for u in r.get("result", []):
            self.offset = max(self.offset, u.get("update_id", 0))
            changed = True
            m = u.get("message") or {}
            if str((m.get("chat") or {}).get("id")) != self.chat:
                continue
            reply = self.handle_text(m.get("text", ""))
            if reply:
                self.out.put(reply)
        if changed:
            self._save_watch()

    # ---------- zones ----------
    def reload_zones(self, force=False):
        try:
            stamp = os.path.getmtime(os.path.join(SITE_DATA, "index.json"))
        except OSError:
            return
        if not force and stamp == self.data_stamp:
            return
        try:                                       # fresh zones of every stock, written by each build
            with open(os.path.join(SITE_DATA, "zones_all.json")) as f:
                zall = json.load(f)
        except Exception:
            zall = {}
        if self.footprint is not None and zall:
            self.footprint.update_zones(zall)
        zones = {}
        for name in self.watch:
            zl = []
            if name in zall:
                for tf, k, b, t, s in zall[name]:
                    zl.append((tf, "demand" if k == "d" else "supply", b, t, f"{name}|{tf}|{k}|{b}|{t}|{s}"))
                zones[name] = zl
                continue
            for tf in TFS:
                try:
                    with open(os.path.join(SITE_DATA, name, f"{tf}.json")) as f:
                        z = json.load(f).get("z", [])
                except Exception:
                    continue
                for x in z:
                    if not x.get("x"):            # fresh zones only
                        zl.append((tf, "demand" if x["k"] == "d" else "supply", x["b"], x["t"],
                                   f"{name}|{tf}|{x['k']}|{x['b']}|{x['t']}|{x['s']}"))
            zones[name] = zl
        with self.lock:
            self.zones = zones
            self.data_stamp = stamp

    def on_price(self, name, ltp):
        if self.hand_over is not None and not self.active():
            return
        if name in self.trades:
            self.check_trade(name, ltp)
        zl = self.zones.get(name)
        if not zl:
            return
        for tf, kind, b, t, key in zl:
            edge = 0.003 * b                      # allow a tiny overshoot past the far edge
            inside = (b - edge <= ltp <= t) if kind == "demand" else (b <= ltp <= t + edge)
            if inside and key not in self.sent:
                with self.lock:
                    if key in self.sent:
                        continue
                    self.sent.add(key)
                icon = "🟢" if kind == "demand" else "🔴"
                link = f"\n{self.url}#{quote(name)}/{tf}" if self.url else ""
                self.out.put(f"⚡{icon} {name} touched {tf} {kind.upper()} zone {b:,.2f}–{t:,.2f}\n"
                             f"price {ltp:,.2f} at {self.now():%H:%M:%S}{link}")

    # ---------- background loop ----------
    def run(self, stop_at):
        last_poll = 0
        while self.now() < stop_at:
            if time.monotonic() - last_poll > 8:
                act = self.active()
                if act and not self.was_active:
                    self._take_over()
                self.was_active = act
                if act:
                    self.poll_telegram()
                self.reload_zones()
                last_poll = time.monotonic()
            try:
                msg = self.out.get(timeout=1)
            except queue.Empty:
                continue
            if self.token:
                try:
                    requests.post(f"https://api.telegram.org/bot{self.token}/sendMessage",
                                  data={"chat_id": self.chat, "text": msg, "disable_web_page_preview": "true"},
                                  timeout=20)
                except Exception as e:
                    print("telegram send failed:", e, flush=True)
            print("ALERT/REPLY:", msg.replace("\n", " | "), flush=True)
