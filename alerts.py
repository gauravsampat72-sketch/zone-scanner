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
        w = self._read_watch()
        self.watch = [s for s in w.get("stocks", []) if s in stocks]
        self.offset = w.get("offset", 0)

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

    def _commit(self):
        try:
            for cmd in (["git", "add", WATCH_FILE],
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
        if cmd == "setwatch":                      # replace the whole list (sent by the app)
            self.watch = [a for a in args if a in self.stocks]
            self._save_watch()
            self.reload_zones(force=True)
            return "Watchlist updated. Touch alerts for: " + (", ".join(self.watch) if self.watch else "(none)")
        return None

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
        zones = {}
        for name in self.watch:
            zl = []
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
