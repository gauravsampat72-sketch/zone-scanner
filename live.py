"""Live candle collector.

Stays connected to Angel One's live price stream (the same feed the app's watchlist uses)
for every F&O stock and builds 5-minute candles from the ticks. Every few seconds it writes
them to live_candles.json, which scanner.py (SCAN_MODE=build) merges with stored history.
This avoids Angel's historical-candle API during market hours, which keeps refusing calls
("exceeding access rate") even at very low request rates.

It also builds the volume footprint and footprint signals (footprint.py): the feed runs in
"quote" mode, which adds the day's traded volume and the order book's total buy/sell quantity.

Runs until STOP_AT (IST, "HH:MM"). Reconnects by itself; logs in again if needed.
"""
import json
import os
import struct
import threading
import time
from datetime import datetime

import websocket

import requests

from alerts import Alerts
from footprint import Footprint
from scanner import IST, app_url, fno_stocks, load_store, login

URL = "wss://smartapisocket.angelone.in/smart-stream"
OUT = "live_candles.json"
STOCKS_FILE = "stocks.json"
OPEN_MIN, CLOSE_MIN = 9 * 60 + 15, 15 * 60 + 30
STEP = 5                                   # minutes per candle

lock = threading.Lock()
candles = {}                               # token -> {bucket_iso: [o, h, l, c, volume]}
first_tick = {}                            # token -> iso time of the first tick seen
stats = {"ticks": 0, "connects": 0, "since": None}
names = {}                                 # token -> stock name
alerts = None
fp = None


def now_ist():
    return datetime.now(IST).replace(tzinfo=None)


def bucket_of(ts):
    mins = ts.hour * 60 + ts.minute
    if mins < OPEN_MIN or mins >= CLOSE_MIN:
        return None
    b = OPEN_MIN + (mins - OPEN_MIN) // STEP * STEP
    return ts.replace(hour=b // 60, minute=b % 60, second=0, microsecond=0).isoformat(timespec="minutes")


def on_tick(buf):
    if len(buf) < 51:
        return
    token = buf[2:27].split(b"\x00", 1)[0].decode()
    ts_ms = struct.unpack_from("<q", buf, 35)[0]
    ltp = struct.unpack_from("<q", buf, 43)[0] / 100
    if ltp <= 0:
        return
    ts = datetime.fromtimestamp(ts_ms / 1000, IST).replace(tzinfo=None) if ts_ms > 1e12 else now_ist()
    b = bucket_of(ts)
    if not b:
        return
    name = names.get(token, "")
    if alerts is not None:
        alerts.on_price(name, ltp)
    dv = 0
    if fp is not None and name and len(buf) >= 123:      # quote mode: volume and order book totals
        vol = struct.unpack_from("<q", buf, 67)[0]
        tbq, tsq = struct.unpack_from("<d", buf, 75)[0], struct.unpack_from("<d", buf, 83)[0]
        try:
            dv = fp.on_tick(name, ts, datetime.fromisoformat(b), ltp, vol, tbq, tsq)
        except Exception as e:
            print("footprint tick failed:", e, flush=True)
    with lock:
        stats["ticks"] += 1
        first_tick.setdefault(token, ts.isoformat(timespec="seconds"))
        c = candles.setdefault(token, {}).get(b)
        if c is None:
            candles[token][b] = [ltp, ltp, ltp, ltp, dv]
        else:
            c[1] = max(c[1], ltp)
            c[2] = min(c[2], ltp)
            c[3] = ltp
            c[4] += dv


def dump(names):
    with lock:
        data = {"written": now_ist().isoformat(timespec="seconds"), "since": stats["since"],
                "ticks": stats["ticks"], "first": {names[t]: v for t, v in first_tick.items() if t in names},
                "c": {names[t]: [[b] + v for b, v in sorted(cs.items())] for t, cs in candles.items() if t in names}}
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    os.replace(tmp, OUT)


def run_socket(api, tokens, stop_at):
    """One connection; returns when it closes."""
    def on_open(ws):
        stats["connects"] += 1
        stats["since"] = stats["since"] or now_ist().isoformat(timespec="seconds")
        for i in range(0, len(tokens), 500):
            ws.send(json.dumps({"correlationID": "zones", "action": 1,
                                "params": {"mode": 2, "tokenList": [{"exchangeType": 1, "tokens": tokens[i:i + 500]}]}}))
        print(f"{now_ist():%H:%M:%S} connected, subscribed {len(tokens)} stocks", flush=True)

    def on_data(ws, data, kind, cont):
        if isinstance(data, (bytes, bytearray)):
            on_tick(bytes(data))

    def pinger(ws):
        while ws.keep_running:
            time.sleep(10)
            try:
                ws.send("ping")
            except Exception:
                return
            if now_ist() >= stop_at:
                ws.close()
                return

    ws = websocket.WebSocketApp(URL, header={"Authorization": api.jwt, "x-api-key": os.environ["ANGEL_API_KEY"],
                                             "x-client-code": os.environ["ANGEL_CLIENT_CODE"],
                                             "x-feed-token": api.feed},
                                on_open=on_open, on_data=on_data,
                                on_error=lambda ws, e: print(f"{now_ist():%H:%M:%S} socket error: {e}", flush=True))
    threading.Thread(target=pinger, args=(ws,), daemon=True).start()
    ws.run_forever(ping_interval=0)


def main():
    stop_at = datetime.combine(now_ist().date(), datetime.strptime(os.environ.get("STOP_AT", "15:35"), "%H:%M").time())
    stocks = fno_stocks()
    with open(STOCKS_FILE, "w") as f:
        json.dump(stocks, f)
    global alerts
    names.update({str(t): n for n, t in stocks.items()})
    tokens = list(names)
    global fp
    alerts = Alerts(stocks, now_ist, app_url())
    fp = Footprint(list(stocks), now_ist, alerts.out.put, alerts.active, app_url())
    alerts.footprint = fp
    threading.Thread(target=alerts.run, args=(stop_at,), daemon=True).start()
    print(f"touch alerts for: {', '.join(alerts.watch) or '(no watchlist yet)'}", flush=True)
    api = login()

    def prepare():
        url = app_url()

        def get_json(path):
            if not url:
                return None
            try:
                r = requests.get(url + path, timeout=20)
                return r.json() if r.ok else None
            except Exception:
                return None
        try:
            fp.load_published(get_json)      # earlier footprint today (e.g. from the morning session)
        except Exception as e:
            print("could not load published footprint:", e, flush=True)
        fp.load_avgs(load_store)
        print(f"{now_ist():%H:%M:%S} footprint ready: normal volume for {len(fp.avg)} stocks", flush=True)

    def fp_loop():
        last_save = last_hist = time.monotonic()
        while now_ist() < stop_at:
            time.sleep(2)
            try:
                fp.check_closed()
                if time.monotonic() - last_save > 30:
                    fp.save()
                    last_save = time.monotonic()
                if time.monotonic() - last_hist > 600:
                    fp.save_history()
                    last_hist = time.monotonic()
            except Exception as e:
                print("footprint loop:", e, flush=True)

    threading.Thread(target=prepare, daemon=True).start()
    threading.Thread(target=fp_loop, daemon=True).start()

    def writer():
        while True:
            time.sleep(5)
            try:
                dump(names)
            except Exception as e:
                print("dump failed:", e, flush=True)

    threading.Thread(target=writer, daemon=True).start()
    fails = 0
    while now_ist() < stop_at:
        t = time.monotonic()
        try:
            run_socket(api, tokens, stop_at)
        except Exception as e:
            print(f"{now_ist():%H:%M:%S} socket stopped: {e}", flush=True)
        if now_ist() >= stop_at:
            break
        fails = 0 if time.monotonic() - t > 120 else fails + 1   # long-lived connection = healthy
        print(f"{now_ist():%H:%M:%S} disconnected (ticks so far {stats['ticks']}), reconnecting", flush=True)
        time.sleep(min(60, 3 * 2 ** fails))
        if fails >= 3:
            try:
                api = login()          # tokens may have expired
                fails = 0
            except SystemExit:
                pass
    dump(names)
    try:
        fp.check_closed()
        fp.save()
        fp.save_history()
    except Exception as e:
        print("final footprint save failed:", e, flush=True)
    print(f"{now_ist():%H:%M:%S} stopped; {stats['ticks']} ticks, {stats['connects']} connections", flush=True)


if __name__ == "__main__":
    main()
