"""Tiny SQLite persistence: price-change log, alerts, live product state."""
from __future__ import annotations

import os
import sqlite3
import threading
import time
from pathlib import Path

DB_PATH = Path(os.environ.get("PRICEPULSE_DB", Path(__file__).resolve().parent.parent / "artifacts" / "pricepulse.db"))
_lock = threading.Lock()
_conn: sqlite3.Connection | None = None


def conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.executescript("""
        CREATE TABLE IF NOT EXISTS price_changes(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, sku TEXT,
            old_price REAL, new_price REAL, reason TEXT, source TEXT);
        CREATE TABLE IF NOT EXISTS alerts(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, level TEXT, sku TEXT,
            kind TEXT, message TEXT);
        CREATE TABLE IF NOT EXISTS product_state(sku TEXT PRIMARY KEY, current_price REAL, stock REAL, comp_price REAL);
        CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
        CREATE TABLE IF NOT EXISTS sku_rules(sku TEXT PRIMARY KEY, floor REAL, ceiling REAL, max_step REAL,
            note TEXT, updated_at REAL);
        CREATE TABLE IF NOT EXISTS approvals(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, sku TEXT, old_price REAL,
            new_price REAL, change_pct REAL, reason TEXT, source TEXT, status TEXT, decided_ts REAL, decided_by TEXT);
        """)
    return _conn


def reset():
    with _lock:
        c = conn()
        c.executescript("DELETE FROM price_changes; DELETE FROM alerts; DELETE FROM product_state; DELETE FROM kv;"
                         "DELETE FROM sku_rules; DELETE FROM approvals;")
        c.commit()


def execute(sql, args=()):
    with _lock:
        c = conn()
        cur = c.execute(sql, args)
        c.commit()
        return cur.lastrowid


def query(sql, args=()):
    with _lock:
        return [dict(r) for r in conn().execute(sql, args).fetchall()]


def log_price_change(sku, old, new, reason, source):
    execute("INSERT INTO price_changes(ts,sku,old_price,new_price,reason,source) VALUES(?,?,?,?,?,?)",
            (time.time(), sku, old, new, reason, source))


def log_alert(level, sku, kind, message):
    execute("INSERT INTO alerts(ts,level,sku,kind,message) VALUES(?,?,?,?,?)", (time.time(), level, sku, kind, message))


def save_state(sku, price, stock, comp):
    execute("INSERT OR REPLACE INTO product_state(sku,current_price,stock,comp_price) VALUES(?,?,?,?)",
            (sku, price, stock, comp))


def load_state():
    return {r["sku"]: r for r in query("SELECT * FROM product_state")}


# ------------------------------------------------------------------ pricing rules
def load_rules() -> dict[str, dict]:
    return {r["sku"]: r for r in query("SELECT * FROM sku_rules")}


def save_rule(sku, floor, ceiling, max_step, note):
    execute("INSERT OR REPLACE INTO sku_rules(sku,floor,ceiling,max_step,note,updated_at) VALUES(?,?,?,?,?,?)",
            (sku, floor, ceiling, max_step, note, time.time()))


def delete_rule(sku):
    execute("DELETE FROM sku_rules WHERE sku=?", (sku,))


# ------------------------------------------------------------------ approvals
def log_approval(sku, old, new, change_pct, reason, source):
    return execute("INSERT INTO approvals(ts,sku,old_price,new_price,change_pct,reason,source,status) "
                   "VALUES(?,?,?,?,?,?,?,'pending')",
                   (time.time(), sku, old, new, change_pct, reason, source))


def supersede_approvals(sku):
    execute("UPDATE approvals SET status='superseded', decided_ts=? WHERE sku=? AND status='pending'",
            (time.time(), sku))


def get_approval(aid):
    rows = query("SELECT * FROM approvals WHERE id=?", (aid,))
    return rows[0] if rows else None


def decide_approval(aid, status, decided_by="operator"):
    execute("UPDATE approvals SET status=?, decided_ts=?, decided_by=? WHERE id=? AND status='pending'",
            (status, time.time(), decided_by, aid))
