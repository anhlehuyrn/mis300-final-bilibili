"""Flask Web Server & Pipeline Orchestrator for Real-Time Community Health Monitor.

Exposes:
  - ``GET /``            : Real-time interactive Community Health Dashboard
  - ``GET /stats``       : Current sliding-window metrics, model telemetry, enriched stream
  - ``GET /history``     : SQLite historical time-series for trend charts (survives restarts)
  - ``GET /alerts``      : Human-in-the-Loop community safety / burst alerts
  - ``POST /switch_room``: Switch target Bilibili Live room ID dynamically
  - ``POST /set_mode``   : Toggle seamlessly between Live Bilibili & Offline Replay Demo
  - ``GET /health``      : Liveness endpoint for Docker/orchestrators
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict

import requests
from flask import Flask, jsonify, render_template, request

from storage import StatsStore

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [APP] %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

STORE = StatsStore(str(BASE_DIR / "community_health.db"))

DATA_CACHE: Dict[str, Any] = {
    "room_id": "23755234",
    "room_title": "Bilibili Community Stream (Replay Demo)",
    "stream_mode": "replay",
    "transport": "local_fallback",
    "nlp_backend": "initializing",
    "nlp_model": "Loading NLP engine...",
    "inference_ms_per_msg": 0.0,
    "privacy_mode": "GDPR Pseudonymized (HMAC-SHA256)",
    "health_score": 75.0,
    "sentiment_index": "0.0%",
    "sentiment_counts": {"Positive": 0, "Neutral": 0, "Negative": 0},
    "positive_ratio": 0.0,
    "neutral_ratio": 0.0,
    "negative_ratio": 0.0,
    "toxicity_ratio": 0.0,
    "toxic_count": 0,
    "hourly_traffic": 0,
    "total_traffic": 0,
    "msg_rate_per_min": 0.0,
    "unique_users": 0,
    "window_messages": 0,
    "top_10_keywords": [],
    "top_emojis": [],
    "top_10_users": [],
    "color_distribution": {},
    "alerts": [],
    "recent_chat": [],
}

CACHE_LOCK = threading.Lock()
PROC_LOCK = threading.Lock()

processes: Dict[str, Any] = {"crawler": None, "analyzer": None}


def get_active_room_id() -> str:
    rid_file = BASE_DIR / "room_id.txt"
    if rid_file.exists():
        val = rid_file.read_text(encoding="utf-8").strip()
        if val.isdigit():
            return val
    return "23755234"


def get_active_mode() -> str:
    mode_file = BASE_DIR / "mode.txt"
    if mode_file.exists():
        val = mode_file.read_text(encoding="utf-8").strip().lower()
        if val in ("live", "replay"):
            return val
    env_mode = os.getenv("STREAM_MODE", "replay").strip().lower()
    return env_mode if env_mode in ("live", "replay") else "replay"


def fetch_room_info(room_id: str, mode: str) -> str:
    if mode == "replay":
        return f"Room {room_id} (Anonymized Bilibili Live Replay Dataset)"
    try:
        url = f"https://api.live.bilibili.com/room/v1/Room/get_info?room_id={room_id}"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        resp = requests.get(url, headers=headers, timeout=4)
        data = resp.json()
        if data.get("code") == 0:
            title = data["data"]["title"]
            logger.info(f"Fetched live room title: {title}")
            return title
        return f"Live Room {room_id}"
    except Exception as exc:
        logger.warning(f"Could not fetch room title for {room_id}: {exc}")
        return f"Live Room {room_id}"


def load_data_background() -> None:
    """Poll atomic JSON artifacts produced by analyzer/crawler into RAM."""
    stats_path = BASE_DIR / "realtime_stats.json"
    enriched_path = BASE_DIR / "recent_chat_enriched.json"
    raw_chat_path = BASE_DIR / "recent_chat.json"

    while True:
        try:
            if stats_path.exists():
                try:
                    new_data = json.loads(stats_path.read_text(encoding="utf-8"))
                    if isinstance(new_data, dict) and new_data:
                        with CACHE_LOCK:
                            title = DATA_CACHE.get("room_title")
                            chat = DATA_CACHE.get("recent_chat", [])
                            DATA_CACHE.update(new_data)
                            DATA_CACHE["room_title"] = title
                            DATA_CACHE["recent_chat"] = chat
                except json.JSONDecodeError:
                    pass

            chat_source = enriched_path if enriched_path.exists() else raw_chat_path
            if chat_source.exists():
                try:
                    chats = json.loads(chat_source.read_text(encoding="utf-8"))
                    if isinstance(chats, list):
                        with CACHE_LOCK:
                            DATA_CACHE["recent_chat"] = chats
                except json.JSONDecodeError:
                    pass
        except Exception as exc:
            logger.error(f"Error syncing state: {exc}")

        time.sleep(0.8)


def start_processes() -> None:
    with PROC_LOCK:
        room_id = get_active_room_id()
        mode = get_active_mode()
        (BASE_DIR / "room_id.txt").write_text(room_id, encoding="utf-8")
        (BASE_DIR / "mode.txt").write_text(mode, encoding="utf-8")

        title = fetch_room_info(room_id, mode)
        with CACHE_LOCK:
            DATA_CACHE["room_id"] = room_id
            DATA_CACHE["stream_mode"] = mode
            DATA_CACHE["room_title"] = title

        env = os.environ.copy()
        env["STREAM_MODE"] = mode
        env["PYTHONUNBUFFERED"] = "1"

        logger.info(f"Starting worker processes (mode={mode}, room={room_id})...")
        processes["analyzer"] = subprocess.Popen(
            [sys.executable, str(BASE_DIR / "analyzer.py")],
            cwd=str(BASE_DIR),
            env=env,
        )
        processes["crawler"] = subprocess.Popen(
            [sys.executable, str(BASE_DIR / "crawler.py")],
            cwd=str(BASE_DIR),
            env=env,
        )


def stop_processes() -> None:
    with PROC_LOCK:
        logger.info("Stopping worker processes...")
        for name, proc in list(processes.items()):
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            processes[name] = None


def restart_workers(new_room_id: str, new_mode: str) -> None:
    stop_processes()

    (BASE_DIR / "room_id.txt").write_text(new_room_id, encoding="utf-8")
    (BASE_DIR / "mode.txt").write_text(new_mode, encoding="utf-8")

    # Clean transient queue & chat files while preserving SQLite history
    for fname in [
        "recent_chat.json",
        "recent_chat_enriched.json",
        "local_danmaku.json",
        "processing_danmaku.json",
        "realtime_stats.json",
    ]:
        try:
            (BASE_DIR / fname).unlink(missing_ok=True)
        except Exception:
            pass

    title = fetch_room_info(new_room_id, new_mode)
    with CACHE_LOCK:
        DATA_CACHE["room_id"] = new_room_id
        DATA_CACHE["stream_mode"] = new_mode
        DATA_CACHE["room_title"] = title
        DATA_CACHE["top_10_keywords"] = []
        DATA_CACHE["top_10_users"] = []
        DATA_CACHE["recent_chat"] = []
        DATA_CACHE["alerts"] = []
        DATA_CACHE["hourly_traffic"] = 0
        DATA_CACHE["window_messages"] = 0

    time.sleep(0.6)
    start_processes()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "mode": get_active_mode(), "room_id": get_active_room_id()})


@app.route("/stats")
def get_stats():
    with CACHE_LOCK:
        return jsonify(DATA_CACHE)


@app.route("/history")
def get_history():
    room_id = request.args.get("room_id") or get_active_room_id()
    limit = min(int(request.args.get("limit", 90)), 300)
    return jsonify({"room_id": room_id, "points": STORE.get_history(room_id=room_id, limit=limit)})


@app.route("/alerts")
def get_alerts():
    room_id = request.args.get("room_id") or get_active_room_id()
    return jsonify({"room_id": room_id, "alerts": STORE.get_recent_alerts(room_id=room_id, limit=20)})


@app.route("/switch_room", methods=["POST"])
def switch_room():
    try:
        data = request.get_json(silent=True) or {}
        input_value = str(data.get("room_id", "")).strip()
        match = re.search(r"(?:live\.bilibili\.com/|^)(\d+)", input_value)
        if not match:
            return jsonify({"status": "error", "message": "Invalid Room ID"}), 400

        new_room_id = match.group(1)
        logger.info(f"Switching to Live Room {new_room_id}")
        threading.Thread(target=restart_workers, args=(new_room_id, "live"), daemon=True).start()
        return jsonify({"status": "success", "message": f"Switching to Live Room {new_room_id}..."})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.route("/set_mode", methods=["POST"])
def set_mode():
    try:
        data = request.get_json(silent=True) or {}
        mode = str(data.get("mode", "")).strip().lower()
        if mode not in ("live", "replay"):
            return jsonify({"status": "error", "message": "Mode must be 'live' or 'replay'"}), 400

        room_id = get_active_room_id()
        logger.info(f"Switching stream mode to '{mode}' (room={room_id})")
        threading.Thread(target=restart_workers, args=(room_id, mode), daemon=True).start()
        return jsonify({"status": "success", "mode": mode, "message": f"Switched to {mode.upper()} mode."})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 500


if __name__ == "__main__":
    threading.Thread(target=load_data_background, daemon=True).start()
    start_processes()
    try:
        port = int(os.getenv("PORT", "8080"))
        app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)
    finally:
        stop_processes()
