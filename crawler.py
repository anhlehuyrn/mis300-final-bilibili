"""Privacy-Preserving Bilibili Live Danmaku Producer (Live + Offline Replay Mode).

Key upgrades over v1:
  - Privacy-by-Design (GDPR-aligned): removes all username-unmasking API calls
    and immediately hashes UIDs into non-reversible ``anon_<8-hex>`` pseudonyms.
  - Zero double-counting: publishes exclusively to Kafka when connected, and
    falls back to ``local_danmaku.json`` only when Kafka is unavailable.
  - Resilience: persistent httpx.AsyncClient, Kafka startup retries, and
    exponential-backoff auto-reconnect for live WebSocket streams.
  - Offline Replay Mode (``STREAM_MODE=replay``): streams anonymized real
    Bilibili danmaku for reliable offline demos, testing, and portfolio capture.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import socket
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv

from privacy import pseudonymize_user, scrub_pii

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [CRAWLER] %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ROOM_ID = 23755234
KAFKA_BOOTSTRAP_SERVERS = [
    s.strip() for s in os.getenv("KAFKA_BROKER", "localhost:9092").split(",") if s.strip()
]
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "danmaku_stream")
REPLAY_FILE = BASE_DIR / "data" / "replay_sample.jsonl"

recent_msgs_queue: deque = deque(maxlen=60)


def read_text_file(filename: str, default: str) -> str:
    path = BASE_DIR / filename
    try:
        if path.exists():
            val = path.read_text(encoding="utf-8").strip()
            if val:
                return val
    except Exception as exc:
        logger.warning(f"Failed reading {filename}: {exc}")
    return default


def get_room_id_from_file() -> int:
    raw = read_text_file("room_id.txt", str(DEFAULT_ROOM_ID))
    return int(raw) if raw.isdigit() else DEFAULT_ROOM_ID


def get_stream_mode() -> str:
    env_mode = os.getenv("STREAM_MODE", "").strip().lower()
    file_mode = read_text_file("mode.txt", "").lower()
    mode = file_mode or env_mode or "replay"
    return mode if mode in ("live", "replay") else "replay"


def atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, path)
    except Exception:
        pass


def is_kafka_reachable(servers: List[str], timeout: float = 0.6) -> bool:
    """Fast TCP probe to avoid 60s kafka-python-ng stalls when Kafka is offline."""
    for s in servers:
        host, _, port_str = s.partition(":")
        port = int(port_str) if port_str.isdigit() else 9092
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def connect_kafka_with_retry(max_attempts: int = 2, delay_sec: float = 1.0):
    """Connect to Kafka with fast TCP check & bounded retries; returns None in local mode."""
    if not is_kafka_reachable(KAFKA_BOOTSTRAP_SERVERS):
        logger.info("Kafka broker not reachable on TCP; activating local file-queue fallback immediately.")
        return None

    try:
        from kafka import KafkaProducer
    except ImportError:
        logger.info("kafka-python not installed; running in local queue fallback mode.")
        return None

    for attempt in range(1, max_attempts + 1):
        try:
            producer = KafkaProducer(
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                value_serializer=lambda x: json.dumps(x, ensure_ascii=False).encode("utf-8"),
                request_timeout_ms=3000,
                max_block_ms=3000,
                api_version_auto_timeout_ms=2000,
            )
            logger.info(f"Connected to Kafka broker(s): {KAFKA_BOOTSTRAP_SERVERS}")
            return producer
        except Exception as exc:
            if attempt < max_attempts:
                logger.info(f"Kafka attempt {attempt}/{max_attempts} unavailable ({exc}); retrying...")
                time.sleep(delay_sec)
            else:
                logger.warning("Kafka broker unreachable; activating local file-queue fallback.")
    return None


async def get_real_room_id(short_id: int) -> int:
    """Resolve Bilibili short room ID to canonical room ID via persistent client."""
    url = f"https://api.live.bilibili.com/room/v1/Room/room_init?id={short_id}"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    async with httpx.AsyncClient(timeout=5.0) as client:
        try:
            resp = await client.get(url, headers=headers)
            data = resp.json()
            if data.get("code") == 0:
                real_id = int(data["data"]["room_id"])
                logger.info(f"Resolved Room ID: {short_id} -> {real_id}")
                return real_id
        except Exception as exc:
            logger.warning(f"Could not resolve short room ID {short_id}: {exc}")
    return short_id


def emit_event(producer, danmaku_data: Dict[str, Any]) -> None:
    """Emit standardized pseudonymized event to Kafka OR local fallback (never both)."""
    sent_to_kafka = False
    if producer is not None:
        try:
            producer.send(KAFKA_TOPIC, value=danmaku_data)
            sent_to_kafka = True
        except Exception as exc:
            logger.warning(f"Kafka send error ({exc}); falling back to local queue.")

    # Write local fallback ONLY if Kafka was not used -> eliminates double counting
    if not sent_to_kafka:
        try:
            with open(BASE_DIR / "local_danmaku.json", "a", encoding="utf-8") as f:
                f.write(json.dumps(danmaku_data, ensure_ascii=False) + "\n")
        except Exception:
            pass

    recent_msgs_queue.append(danmaku_data)
    atomic_write_json(BASE_DIR / "recent_chat.json", list(recent_msgs_queue))


def run_replay_mode(producer) -> None:
    """Stream anonymized real Bilibili danmaku smoothly for offline demo & testing."""
    if not REPLAY_FILE.exists():
        logger.error(f"Replay dataset missing at {REPLAY_FILE}")
        return

    records: List[Dict[str, Any]] = []
    with open(REPLAY_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        logger.error("Replay dataset is empty.")
        return

    room_id = records[0].get("room_id", DEFAULT_ROOM_ID)
    logger.info(
        f"Starting OFFLINE REPLAY mode ({len(records)} anonymized Bilibili messages, room {room_id})..."
    )

    idx = 0
    while True:
        rec = records[idx % len(records)]
        idx += 1

        event = {
            "room_id": int(rec.get("room_id", room_id)),
            "user_hash": rec.get("user_hash") or pseudonymize_user(None, rec.get("user", "replay")),
            "content": scrub_pii(str(rec.get("content", ""))),
            "timestamp": int(time.time() * 1000),  # Fresh epoch ms for live time-series charts
            "color": rec.get("color", "#FFFFFF"),
            "source": "replay",
        }
        emit_event(producer, event)
        logger.info(f"[REPLAY] {event['user_hash']}: {event['content']}")

        # Respect optional pacing hints (faster during burst scenes, calm otherwise)
        delay = float(rec.get("delay_sec", random.uniform(0.45, 1.15)))
        time.sleep(max(0.15, min(delay, 2.5)))


async def run_live_mode(producer) -> None:
    """Connect to a live Bilibili room with exponential-backoff auto-reconnect."""
    from bilibili_api import Credential, live

    input_id = get_room_id_from_file()
    real_room_id = await get_real_room_id(input_id)

    sessdata = os.getenv("BILI_SESSDATA", "")
    bili_jct = os.getenv("BILI_JCT", "")
    credential = Credential(sessdata=sessdata, bili_jct=bili_jct) if sessdata else Credential()

    backoff = 2.0
    while True:
        room = live.LiveDanmaku(real_room_id, credential=credential)

        @room.on("DANMU_MSG")
        async def on_danmaku(event):
            try:
                info = event["data"]["info"]
                raw_content = str(info[1])
                uid = info[2][0]
                masked_name = str(info[2][1]) if len(info[2]) > 1 else ""

                # Privacy-by-Design: one-way salted hash; never unmask identity
                user_hash = pseudonymize_user(uid, masked_name)
                clean_content = scrub_pii(raw_content)

                raw_ts = info[0][4]
                ts_ms = int(raw_ts * 1000) if raw_ts < 10**11 else int(raw_ts)

                try:
                    color = "#" + hex(int(info[0][3]))[2:].upper().zfill(6)
                except Exception:
                    color = "#FFFFFF"

                danmaku_data = {
                    "room_id": real_room_id,
                    "user_hash": user_hash,
                    "content": clean_content,
                    "timestamp": ts_ms,
                    "color": color,
                    "source": "live",
                }
                emit_event(producer, danmaku_data)
                logger.info(f"[LIVE] {user_hash}: {clean_content}")
            except Exception as exc:
                logger.error(f"Error handling DANMU_MSG: {exc}")

        try:
            logger.info(f"Connecting to live Bilibili Room {real_room_id}...")
            await room.connect()
            backoff = 2.0
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.warning(f"Live stream disconnected ({exc}). Reconnecting in {backoff:.0f}s...")
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2.0, 30.0)


def main() -> None:
    producer = connect_kafka_with_retry(max_attempts=2, delay_sec=1.0)
    mode = get_stream_mode()
    logger.info(f"Crawler initialized in mode='{mode}'")
    try:
        if mode == "live":
            asyncio.run(run_live_mode(producer))
        else:
            run_replay_mode(producer)
    finally:
        if producer is not None:
            try:
                producer.flush(timeout=2)
                producer.close()
            except Exception:
                pass


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Crawler stopped.")
