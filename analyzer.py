"""Real-Time Stream Analytics, Micro-Batched Quantized NLP & Community Health Engine.

Key upgrades over v1:
  - Thread-safe ``queue.Queue`` replacing unsafe shared list.
  - Persistent ``KafkaConsumer`` with consumer group (no recreate/close loop).
  - Zero double-counting: reads local fallback file ONLY when Kafka is offline.
  - Bounded 5-minute sliding window + EWMA/Z-score anomaly alerting.
  - Micro-batched ONNX INT8 Transformer inference with live latency telemetry.
  - SQLite persistence (``storage.StatsStore``) restoring historical state on boot.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import socket
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv

from nlp_engine import SentimentToxicityEngine, SlidingWindowHealthMonitor
from privacy import pseudonymize_user
from storage import StatsStore

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [ANALYZER] %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
KAFKA_BROKER = os.getenv("KAFKA_BROKER", "localhost:9092")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "danmaku_stream")
REALTIME_STATS_FILE = BASE_DIR / "realtime_stats.json"
ENRICHED_CHAT_FILE = BASE_DIR / "recent_chat_enriched.json"
LOCAL_QUEUE_FILE = BASE_DIR / "local_danmaku.json"

event_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=5000)
enriched_chat_window: deque = deque(maxlen=60)
transport_state = {"mode": "local_fallback"}


def read_active_room_and_mode() -> tuple[str, str]:
    room_id = "23755234"
    mode = os.getenv("STREAM_MODE", "replay")
    rid_path = BASE_DIR / "room_id.txt"
    mode_path = BASE_DIR / "mode.txt"
    if rid_path.exists():
        val = rid_path.read_text(encoding="utf-8").strip()
        if val:
            room_id = val
    if mode_path.exists():
        val = mode_path.read_text(encoding="utf-8").strip().lower()
        if val in ("live", "replay"):
            mode = val
    return room_id, mode


def atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, path)
    except Exception:
        pass


def is_kafka_reachable(broker_str: str, timeout: float = 0.6) -> bool:
    for s in [x.strip() for x in broker_str.split(",") if x.strip()]:
        host, _, port_str = s.partition(":")
        port = int(port_str) if port_str.isdigit() else 9092
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def consume_stream_worker() -> None:
    """Ingest events from persistent KafkaConsumer, falling back cleanly to local file."""
    consumer = None
    kafka_retry_after = 0.0

    while True:
        # 1. Maintain persistent Kafka consumer if broker is reachable
        if consumer is None and time.time() >= kafka_retry_after:
            if is_kafka_reachable(KAFKA_BROKER):
                try:
                    from kafka import KafkaConsumer

                    consumer = KafkaConsumer(
                        KAFKA_TOPIC,
                        bootstrap_servers=[s.strip() for s in KAFKA_BROKER.split(",") if s.strip()],
                        group_id="bilibili_health_analyzer_v2",
                        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
                        auto_offset_reset="latest",
                        request_timeout_ms=3000,
                        api_version_auto_timeout_ms=2000,
                    )
                    transport_state["mode"] = "kafka"
                    logger.info(f"Persistent KafkaConsumer connected to {KAFKA_BROKER} ({KAFKA_TOPIC})")
                except Exception:
                    consumer = None
                    transport_state["mode"] = "local_fallback"
                    kafka_retry_after = time.time() + 15.0
            else:
                transport_state["mode"] = "local_fallback"
                kafka_retry_after = time.time() + 15.0

        if consumer is not None:
            try:
                records_map = consumer.poll(timeout_ms=500, max_records=200)
                for _, msgs in records_map.items():
                    for msg in msgs:
                        try:
                            event_queue.put_nowait(msg.value)
                        except queue.Full:
                            pass
                continue
            except Exception as exc:
                logger.warning(f"Kafka poll error ({exc}); switching to local fallback.")
                try:
                    consumer.close()
                except Exception:
                    pass
                consumer = None
                transport_state["mode"] = "local_fallback"
                kafka_retry_after = time.time() + 15.0

        # 2. Local file queue fallback (ONLY runs when Kafka consumer is offline!)
        if LOCAL_QUEUE_FILE.exists():
            processing_file = BASE_DIR / "processing_danmaku.json"
            try:
                os.replace(LOCAL_QUEUE_FILE, processing_file)
                with open(processing_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            event_queue.put_nowait(json.loads(line))
                        except (json.JSONDecodeError, queue.Full):
                            pass
                processing_file.unlink(missing_ok=True)
            except Exception:
                pass

        time.sleep(0.25)


def process_loop() -> None:
    room_id, stream_mode = read_active_room_and_mode()
    store = StatsStore(str(BASE_DIR / "community_health.db"))
    engine = SentimentToxicityEngine(backend=os.getenv("NLP_BACKEND", "auto"))
    monitor = SlidingWindowHealthMonitor(window_seconds=300, bucket_seconds=10)

    total_traffic = store.get_last_total_traffic(room_id)
    hourly_traffic = 0
    current_hour_str = datetime.now().strftime("%Y-%m-%d %H")
    last_snapshot_ts = 0.0
    last_latency_ms = 0.0

    logger.info(
        f"Analyzer ready | backend={engine.backend_name} ({engine.model_display_name}) "
        f"| restored total_traffic={total_traffic} for room={room_id}"
    )

    while True:
        time.sleep(1.0)
        now_ts = time.time()

        # Drain current 1-second micro-batch
        batch: List[Dict[str, Any]] = []
        while len(batch) < 256:
            try:
                batch.append(event_queue.get_nowait())
            except queue.Empty:
                break

        now_hour_str = datetime.now().strftime("%Y-%m-%d %H")
        if now_hour_str != current_hour_str:
            hourly_traffic = 0
            current_hour_str = now_hour_str

        if batch:
            t0 = time.perf_counter()
            texts = [str(d.get("content", "")) for d in batch]
            analyses = engine.analyze_batch(texts, use_calibration=True)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            last_latency_ms = round(elapsed_ms / max(len(batch), 1), 2)

            for d, analysis in zip(batch, analyses):
                hourly_traffic += 1
                total_traffic += 1

                # Enforce pseudonymization even if an older payload format arrives
                user_hash = d.get("user_hash") or pseudonymize_user(None, str(d.get("user", "anon")))
                color = str(d.get("color", "#FFFFFF"))
                raw_ts = d.get("timestamp", int(now_ts * 1000))
                ts_ms = int(raw_ts * 1000) if raw_ts < 10**11 else int(raw_ts)

                monitor.add_event(
                    user_hash=user_hash,
                    color=color,
                    analysis=analysis,
                    now=now_ts,
                )

                enriched_chat_window.append(
                    {
                        "room_id": d.get("room_id", room_id),
                        "user_hash": user_hash,
                        "content": str(d.get("content", "")),
                        "timestamp": ts_ms,
                        "color": color,
                        "sentiment": analysis.sentiment,
                        "confidence": analysis.confidence,
                        "is_toxic": analysis.is_toxic,
                        "is_sarcastic_cue": analysis.is_sarcastic_cue,
                    }
                )

            atomic_write_json(ENRICHED_CHAT_FILE, list(enriched_chat_window))
            logger.info(
                f"Processed micro-batch of {len(batch)} msgs in {elapsed_ms:.1f}ms "
                f"({last_latency_ms:.2f} ms/msg)"
            )

        window_metrics, new_alerts = monitor.compute_window_metrics(now=now_ts)

        # Persist newly triggered Human-in-the-Loop alerts to SQLite
        for alert in new_alerts:
            store.record_alert(
                room_id=room_id,
                severity=str(alert["severity"]),
                alert_type=str(alert["alert_type"]),
                message=str(alert["message"]),
                metric_value=float(alert["metric_value"]),
            )

        # Persist time-series snapshot every 5 seconds when stream is active
        if (batch or total_traffic > 0) and (now_ts - last_snapshot_ts >= 5.0):
            store.record_snapshot(
                room_id=room_id,
                mode=stream_mode,
                msg_rate_per_min=float(window_metrics["msg_rate_per_min"]),
                hourly_traffic=hourly_traffic,
                total_traffic=total_traffic,
                positive_ratio=float(window_metrics["positive_ratio"]),
                neutral_ratio=float(window_metrics["neutral_ratio"]),
                negative_ratio=float(window_metrics["negative_ratio"]),
                toxicity_ratio=float(window_metrics["toxicity_ratio"]),
                health_score=float(window_metrics["health_score"]),
                top_keywords=list(window_metrics["top_10_keywords"]),
            )
            last_snapshot_ts = now_ts

        payload = {
            **window_metrics,
            "room_id": room_id,
            "stream_mode": stream_mode,
            "transport": transport_state["mode"],
            "nlp_backend": engine.backend_name,
            "nlp_model": engine.model_display_name,
            "inference_ms_per_msg": last_latency_ms,
            "hourly_traffic": hourly_traffic,
            "total_traffic": total_traffic,
            "current_traffic": len(batch),
            "privacy_mode": "GDPR Pseudonymized (HMAC-SHA256)",
            "updated_at": datetime.now().strftime("%H:%M:%S"),
        }
        atomic_write_json(REALTIME_STATS_FILE, payload)


if __name__ == "__main__":
    logger.info("Starting Privacy-Preserving Real-Time Community Health Analyzer...")
    consumer_thread = threading.Thread(target=consume_stream_worker, daemon=True)
    consumer_thread.start()
    process_loop()
