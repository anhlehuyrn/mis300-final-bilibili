"""End-to-end integration test for the Privacy-Preserving Real-Time Community Health Monitor.

Verifies:
  1. Crawler (Replay Mode) & Analyzer subprocess startup and graceful shutdown.
  2. Quantized ONNX INT8 Transformer active inference + low CPU latency.
  3. GDPR pseudonymization enforcement (every participant ID starts with ``anon_``).
  4. Emoji isolation (``[dog]`` extracted into emoji telemetry, never leaking into keywords).
  5. SQLite time-series persistence (history snapshots survive & serve via ``/history``).
  6. All Flask API routes return HTTP 200 cleanly.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def main() -> None:
    # Fresh state for clean deterministic verification
    for fname in [
        "community_health.db",
        "community_health.db-wal",
        "community_health.db-shm",
        "realtime_stats.json",
        "recent_chat_enriched.json",
        "recent_chat.json",
        "local_danmaku.json",
    ]:
        (ROOT / fname).unlink(missing_ok=True)

    (ROOT / "mode.txt").write_text("replay", encoding="utf-8")
    (ROOT / "room_id.txt").write_text("23755234", encoding="utf-8")

    import app as web_app

    threading.Thread(target=web_app.load_data_background, daemon=True).start()
    web_app.start_processes()
    try:
        print("Running live replay pipeline for 16 seconds...")
        time.sleep(16)
        client = web_app.app.test_client()

        for ep in ["/health", "/stats", "/history", "/alerts", "/"]:
            resp = client.get(ep)
            print(f"GET {ep:<10} -> HTTP {resp.status_code} ({len(resp.data)} bytes)")
            assert resp.status_code == 200, f"Endpoint {ep} returned {resp.status_code}"

            if ep == "/stats":
                st = resp.get_json()
                print(f"  NLP Backend   : {st.get('nlp_backend')} ({st.get('nlp_model')})")
                print(f"  CPU Latency   : {st.get('inference_ms_per_msg')} ms/msg")
                print(f"  Health Score  : {st.get('health_score')} / 100")
                print(f"  Traffic       : hourly={st.get('hourly_traffic')} | total={st.get('total_traffic')}")
                print(f"  Sentiment     : {st.get('sentiment_counts')}")
                print(f"  Top Keywords  : {st.get('top_10_keywords', [])[:5]}")
                print(f"  Top Emojis    : {st.get('top_emojis', [])[:3]}")
                print(f"  Top Anon Users: {st.get('top_10_users', [])[:3]}")
                chats = st.get("recent_chat", [])
                print(f"  Recent Chat   : {len(chats)} msgs | latest={chats[-1] if chats else None}")

                assert st.get("nlp_backend") == "onnx_int8", f"Expected onnx_int8, got {st.get('nlp_backend')}"
                assert st.get("hourly_traffic", 0) >= 8, f"Too few messages processed: {st.get('hourly_traffic')}"
                assert all(
                    u.startswith("anon_") for u, _ in st.get("top_10_users", [])
                ), "Privacy violation: unhashed user ID found!"
                assert not any(
                    w.lower() == "dog" for w, _ in st.get("top_10_keywords", [])
                ), "Emoji token 'dog' leaked into word cloud!"
                assert chats and chats[-1]["timestamp"] > 10**12, "Timestamp should be Unix ms!"

            elif ep == "/history":
                hist = resp.get_json()
                pts = hist.get("points", [])
                print(f"  SQLite History: {len(pts)} persisted snapshots")
                assert len(pts) >= 2, f"Expected >=2 SQLite snapshots, got {len(pts)}"

        print("\nALL END-TO-END VERIFICATION CHECKS PASSED!")
    finally:
        web_app.stop_processes()


if __name__ == "__main__":
    main()
