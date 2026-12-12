# Apache Flink Streaming Job Guide

`flink_job.py` implements the distributed stream-processing tier using **PyFlink Table API (Flink 1.16)** with event-time watermarks (`5s` bounded out-of-orderness) and a unified `StatementSet`.

## Aligned Privacy-Preserving Event Schema

All messages published by `crawler.py` to Kafka topic `danmaku_stream` follow this schema:

```json
{
  "room_id": 23755234,
  "user_hash": "anon_4f91a2c8",
  "content": "表演赛还打三盘 太亏了[dog]",
  "timestamp": 1766747000808,
  "color": "#FFFFFF"
}
```

## Streaming Aggregations
1. **Color Distribution (`COLOR_STATS`):** Stateful frequency aggregation across danmaku hex colors.
2. **Participant Activity (`USER_ACTIVITY`):** Activity ranking over HMAC-SHA256 pseudonymized `user_hash` IDs (no PII exposed).
3. **Hourly Traffic (`HOURLY_TRAFFIC`):** Event-time 1-hour tumbling window count.
4. **Minute Burst & Unique Reach (`MINUTE_BURST`):** Event-time 1-minute tumbling window tracking message spikes and unique active users.

## Running with Docker Compose

`Dockerfile.flink` builds a custom Flink 1.16 image preloaded with Python 3, `apache-flink==1.16.3`, and `flink-sql-connector-kafka-1.16.0.jar`.

```bash
docker compose up --build -d
docker compose logs -f flink-taskmanager
```

You can also inspect the running Flink topology in the Flink Web UI at `http://localhost:8081`.

## Local Mode (Without Docker)

If Docker is not installed on your workstation, `app.py` automatically runs the local stream-processing engine (`analyzer.py`) using a thread-safe fallback queue, SQLite persistence, and quantized ONNX Transformer NLP inference.
