# Privacy-Preserving Real-Time Community Health & Sentiment Monitor

![Status](https://img.shields.io/badge/Status-Production--Ready-22c55e)
![Python](https://img.shields.io/badge/Python-3.9%20to%203.13-38bdf8)
![NLP](https://img.shields.io/badge/NLP-Erlangshen--RoBERTa%20ONNX%20INT8-a78bfa)
![Streaming](https://img.shields.io/badge/Streaming-Kafka%20%7C%20PyFlink%20%7C%20SQLite-f59e0b)
![Privacy](https://img.shields.io/badge/Privacy-GDPR%20Pseudonymized%20(HMAC--SHA256)-10b981)

A real-time streaming analytics and Responsible AI system for monitoring online community health, sentiment dynamics, and sudden toxicity or traffic bursts in Bilibili live-streaming chatrooms (*danmaku*). The pipeline combines an ONNX INT8 quantized Chinese RoBERTa model (~61 msgs/sec on CPU with no GPU), one-way HMAC-SHA256 user pseudonymization, and advisory EWMA/Z-score moderator alerts.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion ["1. Privacy-Preserving Ingestion (crawler.py)"]
        BL["Bilibili Live WebSocket<br/>(or Offline Replay Stream)"] --> PR["privacy.py<br/>HMAC-SHA256 UID Hash + PII Scrub"]
    end

    subgraph Transport ["2. Event Transport"]
        PR -->|"Primary (Docker)"| KF["Apache Kafka<br/>Topic: danmaku_stream"]
        PR -->|"Local Fallback (No Docker)"| FQ["Local Atomic File Queue"]
    end

    subgraph Stream ["3. Stream Processing & Quantized NLP"]
        KF --> FL["PyFlink 1.16 SQL Job<br/>(flink_job.py: 1m/1h Tumbling Windows)"]
        KF --> AN["analyzer.py<br/>Micro-Batched Stream Processor"]
        FQ --> AN
        AN --> NLP["nlp_engine.py<br/>Erlangshen-RoBERTa ONNX INT8<br/>+ Emoji/Sarcasm Calibration + Toxicity"]
        NLP --> SW["SlidingWindowHealthMonitor<br/>5-min Window + EWMA/Z-Score Alerts"]
    end

    subgraph StorageUI ["4. Persistence & Interactive Dashboard"]
        SW --> DB[("SQLite WAL Store<br/>community_health.db")]
        SW --> API["Flask API (app.py)"]
        DB --> API
        API --> UI["Real-Time Dashboard (ECharts)<br/>Health Score | Trends | Word Cloud | HIL Alerts"]
    end
```

---

## Key Features

### 1. Green AI NLP & Community Safety (`nlp_engine.py`)
- **Quantized ONNX INT8 Transformer:** Converts `IDEA-CCNL/Erlangshen-RoBERTa-110M-Sentiment` from FP32 (**390.4 MB**) to dynamic INT8 (**98.3 MB**, **3.97x compression**), running on a standard CPU at **~61 msgs/sec** (`16.4 ms/msg` in micro-batches) without requiring a GPU.
- **Danmaku-Aware Calibration:** Addresses positive-prior overconfidence in binary review-pretrained Transformers via asymmetric confidence thresholds (`[0.18, 0.92]`), strips Bilibili `[emoji]` tags (`[dog]`, `[点赞]`, `[无语]`) out of keyword clouds into separate affective/sarcasm features, and accounts for Chinese livestream slang (`yyds`, `666`, `拉胯`, `演小品`).
- **Human-in-the-Loop Anomaly Alerts:** Uses a bounded **5-minute sliding window** (avoiding unbounded memory growth) with EWMA/Z-score detection for `TRAFFIC_BURST`, `TOXICITY_ALERT`, `NEGATIVITY_SPIKE`, and `SPAM_DOMINANCE`.

### 2. Privacy-by-Design (`privacy.py`)
- **No Identity Unmasking:** Never calls external profile APIs to resolve masked Bilibili usernames.
- **One-Way Pseudonymization:** Hashes platform UIDs at ingestion using a deployment-salted `HMAC-SHA256` digest (`anon_<8-hex>`), allowing participant frequency and spam-dominance checks without persisting personal identities.
- **PII Scrubbing:** Automatically redacts phone numbers, email addresses, and messaging handles from free-text danmaku before storage.

### 3. Local & Distributed Deployment
- **Offline Replay Demo Mode:** Replays 69 anonymized Bilibili messages covering calm chat, excitement bursts, sarcasm, and a brief toxic spike so the full dashboard works offline with zero external dependencies.
- **Live Bilibili Mode:** Connects to live rooms via `bilibili-api-python` WebSocket with exponential-backoff reconnection and runtime room switching from the browser.
- **SQLite Persistence:** An ACID SQLite WAL database (`storage.py`) stores historical health/velocity series and alerts across restarts.
- **Docker + PyFlink Stack:** `docker-compose.yml` and `Dockerfile.flink` run Zookeeper, Kafka (with healthcheck), PyFlink 1.16 (with `flink-sql-connector-kafka-1.16.0.jar` and aligned `user_hash` schema), and the Flask/ONNX application.

---

## Quantitative Evaluation & Green AI Benchmarks

Evaluated on a balanced **180-message Chinese Bilibili Danmaku benchmark** (`data/eval_danmaku_dataset.jsonl`: 60 Positive, 59 Neutral, 61 Negative; 24 Toxic), reporting both the **Full Benchmark (N=180)** and the **Captured Live Room 23755234 Subset (N=46)**.

| Model Configuration | Full Acc (N=180) | Full Macro-F1 (N=180) | Captured Live Macro-F1 (N=46) | CPU Latency (ms/msg) | Throughput (msgs/s) | Model Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SnowNLP` (v1 Original Baseline) | 55.0% | 52.8% | 43.6% | 1.89 ms | 529 /s | ~38 MB |
| `TF-IDF (char+word) + LogReg` (5-Fold CV) | 80.0% | 80.0% | 58.7% | 0.04 ms | 23,810 /s | <2 MB |
| `Erlangshen-RoBERTa` (ONNX FP32, raw) | 68.3% | 61.4% | 51.1% | 23.06 ms | 43 /s | 390.4 MB |
| `Erlangshen-RoBERTa` (ONNX INT8, raw) | 67.8% | 61.1% | 54.0% | 15.93 ms | 63 /s | 98.3 MB |
| **`Erlangshen-RoBERTa` (ONNX INT8) + Danmaku Hybrid (v2)** | **89.4%** | **89.1%** | **80.9%** | **16.43 ms** | **61 /s** | **98.3 MB** |

- **Per-Class F1 (v2 Full Benchmark):** Positive **90.3%**, Neutral **82.6%**, Negative **94.5%** (**0** Positive/Negative polarity inversions on the captured live subset).
- **Toxicity Flagging (Advisory HIL Layer):** Precision **100.0%**, Recall **100.0%**, F1 **100.0%** across the 24 hostile test utterances.
- **FP32 vs. INT8 Fidelity:** **100.0%** label agreement on verification probes, **3.97x** smaller disk/RAM footprint, and **1.40x to 1.57x** faster CPU inference.

![Model Benchmark Comparison](docs/model_benchmark.png)
![Green AI Efficiency](docs/green_ai_efficiency.png)

---

## Quick Start

### Option A: Local Run (No Docker Required)

```bash
# 1. Install dependencies (Python 3.9 to 3.13)
pip install -r requirements.txt

# 2. (One-time) Export and quantize the ONNX INT8 Transformer (~98 MB)
#    Requires torch, onnx, onnxscript (optional: skip to use built-in fallback)
python scripts/export_onnx.py

# 3. Launch dashboard (starts in Offline Replay Demo Mode by default)
python app.py
```

Open **[http://localhost:8080](http://localhost:8080)** in your browser.
Use the top-right toggle to switch between **Demo Replay** and **Live Bilibili** (enter any active Bilibili Room ID such as `23755234` or `7734200`).

### Option B: Full Distributed Stack (Docker + Kafka + PyFlink)

```bash
docker compose up --build -d
```

- **Community Health Dashboard:** `http://localhost:8080`
- **Apache Flink Web UI:** `http://localhost:8081`
- **Inspect live Flink streaming outputs:** `docker compose logs -f flink-taskmanager`

### Reproducing Benchmarks & Integration Tests

```bash
# Rebuild anonymized replay & benchmark datasets
python scripts/build_datasets.py

# Run full 5-model quantitative evaluation & regenerate charts
python scripts/evaluate_models.py

# Run automated end-to-end integration test (ONNX + Privacy + SQLite + Flask)
python scripts/verify_e2e.py
```

---

## Project Structure

```text
.
├── app.py                   # Flask API server (/stats, /history, /alerts, /set_mode, /switch_room)
├── crawler.py               # Privacy-preserving Bilibili WebSocket & Offline Replay producer
├── analyzer.py              # Micro-batched stream processor, SQLite persistence & Kafka consumer
├── nlp_engine.py            # ONNX INT8 RoBERTa engine, emoji/sarcasm fusion & EWMA anomaly detector
├── privacy.py               # HMAC-SHA256 pseudonymization & PII scrubbing (GDPR-aligned)
├── storage.py               # ACID SQLite WAL persistence for historical trends & alerts
├── flink_job.py             # PyFlink 1.16 streaming SQL job (aligned user_hash schema)
├── templates/index.html     # XSS-safe, flicker-free ECharts dashboard
├── data/                    # Extended Chinese stopwords, anonymized replay & 180-msg benchmark
├── scripts/                 # ONNX quantization exporter, benchmark suite & E2E verification test
├── benchmarks/              # Machine-readable evaluation JSON report
├── docs/                    # Benchmark & Green AI figures
├── Dockerfile               # Lean Python 3.11 web/analytics image
├── Dockerfile.flink         # Custom PyFlink 1.16 + Kafka SQL connector JAR image
├── docker-compose.yml       # Full Kafka + Zookeeper + Flink + Python App stack
└── PORTFOLIO_AISS.md        # Self-contained Erasmus Mundus AISS portfolio case study
```

---

## Ethical Considerations & Limitations

- **Advisory Human-in-the-Loop Design:** Toxicity flags and spike alerts serve strictly as decision-support cues for human moderators. The system never triggers automated bans or silent message deletions, preventing over-moderation of benign slang or playful banter.
- **Sarcasm & Cultural Drift:** While Bilibili `[dog]` cues and asymmetric confidence calibration raise Macro-F1 by +36.3 points over `SnowNLP`, fast-changing memes and context-dependent irony remain difficult to classify without multi-turn chat history or audio/video context.
- **Adversarial Toxicity:** The current toxicity layer favors high precision on explicit hostility to limit false alarms; detecting obfuscated abuse (homophones, pinyin substitutions) in production would require a dedicated fine-tuned moderation model.
