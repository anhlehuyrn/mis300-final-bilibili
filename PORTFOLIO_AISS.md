# AISS Erasmus Mundus Portfolio Entry: Case Study

> **Note for AISS Application Packaging**
> Per official AISS Erasmus Mundus guidelines, the submitted portfolio PDF may include up to **5 works** and must be **self-contained** (evaluators assess the PDF directly without running external code). Sections 1 to 6 below can be exported into 2 to 3 formatted pages alongside `docs/model_benchmark.png`, `docs/green_ai_efficiency.png`, and a screenshot of the live dashboard at `http://localhost:8080`. If you link this GitHub repository, freeze it after submission.

---

## Project Title
**Privacy-Preserving Real-Time Community Health & Sentiment Monitor for Live Streaming**
*An Energy-Efficient (ONNX INT8), GDPR-Aligned Streaming NLP Pipeline & Human-in-the-Loop Moderation Dashboard*

| Attribute | Details |
| :--- | :--- |
| **Role & Authorship** | **Sole Author & Engineer (100% Individual Project):** Architecture, Streaming Pipeline, NLP Optimization, Evaluation, Privacy Redesign, and Dashboard UI |
| **Origin & Evolution** | Started as an individual Big Data Systems course project (MIS300, SUSTech) and independently re-engineered into a Responsible AI and Green AI prototype |
| **AISS Thematic Fit** | Responsible & Ethical AI, Green AI (CPU Quantization), Digital Community Well-Being (SDG 16), Human-in-the-Loop Design |
| **Core Tech Stack** | Python, ONNX Runtime (INT8 Quantization), HuggingFace Transformers (`Erlangshen-RoBERTa`), Apache Kafka, Apache PyFlink 1.16, SQLite (WAL), Flask, ECharts, Docker Compose |

---

## 1. Executive Summary
Live-streaming platforms host dense, high-velocity public chats (*danmaku*, scrolling overlay comments) where constructive audience interaction can quickly turn into harassment, spam floods, or toxic pile-ons. Small creators and volunteer moderators rarely have access to GPU clusters or commercial moderation platforms, while opaque automated moderation systems often misclassify harmless slang and collect unnecessary personal data.

To explore a practical and ethical alternative, I built an end-to-end **privacy-preserving, CPU-efficient real-time community health monitor**. Starting from an initial coursework prototype (Kafka + Flink + `SnowNLP`), I audited its technical and ethical bottlenecks and rebuilt the system around three goals closely aligned with **Artificial Intelligence for Sustainable Societies (AISS)**:

1. **Green AI on Commodity Hardware:** Dynamically quantized a 110M-parameter Chinese RoBERTa sentiment Transformer from FP32 (**390.4 MB**) to ONNX INT8 (**98.3 MB**, **3.97x compression**), reaching **~61 msgs/sec** (`16.4 ms/msg`) on a standard CPU with no GPU required.
2. **Domain-Calibrated Sentiment Accuracy:** Replaced the `SnowNLP` baseline (**52.8%** Macro-F1; **43.6%** on captured live chat) with a calibrated ONNX INT8 Transformer plus danmaku emoji/sarcasm fusion, raising 3-class Macro-F1 to **89.1%** (**+36.3 percentage points**) on a 180-message benchmark and **80.9%** on captured live messages (**+37.3 percentage points**).
3. **Privacy-by-Design & Human-in-the-Loop Safety:** Removed username-unmasking logic in favor of one-way salted `HMAC-SHA256` pseudonymization (`anon_<8-hex>`), added automatic PII scrubbing, and built an EWMA/Z-score anomaly detector that surfaces **advisory alerts** for human moderators rather than enforcing silent automated bans.

---

## 2. Societal Context & Alignment with AISS
Online public spaces play a growing role in civic discourse, youth well-being, and community trust (connecting directly to **UN SDG 16: Peace, Justice, and Strong Institutions** and **SDG 3: Good Health and Well-Being**). Real-time moderation tools, however, face three recurring sustainability tensions:
- **Compute & Environmental Cost:** Deploying unquantized neural models on cloud GPUs excludes small community groups and raises energy consumption.
- **Privacy Erosion:** Many social-analytics pipelines scrape, deanonymize, and retain user profile metadata far beyond what moderation requires.
- **Over-Automation Harm:** Fully autonomous blocking tools struggle with community slang and irony (such as Bilibili's `[dog]` sarcasm tag), risking unfair silencing of normal viewers.

This project demonstrates a **human-centered, resource-conscious alternative**: lightweight CPU inference that protects viewer anonymity while giving human moderators timely visibility into sudden hostility or spam bursts.

---

## 3. System Architecture & Engineering Design

The pipeline is structured into four decoupled layers:

1. **Privacy-Preserving Ingestion (`crawler.py`, `privacy.py`):** Connects to live Bilibili WebSocket rooms with exponential-backoff auto-reconnect, or streams an anonymized offline replay dataset for reproducible demonstrations. Upon arrival, raw UIDs are hashed via deployment-salted `HMAC-SHA256` (`anon_4f91a2c8`) and free-text comments pass through PII redaction (phones, emails, contact IDs) before entering any queue or database.
2. **Dual-Mode Event Transport (`docker-compose.yml`, `flink_job.py`):** In containerized deployments, events flow through **Apache Kafka** (`danmaku_stream`) into both a **PyFlink 1.16 Streaming SQL job** (1-hour and 1-minute event-time watermarked tumbling windows) and the Python analytics service. When Kafka/Docker is absent on a laptop, a 0.6-second TCP probe activates a single-writer local atomic queue automatically, preventing startup stalls and double-counting.
3. **Sliding-Window Analytics & Persistence (`analyzer.py`, `nlp_engine.py`, `storage.py`):** Drains 1-second micro-batches from a thread-safe `queue.Queue`, maintains a bounded **5-minute sliding window** (preventing unbounded RAM growth while keeping topics responsive), calculates a composite **Community Health Score (0 to 100)**, raises EWMA/Z-score alerts (`TRAFFIC_BURST`, `TOXICITY_ALERT`, `NEGATIVITY_SPIKE`, `SPAM_DOMINANCE`), and persists time-series snapshots in an ACID **SQLite WAL** database that survives restarts.
4. **Secure Interactive Dashboard (`app.py`, `templates/index.html`):** Visualizes health trends, polarity breakdown, flicker-free word clouds, and alert feeds in ECharts, using strict DOM `textContent` updates (blocking XSS payloads from untrusted live chat), accurate millisecond timestamp formatting, and a one-click Live/Replay mode toggle.

---

## 4. Technical Investigation: NLP Upgrade & Quantitative Evaluation

### Diagnosing Failure Modes in Baseline & Raw Transformer Models
Inspecting captured live logs exposed two clear modeling issues:
- **Domain Mismatch in `SnowNLP` (v1):** Trained on 2014 e-commerce reviews, it misclassified over half of short livestream remarks (43.6% Macro-F1 on captured live chat), while basic tokenization pushed Bilibili emoji markup (`[dog]`, `[手机]`) into the #1 trending keyword slot.
- **Positive-Prior Overconfidence in Binary Pretrained Transformers:** Switching to `IDEA-CCNL/Erlangshen-RoBERTa-110M-Sentiment` improved negative detection sharply, yet naive symmetric thresholds (`[0.35, 0.65]`) produced only **25.0% Neutral F1**. Probability quantile analysis explained why: because product review datasets skew positive, neutral factual questions clustered around median $P(\text{Pos}) = 0.843$, whereas genuinely positive messages had median $0.982$ and negative messages had median $0.003$.

### Solution: Asymmetric Confidence Calibration, Danmaku Fusion & INT8 Quantization
Introducing asymmetric confidence-band calibration (`[0.18, 0.92]`), separating bracket emojis into explicit sarcasm/affective cues, adding short-question neutrality priors, and dynamically quantizing weights to `QUInt8` delivered strong gains across every benchmark slice:

| Model Configuration | Full Acc (N=180) | Full Macro-F1 (N=180) | Live Subset Macro-F1 (N=46) | CPU Latency (ms/msg) | Size (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `SnowNLP` (v1 Baseline) | 55.0% | 52.8% | 43.6% | 1.89 ms | ~38 MB |
| `TF-IDF + Logistic Regression` (5-Fold CV) | 80.0% | 80.0% | 58.7% | 0.04 ms | <2 MB |
| `Erlangshen-RoBERTa` (ONNX FP32, raw) | 68.3% | 61.4% | 51.1% | 23.06 ms | 390.4 MB |
| `Erlangshen-RoBERTa` (ONNX INT8, raw) | 67.8% | 61.1% | 54.0% | 15.93 ms | 98.3 MB |
| **`Erlangshen-RoBERTa` (ONNX INT8) + Hybrid (v2)** | **89.4%** | **89.1%** | **80.9%** | **16.43 ms** | **98.3 MB** |

**Key Observations:**
- **Generalization to Live Chat:** Although in-domain TF-IDF + Logistic Regression reached 80.0% Macro-F1 under 5-fold CV, it fell to **58.7% Macro-F1** on the noisier captured live tennis stream (N=46). The calibrated RoBERTa INT8 Hybrid maintained **80.9% Macro-F1** with **zero Positive/Negative polarity inversions**.
- **Green AI Efficiency:** Dynamic INT8 quantization compressed model size by **3.97x** (390.4 MB to 98.3 MB) and accelerated CPU streaming latency by **1.40x to 1.57x** while keeping **100% label agreement** with FP32 on verification tests.

*(Include figures: `docs/model_benchmark.png` and `docs/green_ai_efficiency.png`)*

---

## 5. Ethical Reflection & Honest Limitations
Rebuilding this project taught me an important lesson in Responsible AI: **my original coursework prototype actively attempted to unmask Bilibili's anonymized usernames (`a***`) through public profile APIs** simply to make the leaderboard look cleaner. Reviewing the code from a GDPR and social-impact perspective led me to delete all unmasking routines and apply cryptographic pseudonymization at the ingestion boundary, confirming that useful community metrics do not require sacrificing user privacy.

**Acknowledged Limitations & Future Work:**
- **Benchmark Scale & Annotator Agreement:** The 180-message evaluation benchmark (including 46 captured live comments) was single-annotator labeled. Production deployment would require multi-annotator validation (Cohen's $\kappa$) across diverse livestream categories.
- **Covert Harassment & Multi-Turn Context:** The current toxicity layer achieves 100% precision/recall on explicit test hostility, but coded abuse (homophones, pinyin substitutions, coordinated dogpiling) requires a fine-tuned conversational safety classifier.
- **Participatory Governance:** Future work should involve co-designing alert thresholds and explanation interfaces directly with livestream moderators and viewers, a human-centered methodology I aim to deepen through the AISS programme.

---

## 6. Personal Contribution & Applied Skill Set
As the **sole creator** of this individual project, I personally designed, implemented, and validated every component:
- **Streaming & Data Engineering:** Built the Kafka + PyFlink 1.16 SQL topology (event-time watermarks, tumbling windows), Dockerfiles, SQLite WAL persistence, and thread-safe micro-batching pipeline.
- **Applied ML & Green AI:** Diagnosed Transformer calibration bias, implemented PyTorch-to-ONNX FP32/INT8 quantization, developed domain-calibrated sentiment/toxicity scoring and EWMA/Z-score burst detection, and wrote the 5-model benchmark suite.
- **Privacy & Security:** Implemented GDPR-aligned `HMAC-SHA256` pseudonymization, PII scrubbing, and XSS-safe DOM updates.
- **Visualization & Verification:** Created the real-time ECharts dashboard and the automated end-to-end integration test (`scripts/verify_e2e.py`).

---

## 7. Checklist for Final AISS Portfolio PDF Export
1. **Capture 1 Live Dashboard Screenshot:** Run `python app.py` locally, open `http://localhost:8080`, let Replay Mode run for ~45 seconds until the Trend Chart, Word Cloud, Sentiment Donut, and Moderator Alert panel populate, then capture a clean 16:9 screenshot.
2. **Recommended 2-Page PDF Layout:**
   - *Page 1:* Title block, Executive Summary, System Architecture diagram, and Live Dashboard Screenshot.
   - *Page 2:* Quantitative Evaluation table, `docs/model_benchmark.png`, `docs/green_ai_efficiency.png`, Ethical Reflection & Limitations, and Personal Contribution.
3. **GitHub Readiness:** Commit and push the clean repository root via GitHub Desktop, and avoid modifying the repository after submitting your application.
