"""Rigorous Quantitative Evaluation & Green-AI Benchmarking Suite.

Compares 5 model configurations on the 180-message Bilibili Danmaku benchmark
(reporting BOTH full benchmark N=180 and the captured live-room subset N=46):
  1. SnowNLP (v1 Original Baseline)
  2. TF-IDF (char+word n-grams) + Logistic Regression (5-fold Stratified CV)
  3. Erlangshen-RoBERTa ONNX FP32 (raw pretrained Transformer)
  4. Erlangshen-RoBERTa ONNX INT8 (Green AI quantized Transformer)
  5. Erlangshen-RoBERTa ONNX INT8 + Danmaku Calibration (v2 Production Engine)

Also evaluates:
  - Toxicity Detection (Precision, Recall, F1)
  - CPU Latency (ms/msg), Throughput (msgs/s), and Model Footprint (MB)

Outputs:
  - benchmarks/evaluation_results.json
  - docs/model_benchmark.png
  - docs/green_ai_efficiency.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline
from snownlp import SnowNLP

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nlp_engine import SentimentToxicityEngine  # noqa: E402

DATASET_PATH = ROOT / "data" / "eval_danmaku_dataset.jsonl"
ONNX_META_PATH = ROOT / "models" / "sentiment_onnx_int8" / "export_metadata.json"
BENCH_DIR = ROOT / "benchmarks"
DOCS_DIR = ROOT / "docs"
BENCH_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)

LABELS = ["Positive", "Neutral", "Negative"]


def load_dataset() -> List[Dict]:
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score_predictions(y_true: List[str], y_pred: List[str]) -> Dict:
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)
    per_class = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS).tolist()
    return {
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class_f1": {lbl: round(float(f1), 4) for lbl, f1 in zip(LABELS, per_class[2])},
        "confusion_matrix": cm,
    }


def eval_snownlp(texts: List[str]) -> tuple[List[str], float]:
    preds = []
    t0 = time.perf_counter()
    for t in texts:
        try:
            s = SnowNLP(t).sentiments if t.strip() else 0.5
            if s > 0.6:
                preds.append("Positive")
            elif s < 0.4:
                preds.append("Negative")
            else:
                preds.append("Neutral")
        except Exception:
            preds.append("Neutral")
    ms_per_msg = ((time.perf_counter() - t0) * 1000.0) / max(len(texts), 1)
    return preds, round(ms_per_msg, 3)


def eval_tfidf_lr(texts: List[str], y_true: List[str]) -> tuple[List[str], float]:
    pipe = Pipeline(
        [
            (
                "feats",
                FeatureUnion(
                    [
                        ("char", TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=1)),
                        ("word", TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b", min_df=1)),
                    ]
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced")),
        ]
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = cross_val_predict(pipe, texts, y_true, cv=cv).tolist()

    # Measure inference speed on fitted pipeline
    pipe.fit(texts, y_true)
    t0 = time.perf_counter()
    pipe.predict(texts)
    ms_per_msg = ((time.perf_counter() - t0) * 1000.0) / max(len(texts), 1)
    return oof_preds, round(ms_per_msg, 3)


def eval_engine(backend: str, texts: List[str], use_calibration: bool, batch_size: int = 16):
    engine = SentimentToxicityEngine(backend=backend)
    # Warmup
    engine.analyze_batch(texts[:4], use_calibration=use_calibration)

    all_res = []
    t0 = time.perf_counter()
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        all_res.extend(engine.analyze_batch(chunk, use_calibration=use_calibration))
    ms_per_msg = ((time.perf_counter() - t0) * 1000.0) / max(len(texts), 1)

    preds = [r.sentiment for r in all_res]
    tox_preds = [r.is_toxic for r in all_res]
    return engine.backend_name, preds, tox_preds, round(ms_per_msg, 3)


def generate_charts(report: Dict, onnx_meta: Dict) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0f172a",
            "axes.facecolor": "#1e293b",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "text.color": "#f1f5f9",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
            "grid.color": "#334155",
            "font.size": 10,
        }
    )

    # --- Chart 1: Accuracy & Macro-F1 Comparison ---
    models = list(report["models"].keys())
    short_names = [
        "SnowNLP\n(v1 Baseline)",
        "TF-IDF + LogReg\n(5-Fold CV)",
        "RoBERTa FP32\n(Raw ONNX)",
        "RoBERTa INT8\n(Raw ONNX)",
        "RoBERTa INT8 +\nDanmaku Hybrid (v2)",
    ][: len(models)]

    full_acc = [report["models"][m]["full_benchmark"]["accuracy"] * 100 for m in models]
    full_f1 = [report["models"][m]["full_benchmark"]["macro_f1"] * 100 for m in models]
    cap_f1 = [report["models"][m]["captured_live_subset"]["macro_f1"] * 100 for m in models]

    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=180)
    b1 = ax.bar(x - width, full_acc, width, label="Accuracy (Full N=180)", color="#38bdf8", edgecolor="none")
    b2 = ax.bar(x, full_f1, width, label="Macro-F1 (Full N=180)", color="#22c55e", edgecolor="none")
    b3 = ax.bar(x + width, cap_f1, width, label="Macro-F1 (Captured Live N=46)", color="#a78bfa", edgecolor="none")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color="#f8fafc",
            )

    ax.set_ylabel("Score (%)")
    ax.set_title("Bilibili Danmaku 3-Class Sentiment Benchmark (Baseline vs. Upgraded Engine)", fontsize=12.5, fontweight="bold", pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155", loc="upper left")

    fig.tight_layout()
    fig.savefig(DOCS_DIR / "model_benchmark.png", dpi=180)
    plt.close(fig)

    # --- Chart 2: Green AI Efficiency (Model Footprint & CPU Latency) ---
    if onnx_meta:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=180)

        # Panel A: Model Size Footprint
        sizes = [onnx_meta.get("fp32_size_mb", 390), onnx_meta.get("int8_size_mb", 105)]
        bars_a = ax1.bar(["ONNX FP32", "ONNX INT8 (Green AI)"], sizes, color=["#64748b", "#22c55e"], width=0.5)
        for b in bars_a:
            ax1.annotate(
                f"{b.get_height():.1f} MB",
                xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontweight="bold",
            )
        ax1.set_title(f"Model Footprint ({onnx_meta.get('compression_ratio', 3.7):.2f}x Compression)", fontweight="bold")
        ax1.set_ylabel("Disk / RAM Size (MB)")
        ax1.set_ylim(0, max(sizes) * 1.22)
        ax1.grid(axis="y", linestyle="--", alpha=0.4)

        # Panel B: CPU Latency per message (batch=16)
        fp32_lat = report["models"].get("roberta_onnx_fp32_raw", {}).get("cpu_ms_per_msg", onnx_meta.get("fp32_ms_per_msg_batch6", 30))
        int8_lat = report["models"].get("roberta_onnx_int8_hybrid", {}).get("cpu_ms_per_msg", onnx_meta.get("int8_ms_per_msg_batch6", 12))
        bars_b = ax2.bar(["ONNX FP32\n(CPU Batch=16)", "ONNX INT8 Hybrid\n(CPU Batch=16)"], [fp32_lat, int8_lat], color=["#f59e0b", "#38bdf8"], width=0.5)
        for b in bars_b:
            tp = 1000.0 / max(b.get_height(), 0.01)
            ax2.annotate(
                f"{b.get_height():.2f} ms/msg\n(~{tp:.0f} msg/s)",
                xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
                fontweight="bold",
            )
        speedup = fp32_lat / max(int8_lat, 0.01)
        ax2.set_title(f"CPU Streaming Latency ({speedup:.2f}x Faster, Zero GPU)", fontweight="bold")
        ax2.set_ylabel("Latency (ms / message)")
        ax2.set_ylim(0, max(fp32_lat, int8_lat) * 1.32)
        ax2.grid(axis="y", linestyle="--", alpha=0.4)

        fig.suptitle("Green AI Optimization: FP32 vs. Dynamic INT8 Quantization on Commodity CPU", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(DOCS_DIR / "green_ai_efficiency.png", dpi=180)
        plt.close(fig)


def main() -> None:
    data = load_dataset()
    texts = [d["content"] for d in data]
    y_true = [d["label"] for d in data]
    y_tox = [bool(d["is_toxic"]) for d in data]
    cap_idx = [i for i, d in enumerate(data) if d["source"] == "captured_bilibili_live"]
    y_cap = [y_true[i] for i in cap_idx]

    print(f"Evaluating on {len(data)} messages ({len(cap_idx)} captured live + {len(data)-len(cap_idx)} curated domain)...")
    results: Dict[str, Dict] = {}

    # 1. SnowNLP Baseline
    snow_preds, snow_ms = eval_snownlp(texts)
    results["snownlp_baseline"] = {
        "display_name": "SnowNLP (v1 Original Baseline)",
        "full_benchmark": score_predictions(y_true, snow_preds),
        "captured_live_subset": score_predictions(y_cap, [snow_preds[i] for i in cap_idx]),
        "cpu_ms_per_msg": snow_ms,
        "throughput_msg_per_sec": round(1000.0 / max(snow_ms, 0.001), 1),
    }

    # 2. TF-IDF + Logistic Regression (5-fold CV)
    lr_preds, lr_ms = eval_tfidf_lr(texts, y_true)
    results["tfidf_logreg_cv"] = {
        "display_name": "TF-IDF (char+word) + LogReg (5-Fold CV)",
        "full_benchmark": score_predictions(y_true, lr_preds),
        "captured_live_subset": score_predictions(y_cap, [lr_preds[i] for i in cap_idx]),
        "cpu_ms_per_msg": lr_ms,
        "throughput_msg_per_sec": round(1000.0 / max(lr_ms, 0.001), 1),
    }

    # 3. ONNX FP32 Raw Transformer
    b_fp32, fp32_preds, _, fp32_ms = eval_engine("onnx_fp32", texts, use_calibration=False)
    results["roberta_onnx_fp32_raw"] = {
        "display_name": f"Erlangshen-RoBERTa ({b_fp32}, raw)",
        "full_benchmark": score_predictions(y_true, fp32_preds),
        "captured_live_subset": score_predictions(y_cap, [fp32_preds[i] for i in cap_idx]),
        "cpu_ms_per_msg": fp32_ms,
        "throughput_msg_per_sec": round(1000.0 / max(fp32_ms, 0.001), 1),
    }

    # 4. ONNX INT8 Raw Transformer
    b_int8, int8_raw_preds, _, int8_raw_ms = eval_engine("onnx_int8", texts, use_calibration=False)
    results["roberta_onnx_int8_raw"] = {
        "display_name": f"Erlangshen-RoBERTa ({b_int8}, raw)",
        "full_benchmark": score_predictions(y_true, int8_raw_preds),
        "captured_live_subset": score_predictions(y_cap, [int8_raw_preds[i] for i in cap_idx]),
        "cpu_ms_per_msg": int8_raw_ms,
        "throughput_msg_per_sec": round(1000.0 / max(int8_raw_ms, 0.001), 1),
    }

    # 5. Production Engine: ONNX INT8 + Danmaku Calibration + Toxicity
    b_prod, prod_preds, tox_preds, prod_ms = eval_engine("onnx_int8", texts, use_calibration=True)
    results["roberta_onnx_int8_hybrid"] = {
        "display_name": f"Erlangshen-RoBERTa ({b_prod}) + Danmaku Hybrid (v2)",
        "full_benchmark": score_predictions(y_true, prod_preds),
        "captured_live_subset": score_predictions(y_cap, [prod_preds[i] for i in cap_idx]),
        "cpu_ms_per_msg": prod_ms,
        "throughput_msg_per_sec": round(1000.0 / max(prod_ms, 0.001), 1),
    }

    # Toxicity Detection Evaluation
    tox_p, tox_r, tox_f1, _ = precision_recall_fscore_support(
        y_tox, tox_preds, average="binary", zero_division=0
    )
    toxicity_report = {
        "positive_cases": int(sum(y_tox)),
        "precision": round(float(tox_p), 4),
        "recall": round(float(tox_r), 4),
        "f1": round(float(tox_f1), 4),
    }

    onnx_meta = {}
    if ONNX_META_PATH.exists():
        onnx_meta = json.loads(ONNX_META_PATH.read_text(encoding="utf-8"))

    full_report = {
        "dataset_size": len(data),
        "captured_live_subset_size": len(cap_idx),
        "curated_domain_subset_size": len(data) - len(cap_idx),
        "onnx_quantization_metadata": onnx_meta,
        "models": results,
        "toxicity_detection": toxicity_report,
    }

    out_json = BENCH_DIR / "evaluation_results.json"
    out_json.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

    generate_charts(full_report, onnx_meta)

    print("\n=== BENCHMARK SUMMARY (Full N=180 | Captured Live N=46) ===")
    for k, m in results.items():
        fb = m["full_benchmark"]
        cl = m["captured_live_subset"]
        print(
            f"{m['display_name']:<48} | Acc={fb['accuracy']:.1%} | MacroF1={fb['macro_f1']:.1%} "
            f"| LiveF1={cl['macro_f1']:.1%} | {m['cpu_ms_per_msg']:.2f} ms/msg ({m['throughput_msg_per_sec']:.0f}/s)"
        )
    print(f"\nToxicity Detector: P={tox_p:.1%}, R={tox_r:.1%}, F1={tox_f1:.1%}")
    print(f"Saved JSON -> {out_json}")
    print(f"Saved charts -> {DOCS_DIR / 'model_benchmark.png'} & {DOCS_DIR / 'green_ai_efficiency.png'}")


if __name__ == "__main__":
    main()
