"""Export & Dynamically Quantize Pretrained Chinese Sentiment Transformer to ONNX INT8.

Demonstrates Green AI engineering: converts FP32 RoBERTa (~390 MB) into a dynamic
INT8 ONNX model (~105 MB) for low-latency CPU streaming without GPU infrastructure.

Usage:
    python scripts/export_onnx.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "models" / "sentiment_onnx_int8"
MODEL_ID = os.getenv("SENTIMENT_MODEL_ID", "IDEA-CCNL/Erlangshen-RoBERTa-110M-Sentiment")
MAX_LEN = 64


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = OUTPUT_DIR / "model_fp32.onnx"
    int8_path = OUTPUT_DIR / "model_int8.onnx"

    print(f"[1/4] Loading HuggingFace model & tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()

    # Save tokenizer assets locally (including fast tokenizer.json)
    tokenizer.save_pretrained(str(OUTPUT_DIR))

    print(f"[2/4] Exporting FP32 ONNX graph -> {fp32_path}")
    dummy = tokenizer(
        ["王欣瑜这个反手感觉真好！", "这打的什么玩意"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt",
    )

    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
                "logits": {0: "batch_size"},
            },
            opset_version=14,
            do_constant_folding=True,
            dynamo=False,
        )

    print(f"[3/4] Quantizing FP32 -> INT8 (Green AI CPU optimization) -> {int8_path}")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )

    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    int8_mb = int8_path.stat().st_size / (1024 * 1024)
    compression = fp32_mb / max(int8_mb, 0.01)

    print("[4/4] Verifying ONNX FP32 vs INT8 numerical consistency & CPU speed...")
    test_texts = [
        "哦王欣瑜这个反手，感觉真好",
        "这打的什么玩意",
        "表演赛还打三盘 太亏了",
        "比赛还是精彩的，看抢10才刺激",
        "郑钦文在吗？",
        "垃圾主播滚出去别播了",
    ]
    enc = tokenizer(test_texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="np")
    inputs = {
        "input_ids": enc["input_ids"].astype(np.int64),
        "attention_mask": enc["attention_mask"].astype(np.int64),
    }

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = min(4, os.cpu_count() or 2)

    sess_fp32 = ort.InferenceSession(str(fp32_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    # Warmup
    out_fp32 = sess_fp32.run(None, inputs)[0]
    out_int8 = sess_int8.run(None, inputs)[0]

    # Measure batch latency over 10 runs
    t0 = time.perf_counter()
    for _ in range(10):
        sess_fp32.run(None, inputs)
    fp32_ms = ((time.perf_counter() - t0) / 10) * 1000 / len(test_texts)

    t0 = time.perf_counter()
    for _ in range(10):
        sess_int8.run(None, inputs)
    int8_ms = ((time.perf_counter() - t0) / 10) * 1000 / len(test_texts)

    agreement = float(np.mean(np.argmax(out_fp32, axis=-1) == np.argmax(out_int8, axis=-1)))

    meta = {
        "model_id": MODEL_ID,
        "fp32_size_mb": round(fp32_mb, 2),
        "int8_size_mb": round(int8_mb, 2),
        "compression_ratio": round(compression, 2),
        "fp32_ms_per_msg_batch6": round(fp32_ms, 2),
        "int8_ms_per_msg_batch6": round(int8_ms, 2),
        "speedup_ratio": round(fp32_ms / max(int8_ms, 0.01), 2),
        "fp32_vs_int8_label_agreement": round(agreement, 4),
    }
    with open(OUTPUT_DIR / "export_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("Export complete! Summary:")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
