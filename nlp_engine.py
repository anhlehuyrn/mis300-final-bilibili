"""Real-time Danmaku NLP, Toxicity, and Community Health Engine.

Architecture highlights (aligned with Green AI & Responsible AI):
  1. DanmakuPreprocessor: separates Bilibili bracket emojis (e.g. ``[dog]``) from
     word-cloud tokens, strips noise, and applies an extended Chinese stopword list.
  2. Quantized ONNX INT8 Transformer (IDEA-CCNL/Erlangshen-RoBERTa-110M-Sentiment)
     with micro-batching for low-latency CPU inference (~4x smaller than FP32,
     zero GPU dependency). Automatically falls back to PyTorch Transformer or a
     lightweight domain lexicon if ONNX weights have not yet been exported.
  3. Danmaku-Aware Calibration: fuses Transformer probabilities with Chinese
     livestream slang, question-neutrality priors, and sarcasm emoji cues.
  4. Community Safety & Anomaly Detection: tracks sliding-window toxicity rate,
     spam dominance, and EWMA/Z-score traffic & negativity bursts to surface
     Human-in-the-Loop moderator alerts.
"""

from __future__ import annotations

import math
import os
import re
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import jieba
import numpy as np

# Silence verbose jieba initialization banner
jieba.setLogLevel(20)

BASE_DIR = Path(__file__).resolve().parent
STOPWORDS_PATH = BASE_DIR / "data" / "stopwords_zh.txt"
DEFAULT_ONNX_DIR = BASE_DIR / "models" / "sentiment_onnx_int8"
DEFAULT_HF_MODEL = os.getenv(
    "SENTIMENT_MODEL_ID", "IDEA-CCNL/Erlangshen-RoBERTa-110M-Sentiment"
)

# Regex patterns for Bilibili bracket emojis, repeated characters, URLs
EMOJI_TAG_RE = re.compile(r"\[([^\[\]]{1,16})\]")
PUNCT_ONLY_RE = re.compile(r"^[\W_0-9]+$", re.UNICODE)
REPEAT_CHAR_RE = re.compile(r"(.)\1{4,}")

# Domain-specific Bilibili emoji cues
POSITIVE_EMOJIS = {
    "点赞", "打call", "星星眼", "花", "妙啊", "支持", "鼓掌", "大笑",
    "喜欢", "爱心", "比心", "笑哭", "热词系列_妙啊", "热词系列_YYDS", "干杯",
}
NEGATIVE_EMOJIS = {
    "生气", "无语", "翻白眼", "流泪", "大哭", "撇嘴", "捂脸", "委屈",
    "吐", "嫌弃", "裂开", "微笑", "难过", "热词系列_裂开",
}
SARCASM_EMOJIS = {"dog", "doge", "吃瓜", "滑稽", "妙啊", "手动狗头"}

# Chinese livestream slang priors (high precision)
POSITIVE_SLANG = {
    "666", "yyds", "牛逼", "牛啊", "太强了", "漂亮", "精彩", "绝了", "好球",
    "刺激", "开心", "给力", "厉害", "真好", "喜欢", "支持", "加油", "爱了",
    "太棒了", "佩服", "舒服", "顶", "帅", "神了", "稳", "感谢", "谢谢",
    "学到了", "干货", "清晰", "靠谱", "tql", "nice", "good", "ggwp",
}
NEGATIVE_SLANG = {
    "太亏了", "打不了一点", "什么玩意", "磕磕绊绊", "可惜", "拉胯", "下头",
    "离谱", "无语", "失望", "不行", "太差", "演小品", "人情赛", "难看",
    "看不下去", "翻车", "崩了", "寄了", "血亏", "太烂", "烦死了", "卡死了",
    "掉线", "退票", "尴尬", "逆天", "烂透了", "浪费时间", "不认真",
}

# Community safety / hostility lexicon (for Human-in-the-Loop toxicity flagging)
TOXIC_TERMS = {
    "傻逼", "sb", "智障", "废物", "垃圾主播", "滚出去", "滚吧", "去死",
    "脑残", "弱智", "菜逼", "恶心", "闭嘴", "别播了", "退网", "畜生",
    "狗东西", "操你", "妈的", "cnm", "nmsl", "蠢货", "白痴", "有病吧",
    "死全家", "水军", "骗子", "黑哨", "滚蛋", "丢人现眼", "真下贱",
}

# Neutral question markers
QUESTION_MARKERS = ("吗", "吗？", "吗?", "呢？", "呢?", "啥", "什么", "几个", "多少", "有没有", "在吗", "几点", "哪")


def load_stopwords(path: Path = STOPWORDS_PATH) -> set:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return {line.strip().lower() for line in f if line.strip()}
    return {"的", "了", "是", "我", "你", "他", "啊", "吧", "吗", "呢", "这个", "那个"}


@dataclass
class DanmakuAnalysis:
    sentiment: str          # "Positive" | "Neutral" | "Negative"
    confidence: float       # 0.0 - 1.0
    pos_prob: float         # 0.0 - 1.0
    is_sarcastic_cue: bool
    toxicity_score: float   # 0.0 - 1.0
    is_toxic: bool
    emojis: List[str]
    keywords: List[str]


class DanmakuPreprocessor:
    """Cleans Bilibili danmaku, extracts [emoji] metadata, and tokenizes keywords."""

    def __init__(self, stopwords_path: Path = STOPWORDS_PATH) -> None:
        self.stopwords = load_stopwords(stopwords_path)

    def extract_emojis(self, text: str) -> List[str]:
        return [m.strip() for m in EMOJI_TAG_RE.findall(text or "") if m.strip()]

    def clean_for_model(self, text: str) -> str:
        """Remove bracket emoji markup (handled separately) and compress char floods."""
        if not text:
            return ""
        no_emoji = EMOJI_TAG_RE.sub(" ", text)
        collapsed = REPEAT_CHAR_RE.sub(r"\1\1\1", no_emoji)
        return " ".join(collapsed.split()).strip()

    def extract_keywords(self, text: str) -> List[str]:
        """Extract clean semantic tokens for Word Cloud (no [dog] / emoji leaks)."""
        cleaned = self.clean_for_model(text)
        if not cleaned:
            return []
        tokens = []
        for w in jieba.lcut(cleaned):
            w_strip = w.strip()
            w_low = w_strip.lower()
            if len(w_strip) < 2:
                continue
            if w_low in self.stopwords:
                continue
            if PUNCT_ONLY_RE.match(w_strip):
                continue
            # Filter pure laughter floods like hhhhhh / 233333
            if re.fullmatch(r"(h+|23+|6+|a+|w+)", w_low):
                continue
            tokens.append(w_strip)
        return tokens


class SentimentToxicityEngine:
    """Multi-backend sentiment & toxicity analyzer optimized for CPU streaming.

    Backend priority (when ``backend="auto"``):
      1. ``onnx_int8``: Quantized INT8 ONNX Runtime Transformer (~4x smaller, fast CPU)
      2. ``pytorch``: HuggingFace PyTorch Transformer (if downloaded locally)
      3. ``hybrid_lexicon``: Lightweight deterministic fallback (zero download needed)
    """

    def __init__(
        self,
        backend: str = "auto",
        onnx_dir: Path = DEFAULT_ONNX_DIR,
        hf_model_id: str = DEFAULT_HF_MODEL,
        max_length: int = 64,
    ) -> None:
        self.preprocessor = DanmakuPreprocessor()
        self.onnx_dir = Path(onnx_dir)
        self.hf_model_id = hf_model_id
        self.max_length = max_length

        self.backend_name = "hybrid_lexicon"
        self.model_display_name = "Danmaku Hybrid Lexicon (Fallback)"
        self._ort_session = None
        self._tokenizer = None
        self._torch_model = None
        self._torch = None

        requested = (backend or os.getenv("NLP_BACKEND", "auto")).lower()
        self._init_backend(requested)

    def _init_backend(self, requested: str) -> None:
        onnx_int8_path = self.onnx_dir / "model_int8.onnx"
        onnx_fp32_path = self.onnx_dir / "model_fp32.onnx"

        # 1. Try Quantized ONNX INT8 (preferred Green AI production backend)
        if requested in ("auto", "onnx", "onnx_int8", "onnx_fp32"):
            target_onnx = (
                onnx_fp32_path
                if requested == "onnx_fp32" and onnx_fp32_path.exists()
                else (onnx_int8_path if onnx_int8_path.exists() else onnx_fp32_path)
            )
            if target_onnx.exists():
                try:
                    import onnxruntime as ort
                    from tokenizers import Tokenizer

                    tok_json = self.onnx_dir / "tokenizer.json"
                    if tok_json.exists():
                        self._tokenizer = Tokenizer.from_file(str(tok_json))
                        self._tokenizer.enable_truncation(max_length=self.max_length)
                        self._tokenizer.enable_padding(length=None, pad_id=0, pad_token="[PAD]")
                    else:
                        from transformers import AutoTokenizer

                        self._tokenizer = AutoTokenizer.from_pretrained(str(self.onnx_dir))

                    sess_opts = ort.SessionOptions()
                    sess_opts.intra_op_num_threads = min(4, os.cpu_count() or 2)
                    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    self._ort_session = ort.InferenceSession(
                        str(target_onnx),
                        sess_options=sess_opts,
                        providers=["CPUExecutionProvider"],
                    )
                    is_int8 = "int8" in target_onnx.name
                    self.backend_name = "onnx_int8" if is_int8 else "onnx_fp32"
                    self.model_display_name = (
                        "Erlangshen-RoBERTa (ONNX INT8)"
                        if is_int8
                        else "Erlangshen-RoBERTa (ONNX FP32)"
                    )
                    return
                except Exception as exc:
                    print(f"[NLP] ONNX init failed ({exc}); trying fallback backend.")

        # 2. Try PyTorch HuggingFace model if explicitly requested or cached
        if requested in ("pytorch", "torch"):
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                self._torch = torch
                self._tokenizer = AutoTokenizer.from_pretrained(self.hf_model_id)
                self._torch_model = AutoModelForSequenceClassification.from_pretrained(
                    self.hf_model_id
                )
                self._torch_model.eval()
                self.backend_name = "pytorch"
                self.model_display_name = f"{self.hf_model_id.split('/')[-1]} (PyTorch FP32)"
                return
            except Exception as exc:
                print(f"[NLP] PyTorch init failed ({exc}); falling back to lexicon.")

        # 3. Deterministic fallback (works offline with zero model files)
        self.backend_name = "hybrid_lexicon"
        self.model_display_name = "Danmaku Domain Lexicon (Lightweight)"

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exp_vals = np.exp(shifted)
        return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)

    def _infer_transformer_probs(self, texts: Sequence[str]) -> List[float]:
        """Return P(Positive) for a batch of cleaned texts."""
        if not texts:
            return []

        if self._ort_session is not None:
            # Support fast Rust `tokenizers.Tokenizer` OR HuggingFace AutoTokenizer
            if hasattr(self._tokenizer, "encode_batch"):
                encoded = self._tokenizer.encode_batch(list(texts))
                input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
                attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
            else:
                enc = self._tokenizer(
                    list(texts),
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="np",
                )
                input_ids = enc["input_ids"].astype(np.int64)
                attention_mask = enc["attention_mask"].astype(np.int64)

            input_names = {inp.name for inp in self._ort_session.get_inputs()}
            ort_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
            if "token_type_ids" in input_names:
                ort_inputs["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

            logits = self._ort_session.run(None, ort_inputs)[0]
            probs = self._softmax(logits)
            # Erlangshen-RoBERTa-110M-Sentiment: idx 0 = Negative, idx 1 = Positive
            return [float(p[-1]) for p in probs]

        if self._torch_model is not None and self._torch is not None:
            with self._torch.no_grad():
                enc = self._tokenizer(
                    list(texts),
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                logits = self._torch_model(**enc).logits.cpu().numpy()
                probs = self._softmax(logits)
                return [float(p[-1]) for p in probs]

        # Lightweight lexicon fallback
        return [self._lexicon_pos_prob(t) for t in texts]

    def _lexicon_pos_prob(self, text: str) -> float:
        low = text.lower()
        pos_hits = sum(1 for w in POSITIVE_SLANG if w in low)
        neg_hits = sum(1 for w in NEGATIVE_SLANG if w in low)
        tox_hits = sum(1 for w in TOXIC_TERMS if w in low)
        score = 0.5 + 0.18 * pos_hits - 0.20 * neg_hits - 0.30 * tox_hits
        return float(max(0.02, min(0.98, score)))

    def compute_toxicity(self, raw_text: str, cleaned_text: str) -> Tuple[float, bool]:
        """Score abusive/hostile/harassment signals for Human-in-the-Loop alerts."""
        low = (raw_text or "").lower()
        hits = [term for term in TOXIC_TERMS if term in low]
        score = 0.0
        if hits:
            score = min(1.0, 0.55 + 0.25 * len(hits))
        # Excessive hostile punctuation + negative slang boost
        if cleaned_text.count("!") + cleaned_text.count("！") >= 3 and any(
            w in low for w in NEGATIVE_SLANG
        ):
            score = max(score, 0.45)
        return round(score, 3), score >= 0.55

    def _is_factual_question(self, cleaned: str) -> bool:
        if not cleaned or len(cleaned) > 28:
            return False
        has_q = cleaned.endswith(("?", "？")) or any(m in cleaned for m in QUESTION_MARKERS)
        if not has_q:
            return False
        low = cleaned.lower()
        has_strong_polar = any(w in low for w in POSITIVE_SLANG) or any(
            w in low for w in NEGATIVE_SLANG
        ) or any(w in low for w in TOXIC_TERMS)
        return not has_strong_polar

    def analyze_batch(self, raw_texts: Sequence[str], use_calibration: bool = True) -> List[DanmakuAnalysis]:
        """Analyze a micro-batch of danmaku strings with emoji/sarcasm fusion & toxicity."""
        if not raw_texts:
            return []

        cleaned_list = [self.preprocessor.clean_for_model(t) for t in raw_texts]
        emoji_lists = [self.preprocessor.extract_emojis(t) for t in raw_texts]
        keyword_lists = [self.preprocessor.extract_keywords(t) for t in raw_texts]

        # Run batch Transformer inference only on non-empty texts
        non_empty_indices = [i for i, c in enumerate(cleaned_list) if c]
        non_empty_texts = [cleaned_list[i] for i in non_empty_indices]
        raw_probs = [0.5] * len(raw_texts)
        if non_empty_texts:
            inferred = self._infer_transformer_probs(non_empty_texts)
            for idx, prob in zip(non_empty_indices, inferred):
                raw_probs[idx] = prob

        results: List[DanmakuAnalysis] = []
        for raw, cleaned, emojis, keywords, base_p in zip(
            raw_texts, cleaned_list, emoji_lists, keyword_lists, raw_probs
        ):
            tox_score, is_toxic = self.compute_toxicity(raw, cleaned)
            is_sarcastic = any(e.lower() in SARCASM_EMOJIS for e in emojis)
            p_pos = base_p

            if use_calibration:
                low = cleaned.lower()
                # 1. Explicit toxicity overrides positive false-positives
                if is_toxic:
                    p_pos = min(p_pos, 0.08)

                # 2. Emoji sentiment fusion
                pos_e = sum(1 for e in emojis if e in POSITIVE_EMOJIS)
                neg_e = sum(1 for e in emojis if e in NEGATIVE_EMOJIS)
                p_pos += 0.14 * pos_e - 0.16 * neg_e

                # 3. Domain slang adjustment (handles short Chinese slang where BERT is uncertain)
                pos_s = sum(1 for w in POSITIVE_SLANG if w in low)
                neg_s = sum(1 for w in NEGATIVE_SLANG if w in low)
                if pos_s > 0 and neg_s == 0:
                    p_pos = max(p_pos, 0.93) + 0.02 * min(pos_s, 2)
                elif neg_s > 0 and pos_s == 0:
                    p_pos = min(p_pos, 0.12) - 0.03 * min(neg_s, 2)

                # 4. Sarcasm cue handling: `[dog]` with negative slang stays strongly negative;
                #    `[dog]` on borderline statements pulls toward playful/ironic negativity or neutral
                if is_sarcastic:
                    if neg_s > 0 or base_p < 0.45:
                        p_pos = min(p_pos, 0.12)
                    elif base_p < 0.94:
                        p_pos = min(p_pos, 0.65)

                # 5. Pure short factual questions -> Neutral prior
                if self._is_factual_question(cleaned) and not emojis:
                    p_pos = 0.50 + (p_pos - 0.50) * 0.25

                # 6. Emoji-only messages (no text)
                if not cleaned and emojis:
                    if pos_e > neg_e:
                        p_pos = 0.94
                    elif neg_e > pos_e:
                        p_pos = 0.10
                    else:
                        p_pos = 0.50

                # 7. Very short laughter ("hhhhh", "2333")
                if re.fullmatch(r"(h+|23+|6+)", low):
                    p_pos = 0.95

                # Boost explicit positive/negative Bilibili emojis past calibration thresholds
                if pos_e > 0 and neg_e == 0 and not is_toxic and neg_s == 0:
                    p_pos = max(p_pos, 0.93)
                elif neg_e > 0 and pos_e == 0:
                    p_pos = min(p_pos, 0.14)

                p_pos = float(max(0.01, min(0.99, p_pos)))

            # Map probability to 3-class sentiment.
            # Calibrated mode uses asymmetric confidence thresholds [0.18, 0.92] to
            # counter positive-prior overconfidence in binary-pretrained review RoBERTa.
            pos_thresh = 0.92 if use_calibration else 0.65
            neg_thresh = 0.18 if use_calibration else 0.35

            if p_pos >= pos_thresh:
                label = "Positive"
                conf = p_pos
            elif p_pos <= neg_thresh:
                label = "Negative"
                conf = 1.0 - p_pos
            else:
                label = "Neutral"
                mid = 0.5 * (pos_thresh + neg_thresh)
                half_span = max(0.5 * (pos_thresh - neg_thresh), 0.05)
                conf = max(0.5, 1.0 - abs(p_pos - mid) / half_span * 0.45)

            results.append(
                DanmakuAnalysis(
                    sentiment=label,
                    confidence=round(float(conf), 3),
                    pos_prob=round(float(p_pos), 3),
                    is_sarcastic_cue=is_sarcastic,
                    toxicity_score=tox_score,
                    is_toxic=is_toxic,
                    emojis=emojis,
                    keywords=keywords,
                )
            )

        return results


class SlidingWindowHealthMonitor:
    """Bounded sliding-window analytics & EWMA/Z-score anomaly detector.

    Prevents unbounded memory growth and detects sudden community shifts
    (traffic bursts, negativity waves, toxicity spikes, and spam dominance)
    for Human-in-the-Loop moderation support.
    """

    def __init__(self, window_seconds: int = 300, bucket_seconds: int = 10) -> None:
        self.window_seconds = window_seconds
        self.bucket_seconds = bucket_seconds

        # Sliding event buffer: (epoch_sec, user_hash, color, sentiment, is_toxic, keywords, emojis)
        self.events: Deque[Tuple[float, str, str, str, bool, List[str], List[str]]] = deque()

        # Rolling 10-second volume buckets for Z-score burst detection (last 30 buckets = 5 min)
        self.volume_buckets: Deque[int] = deque(maxlen=30)
        self._current_bucket_id: int = int(time.time() // bucket_seconds)
        self._current_bucket_count: int = 0

        # Cooldown map to prevent alert spam: alert_type -> last_emit_epoch
        self._alert_cooldowns: Dict[str, float] = {}
        self.recent_alerts: Deque[Dict[str, object]] = deque(maxlen=25)

    def _evict_expired(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self.events and self.events[0][0] < cutoff:
            self.events.popleft()

    def _roll_bucket(self, now: float) -> None:
        bucket_id = int(now // self.bucket_seconds)
        if bucket_id > self._current_bucket_id:
            self.volume_buckets.append(self._current_bucket_count)
            # Fill quiet gaps with zeros (capped to maxlen)
            gap = min(bucket_id - self._current_bucket_id - 1, self.volume_buckets.maxlen)
            for _ in range(gap):
                self.volume_buckets.append(0)
            self._current_bucket_id = bucket_id
            self._current_bucket_count = 0

    def add_event(
        self,
        *,
        user_hash: str,
        color: str,
        analysis: DanmakuAnalysis,
        now: Optional[float] = None,
    ) -> None:
        ts = now if now is not None else time.time()
        self._roll_bucket(ts)
        self._current_bucket_count += 1
        self.events.append(
            (ts, user_hash, color, analysis.sentiment, analysis.is_toxic, analysis.keywords, analysis.emojis)
        )
        self._evict_expired(ts)

    def _maybe_emit_alert(
        self, now: float, alert_type: str, severity: str, message: str, metric_value: float
    ) -> Optional[Dict[str, object]]:
        last_ts = self._alert_cooldowns.get(alert_type, 0.0)
        if now - last_ts < 25.0:  # 25s cooldown per alert type
            return None
        self._alert_cooldowns[alert_type] = now
        alert = {
            "ts_iso": time.strftime("%H:%M:%S", time.localtime(now)),
            "severity": severity,
            "alert_type": alert_type,
            "message": message,
            "metric_value": round(float(metric_value), 3),
        }
        self.recent_alerts.appendleft(alert)
        return alert

    def compute_window_metrics(self, now: Optional[float] = None) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
        ts = now if now is not None else time.time()
        self._roll_bucket(ts)
        self._evict_expired(ts)

        n = len(self.events)
        word_counts: Counter = Counter()
        user_counts: Counter = Counter()
        color_counts: Counter = Counter()
        emoji_counts: Counter = Counter()
        sent_counts: Counter = Counter()
        toxic_count = 0

        for _, user_hash, color, sentiment, is_toxic, keywords, emojis in self.events:
            user_counts[user_hash] += 1
            color_counts[color] += 1
            sent_counts[sentiment] += 1
            word_counts.update(keywords)
            emoji_counts.update(emojis)
            if is_toxic:
                toxic_count += 1

        denom = max(n, 1)
        pos_ratio = sent_counts["Positive"] / denom
        neu_ratio = sent_counts["Neutral"] / denom
        neg_ratio = sent_counts["Negative"] / denom
        tox_ratio = toxic_count / denom

        # Participation diversity & spam dominance
        unique_users = len(user_counts)
        top_user_share = (user_counts.most_common(1)[0][1] / denom) if user_counts else 0.0
        spam_penalty = max(0.0, top_user_share - 0.35) if n >= 10 else 0.0

        # Composite Community Health Score (0-100)
        raw_health = 100.0 * (
            0.60 + 0.32 * (pos_ratio - neg_ratio) - 1.30 * tox_ratio - 0.30 * spam_penalty
        )
        health_score = round(max(0.0, min(100.0, raw_health)), 1) if n > 0 else 75.0

        # Message velocity (messages / minute over active span inside window)
        if n >= 2:
            active_span = max(15.0, ts - self.events[0][0])
            msg_rate_per_min = round((n / active_span) * 60.0, 1)
        elif n == 1:
            msg_rate_per_min = 4.0
        else:
            msg_rate_per_min = 0.0

        # Anomaly Detection -> Human-in-the-Loop Moderator Alerts
        new_alerts: List[Dict[str, object]] = []

        # 1. Traffic Burst (Z-score on 10s buckets)
        if len(self.volume_buckets) >= 5 and self._current_bucket_count >= 6:
            hist = np.array(self.volume_buckets, dtype=np.float64)
            mean_v = float(np.mean(hist))
            std_v = float(np.std(hist))
            z_score = (self._current_bucket_count - mean_v) / max(std_v, 1.0)
            if z_score >= 2.2:
                a = self._maybe_emit_alert(
                    ts,
                    "TRAFFIC_BURST",
                    "warning",
                    f"Sudden traffic surge detected ({self._current_bucket_count} msgs/10s, z={z_score:.1f}).",
                    z_score,
                )
                if a:
                    new_alerts.append(a)

        # 2. Toxicity Spike
        if n >= 6 and tox_ratio >= 0.12:
            a = self._maybe_emit_alert(
                ts,
                "TOXICITY_ALERT",
                "critical",
                f"Elevated hostile/abusive language ({tox_ratio:.0%} of window). Human moderator review advised.",
                tox_ratio,
            )
            if a:
                new_alerts.append(a)

        # 3. Negativity Wave
        if n >= 8 and neg_ratio >= 0.50:
            a = self._maybe_emit_alert(
                ts,
                "NEGATIVITY_SPIKE",
                "warning",
                f"Sustained negative sentiment wave ({neg_ratio:.0%} negative in active window).",
                neg_ratio,
            )
            if a:
                new_alerts.append(a)

        # 4. Single-User Spam / Bot Flooding
        if n >= 12 and top_user_share >= 0.40:
            top_u = user_counts.most_common(1)[0][0]
            a = self._maybe_emit_alert(
                ts,
                "SPAM_DOMINANCE",
                "info",
                f"High concentration from {top_u} ({top_user_share:.0%} of recent messages).",
                top_user_share,
            )
            if a:
                new_alerts.append(a)

        metrics = {
            "window_seconds": self.window_seconds,
            "window_messages": n,
            "unique_users": unique_users,
            "msg_rate_per_min": msg_rate_per_min,
            "top_10_keywords": word_counts.most_common(15),
            "top_emojis": emoji_counts.most_common(8),
            "top_10_users": user_counts.most_common(8),
            "color_distribution": dict(color_counts.most_common(8)),
            "sentiment_counts": {
                "Positive": sent_counts["Positive"],
                "Neutral": sent_counts["Neutral"],
                "Negative": sent_counts["Negative"],
            },
            "positive_ratio": round(pos_ratio, 4),
            "neutral_ratio": round(neu_ratio, 4),
            "negative_ratio": round(neg_ratio, 4),
            "toxicity_ratio": round(tox_ratio, 4),
            "toxic_count": toxic_count,
            "health_score": health_score,
            "sentiment_index": f"{pos_ratio:.1%}",
            "alerts": list(self.recent_alerts)[:10],
        }
        return metrics, new_alerts
