"""Privacy-by-Design utilities (GDPR-aligned pseudonymization & PII scrubbing).

Replaces earlier username-unmasking behavior with one-way salted HMAC-SHA256
pseudonymization so community activity metrics (e.g., top active participants,
concentration index) can be computed without collecting, persisting, or
displaying real personal usernames or raw platform UIDs.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from typing import Union

# Default salt can be overridden per deployment via environment variable
_DEFAULT_SALT = "aiss-privacy-by-design-salt-v1"

# Patterns for lightweight PII scrubbing in free-text danmaku
_PHONE_RE = re.compile(r"(?<!\d)(?:1[3-9]\d{9}|\+?\d{1,3}[-\s]?\d{3,4}[-\s]?\d{4})(?!\d)")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_QQ_WECHAT_RE = re.compile(r"(?i)(?:qq|vx|weixin|微信|加我)[:：\s]*[a-z0-9_-]{5,20}")


def get_privacy_salt() -> bytes:
    """Return deployment-scoped salt for irreversible pseudonymization."""
    return os.getenv("PRIVACY_SALT", _DEFAULT_SALT).encode("utf-8")


def pseudonymize_user(uid: Union[int, str, None], fallback_name: str = "") -> str:
    """Convert a Bilibili UID (or masked label) into a stable pseudonymous ID.

    Output format: ``anon_<8-hex-chars>`` (e.g. ``anon_4f91a2c8``).
    - Deterministic within a deployment (enables active-user frequency & spam detection).
    - Non-reversible without the secret salt (prevents re-identification).
    - Never calls external user-profile APIs to unmask identities.
    """
    uid_str = str(uid).strip() if uid is not None else ""
    if uid_str and uid_str != "0":
        raw_key = f"uid:{uid_str}"
    elif fallback_name:
        # Already masked or replay fallback: still hash so raw handle never persists
        raw_key = f"name:{fallback_name.strip()}"
    else:
        return "anon_system"

    digest = hmac.new(get_privacy_salt(), raw_key.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"anon_{digest[:8]}"


def scrub_pii(text: str) -> str:
    """Redact obvious personal identifiers (phone numbers, emails, contact IDs) in danmaku."""
    if not text:
        return ""
    cleaned = _EMAIL_RE.sub("[EMAIL_REDACTED]", text)
    cleaned = _PHONE_RE.sub("[PHONE_REDACTED]", cleaned)
    cleaned = _QQ_WECHAT_RE.sub("[CONTACT_REDACTED]", cleaned)
    return cleaned
