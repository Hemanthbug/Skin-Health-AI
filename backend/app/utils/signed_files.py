"""Short-lived signed links for photos and heatmaps.

Browsers load images with plain <img> tags, which can't send the login token.
So instead of serving files publicly, the API returns links like

    /api/files/gradcam/abc_overlay.jpg?exp=1765900000&sig=…

The signature is only added after the endpoint has checked that the caller may
see that analysis (its owner, or a clinician it was shared with). A link stops
working when it expires, and changing any part of it breaks the signature.

Stored records keep the old unsigned form ("/outputs/gradcam/x.jpg"); links are
signed fresh each time a result is returned.
"""
from __future__ import annotations

import hashlib
import hmac
import time
from pathlib import Path
from typing import Any

from app.config import get_settings

LINK_LIFETIME_SECONDS = 60 * 60  # long enough to read a result page

# Stored URL prefix → (kind used in /api/files/<kind>/, folder on disk)
_PREFIXES = {
    "/outputs/gradcam/": "gradcam",
    "/outputs/frames/":  "frames",
    "/outputs/shap/":    "shap",
    "/uploads/images/":  "uploads",
}


def _key() -> bytes:
    # Separate key from the JWT signing key, derived from the same secret.
    return hashlib.sha256(b"skin-health-file-links:" + get_settings().jwt_secret_key.encode()).digest()


def _signature(kind: str, filename: str, exp: int) -> str:
    message = f"{kind}/{filename}:{exp}".encode()
    return hmac.new(_key(), message, hashlib.sha256).hexdigest()


def safe_filename(filename: str) -> bool:
    return bool(filename) and Path(filename).name == filename and filename not in {".", ".."}


def sign(kind: str, filename: str, lifetime: int = LINK_LIFETIME_SECONDS, now: float | None = None) -> str:
    exp = int((now if now is not None else time.time()) + lifetime)
    return f"/api/files/{kind}/{filename}?exp={exp}&sig={_signature(kind, filename, exp)}"


def verify(kind: str, filename: str, exp: int, sig: str, now: float | None = None) -> bool:
    if not safe_filename(filename) or exp < (now if now is not None else time.time()):
        return False
    return hmac.compare_digest(_signature(kind, filename, exp), sig)


def sign_url(url: str) -> str:
    """Turn a stored "/outputs/…" or "/uploads/…" link into a signed one.

    Anything else (external links, already-signed links) is returned unchanged.
    """
    for prefix, kind in _PREFIXES.items():
        if url.startswith(prefix):
            name = url[len(prefix):].split("?", 1)[0]
            return sign(kind, name) if safe_filename(name) else url
    return url


def sign_urls(value: Any) -> Any:
    """Sign stored file links inside a response.

    Only values under keys ending in "_url" are signed. Those are filled in by
    the server; user text (journal notes, labels) is never turned into a link.
    """
    if isinstance(value, dict):
        return {
            k: sign_url(v) if isinstance(v, str) and k.endswith("_url") else sign_urls(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [sign_urls(v) for v in value]
    return value


def sign_response(model) -> dict:
    """Pydantic response → plain dict with signed file links."""
    return sign_urls(model.model_dump(mode="json"))
