"""Credentials out of diagnostic text (an exception's words) before it is logged or stored.

The AI review keeps a failure's detail for support, in the app log and the clip index's
``ai_error``; neither may hold an Azure Speech key or a token, however the error worded it.
"""
import re

REDACTED = "[redacted]"
# A header or field that carries a credential, and its value: "Ocp-Apim-Subscription-Key: abc",
# "Authorization: Bearer abc", "'api-key': 'abc'", "subscription_key=abc".
_FIELD = re.compile(
    r"(?i)(ocp-apim-subscription-key|authorization|x-api-key|api[-_]?key|subscription[-_]?key|"
    r"access[-_]?token|auth[-_]?token|token|password|secret)(['\"]?\s*[:=]\s*['\"]?)"
    r"(?:bearer\s+)?[^\s'\",;&)}\]]+")
# A credential in a URL's query: ?key=..., &token=..., &sig=...
_QUERY = re.compile(r"(?i)([?&](?:key|subscription-key|token|access_token|auth|sig|signature|code)=)[^&\s'\"#]+")
_BEARER = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+")
_JWT = re.compile(r"\beyJ[\w-]+\.[\w-]+\.[\w-]*")
# A long run of key-like characters (Azure's keys are 32 hex or 84 base62 characters); 40 or more
# leaves a ConnectionId (32 hex, a support detail, not a secret) alone, and "/" a URL's path.
_LONG = re.compile(r"\b[A-Za-z0-9+_-]{40,}={0,2}")


def redact(text, *secrets):
    """``text`` (anything; str() of it) with the given secrets and anything credential-like replaced."""
    text = "" if text is None else str(text)
    for secret in secrets:
        if secret and len(str(secret)) >= 4:
            text = text.replace(str(secret), REDACTED)
    text = _FIELD.sub(lambda m: m.group(1) + m.group(2) + REDACTED, text)
    text = _QUERY.sub(lambda m: m.group(1) + REDACTED, text)
    text = _BEARER.sub("Bearer " + REDACTED, text)
    text = _JWT.sub(REDACTED, text)
    return _LONG.sub(REDACTED, text)
