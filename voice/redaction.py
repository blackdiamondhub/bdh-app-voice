"""Credentials out of diagnostic text (an exception's words) before it is logged or stored.

The AI review keeps a failure's detail for support, in the app log and the clip index's
``ai_error``; neither may hold an Azure Speech key, a password, a cookie or a token, however
the error worded it. A credential is found by the header, field or URL parameter that carries
it, and its whole value goes (not just the part after "Bearer" or "Basic"): this doesn't guess
at what a token looks like.
"""
import re

REDACTED = "[redacted]"
# Headers and fields that carry a credential: Authorization (any scheme), cookies, Azure's key
# header, any X-...-Key or X-...-Token, api/subscription keys, tokens, passwords, secrets.
_NAMES = (r"(?:proxy-)?authorization|(?:set-)?cookie|ocp-apim-subscription-key|"
          r"x-[a-z0-9-]*(?:key|token)|api[-_]?key|subscription[-_]?key|[a-z0-9_-]*token|"
          r"password|passwd|[a-z0-9_-]*secret")
# A quoted value, in a dict, a tuple or a JSON object: {'Cookie': 'a=1; b=2'},
# ('Authorization', 'Basic abc'), "api_key": "abc", token="abc".
_QUOTED = re.compile(rf"(?i)(\b(?:{_NAMES})['\"]?\s*[:=,]\s*)(['\"])(?:\\.|(?!\2).)*\2")
# A header line: "Authorization: Basic abc", "Cookie: a=1; b=2"; the value runs to the line's end.
# Authorization and cookies run to the line's end after "=" too: a cookie header holds many pairs.
_LINE = re.compile(rf"(?i)(\b(?:{_NAMES})[ \t]*:[ \t]*|\b(?:(?:proxy-)?authorization|(?:set-)?cookie)[ \t]*=[ \t]*)"
                   r"(?!\[redacted\])[^\r\n]+")
# name=value (a form, a log line): up to a space, a separator or a quote.
_PAIR = re.compile(rf"(?i)(\b(?:{_NAMES})[ \t]*=[ \t]*)(?!\[redacted\])[^\s&;,'\")}}\]]+")
# A credential in a URL's query: ?key=..., &Ocp-Apim-Subscription-Key=..., &token=..., &sig=...
_QUERY = re.compile(r"(?i)([?&](?:[a-z0-9_.-]*(?:key|token)|sig|signature|code|auth|password|secret)=)"
                    r"(?!\[redacted\])[^&\s'\"#]+")


def redact(text, *secrets):
    """``text`` (anything; str() of it) with the given secrets, and the value of every header,
    field or URL parameter that carries a credential, replaced by :data:`REDACTED`."""
    text = "" if text is None else str(text)
    for secret in secrets:
        if secret and len(str(secret)) >= 4:
            text = text.replace(str(secret), REDACTED)
    text = _QUERY.sub(lambda m: m.group(1) + REDACTED, text)
    text = _QUOTED.sub(lambda m: m.group(1) + m.group(2) + REDACTED + m.group(2), text)
    text = _LINE.sub(lambda m: m.group(1) + REDACTED, text)
    return _PAIR.sub(lambda m: m.group(1) + REDACTED, text)