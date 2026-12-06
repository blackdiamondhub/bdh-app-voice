"""Review with AI: speech to text labels wake-word training clips.

Each unlabelled clip is sent once to Azure Speech (the "Azure Speech key"
and region in the Voice settings), which transcribes it with the wake
phrase as a hint (a phrase list). Speech to text gives the same transcript
for the same clip every time, so one call settles a clip; a call is repeated
only when it failed (a rate limit, the network), never to get another
answer. :func:`decide` turns the transcript, the clip's level and the
detector's view into a label, or leaves the clip for an admin ("Needs you")
with a reason (:data:`dataset.AI_REASONS`):

- the wake phrase, word for word: a true wake (Needs you if the clip is very quiet);
- a word close to the wake word ("Hey Jennifer", "Hey Jupiter"), or a greeting and
  a word that starts like it ("Hey Junebug"): Needs you;
- no wake phrase, but the detector was sure or a conversation followed: Needs you;
- no words at all (in a loud or a very quiet clip): Needs you, unless the detector
  scored it under 50 %, it didn't wake and nobody spoke (then a false wake);
- otherwise a false wake, unless one of the recognizer's other guesses says or is
  close to the wake phrase (then Needs you).

A label an admin set is never overwritten. Only an admin starts a review
(Settings → Wake-word clips); clips are from admin stays and between stays
(none are collected during guest stays by default).
"""
import asyncio
import json
import logging
import math
import re
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime
from pathlib import PurePath
from urllib.parse import urlsplit

import numpy as np
import websockets
import websockets.exceptions  # submodules aren't attributes until imported

from . import config, dataset
from .detector import SAMPLE_RATE, WAKE_WORDS, parse_wav

log = logging.getLogger(__name__)

WAKE_PHRASE = "Hey Juniper"  # when neither the clip nor the settings name a known wake word
MODEL = "azure-speech en-US"  # stored as the verdict's ai_model
SPEECH_URL = ("wss://{region}.stt.speech.microsoft.com/speech/recognition/conversation/"
              "cognitiveservices/v1?language=en-US&format=detailed&profanity=raw")
HIGH_SCORE = 0.9  # no wake phrase in a clip the detector scored this high: a human decides
LOW_SCORE = 0.5  # sound but no words is a false wake only under this score (and no wake, no conversation)
LOUD_DBFS = -40.0  # a clip whose loudest 100 ms reaches this has sound in it
LOUD_WINDOW = SAMPLE_RATE // 10  # 100 ms
CLOSE_RATIO = 0.6  # a word this similar to the wake word's name is a near miss
GREETINGS = frozenset({"hey", "hi", "hay", "ok", "okay", "hello"})
CALL_TIMEOUT = 20.0  # seconds for one transcription, connect to the socket closed
TEARDOWN = 1.0  # at most this long, after a call timed out, to drop its socket
RETRY_WAITS = (2.0, 5.0)  # after a failed call (Speech's free tier turns calls away now and then)
# Seconds for a clip: its calls (each with its teardown) and the waits between.
CLIP_BUDGET = 3 * (CALL_TIMEOUT + TEARDOWN) + sum(RETRY_WAITS)
CHUNK = 3200  # bytes of WAV per audio message (100 ms)
PAUSE = 0.0  # extra seconds between clips
MAX_ERRORS_IN_A_ROW = 3  # then the run stops (a bad key, the service is down...)
STALE = 120.0  # a run whose heartbeat is older than this died with its process

# ai_reason values (dataset.AI_REASONS)
CLOSE, DETECTOR, QUIET, NO_WORDS = dataset.AI_REASONS


# --- what went wrong, in plain words -------------------------------------------------------
#
# Every failure gets a kind. The page and the progress JSON are built from kinds only; the log
# and the index get a diagnostic of structured fields (see diagnostic), and an exception's own
# text goes nowhere.

KEY, REFUSED, BUSY, UNREACHABLE, TIMEOUT, SERVICE, UNEXPECTED, CRASHED, UNKNOWN = (
    "key", "refused", "busy", "unreachable", "timeout", "service", "unexpected", "crashed", "unknown")
CLIP_GONE, CLIP_DAMAGED = "clip_gone", "clip_damaged"  # the clip is skipped, not "not checked"
SKIP_KINDS = (CLIP_GONE, CLIP_DAMAGED)

# kind -> (reason, a clause; what to do)
KINDS = {
    KEY: ("Azure Speech didn't accept the key",
          "Check “Azure Speech key” and “Azure Speech region” in Settings → Voice, "
          "then press Review with AI again."),
    REFUSED: ("Azure Speech refused the request",
              "The Speech resource may have used its free allowance. Check it in the Azure portal, "
              "then press Review with AI again."),
    BUSY: ("Azure Speech was too busy", "Wait a minute, then press Review with AI again."),
    UNREACHABLE: ("couldn't reach Azure Speech",
                  "Check the hub's internet connection and “Azure Speech region” in Settings → Voice, "
                  "then press Review with AI again."),
    TIMEOUT: ("Azure Speech didn't answer in time",
              "Press Review with AI again. If it keeps happening, check the hub's internet connection."),
    SERVICE: ("Azure Speech had a problem on its side", "Press Review with AI again in a few minutes."),
    UNEXPECTED: ("Azure Speech's answer couldn't be read",
                 "Press Review with AI to try again. If it keeps happening, label these clips yourself "
                 "under “Unlabelled”."),
    CRASHED: ("something went wrong in the Voice app", "Press Review with AI to carry on."),
    UNKNOWN: ("the reason wasn't recorded", "Press Review with AI to try them again."),
    CLIP_GONE: ("its audio is no longer on the hub", ""),
    CLIP_DAMAGED: ("its audio file is damaged", "Label it yourself under “Unlabelled”."),
}
SKIPPED_MANY = {  # the skipped lines for more than one clip
    CLIP_GONE: ("their audio is no longer on the hub", ""),
    CLIP_DAMAGED: ("their audio files are damaged", "Label them yourself under “Unlabelled”."),
}
NO_KEY = "Review with AI needs an Azure Speech key. Add it in “Azure Speech key” in Settings → Voice."
INTERRUPTED = ("The last review stopped part-way, probably because the Voice app restarted. "
               "Press Review with AI to carry on.")

# speech.phrase RecognitionStatus values that are a failure with a known meaning (the Speech SDK's
# CancellationErrorCode: Forbidden is a free (F0) resource out of quota, TooManyRequests its limit
# on requests at once, BadRequest a request the service didn't understand).
STATUS_KINDS = {"Forbidden": REFUSED, "TooManyRequests": BUSY, "BadRequest": UNEXPECTED}
# The only codes a diagnostic keeps: speech.phrase RecognitionStatus values and the Speech SDK's
# CancellationErrorCode / CancellationReason names. Anything else the service sends in that field
# is kept as ``unknown``: a field the hub doesn't control could carry anything, even a key.
UNKNOWN_CODE = "unknown"
KNOWN_CODES = frozenset({
    # RecognitionStatus
    "Success", "NoMatch", "InitialSilenceTimeout", "BabbleTimeout", "Error", "EndOfDictation",
    "TooManyRequests", "BadRequest", "Forbidden", "ServiceUnavailable", "Canceled",
    # CancellationErrorCode / CancellationReason
    "NoError", "AuthenticationFailure", "ConnectionFailure", "ServiceTimeout", "ServiceError",
    "RuntimeError", "ServiceRedirectTemporary", "ServiceRedirectPermanent",
    "EmbeddedModelError", "EndOfStream", "CancelledByUser",
})


def known_code(code):
    """``code`` if it is a recognised Speech status or cancellation code, or an HTTP status
    (an int, 100-599); else :data:`UNKNOWN_CODE`. None stays None."""
    if code is None:
        return None
    if isinstance(code, int) and not isinstance(code, bool):
        return code if 100 <= code <= 599 else UNKNOWN_CODE
    return code if isinstance(code, str) and code in KNOWN_CODES else UNKNOWN_CODE


class ReviewError(Exception):
    """The clip couldn't be transcribed.

    ``kind``: what went wrong (a :data:`KINDS` key). The message is never logged or stored;
    :func:`diagnostic` is, built from the structured fields only:
    ``status`` (an HTTP status, or the service's cancellation code), ``cls`` (the class of the
    exception behind it), ``connection_id`` (the X-ConnectionId the hub sent) and ``url``
    (:func:`safe_url` of the request).
    ``retry_after``: seconds Azure asked us to wait (HTTP 429 ``Retry-After``), or None.
    ``defer``: stop the run here; the clip and the rest wait for the next one.
    ``audio``: for a skip, the audio that failed as ``(fingerprint, stat)`` (see
    :func:`dataset.audio_sig` and :func:`dataset.stat_key`).
    """

    def __init__(self, message, retry_after=None, defer=False, kind=UNEXPECTED, audio=None,
                 status=None, cls=None):
        super().__init__(message)
        self.retry_after = retry_after
        self.defer = defer
        self.kind = kind
        self.audio = audio
        self.status = status
        self.cls = cls
        self.connection_id = None
        self.url = None

    def note_call(self, held):
        """The call it came from: its connection id and URL (scheme, host and path only)."""
        self.connection_id = self.connection_id or held.get("connection_id")
        self.url = self.url or safe_url(held.get("url"))
        return self


_CLASS = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{0,79}")
_CONNECTION_ID = re.compile(r"[0-9A-F]{32}")


def safe_url(url):
    """``scheme://host/path`` of a URL: no user, password, port, query or fragment. None if it
    isn't a URL with a host."""
    try:
        parts = urlsplit(str(url)) if url else None
        host = parts.hostname if parts else None
    except ValueError:
        return None
    if not parts or not parts.scheme or not host:
        return None
    return f"{parts.scheme}://{host}{parts.path}"


def diagnostic(kind, exc):
    """What the log and the index keep about a failure, for support: an allow-list of structured
    fields (``kind=… status=… class=… connection=… url=…``), never an exception's text, which
    can quote a request, its headers or a credential."""
    parts = [f"kind={kind}"]
    status = known_code(getattr(exc, "status", None))
    if status is not None:
        parts.append(f"status={status}")
    cls = getattr(exc, "cls", None)
    if cls is None and not isinstance(exc, ReviewError):
        cls = type(exc).__name__
    if isinstance(cls, str) and _CLASS.fullmatch(cls):
        parts.append(f"class={cls}")
    cid = getattr(exc, "connection_id", None)
    if isinstance(cid, str) and _CONNECTION_ID.fullmatch(cid):
        parts.append(f"connection={cid}")
    url = safe_url(getattr(exc, "url", None))
    if url:
        parts.append(f"url={url}")
    return " ".join(parts)


def crash_diagnostic(exc):
    """A crash, for the log: its class and where it happened (file, line and function of each
    frame), never its text."""
    frames = traceback.extract_tb(exc.__traceback__)
    where = "; ".join(f"{PurePath(f.filename).name}:{f.lineno} {f.name}" for f in frames)
    return f"kind={CRASHED} class={type(exc).__name__} at {where}"


def classify(exc):
    """The kind of a failed call to Azure Speech (any exception :func:`transcribe` can raise)."""
    if isinstance(exc, ReviewError):
        return exc.kind
    code = _status_code(exc)
    if code is not None:
        if code == 401:
            return KEY
        if code == 403:  # a free (F0) resource out of quota, or a key the region turns away
            return REFUSED
        if code == 429:
            return BUSY
        if 500 <= code <= 599:
            return SERVICE
        return UNEXPECTED
    if isinstance(exc, asyncio.TimeoutError):  # before OSError: TimeoutError is one
        return TIMEOUT
    if isinstance(exc, (OSError, websockets.exceptions.ConnectionClosed)):
        return UNREACHABLE
    return UNEXPECTED


def clip_kind(exc):
    """The kind of a clip's failed review: :func:`classify`, or a skip for its audio."""
    if isinstance(exc, ReviewError):
        return exc.kind
    if isinstance(exc, ValueError):  # not a 16 kHz mono WAV, or cut short
        return CLIP_DAMAGED
    if isinstance(exc, FileNotFoundError):
        return CLIP_GONE
    if isinstance(exc, OSError):  # there, but unreadable (permissions, a disk error)
        return CLIP_DAMAGED
    return classify(exc)


def _clips(n):
    return f"{n} clip{'' if n == 1 else 's'}"


def _cap(text):
    return text[:1].upper() + text[1:]


def wait_words(seconds):
    """"about 10 minutes" for a wait Azure asked for, or None if it isn't a usable number (none,
    infinite, or over a day: a date far off is no use as a countdown)."""
    if seconds is None or not math.isfinite(seconds) or seconds < 0 or seconds > 86400:
        return None
    minutes = max(1, math.ceil(seconds / 60))
    if minutes > 90:
        hours = math.ceil(seconds / 3600)
        return f"about {hours} hours"
    return "about 1 minute" if minutes == 1 else f"about {minutes} minutes"


def _counts(value):
    """A stored ``{kind: count}`` (JSON), unknown kinds and bad values dropped."""
    try:
        counts = json.loads(value) if value else {}
    except (TypeError, ValueError):
        return {}
    if not isinstance(counts, dict):
        return {}
    return {k: int(n) for k, n in counts.items()
            if k in KINDS and isinstance(n, (int, float)) and not isinstance(n, bool) and n > 0}


def _ranked(counts):
    order = list(KINDS)
    return sorted(counts.items(), key=lambda kv: (-kv[1], order.index(kv[0])))


def describe(run):
    """The AI card's message for a run (:func:`status`), in plain words only.

    ``{"notes": [...], "error": {"heading", "lines", "advice"} or None, "skipped": [...],
    "key": str or None}``. ``notes`` are neutral (paused, interrupted); ``error`` is the red
    block, hidden by Hide message under ``key`` (the run and the message's words).
    """
    notes, error, skipped = [], None, []
    kinds = {k: n for k, n in (run.get("kinds") or {}).items() if k not in SKIP_KINDS and k != CRASHED}
    stop = run.get("stop_kind")
    total = sum(kinds.values())
    if run.get("paused"):
        wait = wait_words(run.get("wait_seconds"))
        notes.append(f"Paused: Azure Speech asked the hub to wait {wait}. Press Review with AI again after that."
                     if wait else "Paused: Azure Speech asked the hub to wait. Press Review with AI again later.")
    if run.get("interrupted"):
        notes.append(INTERRUPTED)
    ranked = _ranked(kinds)
    lines = []
    if len(ranked) > 1:
        # Up to four lines: three reasons and "Other reasons" for the rest, or, when only one
        # reason is left over, that reason's own line. The dot never starts a line.
        shown = ranked if len(ranked) <= 4 else ranked[:3]
        lines = [f"{n}\u00a0· {_cap(KINDS[k][0])}" for k, n in shown]
        if len(ranked) > 4:
            lines.append(f"{sum(n for _, n in ranked[3:])}\u00a0· Other reasons")
    if stop == CRASHED:
        error = {"heading": f"Stopped: {KINDS[CRASHED][0]}.", "lines": lines, "advice": KINDS[CRASHED][1]}
    elif total:
        main = stop if stop in kinds else ranked[0][0]
        if stop in kinds:
            heading = f"Stopped: {KINDS[stop][0]} ({_clips(total)} not checked)."
        elif len(ranked) == 1:
            heading = f"{_clips(total)} not checked: {KINDS[main][0]}."
        else:
            heading = f"{_clips(total)} not checked:"
        error = {"heading": heading, "lines": lines, "advice": KINDS[main][1]}
    for k, n in _ranked({k: n for k, n in (run.get("skipped") or {}).items() if k in SKIP_KINDS and n}):
        reason, advice = KINDS[k] if n == 1 else SKIPPED_MANY[k]
        skipped.append(f"{_clips(n)} skipped: {reason}." + (f" {advice}" if advice else ""))
    key = None
    if error:
        key = "\n".join([str(run.get("started_at") or ""), error["heading"], *error["lines"]])
    return {"notes": notes, "error": error, "skipped": skipped, "key": key}


def summary(run):
    """"5 labelled by AI, 2 need you, 4 not checked" (the So far / Last run line)."""
    return (f"{run.get('applied') or 0} labelled by AI, {run.get('needs_review') or 0} need you, "
            f"{run.get('not_checked') or 0} not checked")


class Clock:
    """Sleep and a monotonic clock (replaced in tests)."""

    sleep = staticmethod(time.sleep)
    now = staticmethod(time.monotonic)


clock = Clock()


# --- the transcript ---------------------------------------------------------------------

def normalize(text):
    """Lower case, anything but letters and digits (any script) turned into spaces, spaces collapsed.

    A text has words exactly when it has a letter or a digit: the result check and the
    labeller agree on that."""
    text = (text or "").lower().replace("'", "")
    return " ".join(re.sub(r"[\W_]+", " ", text).split())


def words(text):
    return normalize(text).split()


def says(heard, phrase):
    """Are the wake phrase's words in ``heard``, in order and together?"""
    want, got = words(phrase), words(heard)
    return bool(want) and any(got[i:i + len(want)] == want for i in range(len(got) - len(want) + 1))


def sounds_close(heard, phrase):
    """Does ``heard`` have a word like the wake word's name ("Hey Jennifer", "hey jupiter")?

    Two checks, both on the clip's recorded wake phrase: a word spelled much like the
    name, or a greeting followed by a word that starts like the name ("Hey Junebug",
    "Hi Juno" for "Hey Juniper"). Generous on purpose: a near miss only costs an admin
    a listen, while a real wake labelled negative poisons the training data.
    """
    names = [w for w in words(phrase) if w not in GREETINGS] or words(phrase)
    got = words(heard)
    for w in got:
        if len(w) >= 3 and any(SequenceMatcher(None, w, n).ratio() >= CLOSE_RATIO for n in names):
            return True
    if any(w in GREETINGS for w in words(phrase)):
        initial = names[0][0]
        for greeting, w in zip(got, got[1:]):
            if greeting in GREETINGS and w[0] == initial:
                return True
    return False


def decide(heard, *, phrase, loud, fired=False, score=None, user_turns=None, alternates=()):
    """A clip's transcript: ``(label, None)`` to label it, or ``(None, reason)`` for an admin.

    ``loud``: the clip's loudest 100 ms reaches :data:`LOUD_DBFS`. ``fired``:
    it woke the assistant, ``user_turns``: what was said after, ``score``: the
    detector's peak score. ``alternates``: the recognizer's other guesses; one
    that says or is close to the wake phrase keeps the clip from a negative label.
    """
    if says(heard, phrase):
        return ("true", None) if loud else (None, QUIET)
    if sounds_close(heard, phrase):
        return None, CLOSE  # "Hey Jennifer" is probably a real wake misheard
    if (fired and (user_turns or 0) >= 1) or (score is not None and score >= HIGH_SCORE):
        return None, DETECTOR
    if not words(heard) and not (score is not None and score < LOW_SCORE and not fired and not user_turns):
        # No words, loud or quiet: not proof of a false wake unless all else says so.
        return None, NO_WORDS
    if any(says(a, phrase) or sounds_close(a, phrase) for a in alternates):
        return None, CLOSE  # the recognizer's second guess was the wake word
    return "false", None


def phrases(phrase):
    """The phrase list sent with the audio: the wake phrase and its name ("Hey Juniper", "Juniper")."""
    names = [w for w in phrase.split() if w.lower() not in GREETINGS]
    return [phrase] + ([" ".join(names)] if names and " ".join(names) != phrase else [])


# --- the audio --------------------------------------------------------------------------

def loudness_dbfs(samples):
    """The RMS of the loudest 100 ms of int16 ``samples`` (the whole clip when shorter), in dBFS.

    Silence (or no samples) is ``-inf``.
    """
    x = np.asarray(samples, dtype=np.float64)
    if not len(x):
        return float("-inf")
    n = min(LOUD_WINDOW, len(x))
    sums = np.concatenate(([0.0], np.cumsum(x * x)))
    mean_sq = float(np.max(sums[n:] - sums[:-n])) / n
    if mean_sq <= 0:
        return float("-inf")
    return 20 * np.log10(np.sqrt(mean_sq) / 32768)


# --- Azure Speech -----------------------------------------------------------------------
# The Speech service's websocket protocol (what its SDKs speak): text messages are headers,
# a blank line and a JSON body; audio messages are a 2-byte header length, the headers and
# the audio. The phrase list goes in speech.context; an empty audio message ends the audio.

def _stamp():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _text(path, request_id, body):
    return (f"Path: {path}\r\nX-RequestId: {request_id}\r\nX-Timestamp: {_stamp()}\r\n"
            f"Content-Type: application/json\r\n\r\n{json.dumps(body)}")


def _audio(request_id, data):
    head = (f"Path: audio\r\nX-RequestId: {request_id}\r\nX-Timestamp: {_stamp()}\r\n"
            "Content-Type: audio/x-wav").encode()
    return len(head).to_bytes(2, "big") + head + data


def _parse(message):
    """``(path, body)`` of a text message from the service."""
    head, _, body = message.partition("\r\n\r\n")
    path = ""
    for line in head.split("\r\n"):
        name, _, value = line.partition(":")
        if name.strip().lower() == "path":
            path = value.strip().lower()
    return path, body


# speech.phrase statuses that are a result: words ("Success", possibly with empty text) or an explicit
# "no words". EndOfDictation marks the end of the audio after the results and is skipped. Any other
# status, or a turn that ends without one of these, is a failed call.
RESULT_STATUSES = frozenset({"Success", "NoMatch", "InitialSilenceTimeout"})
END_MARKER = "EndOfDictation"
TRANSCRIPT_FIELDS = ("Display", "Lexical", "ITN", "MaskedITN")  # an NBest entry's forms of the transcript


def _unreadable(why):
    return ReviewError(f"Azure Speech sent an unreadable result ({why})")


class Transcript(tuple):
    """``(text, confidence)``, and ``alternates``: the recognizer's other guesses (every form
    with words: Display, Lexical, ITN, MaskedITN).

    Speech sends its best result first in NBest and lower-confidence guesses after it, also
    under ``InitialSilenceTimeout`` (where the best is empty: it decided nobody spoke). The
    guesses are never the transcript; :func:`decide` only uses them to keep a near miss
    from becoming a negative label."""

    def __new__(cls, text, confidence, alternates=()):
        self = super().__new__(cls, (text, confidence))
        self.alternates = tuple(alternates)
        return self


def _phrase(body):
    """A :class:`Transcript` of a speech.phrase body, or None for the end-of-audio marker;
    ReviewError unless it is a well-formed result.

    The rule is total, and checked against what the service really sends. The transcript
    is ``DisplayText`` and the best NBest entry (the first: ``Display``, ``Lexical``,
    ``ITN``, ``MaskedITN``); the entries after it are other guesses. A result is "no
    words" ("") only if its status is ``NoMatch`` or ``InitialSilenceTimeout``, or
    ``Success``, and no transcript field has a letter or digit. A ``Success`` with words
    needs words in all of them (``MaskedITN`` excepted: the service sends it empty).
    Anything else (words in the transcript under a no-match status, transcript fields that
    disagree, a missing or wrong-typed field anywhere) is an error: with this undocumented
    protocol, an answer the client doesn't fully understand must fail the call, not become
    a label.
    """
    try:
        result = json.loads(body)
    except ValueError as exc:
        raise _unreadable("not JSON") from exc
    if not isinstance(result, dict):
        raise _unreadable("not an object")
    status = result.get("RecognitionStatus")
    if status == END_MARKER:
        return None
    if status not in RESULT_STATUSES:
        kind = STATUS_KINDS.get(status, SERVICE) if isinstance(status, str) and status else UNEXPECTED
        code = known_code(UNKNOWN_CODE if status is None else status)
        raise ReviewError(f"Azure Speech: {code} status", kind=kind, status=code)
    nbest = result.get("NBest", [])
    if not isinstance(nbest, list) or not all(isinstance(n, dict) for n in nbest):
        raise _unreadable("NBest")
    if not isinstance(result.get("DisplayText", ""), str):
        raise _unreadable("DisplayText")
    for n in nbest:
        for k in TRANSCRIPT_FIELDS:
            if not isinstance(n.get(k, ""), str):
                raise _unreadable(k)
        c = n.get("Confidence")
        if c is not None and (isinstance(c, bool) or not isinstance(c, (int, float))):
            raise _unreadable("Confidence")
    # The transcript's fields: DisplayText and the best entry's.
    fields = [("DisplayText", result["DisplayText"])] if "DisplayText" in result else []
    if nbest:
        fields += [(k, nbest[0][k]) for k in TRANSCRIPT_FIELDS if k in nbest[0]]
    # Every form of every other guess with words (Display, Lexical, ITN, MaskedITN), once each.
    alternates = list(dict.fromkeys(n[k].strip() for n in nbest[1:] for k in TRANSCRIPT_FIELDS
                                    if words(n.get(k))))
    has_words = any(words(value) for _, value in fields)
    if status != "Success":
        if has_words:
            raise _unreadable(f"{status} with words")
        return Transcript("", None, alternates)
    if nbest:
        if "Display" not in nbest[0]:
            raise _unreadable("no Display")
        text, confidence = nbest[0]["Display"], nbest[0].get("Confidence")
    elif "DisplayText" in result:
        text, confidence = result["DisplayText"], None
    else:
        raise _unreadable("no transcript")
    if not has_words:
        return Transcript("", None, alternates)
    if not all(words(value) for name, value in fields if name != "MaskedITN"):
        raise _unreadable("its transcript fields disagree")
    return Transcript(text.strip(), float(confidence) if confidence is not None else None, alternates)


async def transcribe(wav, key, region, hints=(), connect=None, held=None):
    """One transcription of a 16 kHz mono WAV (bytes): ``(text, confidence)``.

    ``text`` is "" when no words were recognized; ``confidence`` is the
    lowest of the recognized phrases', or None. ``held["ws"]`` is the open
    socket, for :func:`_call` to drop it if the call runs out of time.
    """
    connect = connect or websockets.connect
    held = held if held is not None else {}
    request_id = uuid.uuid4().hex.upper()
    url = SPEECH_URL.format(region=region)
    connection_id = uuid.uuid4().hex.upper()
    held["url"], held["connection_id"] = url, connection_id  # for the diagnostic if it fails
    headers = {"Ocp-Apim-Subscription-Key": key, "X-ConnectionId": connection_id}
    async with connect(url, additional_headers=headers, open_timeout=CALL_TIMEOUT,
                       close_timeout=TEARDOWN) as ws:
        held["ws"] = ws
        await ws.send(_text("speech.config", request_id, {"context": {
            "system": {"name": "bdh-app-voice", "version": "1"},
            "os": {"platform": "Linux", "name": "bdh", "version": "1"},
            "audio": {"source": {"type": "File"}}}}))
        if hints:
            await ws.send(_text("speech.context", request_id, {"dgi": {"Groups": [
                {"Type": "Generic", "Items": [{"Text": h} for h in hints]}]}}))
        for i in range(0, len(wav), CHUNK):
            await ws.send(_audio(request_id, wav[i:i + CHUNK]))
        await ws.send(_audio(request_id, b""))
        texts, confidences, alternates, results = [], [], [], 0
        while True:
            message = await ws.recv()
            if isinstance(message, bytes):
                continue
            path, body = _parse(message)
            if path == "speech.phrase":
                phrase = _phrase(body)
                if phrase is None:  # the end-of-audio marker: not a result
                    continue
                text, confidence = phrase
                results += 1
                alternates += phrase.alternates
                if text:
                    texts.append(text)
                if confidence is not None:
                    confidences.append(confidence)
            elif path == "turn.end":
                if not results:  # fail closed: no result is not "no words"
                    raise ReviewError("Azure Speech ended the turn without a result")
                return Transcript(" ".join(texts)[:300], min(confidences) if confidences else None, alternates)


def _status_code(exc):
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    return code if isinstance(code, int) and not isinstance(code, bool) else None


def _retry_after(exc):
    """The seconds an HTTP error's ``Retry-After`` asks us to wait, or None without one.

    Both forms count: a number of seconds, or an HTTP date (0 once it has passed).
    A header we can't read, or more than one, is taken as "a long time" (``inf``): waiting too long
    costs a press of the button, retrying too early can get the key throttled.
    """
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is None:
        return None
    try:
        values = (headers.get_all("Retry-After") if hasattr(headers, "get_all")
                  else [v for k, v in headers.items() if k.lower() == "retry-after"])
        if not values:
            return None
        if len(values) > 1:  # two answers to "how long": neither is trusted
            return math.inf
        return _seconds(str(values[0]).strip())
    except Exception:  # whatever the header holds, it must not crash the run
        return math.inf


def _seconds(value):
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError, IndexError):
            return math.inf
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
    return seconds if math.isfinite(seconds) and seconds >= 0 else math.inf


def _waiting(problem):
    """Stop the run: Azure asked ``problem`` (a ReviewError) to wait longer than this clip may."""
    retry_after = problem.retry_after
    wait = f" {retry_after:.0f} s" if math.isfinite(retry_after) else ""
    out = ReviewError(f"Azure Speech asked to wait{wait}; stopped, press Review with AI again later",
                      retry_after=retry_after, defer=True, kind=BUSY, status=problem.status, cls=problem.cls)
    out.connection_id, out.url = problem.connection_id, problem.url
    return out


def _run_bounded(make, timeout, held=None):
    """Run the coroutine ``make(held)`` for at most ``timeout`` s, then at most :data:`TEARDOWN`
    s more to drop its socket: :func:`asyncio.wait_for` (and ``asyncio.run``) would wait for
    the socket's close handshake however long it takes."""
    held = held if held is not None else {}
    loop = asyncio.new_event_loop()
    executor = ThreadPoolExecutor(max_workers=1)  # name lookups; never waited for at the end
    loop.set_default_executor(executor)
    task = loop.create_task(make(held))
    try:
        loop.run_until_complete(asyncio.wait({task}, timeout=timeout))
        if not task.done():
            task.cancel()
            transport = getattr(held.get("ws"), "transport", None)
            if transport is not None:
                transport.abort()  # the socket goes now, without a close handshake
            loop.run_until_complete(asyncio.wait({task}, timeout=TEARDOWN))
            if not task.done():
                task._log_destroy_pending = False  # left behind on purpose, with its loop
            elif not task.cancelled():
                task.exception()  # retrieved: the timeout is the error
            raise asyncio.TimeoutError
        return task.result()
    finally:
        loop.close()
        executor.shutdown(wait=False)


def _call(wav, key, region, hints, connect, timeout=None):
    """One transcription, socket closed included, within ``timeout`` s (plus at most
    :data:`TEARDOWN` s to drop a socket that ran out of time); :class:`ReviewError` if it failed."""
    timeout = CALL_TIMEOUT if timeout is None else timeout
    held = {}
    try:
        return _run_bounded(lambda h: transcribe(wav, key, region, hints, connect, h), timeout, held)
    except ReviewError as exc:
        raise exc.note_call(held)
    except Exception as exc:  # anything the protocol throws up is this clip's failure, not the run's
        # Only structured fields go on (diagnostic): the exception's text may quote the request.
        kind = classify(exc)
        name = type(exc).__name__
        if isinstance(exc, asyncio.TimeoutError):
            raise ReviewError(f"Azure Speech didn't answer within {timeout:.3g} s", kind=kind,
                              cls=name).note_call(held) from exc
        code = _status_code(exc)
        retry_after = _retry_after(exc) if code == 429 else None
        raise ReviewError(f"Azure Speech call failed ({name})", retry_after=retry_after, kind=kind,
                          status=code, cls=name).note_call(held) from exc


def phrase_of(row, cfg=None):
    """The wake phrase a clip was collected for ("Hey Juniper")."""
    for word in ((row or {}).get("word"), getattr(cfg, "word", None)):
        if word in WAKE_WORDS:
            return WAKE_WORDS[word][1]
    return WAKE_PHRASE


def _read_clip(path):
    """The clip's bytes, read once, and its file's :func:`dataset.stat_key` from before the read.

    The stat comes first: if the file changes after it (a repair), the stored stat no longer
    matches and the next look hashes the file again.
    """
    st = path.stat()  # FileNotFoundError: gone
    with open(path, "rb") as f:
        return f.read(), dataset.stat_key(st)


def load_audio(path):
    """``(samples, wav)`` of the clip at ``path``: read once, checked, and those same bytes are
    what is sent. :class:`ReviewError` (a skip kind) if the file is gone, can't be read or isn't
    a whole 16 kHz mono WAV.

    Only damage in the content (a bad header, cut short, the wrong format) carries the
    fingerprint of the bytes that failed: the clip is skipped until they change. A file that
    couldn't be read (a disk error, permissions, a directory) carries :data:`dataset.UNREADABLE`
    and no stat: nothing is cached, and the next run tries it again.
    """
    try:
        wav, stat = _read_clip(path)
    except OSError as exc:  # the dataset writer pruned it meanwhile, a disk error, a directory...
        gone = isinstance(exc, FileNotFoundError)
        raise ReviewError("the clip's audio couldn't be read", kind=CLIP_GONE if gone else CLIP_DAMAGED,
                          cls=type(exc).__name__,
                          audio=(dataset.MISSING if gone else dataset.UNREADABLE, None)) from exc
    try:
        samples = parse_wav(wav)
    except ValueError as exc:  # not a WAV, not 16 kHz mono, cut short
        raise ReviewError("the clip's audio is damaged", kind=CLIP_DAMAGED, cls=type(exc).__name__,
                          audio=(dataset.audio_sig(wav), stat)) from exc
    return samples, wav


def review(path, cfg, key, connect=None, *, row=None, stats=None, beat=None):
    """Transcribe the clip at ``path`` once and decide: ``(label, decision, reason, verdict)``.

    A failed call is tried again (:data:`RETRY_WAITS`); a transcript, even an
    empty one, is final. Raises :class:`ReviewError` if every try failed.
    """
    stats = stats if stats is not None else {}
    beat = beat or (lambda: None)
    row = row or {}
    samples, wav = load_audio(path)
    loud = loudness_dbfs(samples) >= LOUD_DBFS
    phrase = phrase_of(row, cfg)
    problem = None
    start = clock.now()
    for wait in (0.0,) + RETRY_WAITS:
        if problem is not None:
            wait = max(wait, problem.retry_after or 0.0)
            left = CLIP_BUDGET - (clock.now() - start) - wait - TEARDOWN
            if problem.retry_after is not None and left < CALL_TIMEOUT:
                raise _waiting(problem)
            if left <= 0:
                break
            clock.sleep(wait)
            beat()
        timeout = min(CALL_TIMEOUT, CLIP_BUDGET - (clock.now() - start) - TEARDOWN)
        if timeout <= 0:
            break
        stats["calls"] = stats.get("calls", 0) + 1
        try:
            result = _call(wav, key, cfg.speech_region, phrases(phrase), connect, timeout)
        except ReviewError as exc:
            stats["failed"] = stats.get("failed", 0) + 1
            problem = exc
            continue
        heard, confidence = result
        label, reason = decide(heard, phrase=phrase, loud=loud, fired=bool(row.get("fired")),
                               score=row.get("score"), user_turns=row.get("user_turns"),
                               alternates=getattr(result, "alternates", ()))
        verdict = {"wake": says(heard, phrase), "confidence": confidence, "heard": heard,
                   "intelligible": bool(words(heard))}
        decision = dataset.AI_APPLIED if label else dataset.AI_NEEDS_REVIEW
        return label, decision, reason, verdict
    if problem is not None and problem.retry_after:
        # The last try was told to wait: the next clip must not go straight to Azure either.
        raise _waiting(problem)
    raise problem or ReviewError("no time left for this clip", kind=TIMEOUT)


def review_clip(clip_id, cfg, key, connect=None, beat=None, stats=None):
    """Review one clip and store the outcome; its decision (an ``AI_*`` value).

    A failure's kind is left in ``stats["kind"]``. A clip whose audio is missing or damaged is
    skipped (:data:`dataset.AI_NO_AUDIO`): runs leave it alone until its audio changes.
    """
    path = dataset.wav_path(clip_id)
    stats = stats if stats is not None else {}
    stats.pop("kind", None)
    # Outside the try: the index failing is the run's problem (it stops as crashed), not this
    # clip's audio.
    row = dataset.get(clip_id)
    try:
        if path is None:  # not a clip id: nothing on disk to look at
            raise ReviewError("the clip has no audio path", kind=CLIP_GONE, audio=(dataset.MISSING, None))
        label, decision, reason, verdict = review(path, cfg, key, connect, row=row, stats=stats, beat=beat)
    except ReviewError as exc:  # the audio (load_audio) or every call to Azure (_call) failed
        kind = clip_kind(exc)
        # The log and the index's ai_error keep structured fields only (diagnostic), never an
        # exception's text; the page shows the kind.
        detail = diagnostic(kind, exc)
        log.warning("AI review of clip %s failed: %s", clip_id, detail)
        stats["kind"] = kind
        if getattr(exc, "defer", False):
            stats["defer"] = True
            stats["wait"] = exc.retry_after
        if kind in SKIP_KINDS:
            sig, stat = exc.audio or (dataset.UNREADABLE, None)
            dataset.set_ai_no_audio(clip_id, detail, kind, MODEL, sig, stat)
            return dataset.AI_NO_AUDIO
        dataset.set_ai_error(clip_id, detail, MODEL, kind)
        return dataset.AI_ERROR
    dataset.set_ai_verdict(clip_id, verdict, MODEL, label, decision, reason)
    return (dataset.get(clip_id) or {}).get("ai_decision") or decision


# --- runs (one at a time, in the background) ------------------------------------------

def _run_row(db):
    row = db.execute("SELECT * FROM ai_review_run WHERE id = 1").fetchone()
    return dict(row) if row else None


def _claim(total):
    """Mark a run as started; False if one is already running (in any process)."""
    with dataset._db_lock:
        db = dataset._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            row = _run_row(db)
            if row and row["running"] and time.time() - (row["heartbeat"] or 0) < STALE:
                db.rollback()
                return False
            # REPLACE: every column not named here (the kinds, the pause...) starts as NULL.
            db.execute("INSERT OR REPLACE INTO ai_review_run (id, running, heartbeat, started_at, "
                       "finished_at, total, done, applied, needs_review, errors, last_error) "
                       "VALUES (1, 1, ?, ?, NULL, ?, 0, 0, 0, 0, NULL)",
                       (time.time(), datetime.now(timezone.utc).isoformat(), total))
            db.commit()
            return True
        finally:
            db.close()


def _update(**fields):
    fields["heartbeat"] = time.time()
    with dataset._db_lock:
        db = dataset._connect()
        try:
            with db:
                db.execute("INSERT OR IGNORE INTO ai_review_run (id, running) VALUES (1, 0)")
                db.execute("UPDATE ai_review_run SET %s WHERE id = 1"
                           % ", ".join(f"{k} = ?" for k in fields), list(fields.values()))
        finally:
            db.close()


def status():
    """The latest run and how many clips are waiting for one (for the page and its poll).

    Plain words and codes only: ``message`` (:func:`describe`) and ``summary`` are what the
    page shows; no exception text or diagnostic is in here.
    """
    with dataset._db_lock:
        db = dataset._connect()
        try:
            row = _run_row(db) or {}
        finally:
            db.close()
    fresh = time.time() - (row.get("heartbeat") or 0) < STALE
    errors = row.get("errors") or 0
    kinds = _counts(row.get("kinds"))
    if errors and not kinds and row.get("kinds") is None:
        kinds = {UNKNOWN: errors}  # a run from before kinds were recorded
    wait = row.get("wait_seconds")
    out = {
        "running": bool(row.get("running")) and fresh,
        "interrupted": bool(row.get("running")) and not fresh and not row.get("finished_at"),
        "started_at": row.get("started_at"), "finished_at": row.get("finished_at"),
        "total": row.get("total"), "done": row.get("done"),
        "applied": row.get("applied"), "needs_review": row.get("needs_review"),
        "not_checked": errors, "kinds": kinds, "skipped": _counts(row.get("skipped")),
        "stop_kind": row.get("stop_kind") if row.get("stop_kind") in KINDS else None,
        "paused": bool(row.get("paused")),
        "wait_seconds": wait if isinstance(wait, (int, float)) and math.isfinite(wait) else None,
    }
    out["message"] = describe(out)
    out["summary"] = summary(out)
    out["pending"] = len(dataset.to_review())
    return out


def start(cfg=None, key=None, connect=None, pause=PAUSE):
    """Review every unlabelled, unreviewed clip on a background thread.

    Returns ``"started"``, ``"running"`` (a run is under way), ``"nothing"``
    (no clips to review) or ``"no_key"`` (no Azure Speech key set).
    """
    cfg = cfg or config.current()
    key = key if key is not None else config.speech_key()
    if not key:
        return "no_key"
    ids = dataset.to_review()
    if not ids:
        return "nothing"
    if not _claim(len(ids)):
        return "running"
    thread = threading.Thread(target=run, args=(ids, cfg, key, connect, pause),
                              name="voice-ai-review", daemon=True)
    thread.start()
    return "started"


def run(ids, cfg, key, connect=None, pause=PAUSE, stats=None):
    """Review ``ids`` in order, recording progress.

    Stops after :data:`MAX_ERRORS_IN_A_ROW` failed clips; the clips not
    reached stay waiting for the next run. A skipped clip (its audio is
    missing or damaged) neither counts towards that nor breaks a streak.
    The run row holds counts by kind, never an exception's text.
    """
    tally = {"done": 0, "applied": 0, "needs_review": 0, "errors": 0}
    kinds, skipped = {}, {}
    stats = stats if stats is not None else {}
    in_a_row = 0
    last_kind = None
    stop = {}

    def counts():
        return {"kinds": json.dumps(kinds), "skipped": json.dumps(skipped), **tally}

    log.info("AI review of %d clip(s) with %s (%s)", len(ids), MODEL, cfg.speech_region)
    try:
        for i, clip_id in enumerate(ids):
            row = dataset.get(clip_id)
            if row is not None and row.get("label") is None:
                if i and pause:
                    clock.sleep(pause)
                decision = review_clip(clip_id, cfg, key, connect, beat=_update, stats=stats)
                kind = stats.get("kind")
                if stats.get("defer"):
                    pass  # Azure asked to wait: this clip isn't "not checked", it waits for the next run
                elif decision == dataset.AI_NO_AUDIO:
                    skipped[kind] = skipped.get(kind, 0) + 1
                elif decision == dataset.AI_ERROR:
                    tally["errors"] += 1
                    kinds[kind] = kinds.get(kind, 0) + 1
                    in_a_row += 1
                    last_kind = kind
                else:
                    in_a_row = 0
                    if decision == dataset.AI_APPLIED:
                        tally["applied"] += 1
                    elif decision == dataset.AI_NEEDS_REVIEW:
                        tally["needs_review"] += 1
            tally["done"] += 1
            _update(**counts())
            if stats.pop("defer", False):
                wait = stats.pop("wait", None)
                log.warning("AI review paused: Azure Speech asked to wait %s s", wait)
                stop = {"paused": 1, "wait_seconds": wait if wait is not None and math.isfinite(wait) else None}
                break
            if in_a_row >= MAX_ERRORS_IN_A_ROW:
                log.warning("AI review stopped after %d errors in a row (%s)", in_a_row, last_kind)
                stop = {"stop_kind": last_kind}
                break
    except Exception as exc:
        # Its class and where, never its text (an exception's text may quote a request).
        log.error("AI review crashed: %s", crash_diagnostic(exc))
        stop = {"stop_kind": CRASHED}
    finally:
        _update(running=0, finished_at=datetime.now(timezone.utc).isoformat(), last_error=None,
                **stop, **counts())
    log.info("AI review done: %(done)d reviewed, %(applied)d labelled, "
             "%(needs_review)d need a human, %(errors)d errors", tally)
    return tally
