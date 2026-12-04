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
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime

import numpy as np
import websockets
import websockets.exceptions  # submodules aren't attributes until imported

from . import config, dataset
from .detector import SAMPLE_RATE, WAKE_WORDS, read_wav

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


class ReviewError(Exception):
    """The clip couldn't be transcribed.

    ``retry_after``: seconds Azure asked us to wait (HTTP 429 ``Retry-After``), or None.
    ``defer``: stop the run here; the clip and the rest wait for the next one.
    """

    def __init__(self, message, retry_after=None, defer=False):
        super().__init__(message)
        self.retry_after = retry_after
        self.defer = defer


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
        raise ReviewError(f"Azure Speech: {status}"[:200])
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
    request_id = uuid.uuid4().hex.upper()
    url = SPEECH_URL.format(region=region)
    headers = {"Ocp-Apim-Subscription-Key": key, "X-ConnectionId": uuid.uuid4().hex.upper()}
    async with connect(url, additional_headers=headers, open_timeout=CALL_TIMEOUT,
                       close_timeout=TEARDOWN) as ws:
        if held is not None:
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
    return getattr(response, "status_code", None)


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


def _waiting(retry_after):
    wait = f" {retry_after:.0f} s" if math.isfinite(retry_after) else ""
    return ReviewError(f"Azure Speech asked to wait{wait}; stopped, press Review with AI again later",
                       defer=True)


def _run_bounded(make, timeout):
    """Run the coroutine ``make(held)`` for at most ``timeout`` s, then at most :data:`TEARDOWN`
    s more to drop its socket: :func:`asyncio.wait_for` (and ``asyncio.run``) would wait for
    the socket's close handshake however long it takes."""
    held = {}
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
    try:
        return _run_bounded(lambda held: transcribe(wav, key, region, hints, connect, held), timeout)
    except ReviewError:
        raise
    except (OSError, asyncio.TimeoutError, ValueError, websockets.exceptions.WebSocketException) as exc:
        code = _status_code(exc)
        if code == 401:
            raise ReviewError("Azure Speech turned the key away (HTTP 401): check the Azure Speech "
                              "key and region, or the free tier is busy") from exc
        if code == 429:
            raise ReviewError("Azure Speech rate limit (HTTP 429)", retry_after=_retry_after(exc)) from exc
        if isinstance(exc, asyncio.TimeoutError):
            raise ReviewError(f"Azure Speech didn't answer within {timeout:.3g} s") from exc
        raise ReviewError(f"{type(exc).__name__}: {exc}"[:300]) from exc
    except Exception as exc:  # anything else the protocol throws up is this clip's failure, not the run's
        raise ReviewError(f"Azure Speech: {type(exc).__name__}: {exc}"[:300]) from exc


def phrase_of(row, cfg=None):
    """The wake phrase a clip was collected for ("Hey Juniper")."""
    for word in ((row or {}).get("word"), getattr(cfg, "word", None)):
        if word in WAKE_WORDS:
            return WAKE_WORDS[word][1]
    return WAKE_PHRASE


def review(path, cfg, key, connect=None, *, row=None, stats=None, beat=None):
    """Transcribe the clip at ``path`` once and decide: ``(label, decision, reason, verdict)``.

    A failed call is tried again (:data:`RETRY_WAITS`); a transcript, even an
    empty one, is final. Raises :class:`ReviewError` if every try failed.
    """
    stats = stats if stats is not None else {}
    beat = beat or (lambda: None)
    row = row or {}
    try:
        samples = read_wav(path)
        wav = path.read_bytes()
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"not a WAV file: {exc}") from exc  # ValueError too: not 16 kHz mono
    except OSError as exc:  # the dataset writer pruned it meanwhile, a disk error...
        raise ReviewError(f"the clip's audio couldn't be read: {exc}"[:300]) from exc
    loud = loudness_dbfs(samples) >= LOUD_DBFS
    phrase = phrase_of(row, cfg)
    problem = None
    start = clock.now()
    for wait in (0.0,) + RETRY_WAITS:
        if problem is not None:
            wait = max(wait, problem.retry_after or 0.0)
            left = CLIP_BUDGET - (clock.now() - start) - wait - TEARDOWN
            if problem.retry_after is not None and left < CALL_TIMEOUT:
                raise _waiting(problem.retry_after)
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
        raise _waiting(problem.retry_after)
    raise problem or ReviewError("no time left for this clip")


def review_clip(clip_id, cfg, key, connect=None, beat=None, stats=None):
    """Review one clip and store the outcome; its decision (an ``AI_*`` value)."""
    path = dataset.wav_path(clip_id)
    stats = stats if stats is not None else {}
    try:
        if path is None or not path.is_file():
            raise ReviewError("the clip's audio is missing")
        label, decision, reason, verdict = review(path, cfg, key, connect, row=dataset.get(clip_id),
                                                  stats=stats, beat=beat)
    except (ReviewError, ValueError, OSError) as exc:  # ValueError: not a 16 kHz mono WAV
        log.warning("AI review of clip %s failed: %s", clip_id, exc)
        if getattr(exc, "defer", False):
            stats["defer"] = True
        dataset.set_ai_error(clip_id, exc, MODEL)
        return dataset.AI_ERROR
    dataset.set_ai_verdict(clip_id, verdict, MODEL, label, decision, reason)
    return (dataset.get(clip_id) or {}).get("ai_decision") or decision


# --- runs (one at a time, in the background) ------------------------------------------

_RUN_FIELDS = ("running", "heartbeat", "started_at", "finished_at", "total", "done", "applied",
               "needs_review", "errors", "last_error")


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
    """The latest run and how many clips are waiting for one (for the page and its poll)."""
    with dataset._db_lock:
        db = dataset._connect()
        try:
            row = _run_row(db) or {}
        finally:
            db.close()
    out = {k: row.get(k) for k in _RUN_FIELDS}
    out["running"] = bool(row.get("running")) and time.time() - (row.get("heartbeat") or 0) < STALE
    out.pop("heartbeat")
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
    reached stay waiting for the next run.
    """
    tally = {"done": 0, "applied": 0, "needs_review": 0, "errors": 0}
    stats = stats if stats is not None else {}
    in_a_row = 0
    last_error = None
    log.info("AI review of %d clip(s) with %s (%s)", len(ids), MODEL, cfg.speech_region)
    try:
        for i, clip_id in enumerate(ids):
            row = dataset.get(clip_id)
            if row is not None and row.get("label") is None:
                if i and pause:
                    clock.sleep(pause)
                decision = review_clip(clip_id, cfg, key, connect, beat=_update, stats=stats)
                if decision == dataset.AI_ERROR:
                    tally["errors"] += 1
                    in_a_row += 1
                    last_error = (dataset.get(clip_id) or {}).get("ai_error")
                else:
                    in_a_row = 0
                    if decision == dataset.AI_APPLIED:
                        tally["applied"] += 1
                    elif decision == dataset.AI_NEEDS_REVIEW:
                        tally["needs_review"] += 1
            tally["done"] += 1
            _update(last_error=last_error, **tally)
            if stats.pop("defer", False):
                log.warning("AI review stopped: Azure Speech asked to wait longer than a clip may take")
                break
            if in_a_row >= MAX_ERRORS_IN_A_ROW:
                log.warning("AI review stopped after %d errors in a row", in_a_row)
                last_error = f"{last_error}; stopped, press Review with AI again later"
                break
    except Exception as exc:
        log.exception("AI review crashed")
        last_error = f"{type(exc).__name__}: {exc}"
    finally:
        _update(running=0, finished_at=datetime.now(timezone.utc).isoformat(),
                last_error=last_error, **tally)
    log.info("AI review done: %(done)d reviewed, %(applied)d labelled, "
             "%(needs_review)d need a human, %(errors)d errors", tally)
    return tally
