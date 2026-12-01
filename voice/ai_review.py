"""Review with AI: an audio-native realtime model labels wake-word training clips.

Each unlabelled clip is sent, one at a time, to the app's Azure OpenAI
resource (the realtime deployment in the "Clip review model" setting), which
answers ``{"wake", "confidence", "heard", "intelligible"}``. The verdict is
stored next to the clip, apart from its label (:func:`dataset.set_ai_verdict`),
and :func:`decide` turns it into a label only when it is sure: anything else
waits for an admin ("Needs you"). A label an admin set is never overwritten.

Only an admin starts a review (Settings → Wake-word clips); clips are
from admin stays and between stays (none are collected during guest stays by default).
"""
import asyncio
import base64
import json
import logging
import re
import threading
import time
from datetime import datetime, timezone

import numpy as np
import websockets

from . import config, dataset
from .assistant import realtime_url
from .audio import MODEL_RATE, Resampler
from .detector import SAMPLE_RATE, read_wav

log = logging.getLogger(__name__)

WAKE_PHRASE = "Hey Juniper"
CONFIDENT = 0.9  # a verdict at least this sure (and clear) labels the clip
MAX_GAIN = 20.0
TARGET_PEAK = 30000
TIMEOUT = 60.0  # seconds for one clip, connect to answer
ATTEMPTS = 2  # asks per clip when the answer has no verdict in it
PAUSE = 1.0  # seconds between clips
MAX_ERRORS_IN_A_ROW = 3  # then the run stops (a bad key, the resource is down...)
STALE = 120.0  # a run whose heartbeat is older than this died with its process

INSTRUCTIONS = f"""You label short audio clips for training a wake-word detector. Each clip is \
about 3 seconds from a microphone on a wall screen in a ski lodge. The wake phrase is \
"{WAKE_PHRASE}". Report only what is actually audible in the clip: never fill in words you can't \
clearly make out, and don't assume the wake phrase is there because you were asked about it. \
Many clips do not contain it.

- wake: true ONLY if a person clearly and intelligibly says the phrase "{WAKE_PHRASE}" (a quiet \
voice or an accent is fine if the words are clear).
- If the speech is garbled, muffled, cut off or unintelligible, sounds like TV, movie, radio or \
music audio, is a different or similar-sounding phrase, or you are unsure at all: wake false, a \
low confidence, and describe what you heard.
- If the clip is silent, or too quiet to make out any speech: wake false, and heard "no audio".
- heard: a short literal transcript of what you could make out, or a short description such as \
"TV dialogue, unintelligible", "music", "no audio".
- intelligible: true only if the speech is clear enough to transcribe with confidence.
- confidence: 0 to 1, how sure you are of the wake verdict.

Reply with one JSON object and nothing else:
{{"wake": true or false, "confidence": 0.0 to 1.0, "heard": "...", "intelligible": true or false}}"""

# "heard" descriptions of a clip with nothing to hear: never labelled without a human.
NO_AUDIO = re.compile(r"no (audio|speech|sound|voice)|nothing (audible|heard)|silen|quiet|"
                      r"inaudible|blank|empty", re.I)


class ReviewError(Exception):
    """The model couldn't be asked, or its answer couldn't be read."""


# --- the verdict ---------------------------------------------------------------------

def _bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    raise ReviewError(f"not a boolean: {value!r}")


def parse(text):
    """The verdict in the model's answer: the first JSON object in it (stray text around is ignored)."""
    text = text or ""
    decoder = json.JSONDecoder()
    obj = None
    for m in re.finditer(r"\{", text):
        try:
            found, _ = decoder.raw_decode(text, m.start())
        except ValueError:
            continue
        if isinstance(found, dict) and "wake" in found:
            obj = found
            break
    if obj is None:
        # The model sometimes drops the opening brace: '"wake": false, ...}'.
        m = re.search(r'"wake"\s*:', text)
        if m:
            try:
                found, _ = decoder.raw_decode("{" + text[m.start():])
            except ValueError:
                found = None
            if isinstance(found, dict):
                obj = found
    if obj is None:
        raise ReviewError(f"no verdict in the answer: {text[:120]!r}")
    try:
        confidence = float(obj.get("confidence"))
    except (TypeError, ValueError):
        raise ReviewError(f"bad confidence: {obj.get('confidence')!r}") from None
    if confidence != confidence:  # NaN
        raise ReviewError("bad confidence: NaN")
    intelligible = obj.get("intelligible")
    return {
        "wake": _bool(obj["wake"]),
        "confidence": min(max(confidence, 0.0), 1.0),
        "heard": str(obj.get("heard") or "").strip()[:300],
        # Not said: not sure it was clear.
        "intelligible": _bool(intelligible) if intelligible is not None else False,
    }


def decide(verdict):
    """``(label, decision)``: a label only for a confident, clear, consistent verdict.

    Anything else is :data:`dataset.AI_NEEDS_REVIEW` with no label: low
    confidence, unintelligible speech, a clip described as silent or quiet,
    "not a wake" while what it heard mentions Juniper, or "a wake" while what
    it heard doesn't.
    """
    heard = verdict["heard"]
    mentions = "juniper" in heard.lower()
    sure = (verdict["confidence"] >= CONFIDENT and verdict["intelligible"]
            and heard and not NO_AUDIO.search(heard)
            and (mentions if verdict["wake"] else not mentions))
    if not sure:
        return None, dataset.AI_NEEDS_REVIEW
    return ("true" if verdict["wake"] else "false"), dataset.AI_APPLIED


# --- asking the model ------------------------------------------------------------------

def pcm24k(path):
    """A 16 kHz clip as 24 kHz mono pcm16 bytes, quiet clips boosted (up to :data:`MAX_GAIN`)."""
    samples = Resampler(SAMPLE_RATE, MODEL_RATE)(read_wav(path)).astype(np.float32)
    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    if peak > 0:
        gain = min(MAX_GAIN, TARGET_PEAK / peak)
        if gain > 1:
            samples *= gain
    return np.clip(np.rint(samples), -32768, 32767).astype("<i2").tobytes()


def _messages(pcm):
    return [
        {"type": "session.update", "session": {
            "type": "realtime", "output_modalities": ["text"], "instructions": INSTRUCTIONS,
            "audio": {"input": {"format": {"type": "audio/pcm", "rate": MODEL_RATE},
                                "turn_detection": None}}}},
        {"type": "conversation.item.create", "item": {
            "type": "message", "role": "user",
            "content": [{"type": "input_audio", "audio": base64.b64encode(pcm).decode("ascii")}]}},
        {"type": "response.create"},
    ]


def _done_text(response):
    """The text in a ``response.done`` (when no deltas came)."""
    parts = []
    for item in (response or {}).get("output") or ():
        for c in item.get("content") or ():
            parts.append(c.get("text") or c.get("transcript") or "")
    return "".join(parts)


async def ask(url, key, pcm, connect=None):
    """Send one clip to the realtime model; its answer text."""
    connect = connect or websockets.connect
    async with connect(url, additional_headers={"api-key": key}, open_timeout=20,
                       max_size=16 * 2 ** 20) as ws:
        for message in _messages(pcm):
            await ws.send(json.dumps(message))
        text = []
        while True:
            ev = json.loads(await ws.recv())
            kind = ev.get("type")
            if kind == "error":
                err = ev.get("error") or {}
                raise ReviewError(f"{err.get('code') or err.get('type') or 'error'}: "
                                  f"{err.get('message') or ''}".strip())
            if kind == "response.output_text.delta":
                text.append(ev.get("delta") or "")
            elif kind == "response.done":
                response = ev.get("response") or {}
                if response.get("status") == "failed":
                    detail = (response.get("status_details") or {}).get("error") or {}
                    raise ReviewError(f"response failed: {detail.get('message') or detail}")
                return "".join(text) or _done_text(response)


def review(path, cfg, key, connect=None):
    """The model's verdict on the clip at ``path`` (see :func:`parse`)."""
    url = realtime_url(cfg.endpoint, cfg.review_model)
    pcm = pcm24k(path)

    async def go():
        return await asyncio.wait_for(ask(url, key, pcm, connect), TIMEOUT)

    for attempt in range(ATTEMPTS):
        try:
            text = asyncio.run(go())
        except ReviewError:
            raise
        except (OSError, asyncio.TimeoutError, websockets.exceptions.WebSocketException) as exc:
            raise ReviewError(f"{type(exc).__name__}: {exc}") from exc
        try:
            return parse(text)
        except ReviewError:
            # A garbled answer is usually a one-off; ask again before giving up.
            if attempt + 1 == ATTEMPTS:
                raise


def review_clip(clip_id, cfg, key, connect=None):
    """Review one clip and store the verdict; its decision (an ``AI_*`` value)."""
    path = dataset.wav_path(clip_id)
    try:
        if path is None or not path.is_file():
            raise ReviewError("the clip's audio is missing")
        verdict = review(path, cfg, key, connect)
    except (ReviewError, ValueError) as exc:  # ValueError: not a 16 kHz mono WAV
        log.warning("AI review of clip %s failed: %s", clip_id, exc)
        dataset.set_ai_error(clip_id, exc, cfg.review_model)
        return dataset.AI_ERROR
    label, decision = decide(verdict)
    dataset.set_ai_verdict(clip_id, verdict, cfg.review_model, label, decision)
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
    (no clips to review) or ``"no_key"`` (no API key set).
    """
    cfg = cfg or config.current()
    key = key if key is not None else config.api_key()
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


def run(ids, cfg, key, connect=None, pause=PAUSE):
    """Review ``ids`` in order, recording progress; stops after repeated errors."""
    tally = {"done": 0, "applied": 0, "needs_review": 0, "errors": 0}
    in_a_row = 0
    last_error = None
    log.info("AI review of %d clip(s) with %s", len(ids), cfg.review_model)
    try:
        for i, clip_id in enumerate(ids):
            row = dataset.get(clip_id)
            if row is not None and row.get("label") is None:
                if i and pause:
                    time.sleep(pause)
                decision = review_clip(clip_id, cfg, key, connect)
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
            if in_a_row >= MAX_ERRORS_IN_A_ROW:
                log.warning("AI review stopped after %d errors in a row", in_a_row)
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
