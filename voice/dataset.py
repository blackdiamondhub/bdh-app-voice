"""Wake-word training clips: real audio from the screens, for a custom model.

Every time a screen's wake score peaks at or above the *collect threshold*
(lower than the wake threshold, so near-misses count too) the listen session
asks for a clip of :data:`BEFORE_SECONDS` before the peak to
:data:`AFTER_SECONDS` after it: 16 kHz mono 16-bit WAV, the format
openWakeWord trains on. :class:`Events` groups a run of high scores into one
event and takes its peak.

Clips are written by one background thread (:class:`Writer`) fed through a
bounded queue, so the listen loop never waits on the disk; when the queue is
full the clip is dropped. Each clip has a row in a small SQLite index next to
the WAV files: when and where, the scores, whether it woke the assistant and,
once that conversation ends, how it went (:func:`outcome`). From that comes
an automatic label suggestion; an admin can set the real one on the review page.

Everything lives under the app's data directory (``/data/voice/dataset`` in
the container), never in ``MEDIA_ROOT``: only the admin-only review page
serves it. Clips leave the hub only when an admin runs the AI review
(:mod:`voice.ai_review`), which sends them to the app's Azure Speech resource.
"""
import hashlib
import io
import json
import logging
import queue
import re
import sqlite3
import threading
import time
import uuid
import zipfile
from datetime import datetime, timezone

from . import clips
from .config import DEFAULT_MAX_CLIPS
from .detector import SAMPLE_RATE
from .redaction import redact

log = logging.getLogger(__name__)

BEFORE_SECONDS = 2.0
AFTER_SECONDS = 1.0
QUEUE_SIZE = 32
STAY_TTL = 60.0  # seconds a stays.current answer is trusted
TRANSCRIPT_CHARS = 200

NEAR_MISS = "near_miss"
LIKELY_TRUE = "likely_true"
LIKELY_FALSE = "likely_false"
UNKNOWN = "unknown"
AUTO_LABELS = (LIKELY_TRUE, LIKELY_FALSE, NEAR_MISS, UNKNOWN)
CLIP_ID = re.compile(r"^[0-9]{8}T[0-9]{6}-[0-9a-f]{8}$")

_COLUMNS = (
    ("id", "TEXT PRIMARY KEY"), ("at", "TEXT"), ("ip", "TEXT"), ("screen", "TEXT"),
    ("word", "TEXT"), ("score", "REAL"), ("threshold", "REAL"), ("collect_threshold", "REAL"),
    ("fired", "INTEGER"), ("seconds", "REAL"), ("end_reason", "TEXT"),
    ("duration", "REAL"), ("user_turns", "INTEGER"), ("tool_calls", "INTEGER"),
    ("replies", "INTEGER"), ("silent_end", "INTEGER"), ("transcript", "TEXT"),
    ("auto_label", "TEXT"), ("label", "TEXT"), ("labelled_at", "TEXT"),
    # Who set ``label``: "human" (an admin) or "ai" (voice.ai_review); NULL when unlabelled.
    ("label_source", "TEXT"),
    # The AI review's verdict, kept apart from the label (voice.ai_review).
    ("ai_wake", "INTEGER"), ("ai_confidence", "REAL"), ("ai_heard", "TEXT"),
    ("ai_intelligible", "INTEGER"), ("ai_model", "TEXT"), ("ai_at", "TEXT"),
    ("ai_decision", "TEXT"), ("ai_error", "TEXT"),
    # Why a verdict needs a human (an AI_REASONS value), and the review logic that made it
    # (AI_VERSION; only ever set together with a final decision, never on an error).
    ("ai_reason", "TEXT"), ("ai_version", "INTEGER"),
    # 1: an older version's AI verdict was dropped (see _drop_stale_ai) and no current one
    # has replaced it yet; such a clip stays out of the export's positive/negative folders.
    ("ai_reset", "INTEGER"),
    # Goes up by one on every change to the clip's labelling state: a human label, Clear or
    # Undo (any path), an AI verdict, an AI error, an AI verdict dropped, and a status check
    # that settles a lost request. Every label is compare-and-set on it, so a request made on
    # an older state is refused, even when the fields look the same again.
    ("label_rev", "INTEGER"),
    # The request id of the write that made label_rev what it is (the page's id for a label
    # or Undo); NULL for any other write. A request whose answer was lost is the latest
    # change exactly when this is its id; the revision alone never says whose a write was.
    ("label_req", "TEXT"),
    # What went wrong when the AI review failed or skipped a clip (a voice.ai_review kind:
    # "unreachable", "clip_gone"...). ``ai_error`` keeps a diagnostic for support: structured
    # fields only (kind, status, exception class, connection id, URL without user or query;
    # see voice.ai_review.diagnostic), never an exception's text; never shown or exported.
    # NULL on an error from before kinds (shown as "unknown").
    ("ai_error_kind", "TEXT"),
    # A skipped clip's audio as it was when it failed (see audio_sig): "missing", "unreadable"
    # (a read error: not cached, the next run tries again), or the size and hash of the bytes
    # that failed to parse. The clip is reviewed again once its audio differs from this.
    ("ai_audio_sig", "TEXT"),
    # The skipped file's stat_key from before that read: while the file still matches it, the
    # audio hasn't changed and isn't hashed again (the page's progress poll looks every 3 s).
    ("ai_audio_stat", "TEXT"),
)
FIELDS = tuple(name for name, _ in _COLUMNS)
# Not in the export's metadata.jsonl: support diagnostics and bookkeeping. The verdict, and
# ai_error_kind (what went wrong, in a word), stay.
EXPORT_OMIT = ("ai_error", "ai_audio_sig", "ai_audio_stat")

# ai_decision values
AI_APPLIED = "applied"  # the verdict was confident: it set the label
AI_NEEDS_REVIEW = "needs_review"  # not sure enough: an admin should listen
AI_ERROR = "error"  # the review failed; it is retried next time
AI_SKIPPED = "skipped"  # an admin labelled the clip while it was being reviewed
# The clip's audio is missing or damaged (ai_error_kind says which): runs leave it alone, and
# it doesn't count as an error, until its audio is back (see to_review).
AI_NO_AUDIO = "no_audio"

# The review logic's version. AI labels and verdicts made by an older one are dropped when a
# process first opens the index (human labels stay), so the next Review with AI redoes them.
# 1 (0.3.0b11 and before): one realtime-model ask per clip; it trusted "no audio" on clips
# with sound and labelled near misses such as "Hey Jennifer" false wakes.
# 2 (unreleased): several realtime-model asks per clip with a vote.
# 3: one speech-to-text transcription per clip (voice.ai_review).
# 4: the recognizer's other guesses under "no speech" are read (3 failed those clips), and a
#    clip with no words that woke the assistant or scored 50 % or more is never a false wake
#    however quiet it is (3 labelled quiet ones false).
AI_VERSION = 4

# ai_reason values: why the AI left a clip for a human (voice.ai_review.decide).
AI_REASONS = ("close", "detector", "quiet", "no_words")

_db_lock = threading.RLock()
_migrated = set()  # index paths whose columns are up to date


# --- where things live ------------------------------------------------------------

def root():
    return clips.data_dir() / "dataset"


def wav_dir():
    return root() / "clips"


def wav_path(clip_id):
    """The WAV of ``clip_id`` (whether or not it exists), or None for a bad id."""
    if not isinstance(clip_id, str) or not CLIP_ID.match(clip_id):
        return None
    return wav_dir() / f"{clip_id}.wav"


def _connect():
    path = root() / "index.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path), timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("CREATE TABLE IF NOT EXISTS clips (%s)" % ", ".join(f"{n} {t}" for n, t in _COLUMNS))
    db.execute("CREATE INDEX IF NOT EXISTS clips_at ON clips (at)")
    # One row: the latest AI review run (voice.ai_review), shared by every web worker.
    db.execute(_RUN_TABLE)
    # A label's Undo (label_undoable / restore): the clip's labelling fields before and after
    # the label and its label_rev after it, so Undo can put back exactly what was there if
    # nothing happened since. The token is the page's request id, so a repeated request is
    # answered from here instead of labelling twice. ``used``: Undo has spent it.
    db.execute(_UNDO_TABLE)
    if str(path) not in _migrated:
        _migrate(db)
        _migrated.add(str(path))
    return db


_UNDO_TABLE = ("CREATE TABLE IF NOT EXISTS label_undo (token TEXT PRIMARY KEY, clip_id TEXT, "
               "before TEXT, after TEXT, created REAL, rev INTEGER, used INTEGER)")
# The run's columns after ``id``. ``last_error`` is from before kinds (raw text: never shown).
# ``kinds``/``skipped``: JSON {kind: clips}; ``stop_kind``: the kind that stopped the run;
# ``paused``: Azure asked to wait (``wait_seconds``, NULL if it didn't say a usable time).
_RUN_COLUMNS = (
    ("running", "INTEGER"), ("heartbeat", "REAL"), ("started_at", "TEXT"), ("finished_at", "TEXT"),
    ("total", "INTEGER"), ("done", "INTEGER"), ("applied", "INTEGER"), ("needs_review", "INTEGER"),
    ("errors", "INTEGER"), ("last_error", "TEXT"),
    ("kinds", "TEXT"), ("skipped", "TEXT"), ("stop_kind", "TEXT"), ("paused", "INTEGER"),
    ("wait_seconds", "REAL"),
)
_RUN_TABLE = ("CREATE TABLE IF NOT EXISTS ai_review_run (id INTEGER PRIMARY KEY CHECK (id = 1), %s)"
              % ", ".join(f"{n} {t}" for n, t in _RUN_COLUMNS))


def _migrate(db):
    """Bring the index up to date, in one transaction that holds the write lock throughout.

    Adds columns newer than the index (labels set before label_source were
    human) and drops AI verdicts older than :data:`AI_VERSION`. It runs the
    first time each process opens the index, so a verdict written by an older
    release after a rollback is dropped again on the next upgrade.
    """
    saved = db.isolation_level
    db.isolation_level = None  # explicit BEGIN/COMMIT, for this transaction only
    try:
        db.execute("BEGIN IMMEDIATE")
        try:
            have = {r[1] for r in db.execute("PRAGMA table_info(clips)")}
            for name, kind in _COLUMNS:
                if name not in have:
                    db.execute(f"ALTER TABLE clips ADD COLUMN {name} {kind}")
            if "label_source" not in have:
                db.execute("UPDATE clips SET label_source = 'human' WHERE label IS NOT NULL")
            db.execute(_UNDO_TABLE)  # another process may be opening an index from before it
            undo_cols = {r[1] for r in db.execute("PRAGMA table_info(label_undo)")}
            for name in ("rev", "used"):
                if name not in undo_cols:
                    db.execute(f"ALTER TABLE label_undo ADD COLUMN {name} INTEGER")
            db.execute(_RUN_TABLE)  # likewise
            run_cols = {r[1] for r in db.execute("PRAGMA table_info(ai_review_run)")}
            for name, kind in _RUN_COLUMNS:
                if name not in run_cols:
                    db.execute(f"ALTER TABLE ai_review_run ADD COLUMN {name} {kind}")
            _drop_stale_ai(db)
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise
    finally:
        db.isolation_level = saved


# A write by anything but a page request: the clip's labelling state changed, and no
# request may take it as its own.
_BUMP = "label_rev = COALESCE(label_rev, 0) + 1, label_req = NULL"

# Every AI verdict field: cleared together when a verdict is dropped.
_AI_CLEAR = ("ai_wake = NULL, ai_confidence = NULL, ai_heard = NULL, ai_intelligible = NULL, "
             "ai_model = NULL, ai_at = NULL, ai_decision = NULL, ai_error = NULL, ai_error_kind = NULL, "
             "ai_audio_sig = NULL, ai_audio_stat = NULL, "
             "ai_reason = NULL, ai_version = NULL, ai_reset = 1")


def _drop_stale_ai(db):
    """Forget AI labels and verdicts from before :data:`AI_VERSION`; human labels stay.

    Those clips go back to "not reviewed yet" (and out of the export's
    positive/negative folders) until a current review or an admin labels
    them. A clip an admin labelled keeps its label and its old verdict.
    Failed reviews (``error``) are retried anyway and are left as they are.
    """
    db.execute(
        "UPDATE clips SET label = NULL, labelled_at = NULL, label_source = NULL, " + _AI_CLEAR +
        ", " + _BUMP + " WHERE ai_decision IN (?, ?, ?) AND COALESCE(ai_version, 0) < ? "
        "AND COALESCE(label_source, '') <> 'human'",
        (AI_APPLIED, AI_NEEDS_REVIEW, AI_SKIPPED, AI_VERSION))


def _query(sql, args=()):
    with _db_lock:
        db = _connect()
        try:
            with db:
                return [dict(r) for r in db.execute(sql, args)]
        finally:
            db.close()


def new_id(now=None):
    now = now or datetime.now(timezone.utc)
    return f"{now:%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:8]}"


# --- labels -------------------------------------------------------------------------

def auto_label(row):
    """The suggested label of an index row (a dict with the clip's fields)."""
    if not row.get("fired"):
        return NEAR_MISS
    if not row.get("end_reason"):
        return UNKNOWN
    turns = row.get("user_turns") or 0
    if row.get("silent_end"):
        return LIKELY_FALSE  # the model judged it chatter and ended without a word
    if turns == 0 and row.get("end_reason") == "idle":
        return LIKELY_FALSE
    if turns >= 1 and ((row.get("tool_calls") or 0) or (row.get("replies") or 0)):
        return LIKELY_TRUE
    return UNKNOWN


def folder(row):
    """``positive``, ``negative`` or ``unlabelled``: the label, else the suggestion.

    Near-misses count as negatives; clips whose outcome is unknown stay
    unlabelled, and so do clips the AI left for a human ("Needs you") or
    whose old AI verdict was dropped, until they are labelled.
    """
    if row.get("label") == "true":
        return "positive"
    if row.get("label") == "false":
        return "negative"
    if row.get("ai_decision") == AI_NEEDS_REVIEW or row.get("ai_reset"):
        return "unlabelled"
    return {LIKELY_TRUE: "positive", LIKELY_FALSE: "negative",
            NEAR_MISS: "negative"}.get(row.get("auto_label"), "unlabelled")


def set_label(clip_id, label, rev=None):
    """Set the human label (``"true"``, ``"false"`` or None to clear); False if no such clip.

    ``rev``: the clip's ``label_rev`` the request was made on (compare-and-set).
    When given and the clip has changed since, nothing is written and the
    result is :data:`STALE`.

    Clearing a label the AI set sends the clip to "needs review" rather than
    back to the AI. Clearing a label over an AI verdict that can't be trusted
    (an older version's, or one made while the admin was labelling) drops
    that verdict, so the clip goes back to the AI instead of being stranded.
    """
    if label not in ("true", "false", None):
        raise ValueError(f"bad label {label!r}")
    with _db_lock:
        db = _connect()
        try:
            with db:
                # The write lock first: an AI review in another worker can't land between reading
                # the clip's decision and writing the label (_db_lock only covers this process).
                db.execute("BEGIN IMMEDIATE")
                if rev is not None and _rev(db, clip_id) not in (None, rev):
                    return STALE
                return _set_label(db, clip_id, label)
        finally:
            db.close()


def _set_label(db, clip_id, label, req=None):
    """:func:`set_label`'s write, inside the caller's write transaction; ``req`` is the
    request id it is recorded under (``label_req``)."""
    at = datetime.now(timezone.utc).isoformat() if label else None
    row = db.execute("SELECT ai_decision, ai_version FROM clips WHERE id = ?", (clip_id,)).fetchone()
    if row is None:
        return False
    extra, args = "", ()
    decision = row["ai_decision"]
    if label is None and decision in (AI_APPLIED, AI_NEEDS_REVIEW, AI_SKIPPED):
        if decision == AI_SKIPPED or (row["ai_version"] or 0) < AI_VERSION:
            extra = ", " + _AI_CLEAR
        elif decision == AI_APPLIED:
            extra, args = ", ai_decision = ?", (AI_NEEDS_REVIEW,)
    db.execute(f"UPDATE clips SET label = ?, labelled_at = ?, label_source = ?, "
               f"label_rev = COALESCE(label_rev, 0) + 1, label_req = ?{extra} "
               "WHERE id = ?", (label, at, "human" if label else None, req, *args, clip_id))
    return True


# --- undo -----------------------------------------------------------------------------

# Every field a label (or Clear) can change; Undo puts all of them back.
LABEL_FIELDS = ("label", "labelled_at", "label_source", "ai_wake", "ai_confidence", "ai_heard",
                "ai_intelligible", "ai_model", "ai_at", "ai_decision", "ai_error", "ai_reason",
                "ai_version", "ai_reset")
# (ai_error_kind isn't one: a label never changes it, and Undo records from before it stay valid.)
# How long the server honours a label's Undo. The page offers Undo for 6 s (longer while the
# bar is hovered or focused) and closes the bar before this runs out; a record older than
# this is deleted by the next label, Undo or clean-up (prune).
UNDO_SECONDS = 600
TOKEN = re.compile(r"^[0-9a-f]{32}$")

# restore() results
RESTORED = "restored"
DELETED = "deleted"  # the clip is gone (pruned to make room)
CHANGED = "changed"  # the clip changed after the label (another label, a Clear, an AI review): not undone
EXPIRED = "expired"  # no such token: already used, too old, or never issued

# set_label / label_undoable: the clip changed after the page drew it (its label_rev isn't the
# one the request carries), so nothing was written. Every label, Clear and Undo is
# compare-and-set on label_rev: a delayed request can never overwrite a newer change.
STALE = "stale"


def _label_state(db, clip_id):
    row = db.execute(f"SELECT {', '.join(LABEL_FIELDS)} FROM clips WHERE id = ?", (clip_id,)).fetchone()
    return None if row is None else {k: row[k] for k in LABEL_FIELDS}


def _owner(db, clip_id):
    row = db.execute("SELECT label_req FROM clips WHERE id = ?", (clip_id,)).fetchone()
    return None if row is None else row["label_req"]


def _rev(db, clip_id):
    row = db.execute("SELECT COALESCE(label_rev, 0) AS r FROM clips WHERE id = ?", (clip_id,)).fetchone()
    return None if row is None else row["r"]


def _prune_undo(db, now):
    db.execute("DELETE FROM label_undo WHERE created < ? OR clip_id NOT IN (SELECT id FROM clips)",
               (now - UNDO_SECONDS,))


def _write(fn):
    """Run ``fn(db)`` in one write transaction (BEGIN IMMEDIATE: no other writer in between)."""
    with _db_lock:
        db = _connect()
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                return fn(db)
        finally:
            db.close()


def _snapshot(db, clip_id, label_filter):
    """The clip's row, whether ``label_filter`` lists it, and every count, from one read
    inside the caller's transaction (so they agree with each other). ``seq`` orders
    snapshots for the page: taken under the write lock, so a later write's is larger."""
    found = db.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
    row = dict(found) if found else None
    return {"row": row, "stays": bool(row) and _matches(db, clip_id, label_filter),
            "counts": _counts(db), "seq": time.time_ns()}


def label_undoable(clip_id, label, label_filter="", req=None, now=None, rev=None):
    """:func:`set_label` for the page: a dict with ``token`` (for :func:`restore`) and a
    :func:`_snapshot` taken in the same transaction; None if there is no such clip.

    ``req`` is the page's id for this press (32 hex digits). It becomes the
    Undo token and the clip's ``label_req``. A repeat of the same request (a
    retry after a lost reply) changes nothing: if the clip's latest change
    is still this request's, it is answered as before (``replay``, with the
    token); if anything changed it since, the answer is ``stale`` with the
    clip as it is now and no token (the result was never this request's).
    ``rev`` is the clip's ``label_rev`` the page drew (compare-and-set): if
    the clip has changed since, nothing is written and the snapshot comes
    back with ``stale`` (and no token). The clip's labelling fields before
    and after, and its ``label_rev`` after, are kept for :data:`UNDO_SECONDS`.
    """
    if label not in ("true", "false", None):
        raise ValueError(f"bad label {label!r}")
    now = time.time() if now is None else now
    token = req if isinstance(req, str) and TOKEN.match(req) else uuid.uuid4().hex

    def write(db):
        _prune_undo(db, now)
        done = db.execute("SELECT clip_id, used FROM label_undo WHERE token = ?", (token,)).fetchone()
        if done is not None:
            if done["clip_id"] != clip_id:
                raise ValueError("request id reused for another clip")
            snap = _snapshot(db, clip_id, label_filter)
            if snap["row"] is None:
                return None
            if snap["row"].get("label_req") != token or done["used"]:  # changed since: not ours now
                return dict(snap, token=None, replay=True, used=False, stale=True)
            return dict(snap, token=token, replay=True, used=False)
        before = _label_state(db, clip_id)
        if before is None:
            return None
        if rev is not None and _rev(db, clip_id) != rev:
            return dict(_snapshot(db, clip_id, label_filter), token=None, replay=False, used=False, stale=True)
        _set_label(db, clip_id, label, req=token)
        db.execute("INSERT INTO label_undo (token, clip_id, before, after, created, rev, used) "
                   "VALUES (?, ?, ?, ?, ?, ?, 0)",
                   (token, clip_id, json.dumps(before), json.dumps(_label_state(db, clip_id)), now,
                    _rev(db, clip_id)))
        return dict(_snapshot(db, clip_id, label_filter), token=token, replay=False, used=False)

    return _write(write)


def set_label_undoable(clip_id, label, now=None):
    """:func:`label_undoable`'s token alone (None if there is no such clip)."""
    done = label_undoable(clip_id, label, now=now)
    return done and done["token"]


def check(clip_id, req, label_filter="", rev=None):
    """Did the page's label request ``req`` reach the clip? For a reply that never came.

    A dict: ``applied`` and a :func:`_snapshot`, plus ``token`` (its Undo)
    when applied; None if there is no such clip.

    ``applied`` means the clip's latest change is this request's (its
    ``label_req``), never inferred from the revision. Otherwise the answer
    is "not this request's result", final: if the request was applied and
    something changed the clip since, it can't apply again (its id is
    spent). If it hasn't arrived and the clip is still at ``rev`` (its
    ``label_rev`` when pressed), this moves ``label_rev`` on (and changes
    nothing else) in the same transaction, so the request fails its
    compare-and-set if it arrives later; past ``rev`` it can't land anyway.
    Without ``rev`` an unseen request may still land (``final`` False).
    ``bumped`` says this check moved the revision on: then nothing else has
    changed the clip since the press (it is as the page drew it).
    """
    ok = isinstance(req, str) and TOKEN.match(req)
    rev = rev if isinstance(rev, int) and not isinstance(rev, bool) else None

    def write(db):
        if _rev(db, clip_id) is None:
            return None
        done = ok and db.execute("SELECT clip_id, used FROM label_undo WHERE token = ?", (req,)).fetchone()
        seen = bool(done and done["clip_id"] == clip_id)
        if ok and _owner(db, clip_id) == req:
            usable = seen and not done["used"]
            return dict(_snapshot(db, clip_id, label_filter), applied=True, token=req if usable else None,
                        used=False, final=True)
        bumped = not seen and rev is not None and _rev(db, clip_id) == rev
        if bumped:
            db.execute("UPDATE clips SET " + _BUMP + " WHERE id = ?", (clip_id,))
        return dict(_snapshot(db, clip_id, label_filter), applied=False, token=None, used=False,
                    final=seen or rev is not None, bumped=bumped)

    return _write(write)


def restore(token, label_filter="", now=None, clip_id=None, req=None):
    """Undo the label behind ``token``: a dict with ``result`` (:data:`RESTORED`,
    :data:`DELETED`, :data:`CHANGED` or :data:`EXPIRED`), ``clip_id`` (None if
    the token is unknown) and, unless expired, a :func:`_snapshot`.

    Compare-and-set: the clip gets its exact earlier fields back (label, who
    set it, when, and the AI verdict) only if its ``label_rev`` is still the
    one the label left and its fields are unchanged; otherwise nothing is
    written. Undo is itself a change (``label_rev`` goes up), so an older
    token can't undo past it. A token works once. ``clip_id`` (the clip the page
    asked about) tells a clip that has since been deleted from an unknown token.
    ``req`` (the page's id for this Undo) becomes the clip's ``label_req``.
    """
    req = req if isinstance(req, str) and TOKEN.match(req) else None
    now = time.time() if now is None else now
    if not isinstance(token, str) or not TOKEN.match(token):
        return {"result": EXPIRED, "clip_id": None}

    asked = clip_id

    def write(db):
        undo = db.execute("SELECT clip_id, before, after, created, rev, used FROM label_undo WHERE token = ?",
                          (token,)).fetchone()
        _prune_undo(db, now)
        if undo is not None and asked and undo["clip_id"] != asked:
            return {"result": EXPIRED, "clip_id": undo["clip_id"]}
        # A deleted clip is "deleted" whatever became of its record (records go with their clip).
        target = undo["clip_id"] if undo is not None else asked
        if target and _label_state(db, target) is None:
            return dict(_snapshot(db, target, label_filter), result=DELETED, clip_id=target)
        if undo is None or undo["used"]:
            return {"result": EXPIRED, "clip_id": undo and undo["clip_id"]}
        clip_id = undo["clip_id"]
        if undo["created"] < now - UNDO_SECONDS:
            return {"result": EXPIRED, "clip_id": clip_id}
        db.execute("UPDATE label_undo SET used = 1 WHERE token = ?", (token,))
        current = _label_state(db, clip_id)
        if undo["rev"] is None or _rev(db, clip_id) != undo["rev"] or current != json.loads(undo["after"]):
            return dict(_snapshot(db, clip_id, label_filter), result=CHANGED, clip_id=clip_id)
        before = json.loads(undo["before"])
        db.execute(f"UPDATE clips SET {', '.join(f'{k} = ?' for k in LABEL_FIELDS)}, "
                   "label_rev = COALESCE(label_rev, 0) + 1, label_req = ? WHERE id = ?",
                   (*(before[k] for k in LABEL_FIELDS), req, clip_id))
        return dict(_snapshot(db, clip_id, label_filter), result=RESTORED, clip_id=clip_id)

    return _write(write)


def undo_records():
    """How many Undo records are kept (for tests and clean-up checks)."""
    return _query("SELECT COUNT(*) AS n FROM label_undo")[0]["n"]


def set_ai_verdict(clip_id, verdict, model, label, decision, reason=None):
    """Store an AI review of a clip; ``label`` (or None) is applied only if the clip has none.

    A label an admin set meanwhile is never overwritten (the decision becomes
    :data:`AI_SKIPPED`). ``reason`` (an :data:`AI_REASONS` value) says why a
    verdict needs a human. The verdict is stamped :data:`AI_VERSION`, and a
    current verdict on an unlabelled clip ends its ``ai_reset`` quarantine.
    Returns False if there is no such clip.
    """
    at = datetime.now(timezone.utc).isoformat()
    with _db_lock:
        db = _connect()
        try:
            with db:
                cur = db.execute(
                    "UPDATE clips SET ai_wake = ?, ai_confidence = ?, ai_heard = ?, "
                    "ai_intelligible = ?, ai_model = ?, ai_at = ?, ai_error = NULL, ai_error_kind = NULL, "
                    "ai_audio_sig = NULL, ai_audio_stat = NULL, "
                    "ai_reason = ?, ai_version = ?, "
                    "ai_reset = CASE WHEN label IS NULL THEN NULL ELSE ai_reset END, "
                    "ai_decision = CASE WHEN label IS NULL THEN ? ELSE ? END, "
                    "labelled_at = CASE WHEN label IS NULL AND ? IS NOT NULL THEN ? ELSE labelled_at END, "
                    "label_source = CASE WHEN label IS NULL AND ? IS NOT NULL THEN 'ai' ELSE label_source END, "
                    "label = CASE WHEN label IS NULL THEN ? ELSE label END, " + _BUMP +
                    " WHERE id = ?",
                    (int(bool(verdict["wake"])),
                     None if verdict.get("confidence") is None else float(verdict["confidence"]),
                     verdict["heard"],
                     int(bool(verdict["intelligible"])), model, at, reason, AI_VERSION,
                     decision, AI_SKIPPED, label, at, label, label, clip_id))
                return cur.rowcount > 0
        finally:
            db.close()


def set_ai_error(clip_id, error, model, kind=None):
    """The AI review of a clip failed: note why; the clip stays unlabelled and is retried.

    ``error`` is the diagnostic (voice.ai_review.diagnostic: structured fields only; support
    only, never shown, never exported; the redactor runs over it too, as a second line) and
    ``kind`` what went wrong (a voice.ai_review kind; the page's words come from it). It carries no
    :data:`AI_VERSION` (an older release may review the clip after a rollback, and its
    verdict must not pass for a current one) and keeps any ``ai_reset`` quarantine.
    """
    _set_ai_failure(clip_id, AI_ERROR, error, kind, model, None)


def set_ai_no_audio(clip_id, error, kind, model, sig=None, stat=None):
    """The clip's audio is missing or damaged (``kind``): skip it until the audio is back.

    ``sig`` is the audio that failed (:func:`audio_sig` of bytes that didn't parse, :data:`MISSING`,
    or :data:`UNREADABLE` for a read error, which isn't cached: the next run tries it again) and
    ``stat`` the file's :func:`stat_key` from before that read; the clip is reviewed again once
    the audio differs from ``sig``.
    """
    _set_ai_failure(clip_id, AI_NO_AUDIO, error, kind, model, sig, stat)


def _set_ai_failure(clip_id, decision, error, kind, model, sig, stat=None):
    at = datetime.now(timezone.utc).isoformat()
    with _db_lock:
        db = _connect()
        try:
            with db:
                db.execute("UPDATE clips SET ai_decision = ?, ai_error = ?, ai_error_kind = ?, ai_model = ?, "
                           "ai_at = ?, ai_audio_sig = ?, ai_audio_stat = ?, ai_reason = NULL, ai_version = NULL, "
                           + _BUMP + " WHERE id = ? AND label IS NULL",
                           (decision, redact(error)[:300], kind, model, at, sig, stat, clip_id))
        finally:
            db.close()


MISSING = "missing"
UNREADABLE = "unreadable"
# A file changed less than this long ago may change again within the same tick of the kernel's
# clock and keep its times: its stat isn't trusted, and the file is hashed instead.
STAT_SETTLE_NS = 2_000_000_000


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def audio_sig(data):
    """The fingerprint of a clip's audio (bytes): its size and sha256.

    The content decides, not the file's times: a damaged file touched later stays skipped, and
    a good copy restored with its old modification time is reviewed again.
    """
    return f"{len(data)}:{_digest(data)}"


def stat_key(st):
    """A file's stat (inode, size, modified and changed times) to tell cheaply that it hasn't
    changed since; None while it is too fresh to trust (:data:`STAT_SETTLE_NS`)."""
    if time.time_ns() - st.st_ctime_ns < STAT_SETTLE_NS:
        return None
    return f"{st.st_ino}:{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}"


def _audio_now(path):
    """:func:`audio_sig` of the file as it is now, or :data:`MISSING` / :data:`UNREADABLE`."""
    try:
        return audio_sig(path.read_bytes())
    except FileNotFoundError:
        return MISSING
    except OSError:  # there, but unreadable (or a directory)
        return UNREADABLE


def _remember_stat(clip_id, sig, key):
    """The skipped clip's file hashed the same as when it failed: note its stat, so the next look
    is a stat only. (Not a label change: no revision bump.)"""
    with _db_lock:
        db = _connect()
        try:
            with db:
                db.execute("UPDATE clips SET ai_audio_stat = ? WHERE id = ? AND ai_decision = ? "
                           "AND ai_audio_sig = ?", (key, clip_id, AI_NO_AUDIO, sig))
        finally:
            db.close()


def _audio_back(row):
    """A skipped clip (:data:`AI_NO_AUDIO`) that the next run should try again.

    - A file that couldn't be read (:data:`UNREADABLE`: a disk error, permissions...) isn't
      cached: tried again by the next run, if it is there.
    - A skip from before fingerprints: tried again once, if the file is there.
    - A missing file: once it is back.
    - Damaged content: once the file differs from the bytes that failed. Cheap while nothing
      changes: a stat, compared with the one from the failed read; the file is hashed only when
      that differs (or wasn't settled), and if the content is still the same its new stat is
      noted for next time.

    The check is a stat for all but changed damaged files: never a read of an unreadable one.
    """
    path = wav_path(row["id"])
    if path is None:
        return False
    try:
        st = path.stat()
    except FileNotFoundError:
        return False
    except OSError:
        st = None
    if row["ai_audio_sig"] in (None, UNREADABLE):
        return True
    key = stat_key(st) if st is not None else None
    if key is not None and key == row["ai_audio_stat"]:
        return False
    now = _audio_now(path)
    if now == MISSING:
        return False
    if now != row["ai_audio_sig"]:
        return True
    if key is not None:  # the stat from before the hash: a change since then won't match it
        _remember_stat(row["id"], row["ai_audio_sig"], key)
    return False


def to_review():
    """Ids of the clips the AI should review: unlabelled and not reviewed yet (or that
    failed, or were skipped for their audio and it is back)."""
    return [r["id"] for r in _query(
        "SELECT id, ai_decision, ai_audio_sig, ai_audio_stat FROM clips WHERE label IS NULL "
        "AND (ai_decision IS NULL OR ai_decision IN (?, ?)) ORDER BY at, id", (AI_ERROR, AI_NO_AUDIO))
        if r["ai_decision"] != AI_NO_AUDIO or _audio_back(r)]


# --- reading --------------------------------------------------------------------------

def _where(label_filter):
    if label_filter in ("true", "false"):
        return "WHERE label = ?", (label_filter,)
    if label_filter == "unlabelled":
        return "WHERE label IS NULL", ()
    if label_filter == AI_NEEDS_REVIEW:
        return "WHERE label IS NULL AND ai_decision = ?", (AI_NEEDS_REVIEW,)
    if label_filter == "ai":
        return "WHERE label IS NOT NULL AND label_source = 'ai'", ()
    if label_filter in AUTO_LABELS:
        return "WHERE label IS NULL AND auto_label = ?", (label_filter,)
    return "", ()


def rows(label_filter="", limit=100, offset=0):
    """Index rows, newest first."""
    where, args = _where(label_filter)
    return _query(f"SELECT * FROM clips {where} ORDER BY at DESC, id DESC LIMIT ? OFFSET ?",
                  (*args, int(limit), int(offset)))


def count(label_filter=""):
    where, args = _where(label_filter)
    return _query(f"SELECT COUNT(*) AS n FROM clips {where}", args)[0]["n"]


def get(clip_id):
    found = _query("SELECT * FROM clips WHERE id = ?", (clip_id,))
    return found[0] if found else None


def _matches(db, clip_id, label_filter):
    where, args = _where(label_filter)
    where = f"{where} AND id = ?" if where else "WHERE id = ?"
    return bool(db.execute(f"SELECT COUNT(*) AS n FROM clips {where}", (*args, clip_id)).fetchone()["n"])


def matches(clip_id, label_filter=""):
    """True if the clip is listed under ``label_filter`` (a page filter key)."""
    with _db_lock:
        db = _connect()
        try:
            return _matches(db, clip_id, label_filter)
        finally:
            db.close()


def _counts(db):
    out = {"all": 0, "true": 0, "false": 0, "unlabelled": 0}
    for r in db.execute("SELECT label, auto_label, COUNT(*) AS n FROM clips GROUP BY label, auto_label"):
        out["all"] += r["n"]
        if r["label"] in ("true", "false"):
            out[r["label"]] += r["n"]
        else:
            out["unlabelled"] += r["n"]
            out[r["auto_label"] or UNKNOWN] = out.get(r["auto_label"] or UNKNOWN, 0) + r["n"]
    for key in (AI_NEEDS_REVIEW, "ai"):
        where, args = _where(key)
        out[key] = db.execute(f"SELECT COUNT(*) AS n FROM clips {where}", args).fetchone()["n"]
    return out


def counts():
    """Clips per human label, per suggestion (for unlabelled clips) and per AI outcome."""
    with _db_lock:
        db = _connect()
        try:
            with db:
                db.execute("BEGIN")  # one read: the counts agree with each other
                return _counts(db)
        finally:
            db.close()


def cursor(row):
    """A page boundary for links: the clip's exact ``at`` and its id (``at|id``), so the
    boundary holds even after the clip is deleted, and clips recorded in the same second
    (``at`` has microseconds) are told apart."""
    return f"{row['at']}|{row['id']}"


def parse_cursor(value):
    """``(at, id)`` from :func:`cursor`'s text, ``(None, id)`` from a bare clip id (older
    links), else None."""
    if not isinstance(value, str) or len(value) > 80:
        return None
    at, _, clip_id = value.rpartition("|")
    if not CLIP_ID.match(clip_id):
        return None
    if not at:
        return None, clip_id
    try:
        datetime.fromisoformat(at)
    except ValueError:
        return None
    return at, clip_id


def _key(db, clip_id):
    """``(at, id)``, where a clip sorts in the list. ``clip_id`` is an id or a
    :func:`parse_cursor` pair; a pair with ``at`` is used as it is. For a bare id, the
    clip's ``at``, or (a clip that's gone) the second in its id."""
    if isinstance(clip_id, tuple):
        if clip_id[0]:
            return clip_id
        clip_id = clip_id[1]
    if not isinstance(clip_id, str) or not CLIP_ID.match(clip_id):
        return None
    row = db.execute("SELECT at FROM clips WHERE id = ?", (clip_id,)).fetchone()
    if row is not None and row["at"]:
        return row["at"], clip_id
    t = clip_id[:15]
    return f"{t[:4]}-{t[4:6]}-{t[6:8]}T{t[9:11]}:{t[11:13]}:{t[13:15]}+00:00", clip_id


def page(label_filter="", limit=100, before=None, after=None):
    """One page of the list, newest first, by position rather than by offset.

    ``before``: the clips after (older than) that clip; ``after``: the ones
    just before (newer than) it; neither: the newest. A clip labelled out of
    the filter, or put back by Undo, doesn't move any other clip to another
    page, so following Older or Newer never skips or repeats one. Returns
    ``(rows, newer, older)``: the rows and whether there are clips before
    the first and after the last (for an empty page, around the cursor).
    """
    where, args = _where(label_filter)
    joiner = f"{where} AND" if where else "WHERE"
    older_than = "(at < ? OR (at = ? AND id < ?))"
    newer_than = "(at > ? OR (at = ? AND id > ?))"

    def exists(db, cond, key):
        return bool(db.execute(f"SELECT 1 FROM clips {joiner} {cond} LIMIT 1",
                               (*args, key[0], key[0], key[1])).fetchone())

    with _db_lock:
        db = _connect()
        try:
            with db:
                db.execute("BEGIN")
                key = _key(db, before or after)
                if key is None:
                    found = db.execute(f"SELECT * FROM clips {where} ORDER BY at DESC, id DESC LIMIT ?",
                                       (*args, int(limit))).fetchall()
                elif before:
                    found = db.execute(f"SELECT * FROM clips {joiner} {older_than} "
                                       "ORDER BY at DESC, id DESC LIMIT ?",
                                       (*args, key[0], key[0], key[1], int(limit))).fetchall()
                else:
                    found = db.execute(f"SELECT * FROM clips {joiner} {newer_than} "
                                       "ORDER BY at, id LIMIT ?",
                                       (*args, key[0], key[0], key[1], int(limit))).fetchall()[::-1]
                rows_ = [dict(r) for r in found]
                if rows_:
                    first, last = (rows_[0]["at"], rows_[0]["id"]), (rows_[-1]["at"], rows_[-1]["id"])
                    return rows_, exists(db, newer_than, first), exists(db, older_than, last)
                if key is None:
                    return [], False, False
                if before:  # nothing older: everything left is newer than the cursor
                    return [], exists(db, newer_than, key), False
                return [], False, exists(db, older_than, key)
        finally:
            db.close()


# --- writing ----------------------------------------------------------------------------

def _insert(meta):
    row = {k: meta.get(k) for k in FIELDS}
    row["auto_label"] = auto_label(row)
    with _db_lock:
        db = _connect()
        try:
            with db:
                db.execute("INSERT OR REPLACE INTO clips (%s) VALUES (%s)"
                           % (", ".join(FIELDS), ", ".join("?" * len(FIELDS))),
                           [row[k] for k in FIELDS])
        finally:
            db.close()


def _apply_outcome(clip_id, result):
    """Join a conversation's outcome to its clip; False if the clip isn't indexed (yet)."""
    with _db_lock:
        row = get(clip_id)
        if row is None:
            return False
        row.update(result)
        row["auto_label"] = auto_label(row)
        db = _connect()
        try:
            with db:
                db.execute("UPDATE clips SET end_reason = ?, duration = ?, user_turns = ?, "
                           "tool_calls = ?, replies = ?, silent_end = ?, transcript = ?, "
                           "auto_label = ? WHERE id = ?",
                           (row["end_reason"], row["duration"], row["user_turns"],
                            row["tool_calls"], row["replies"], row["silent_end"],
                            row["transcript"], row["auto_label"], clip_id))
        finally:
            db.close()
    return True


def prune(max_clips=DEFAULT_MAX_CLIPS):
    """Delete the oldest clips until ``max_clips`` remain; returns the number deleted.

    Unlabelled clips go first; labelled ones only when they alone are over the cap.
    Also deletes Undo records that have run out, and those of the deleted clips.
    """
    def write(db):
        _prune_undo(db, time.time())
        extra = db.execute("SELECT COUNT(*) AS n FROM clips").fetchone()["n"] - max_clips
        if extra <= 0:
            return []
        ids = [r["id"] for r in db.execute(
            "SELECT id FROM clips ORDER BY (label IS NOT NULL), at, id LIMIT ?", (extra,))]
        db.executemany("DELETE FROM clips WHERE id = ?", [(i,) for i in ids])
        db.executemany("DELETE FROM label_undo WHERE clip_id = ?", [(i,) for i in ids])
        return ids

    doomed = _write(write)
    for clip_id in doomed:
        path = wav_path(clip_id)
        if path:
            path.unlink(missing_ok=True)
    return len(doomed)


# --- guest stays --------------------------------------------------------------------

class StayCheck:
    """Is a guest staying (a stay that isn't an admin stay)? Asked of the hub at most every :data:`STAY_TTL` s.

    When the hub can't say (no ``stays.read`` grant, broker down) it keeps the
    last answer; with no answer yet it assumes a guest, so nothing is recorded.
    """

    def __init__(self, ttl=STAY_TTL):
        self.ttl = ttl
        self._at = None
        self._guest = None
        self._current = None  # the last CurrentStay the hub reported (None between stays)
        self._warned = False

    def _refresh(self):
        now = time.monotonic()
        if self._at is None or now - self._at >= self.ttl:
            self._at = now
            try:
                from bdh_sdk import stays

                current = stays.current()
                self._current = current
                self._guest = bool(current and not current.stay.admin)
                self._warned = False
            except Exception as exc:
                if not self._warned:
                    log.warning("can't tell whether guests are staying (%s)", exc)
                    self._warned = True

    def guest_staying(self):
        self._refresh()
        return True if self._guest is None else self._guest

    def info(self):
        """``{"stay", "stay_key", "stay_checkout"}``; ``stay`` is guest, admin, none or unknown."""
        self._refresh()
        if self._guest is None:
            return {"stay": "unknown", "stay_key": "", "stay_checkout": ""}
        current = self._current
        if current is None:
            return {"stay": "none", "stay_key": "", "stay_checkout": ""}
        checkout = current.stay.checkout
        return {"stay": "admin" if current.stay.admin else "guest", "stay_key": current.key or "",
                "stay_checkout": checkout.isoformat() if checkout else ""}


# --- the writer thread ----------------------------------------------------------------

class Writer:
    """Saves clips and outcomes in order, on its own thread."""

    PENDING_OUTCOMES = 50

    def __init__(self, settings=None, stays=None):
        self._queue = queue.Queue(maxsize=QUEUE_SIZE)
        self._thread = None
        self._lock = threading.Lock()
        self._settings = settings
        self.stays = stays or StayCheck()
        self._outcomes = {}  # clip id -> outcome that arrived before its clip
        self.dropped = 0

    def _start(self):
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="voice-dataset", daemon=True)
                self._thread.start()

    def _put(self, item):
        self._start()
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            self.dropped += 1
            log.warning("dataset writer is behind: dropped a clip (%d so far)", self.dropped)
            return False

    def clip(self, meta, samples):
        """Queue a clip (its index fields and int16 samples) for saving. Never blocks."""
        return self._put(("clip", meta, samples))

    def outcome(self, clip_id, result):
        return self._put(("outcome", clip_id, result))

    def flush(self, timeout=10):
        """Wait until everything queued so far is written (for tests)."""
        done = threading.Event()
        self._start()
        self._queue.put(("flush", done, None), timeout=timeout)
        return done.wait(timeout)

    def _cfg(self):
        if self._settings is not None:
            return self._settings()
        from . import config

        return config.current()

    def _run(self):
        while True:
            kind, a, b = self._queue.get()
            try:
                if kind == "flush":
                    a.set()
                elif kind == "clip":
                    self._save(a, b)
                elif kind == "outcome":
                    if not _apply_outcome(a, b):
                        self._outcomes[a] = b
                        while len(self._outcomes) > self.PENDING_OUTCOMES:
                            self._outcomes.pop(next(iter(self._outcomes)))
            except Exception:
                log.exception("dataset writer: could not save %s", kind)

    def _save(self, meta, samples):
        cfg = self._cfg()
        if not cfg.collect_clips:
            return
        if not cfg.collect_during_stays and self.stays.guest_staying():
            return
        path = wav_path(meta["id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(clips.wav_bytes(samples))
        tmp.replace(path)
        meta = dict(meta, seconds=round(len(samples) / SAMPLE_RATE, 3))
        _insert(meta)
        pending = self._outcomes.pop(meta["id"], None)
        if pending:
            _apply_outcome(meta["id"], pending)
        prune(cfg.collect_max_clips)


writer = Writer()


def outcome(clip_id, *, reason, duration, user_turns, tool_calls, replies, silent_end,
            transcript=""):
    """The conversation a clip's wake started has ended: record how it went."""
    if not clip_id:
        return
    writer.outcome(clip_id, {
        "end_reason": reason, "duration": round(duration, 1), "user_turns": user_turns,
        "tool_calls": tool_calls, "replies": replies, "silent_end": int(bool(silent_end)),
        "transcript": (transcript or "")[:TRANSCRIPT_CHARS],
    })


# --- events (in the listen session) --------------------------------------------------

class Events:
    """Turns a screen's stream of scores into one clip request per detection event.

    An event starts at the first score at or above the collect threshold and
    ends at the first score below it, at a wake, or after :data:`MAX_SECONDS`;
    its clip is centred on the peak. A new event can't start within
    ``debounce`` seconds of the last peak, unless it wakes the assistant.
    """

    MAX_SECONDS = 2.0

    def __init__(self, debounce, rate=SAMPLE_RATE):
        self.debounce = int(debounce * rate)
        self.max_len = int(self.MAX_SECONDS * rate)
        self.open = None  # [start sample, peak score, peak sample, fired]
        self.last_peak = None

    def score(self, score, at, collect_threshold, fired=False):
        """One chunk's score at sample ``at``; return a finished event ``(peak, at, fired)`` or None."""
        done = None
        if self.open is not None:
            if score < collect_threshold or at - self.open[0] > self.max_len:
                done = self._close()
            else:
                if score > self.open[1]:
                    self.open[1], self.open[2] = score, at
                self.open[3] = self.open[3] or fired
                if fired:
                    return self._close()
                return None
        if score >= collect_threshold and (
                fired or self.last_peak is None or at - self.last_peak >= self.debounce):
            self.open = [at, score, at, fired]
            if fired:
                return self._close()
        return done

    def close(self):
        """End the open event (e.g. detection pauses for a conversation)."""
        return self._close() if self.open is not None else None

    def _close(self):
        _, peak, at, fired = self.open
        self.open = None
        self.last_peak = at
        return peak, at, fired


# --- export -----------------------------------------------------------------------------

class _Sink(io.RawIOBase):
    """A write-only stream that hands back what was written (for a streamed zip)."""

    def __init__(self):
        self.parts = []

    def writable(self):
        return True

    def write(self, b):
        self.parts.append(bytes(b))
        return len(b)

    def take(self):
        data, self.parts = b"".join(self.parts), []
        return data


def zip_stream():
    """Yield a zip of every clip: ``positive/``, ``negative/``, ``unlabelled/`` and ``metadata.jsonl``.

    Folders follow the label (an admin's or a confident AI review's), else the
    suggestion (near-misses are negatives, unknowns stay unlabelled); clips
    left for a human or whose old AI verdict was dropped stay unlabelled (see
    :func:`folder`). Each
    metadata line has the clip's index row, including ``label_source``
    (``human`` or ``ai``) and the AI verdict, less :data:`EXPORT_OMIT` (a failure's
    detail stays on the hub). WAVs are stored, not compressed.
    """
    sink = _Sink()
    lines = []
    with zipfile.ZipFile(sink, "w", zipfile.ZIP_STORED) as zf:
        offset = 0
        while True:
            batch = _query("SELECT * FROM clips ORDER BY at, id LIMIT 500 OFFSET ?", (offset,))
            if not batch:
                break
            offset += len(batch)
            for row in batch:
                path = wav_path(row["id"])
                if not path or not path.is_file():
                    continue
                name = f"{folder(row)}/{row['id']}.wav"
                zf.write(path, name)
                lines.append(json.dumps({**{k: v for k, v in dict(row).items() if k not in EXPORT_OMIT},
                                         "file": name}, ensure_ascii=False))
                yield sink.take()
        zf.writestr("metadata.jsonl", "\n".join(lines) + ("\n" if lines else ""))
    yield sink.take()
