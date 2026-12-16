"""The app's settings (Settings → Voice), read with a short cache.

In the container ``app_setting`` asks the hub broker, so the listen socket
re-reads them at most every :data:`TTL` seconds rather than per frame. The
assistant's API key is a secret and is read separately (:func:`api_key`).
"""
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

from bdh_sdk import secrets
from bdh_sdk.settings import app_setting, as_bool, normalize_text

from .detector import DEFAULT_WORD, WAKE_WORDS, WORD_THRESHOLDS

log = logging.getLogger(__name__)

DEFAULT_COLLECT_THRESHOLD = 30  # percent
DEFAULT_MAX_CLIPS = 3000

APP_ID = "voice"
TTL = 10.0
DEFAULT_THRESHOLD = 50  # percent, for a wake word without its own (detector.WORD_THRESHOLDS)
# The "threshold" setting's default: 0 means "the wake word's own default". A single fixed number
# can't be right for every word, and the hub's settings form shows (and won't save) the setting's
# default, so a hidden per-word default behind a fixed one would show the wrong number there.
AUTO_THRESHOLD = 0


def default_threshold(word):
    """The detection threshold (percent) ``word`` uses while no other one is saved."""
    return WORD_THRESHOLDS.get(word, DEFAULT_THRESHOLD)

DEFAULT_ENDPOINT = "https://bdh-ai-lodge.openai.azure.com"
MODELS = (("gpt-realtime-2.1-mini", "gpt-realtime-2.1-mini (fast, cheaper)"),
          ("gpt-realtime-2.1", "gpt-realtime-2.1 (smarter)"))
DEFAULT_MODEL = MODELS[0][0]
DEFAULT_SPEECH_REGION = "westus3"  # Azure Speech, for the AI review of training clips (voice.ai_review)
VOICES = ("marin", "cedar", "alloy", "ash", "ballad", "coral", "echo", "sage", "shimmer", "verse")
DEFAULT_VOICE = "marin"
DEFAULT_MAX_SECONDS = 90
DEFAULT_FOLLOW_UP = 5
DEFAULT_MEMORY_MINUTES = 10
DEFAULT_TRANSCRIPT_GUEST_DAYS = 7
DEFAULT_TRANSCRIPT_DAYS = 30
# "About this place" (a TEXT setting): background facts for the assistant. A saved change reaches
# conversations that start after the SDK's settings lookup (5 s) and :data:`TTL` (10 s) expire.
ABOUT_KEY = "site_description"
ABOUT_MAX = 300


@dataclass(frozen=True)
class Config:
    listen: bool = True
    word: str = DEFAULT_WORD
    threshold: float = DEFAULT_THRESHOLD / 100
    save_clips: bool = True
    # Wake-word training clips (voice.dataset).
    collect_clips: bool = True
    collect_threshold: float = DEFAULT_COLLECT_THRESHOLD / 100
    collect_during_stays: bool = False
    collect_max_clips: int = DEFAULT_MAX_CLIPS
    # The voice assistant (a conversation after each wake word).
    assistant: bool = True
    endpoint: str = DEFAULT_ENDPOINT
    model: str = DEFAULT_MODEL
    voice: str = DEFAULT_VOICE
    max_seconds: float = DEFAULT_MAX_SECONDS
    follow_up_seconds: float = DEFAULT_FOLLOW_UP
    # A new conversation on a screen picks up the last one if it ended this recently
    # (same stay, same guest/admin mode). 0: every conversation starts fresh.
    memory_minutes: int = DEFAULT_MEMORY_MINUTES
    instructions: str = ""
    # "About this place", cleaned (bdh_sdk.settings.normalize_text); "" when unset or invalid.
    site_description: str = ""
    speech_region: str = DEFAULT_SPEECH_REGION
    # "<screen ip or name>=<room>; ..." or just "<room>" for every screen.
    screen_rooms: str = ""
    # How long conversation records (Settings → Conversations) are kept.
    transcript_guest_days: int = DEFAULT_TRANSCRIPT_GUEST_DAYS  # after a guest stay's checkout
    transcript_days: int = DEFAULT_TRANSCRIPT_DAYS  # after any other conversation
    # The hub's voice assistant switch (home screen button, Settings, the stays
    # app). Off: no screen may stream to the app at all. Not an app setting.
    switched_on: bool = True


def room_for(cfg, *screen_ids):
    """The room a screen is in, from the "Where the screens are" setting, or ""."""
    fallback = ""
    for part in cfg.screen_rooms.replace("\n", ";").split(";"):
        key, sep, room = part.partition("=")
        if not sep:
            fallback = fallback or key.strip()
        elif key.strip() and key.strip() in screen_ids:
            return room.strip()
    return fallback


def _bool(key, default):
    try:
        return as_bool(app_setting(APP_ID, key, default))
    except ValueError:
        return default


def _int(key, default, low, high):
    try:
        value = int(app_setting(APP_ID, key, default))
    except (TypeError, ValueError):
        value = default
    return min(max(value, low), high)


def _choice(key, default, allowed):
    value = str(app_setting(APP_ID, key, default) or default)
    return value if value in allowed else default


def about(value):
    """``value`` as "About this place" may use it: the SDK's cleaned text, or "" when it's
    missing, not a string or invalid (e.g. over :data:`ABOUT_MAX` once cleaned). Never cut
    to fit, never logged. Used on read and again when the prompt is built."""
    try:
        return normalize_text(value, ABOUT_MAX) or ""
    except Exception:  # a missing value must never stop a conversation
        return ""


def _fetch_about():
    try:
        return about(app_setting(APP_ID, ABOUT_KEY, ""))
    except Exception:
        return ""


ABOUT_BUDGET = 0.5  # seconds a config refresh waits for "About this place"
_about_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-about")
_about_lock = threading.Lock()
_about_job = None  # the lookup in flight, if any


def _about():
    """The cleaned "About this place", or "" — never a wait of more than :data:`ABOUT_BUDGET`.

    The text is optional, so it never holds up a config refresh (and with it the listen socket
    and the audio): the broker lookup runs on its own thread, and if it isn't back in time this
    refresh goes without it (""). The lookup carries on and fills the SDK's settings cache, so
    the next refresh usually has it. Only one lookup is ever in flight."""
    global _about_job
    with _about_lock:
        job = _about_job
        if job is None or job.done():
            job = _about_job = _about_pool.submit(_fetch_about)
    try:
        return job.result(timeout=ABOUT_BUDGET)
    except Exception:  # FutureTimeout: too slow this time
        return ""


def _region():
    """The Azure Speech region ("westus3"): letters and digits only, it goes into a host name."""
    value = str(app_setting(APP_ID, "speech_region", DEFAULT_SPEECH_REGION) or "").strip().lower()
    return value if re.fullmatch(r"[a-z0-9]+", value) else DEFAULT_SPEECH_REGION


def load():
    word = _choice("wake_word", DEFAULT_WORD, WAKE_WORDS)
    # A saved value (1-99) wins, as it always has; 0 or none saved: the word's own default.
    pct = _int("threshold", AUTO_THRESHOLD, AUTO_THRESHOLD, 99) or default_threshold(word)
    return Config(
        listen=_bool("listen", True),
        word=word,
        threshold=pct / 100,
        save_clips=_bool("save_clips", True),
        collect_clips=_bool("collect_clips", True),
        collect_threshold=_int("collect_threshold", DEFAULT_COLLECT_THRESHOLD, 1, 99) / 100,
        collect_during_stays=_bool("collect_during_stays", False),
        collect_max_clips=_int("collect_max_clips", DEFAULT_MAX_CLIPS, 10, 50000),
        assistant=_bool("enabled", True),
        endpoint=str(app_setting(APP_ID, "endpoint", DEFAULT_ENDPOINT) or DEFAULT_ENDPOINT).strip(),
        model=_choice("model", DEFAULT_MODEL, [m for m, _ in MODELS]),
        voice=_choice("voice", DEFAULT_VOICE, VOICES),
        max_seconds=_int("max_seconds", DEFAULT_MAX_SECONDS, 10, 600),
        follow_up_seconds=_int("follow_up_seconds", DEFAULT_FOLLOW_UP, 2, 60),
        memory_minutes=_int("memory_minutes", DEFAULT_MEMORY_MINUTES, 0, 60),
        instructions=str(app_setting(APP_ID, "instructions", "") or "").strip(),
        site_description=_about(),
        speech_region=_region(),
        screen_rooms=str(app_setting(APP_ID, "screen_rooms", "") or "").strip(),
        transcript_guest_days=_int("transcript_guest_days", DEFAULT_TRANSCRIPT_GUEST_DAYS, 0, 365),
        transcript_days=_int("transcript_days", DEFAULT_TRANSCRIPT_DAYS, 1, 365),
        switched_on=switch(),
    )


_switch = None  # the last state the hub reported


def switch():
    """Whether the hub's voice assistant switch is on.

    A hub without the switch (``unknown_op``/``not_found``) counts as on. If
    the hub can't be asked, the last known state holds, or off if there's
    none yet: a screen never streams to the app because the switch couldn't
    be read. Each change is logged (who changed it, no guest details).
    """
    global _switch
    from bdh_sdk import assistant
    from bdh_sdk.rpc import BrokerError

    try:
        state = assistant.status()
    except BrokerError as exc:
        if exc.code in ("unknown_op", "not_found"):
            return True
        log.warning("couldn't read the voice assistant switch (%s)", exc.code)
        return _switch is not None and _switch.enabled
    except Exception:
        log.warning("couldn't read the voice assistant switch", exc_info=True)
        return _switch is not None and _switch.enabled
    if _switch is None or state.enabled != _switch.enabled:
        when = state.changed_at.isoformat() if state.changed_at else "-"
        log.info("voice assistant switch is %s (changed by %s at %s%s)", "on" if state.enabled else "OFF",
                 state.source or "-", when, f": {state.reason}" if state.reason else "")
    _switch = state
    return state.enabled


def note_switch(state):
    """The app changed the switch itself (the assistant's "turn yourself off")."""
    global _switch, _cache
    log.info("voice assistant switch is %s (changed by this app%s)", "on" if state.enabled else "OFF",
             f": {state.reason}" if state.reason else "")
    _switch = state
    at, cfg = _cache
    if cfg is not None:
        _cache = (at, replace(cfg, switched_on=state.enabled))


def known_off():
    """The switch was last seen off (no broker call)."""
    return _switch is not None and not _switch.enabled


def api_key():
    """The realtime API key (Settings → Voice → API key), or "" if unset."""
    try:
        return secrets.get("api_key", "", app=APP_ID) or ""
    except Exception:  # the broker is unreachable: treat as unset, the wake still chimes
        return ""


def speech_key():
    """The Azure Speech key for Review with AI (Settings → Voice), or "" if unset."""
    try:
        return secrets.get("speech_key", "", app=APP_ID) or ""
    except Exception:  # the broker is unreachable: treat as unset
        return ""


_cache = (0.0, None)


def current(max_age=TTL):
    global _cache
    at, cfg = _cache
    now = time.monotonic()
    if cfg is None or now - at > max_age:
        cfg = load()
        _cache = (now, cfg)
    return cfg


def forget():
    global _cache
    _cache = (0.0, None)
