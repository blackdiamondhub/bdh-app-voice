"""Where the assistant is: the site's name and place, from the hub, never hard-coded.

The name is the site's brand (``site.toml`` ``[brand] name``, passed to the app as
``BDH_HUB_BRAND``; ``bdh_sdk.branding``); the place is the hub's Settings → Location
(``bdh_sdk.location``, read live through the broker). Whatever is missing is left
out; with neither, the assistant is just at :data:`NEUTRAL` and that is logged once.
Nothing here raises.

A conversation gets both its time zone and its place from :func:`lookup`: one read of the
hub's Location, off the event loop, waited for at most :data:`LOOKUP_SECONDS`.
"""
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

from voice import localtime

log = logging.getLogger(__name__)

NEUTRAL = "a home"  # "a wall screen at a home", as "a home in <place>"; "the home" read as a care home
MAX_PART = 80  # characters of a name or place put in the instructions

_said = set()


def _once(level, msg, *args):
    key = (msg,) + args
    if key not in _said:
        _said.add(key)
        log.log(level, msg, *args)


def _clean(text):
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text[:MAX_PART].rstrip()


def name():
    """The site's name (e.g. "Pine Cabin"); "" when the hub gave none."""
    try:
        from bdh_sdk.branding import DEFAULT_NAME, brand

        found = _clean(brand().get("name"))
    except Exception as exc:
        _once(logging.WARNING, "can't read the site's name (%s)", type(exc).__name__)
        return ""
    return "" if found == DEFAULT_NAME else found  # the SDK's default is the product, not a site


_ASK = object()  # read the Location now


def where(snapshot=_ASK):
    """The hub's location (e.g. "Springfield, Oregon, USA"); "" when not set or unreadable.

    ``snapshot``: a :func:`voice.localtime.read_location` answer already read (default: read it).
    """
    if snapshot is _ASK:
        try:
            from bdh_sdk.location import location

            snapshot = location()
        except Exception as exc:
            _once(logging.WARNING, "can't read the hub's location (%s)", type(exc).__name__)
            return ""
    if snapshot is localtime.UNREAD or not snapshot:
        return ""
    return _clean(snapshot.label)


def place(snapshot=_ASK):
    """Where the screen is, for the assistant's instructions.

    ``"Pine Cabin in Springfield, Oregon, USA"``, ``"Pine Cabin"``,
    ``"a home in Springfield, Oregon, USA"`` or :data:`NEUTRAL`.
    """
    site, label = name(), where(snapshot)
    if site and label:
        return f"{site} in {label}"
    if site:
        _once(logging.INFO, "the hub has no location set; the assistant names only the site")
        return site
    if label:
        _once(logging.INFO, "the hub gave no site name; the assistant names only the place")
        return f"a home in {label}"
    _once(logging.WARNING, "the hub gave no site name or location; the assistant says %r", NEUTRAL)
    return NEUTRAL


# A conversation waits this long for the hub's Location (a broker call that can take 30 s on
# retries), then starts without it: the assistant must answer within the shortest
# conversation limit (10 s).
LOOKUP_SECONDS = 2.0

_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-location")
_lock = threading.Lock()
_pending = None  # the read in flight: a wake during a slow read waits on it, not a new one
_last = localtime.UNREAD  # the last Location read


def _read():
    global _last
    found = localtime.read_location()
    if found is not localtime.UNREAD:
        _last = found  # even when no conversation is waiting any more: the next one uses it
    return found


def lookup(timeout=None):
    """``(tzinfo, place)`` for a conversation, from one read of the hub's Location.

    Blocking for at most ``timeout`` (default :data:`LOOKUP_SECONDS`) s, so run it off the
    event loop. If the read is slow or fails, the last Location read stands in; with none,
    the zone the hub gave at install and the site's name alone. Never raises.
    """
    global _pending
    timeout = LOOKUP_SECONDS if timeout is None else timeout
    with _lock:
        if _pending is None or _pending.done():
            _pending = _pool.submit(_read)
        pending = _pending
    try:
        found = pending.result(timeout)
    except FutureTimeout:
        _once(logging.WARNING, "the hub's location took over %s s; going on without it", timeout)
        found = localtime.UNREAD
    except Exception as exc:  # _read doesn't raise; belt and braces
        _once(logging.WARNING, "can't read the hub's location (%s)", type(exc).__name__)
        found = localtime.UNREAD
    if found is localtime.UNREAD:
        found = _last
    return localtime.zone_of(found), place(found)


def reset():
    """Forget which causes were logged and the last Location read (tests)."""
    global _last, _pending
    _said.clear()
    _last, _pending = localtime.UNREAD, None
