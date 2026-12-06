"""The hub's local time: its time zone comes from the hub, never from this app.

Order: the hub's Settings → Location zone (live, via the broker), then the zone the
hub gave this app when it was installed (``BDH_TIME_ZONE``, Django's ``TIME_ZONE``),
then UTC. A missing or unknown zone is logged (once per cause) and never raises.
"""
import logging
import re
from datetime import datetime, timezone

log = logging.getLogger(__name__)

_said = set()  # causes already logged


def _once(level, msg, *args):
    key = (msg,) + args
    if key not in _said:
        _said.add(key)
        log.log(level, msg, *args)


def _site_default():
    """The zone the hub passed at install (``BDH_TIME_ZONE``); None when unusable."""
    try:
        from django.utils import timezone as dj_timezone

        return dj_timezone.get_default_timezone()
    except Exception as exc:  # logged by its kind, not the exception itself: once, no traceback kept
        _once(logging.WARNING, "no usable default time zone (%s)", type(exc).__name__)
        return None


UNREAD = object()  # the hub's Location couldn't be read (as opposed to None: not set)


def read_location():
    """One read of the hub's Settings → Location (a broker call, so blocking): a
    ``bdh_sdk.location.Location``, None when it isn't set, or :data:`UNREAD`; never raises."""
    try:
        from bdh_sdk.location import location

        return location()
    except Exception as exc:
        _once(logging.WARNING, "can't read the hub's time zone (%s); using the default", type(exc).__name__)
        return UNREAD


def zone_of(where):
    """The time zone of one :func:`read_location` answer, else the installed zone, else UTC.

    A hub explicitly set to UTC gives ``ZoneInfo("UTC")``, which is kept. Never raises.
    """
    name = "" if where is UNREAD or where is None else (where.timezone or "")
    if name:
        try:
            from zoneinfo import ZoneInfo

            return ZoneInfo(name)
        except Exception:
            _once(logging.WARNING, "the hub's time zone %r isn't known here; using the default", name)
    elif where is not UNREAD:
        _once(logging.INFO, "the hub has no time zone set; using the default")
    tz = _site_default()
    if tz is None:
        _once(logging.WARNING, "no time zone at all; using UTC")
        return timezone.utc
    return tz


def hub_tz():
    """The hub's time zone as a ``tzinfo`` (one read of its Location); never raises."""
    return zone_of(read_location())


def offset(when):
    """``UTC-8``, ``UTC+5:30`` or ``UTC``: an aware datetime's offset from UTC."""
    minutes = round(when.utcoffset().total_seconds() / 60)
    if not minutes:
        return "UTC"
    sign, minutes = ("-" if minutes < 0 else "+"), abs(minutes)
    return f"UTC{sign}{minutes // 60}" + (f":{minutes % 60:02d}" if minutes % 60 else "")


def zone_name(when):
    """The zone's short name at ``when`` ("PST", "MST"), or its offset when it has none ("-03")."""
    name = when.tzname() or ""
    return name if re.search(r"[A-Za-z]", name) else offset(when)


def describe(when):
    """``"PST (UTC-8)"``, ``"UTC"`` or ``"UTC-3"``: the zone of an aware datetime."""
    zone, off = zone_name(when), offset(when)
    return off if off == "UTC" or zone == off else f"{zone} ({off})"


def now(at=None, tz=None):
    """``at`` (default: now) in ``tz`` (default: :func:`hub_tz`)."""
    return (at or datetime.now(timezone.utc)).astimezone(tz or hub_tz())


def reset():
    """Forget which causes were logged (tests)."""
    _said.clear()
