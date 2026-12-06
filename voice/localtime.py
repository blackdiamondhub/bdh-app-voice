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
    except Exception as exc:
        _once(logging.WARNING, "no usable default time zone (%s)", exc)
        return None


def hub_tz():
    """The hub's time zone as a ``tzinfo``; never raises.

    The SDK answers ``datetime.timezone.utc`` when the hub has no (known) zone; a hub
    explicitly set to UTC gives ``ZoneInfo("UTC")``, which is kept.
    """
    name = ""
    try:
        from bdh_sdk.location import location, tzinfo

        where = location()
        name = where.timezone if where else ""
        tz = tzinfo()
    except Exception as exc:
        _once(logging.WARNING, "can't read the hub's time zone (%s); using the default", type(exc).__name__)
        tz = None
    if tz is not None and tz is not timezone.utc:
        return tz
    if name:
        _once(logging.WARNING, "the hub's time zone %r isn't known here; using the default", name)
    elif tz is timezone.utc:
        _once(logging.INFO, "the hub has no time zone set; using the default")
    tz = _site_default()
    if tz is None:
        _once(logging.WARNING, "no time zone at all; using UTC")
        return timezone.utc
    return tz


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
