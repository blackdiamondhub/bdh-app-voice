"""Where the assistant is: the site's name and place, from the hub, never hard-coded.

The name is the site's brand (``site.toml`` ``[brand] name``, passed to the app as
``BDH_HUB_BRAND``; ``bdh_sdk.branding``); the place is the hub's Settings → Location
(``bdh_sdk.location``, read live through the broker). Whatever is missing is left
out; with neither, the assistant is just at :data:`NEUTRAL` and that is logged once.
Nothing here raises.
"""
import logging
import re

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


def where():
    """The hub's location (e.g. "Springfield, Oregon, USA"); "" when not set."""
    try:
        from bdh_sdk.location import location

        found = location()
    except Exception as exc:
        _once(logging.WARNING, "can't read the hub's location (%s)", type(exc).__name__)
        return ""
    return _clean(found.label) if found else ""


def place():
    """Where the screen is, for the assistant's instructions.

    ``"Pine Cabin in Springfield, Oregon, USA"``, ``"Pine Cabin"``,
    ``"a home in Springfield, Oregon, USA"`` or :data:`NEUTRAL`.
    """
    site, label = name(), where()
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


def reset():
    """Forget which causes were logged (tests)."""
    _said.clear()
