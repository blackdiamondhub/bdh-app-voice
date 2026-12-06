"""Settings → Voice (screens and detections) and Settings → Wake-word clips (admins only)."""
import json
import logging
import re
import time
from datetime import datetime, timezone
from urllib.parse import urlencode

from bdh_sdk.auth import is_admin
from django.http import FileResponse, Http404, HttpResponseRedirect, JsonResponse, StreamingHttpResponse
from django.shortcuts import render
from django.template.loader import render_to_string
from django.urls import reverse
from django.views.decorators.http import require_GET, require_POST

from . import ai_review, clips, config, conversations, dataset, localtime
from .detector import WAKE_WORDS
from .listen import screens

log = logging.getLogger(__name__)


def _admin_only(request):
    if not is_admin(request):
        raise Http404


def _now():
    return datetime.now(timezone.utc)


def _tz():
    """The hub's time zone (Settings → Location), else the site's default (see :mod:`voice.localtime`)."""
    return localtime.hub_tz()


def _fmt(when):
    hour = when.hour % 12 or 12
    return f"{when:%b} {when.day}, {hour}:{when:%M:%S} {'AM' if when.hour < 12 else 'PM'}"


_offset = localtime.offset
_zone = localtime.zone_name


def tz_note(tz, at=None):
    """"Times are PST (UTC-8).": the zone the page's times are in, as of ``at`` (now)."""
    return f"Times are {localtime.describe((at or _now()).astimezone(tz))}."


def _local(iso, tz, header=None, always=False, default=""):
    """``iso`` in ``tz`` ("Dec 1, 7:20:28 PM"), with the zone when it differs from the page's
    (``header``: a summer clip on a winter page) or ``always``."""
    try:
        when = datetime.fromisoformat(iso).astimezone(tz)
    except (TypeError, ValueError):
        return default
    zone = _zone(when)
    text = _fmt(when)
    return f"{text} {zone}" if always or zone != header else text


def _header_zone(tz):
    return _zone(_now().astimezone(tz))


def status_data():
    tz = _tz()
    header = _header_zone(tz)

    def local(iso):
        return _local(iso, tz, header)

    cfg = config.current()
    live = screens()
    for s in live:
        s["since_local"] = local(s["since"])
    found = []
    for d in clips.detections():
        d = dict(d)
        d["at_local"] = local(d.get("at"))
        d["label"] = WAKE_WORDS.get(d.get("word"), ("", d.get("word", "")))[1]
        d["has_clip"] = bool(clips.clip_path(d.get("clip")))
        found.append(d)
    return {
        "listen": cfg.listen,
        "switched_on": cfg.switched_on,
        "word": cfg.word,
        "word_label": WAKE_WORDS[cfg.word][1],
        "threshold": cfg.threshold,
        "save_clips": cfg.save_clips,
        "timezone": str(tz),
        "tz_note": tz_note(tz),
        "screens": live,
        "detections": found,
    }


@require_GET
def status_page(request):
    _admin_only(request)
    return render(request, "voice/settings_voice.html",
                  {"active": "voice", "data": status_data()})


@require_GET
def status_json(request):
    _admin_only(request)
    return JsonResponse(status_data())


@require_GET
def clip(request, name):
    _admin_only(request)
    path = clips.clip_path(name)
    if path is None:
        raise Http404
    return FileResponse(path.open("rb"), content_type="audio/wav", filename=name)


# --- wake-word training clips -------------------------------------------------------

PAGE_SIZE = 100
FILTERS = (("", "All"), ("unlabelled", "Unlabelled"), (dataset.AI_NEEDS_REVIEW, "Needs you"),
           ("true", "True wake"), ("false", "False wake"), ("ai", "Labelled by AI"),
           (dataset.LIKELY_TRUE, "Likely true"), (dataset.LIKELY_FALSE, "Likely false"),
           (dataset.NEAR_MISS, "Near miss"), (dataset.UNKNOWN, "Unknown"))
AUTO_NAMES = {dataset.LIKELY_TRUE: "Likely true", dataset.LIKELY_FALSE: "Likely false",
              dataset.NEAR_MISS: "Near miss", dataset.UNKNOWN: "Unknown"}
# How a conversation ended, in plain words: every code the app stores (assistant.py,
# listen.py, conversations.py), the same on the clips, Conversations and conversation
# pages (#31). test_end_reasons fails on a stored code that has no label here.
END_REASONS = {
    "idle": "went quiet",  # no one spoke within the follow-up window
    "done": "assistant ended it",  # the model called end_conversation
    "max_seconds": "time limit",  # "Longest conversation"
    "switched_off": "turned off by voice",  # turn_off_assistant
    "switched off": "assistant turned off",  # the hub switch (or voice-off on another screen)
    "disabled": "listening off",  # the app's Listen setting
    "ended": "screen stopped it",  # the screen took the mic back
    "disconnected": "screen disconnected",
    "session_ended": "hub ended it",  # admin signed out, or Preferences turned off
    "error": "error",
    "stopped": "interrupted",  # cancelled with no reason (app restart)
    "lost": "interrupted",  # the record was never closed
}
END_OTHER = "other"
_unlabelled = set()  # unknown codes already logged


def end_label(code):
    """The plain words for an end reason code; "" for none, "other" (logged once) if unknown."""
    if not code:
        return ""
    label = END_REASONS.get(code)
    if label:
        return label
    if code not in _unlabelled:
        _unlabelled.add(code)
        log.warning("no label for end reason %r; shown as %r", str(code)[:40], END_OTHER)
    return END_OTHER


def score_percent(score):
    """A score as a whole percentage, rounded exactly like the Score column's
    ``{% widthratio score 1 100 %}``, so a reason line and the column never differ."""
    return round((float(score) / float(1)) * float(100))


def reason_text(row):
    """Why the AI left an unlabelled clip for an admin (shown under "Needs you"), or ""."""
    if row.get("label") or row.get("ai_decision") != dataset.AI_NEEDS_REVIEW:
        return ""
    reason = row.get("ai_reason")
    if reason == "close":
        return f"Close to “{row.get('word_label') or 'the wake word'}” – listen to check."
    if reason == "detector":
        if row.get("fired") and (row.get("user_turns") or 0) >= 1:
            return "AI heard no wake word, but then you spoke."
        if row.get("score") is not None:
            return f"AI heard no wake word, but the score was {score_percent(row['score'])}%."
        return "AI heard no wake word."
    if reason == "no_words":  # why no words isn't enough for a false wake
        if row.get("fired"):
            return "AI heard no words, but the clip woke the assistant."
        if (row.get("user_turns") or 0) >= 1:
            return "AI heard no words, but then you spoke."
        if row.get("score") is not None:
            return f"AI heard no words, but the score was {score_percent(row['score'])}%."
        return "AI heard no words."
    return {
        "quiet": "AI heard the wake word, but the clip is very quiet.",
    }.get(reason, "")


def _page(request):
    """``?page=N`` (older links): the Nth page by position at the time."""
    try:
        return max(1, int(request.GET.get("page") or 1))
    except ValueError:
        return 1


def _cursor(value):
    """A page boundary from ``?before=`` / ``?after=``: ``at|id`` (see
    :func:`voice.dataset.cursor`), or a bare clip id from older links; else ""."""
    return value if dataset.parse_cursor(value) else ""


def _rev(value):
    """The clip revision a page drew (``label_rev``), or None if missing or malformed."""
    try:
        rev = int(value)
    except (TypeError, ValueError):
        return None
    return rev if 0 <= rev < 2 ** 62 else None


def _clip_id(value):
    """A clip id (a form's ``id``, ``next``), else ""."""
    return value if isinstance(value, str) and dataset.CLIP_ID.match(value) else ""


def _clock(when, seconds=True):
    """"7:20:28 PM" (or "7:20 PM")."""
    text = f"{when.hour % 12 or 12}:{when:%M}" + (f":{when:%S}" if seconds else "")
    return f"{text} {'AM' if when.hour < 12 else 'PM'}"


def _day(when, today):
    """"Today", "Yesterday", "Mon, Nov 30" (with the year when it isn't this year's):
    ``when``'s day as seen from ``today`` (a date, both in the hub's zone)."""
    days = (today - when.date()).days
    if days == 0:
        return "Today"
    if days == 1:
        return "Yesterday"
    text = f"{when:%a}, {when:%b} {when.day}"
    return text if when.year == today.year else f"{text}, {when.year}"


def _when(iso, tz, header, today):
    """The clip's day, its time ("7:20:28 PM", with the zone when it isn't the page's) and its
    name for buttons and the Undo bar ("7:20 PM" today, else "Yesterday, 7:20 PM")."""
    try:
        when = datetime.fromisoformat(iso).astimezone(tz)
    except (TypeError, ValueError):
        return "", iso or "", ""
    zone = _zone(when)
    suffix = f" {zone}" if zone != header else ""
    day = _day(when, today)
    short = _clock(when, seconds=False) + suffix
    return day, _clock(when) + suffix, short if day == "Today" else f"{day}, {short}"


def _row(row, tz, header, today=None):
    """An index row with what the page's row template shows."""
    today = today or _now().astimezone(tz).date()
    row["at_day"], row["at_time"], row["at_name"] = _when(row["at"], tz, header, today)
    row["auto_name"] = AUTO_NAMES.get(row["auto_label"], row["auto_label"] or "")
    row["end_label"] = end_label(row.get("end_reason"))
    row["word_label"] = WAKE_WORDS.get(row["word"], ("", row["word"] or ""))[1]
    row["reason_text"] = reason_text(row)
    row["now_text"] = _now_text(row)
    return row


def _now_text(row):
    """How the clip stands now, for "Not saved: it was changed elsewhere. …"."""
    by = " by the AI" if row.get("label_source") == "ai" else ""
    if row.get("label") == "true":
        return f"It's labelled True wake{by} now"
    if row.get("label") == "false":
        return f"It's labelled False wake{by} now"
    if row.get("ai_decision") == dataset.AI_NEEDS_REVIEW:
        return "It needs you now"
    return "It's unlabelled now"


# A no-JS label refused by compare-and-set: kept in the session for the page it redirects to.
STALE_FLASH = "voice_dataset_stale"
STALE_PRESSED = "voice_dataset_stale_label"  # what was pressed: "true", "false" or "unset"


def already_done(row, label):
    """The clip already is what a refused press asked for, so there's nothing to report: the
    same human label, or unlabelled for Clear. A matching label the AI set is not a human
    label: the press still has to be made (on the clip's new revision) to confirm it."""
    if not row or row.get("label") != label:
        return False
    return label is None or row.get("label_source") != "ai"


def _filter(value):
    return value if value in dict(FILTERS) else ""


def _qs(**params):
    """``?label=…&before=…`` from the non-empty ``params``, or ""."""
    params = {k: v for k, v in params.items() if v}
    return "?" + urlencode(params) if params else ""


@require_GET
def dataset_page(request):
    """The clips, newest first, a page at a time.

    Older and Newer are links by position (``?before=<last clip>``,
    ``?after=<first clip>``, each the clip's exact time and id): clips
    labelled out of the filter on this page, or brought back by Undo, never
    make another clip skip a page or show twice. Newer shows only clips newer
    than its cursor, even when there are fewer than a page of them; when
    there are none it says so, with a link to the newest (it never shows
    clips from the other side of its cursor). ``?page=N`` (older links) is
    answered with a redirect to the same place as a cursor, so its forms keep it.
    """
    _admin_only(request)
    label = _filter(request.GET.get("label", ""))
    before, after = _cursor(request.GET.get("before")), _cursor(request.GET.get("after"))
    if not (before or after) and _page(request) > 1:
        prev = dataset.rows(label, 1, (_page(request) - 1) * PAGE_SIZE - 1)
        return HttpResponseRedirect(reverse("voice_dataset") + (
            _qs(label=label, before=dataset.cursor(prev[0])) if prev else (_qs(label=label) or "?")))
    tz = _tz()
    header = _header_zone(tz)
    today = _now().astimezone(tz).date()
    cfg = config.current()
    total = dataset.count(label)
    if before or after:
        found, newer, older = dataset.page(label, PAGE_SIZE, before=dataset.parse_cursor(before) if before else None,
                                           after=dataset.parse_cursor(after) if after else None)
    else:
        found, newer, older = dataset.page(label, PAGE_SIZE)
    items = [_row(row, tz, header, today) for row in found]
    # A no-JS label that arrived after the clip changed: said in its row, or above the list
    # when the clip isn't on this page (the change took it out of the filter).
    stale = _clip_id(str(request.session.pop(STALE_FLASH, "") or ""))
    pressed = request.session.pop(STALE_PRESSED, "")
    stale_note = None
    for row in items:
        row["stale"] = row["id"] == stale
        # The AI set what was pressed first: the row says so, and its Confirm makes it a person's.
        row["ai_first"] = row["stale"] and row.get("label_source") == "ai" and row.get("label") == pressed
    if stale and not any(row["stale"] for row in items):
        gone = dataset.get(stale)
        if gone is not None:
            gone = _row(dict(gone), tz, header, today)
            stale_note = {"name": f"{gone['at_name']} clip", "now": gone["now_text"]}
            if gone.get("label_source") == "ai" and gone.get("label") == pressed:
                # The AI set what was pressed: a way to make it a human label, on the new revision.
                stale_note["confirm"] = {"id": gone["id"], "label": pressed, "rev": gone.get("label_rev") or 0,
                                         "name": LABEL_NAMES[pressed]}
    # Without JS a label reloads the page: it goes back to the next row when the clip leaves
    # the filter (the previous one for the last row).
    for i, row in enumerate(items):
        near = items[i + 1] if i + 1 < len(items) else (items[i - 1] if i else None)
        row["next_id"] = near["id"] if near else ""
    counts = dataset.counts()
    key_set = bool(config.speech_key())
    ai_result = AI_RESULTS.get(request.GET.get("ai", ""))
    if ai_result and ai_result[0] == ai_review.NO_KEY and not key_set:
        ai_result = None  # the card says it already, in the same words
    return render(request, "voice/settings_dataset.html", {
        "active": "voice", "items": items, "label": label, "filters": FILTERS,
        "chips": [(key, name, counts.get(key or "all", 0)) for key, name in FILTERS],
        "counts": counts, "total": total, "before": before, "after": after,
        "newer_url": _qs(label=label, after=dataset.cursor(items[0])) if newer and items else (
            _qs(label=label) if newer else ""),
        "older_url": _qs(label=label, before=dataset.cursor(items[-1])) if older and items else "",
        "first_url": _qs(label=label) or "?",
        "empty_text": EMPTY_TEXT.get(label, EMPTY_TEXT[""]),
        "more": 0 if items else total,
        # An empty Newer page: every clip newer than its cursor has left this list.
        "newer_gone": bool(after and not items and total),
        "stale_note": stale_note,
        "cfg": cfg, "tz_note": tz_note(tz),
        "word_label": WAKE_WORDS.get(cfg.word, ("", ai_review.WAKE_PHRASE))[1],
        "pct": {"collect": round(cfg.collect_threshold * 100), "wake": round(cfg.threshold * 100)},
        "ai": ai_review.status(), "ai_result": ai_result,
        "speech_key_set": key_set, "no_key_text": ai_review.NO_KEY,
        "undo_seconds": dataset.UNDO_SECONDS,
    })


# What an empty list says, per filter: (heading, line).
EMPTY_TEXT = {
    "": ("No clips yet.", "They appear here after the wake word (or something close to it) is heard."),
    "unlabelled": ("Nothing unlabelled.", "Every clip has a label."),
    dataset.AI_NEEDS_REVIEW: ("Nothing needs you.", "Every clip is labelled, or the AI was sure of it."),
    "true": ("No true wakes yet.", "Clips you or the AI label “True wake” show here."),
    "false": ("No false wakes yet.", "Clips you or the AI label “False wake” show here."),
    "ai": ("No clips labelled by AI.", "Review with AI labels the clips it is sure of."),
    dataset.LIKELY_TRUE: ("No unlabelled likely-true clips.", "Clips where someone spoke after the wake show here until labelled."),
    dataset.LIKELY_FALSE: ("No unlabelled likely-false clips.", "Clips where nobody spoke after the wake show here until labelled."),
    dataset.NEAR_MISS: ("No unlabelled near misses.", "Clips that scored under the wake threshold show here until labelled."),
    dataset.UNKNOWN: ("No unlabelled clips with an unknown outcome.", "Wakes whose outcome isn't clear show here until labelled."),
}


@require_GET
def dataset_clip(request, clip_id):
    _admin_only(request)
    path = dataset.wav_path(clip_id)
    if path is None or not path.is_file():
        raise Http404
    return FileResponse(path.open("rb"), content_type="audio/wav", filename=f"{clip_id}.wav")


@require_POST
def dataset_label(request, clip_id):
    """Label a clip without JS: back to the same page (same position), at the clip or the
    row that took its place."""
    _admin_only(request)
    value = request.POST.get("label", "")
    label = {"true": "true", "false": "false", "": None, "unset": None}.get(value, "bad")
    rev = _rev(request.POST.get("rev"))
    # Compare-and-set on the revision the page drew; a form without one (a page from before
    # revisions) is refused the same way, so it can't overwrite a newer label.
    done = dataset.set_label(clip_id, label, rev=-1 if rev is None else rev) if label != "bad" else False
    if not done:
        raise Http404
    label_filter = _filter(request.POST.get("filter", ""))
    stale = done == dataset.STALE
    if stale and already_done(dataset.get(clip_id), label):
        stale = False  # changed elsewhere, but to what was pressed: nothing to say "Not saved" about
    url = reverse("voice_dataset") + _qs(label=label_filter, before=_cursor(request.POST.get("before")),
                                         after=_cursor(request.POST.get("after")))
    if stale:  # nothing written: the page says so, at the row or (if it left the filter) above the list
        request.session[STALE_FLASH] = clip_id
        request.session[STALE_PRESSED] = label or "unset"
        return HttpResponseRedirect(f"{url}#c-{clip_id}" if dataset.matches(clip_id, label_filter)
                                    else f"{url}#vd-stale")
    near = _clip_id(request.POST.get("next", ""))
    if not dataset.matches(clip_id, label_filter) and near:
        clip_id = near
    return HttpResponseRedirect(f"{url}#c-{clip_id}")


# --- the page's label and Undo requests (fetch, JSON) -------------------------------------

LABEL_NAMES = {"true": "True wake", "false": "False wake", None: "Cleared"}


def _json_error(error, status, **extra):
    return JsonResponse({"error": error, **extra}, status=status)


def _deny(request):
    """403 for a request that isn't from a signed-in admin: ``signed_out`` when nobody is
    signed in, ``forbidden`` for a signed-in account that isn't an admin."""
    user = getattr(request, "user", None)
    signed_in = bool(user is not None and getattr(user, "is_authenticated", False))
    return _json_error("forbidden" if signed_in else "signed_out", 403)


def _dest(row):
    """The filter a clip is now under, for the page to pulse: its label, else Needs you or
    Unlabelled."""
    row = row or {}
    if row.get("label") in ("true", "false"):
        return row["label"]
    return dataset.AI_NEEDS_REVIEW if row.get("ai_decision") == dataset.AI_NEEDS_REVIEW else "unlabelled"


def _reply(request, snap, label_filter, status=200, **extra):
    """A JSON reply built from one :func:`voice.dataset._snapshot`: the clip's row as the
    page draws it, whether it stays in the filter, the counts and their ``seq``."""
    row = snap.get("row")
    tz = _tz()
    html = ""
    if row is not None:
        row = _row(dict(row), tz, _header_zone(tz))
        row["next_id"] = ""
        html = render_to_string("voice/_dataset_row.html", {"c": row, "label": label_filter},
                                request=request)
    return JsonResponse({
        **extra, "id": row and row["id"], "name": f"{row['at_name']} clip" if row else "",
        "stays": bool(snap.get("stays")), "dest": _dest(row), "counts": snap.get("counts"),
        "seq": snap.get("seq"), "row_html": html, "undo_seconds": dataset.UNDO_SECONDS,
        "rev": row and row.get("label_rev", 0),
    }, status=status)

def _label_reply(request, done, label_filter):
    label = done["row"].get("label")
    return _reply(request, done, label_filter, token=done["token"], label=label,
                  label_name=LABEL_NAMES.get(label, "Cleared"), replay=done.get("replay", False),
                  used=done.get("used", False))


@require_POST
def dataset_label_json(request, clip_id):
    """Label a clip from the page: the clip as it is now, the counts and an Undo token.

    ``req`` (32 hex digits, made by the page per press) makes a repeat harmless:
    the same request again is answered without labelling twice. ``rev`` is
    the clip revision the page drew: if the clip has changed since (or
    ``rev`` is missing), nothing is written and the reply is 409 ``stale``
    with the clip as it is now. Errors:
    403 ``signed_out`` / ``forbidden``, 404 ``deleted`` (no such clip, e.g.
    pruned to make room), 400 ``bad_label`` / ``bad_request``.
    """
    if not is_admin(request):
        return _deny(request)
    value = request.POST.get("label", "")
    if value not in ("true", "false", "unset"):
        return _json_error("bad_label", 400)
    label = None if value == "unset" else value
    label_filter = _filter(request.POST.get("filter", ""))
    rev = _rev(request.POST.get("rev"))
    try:
        done = dataset.label_undoable(clip_id, label, label_filter, req=request.POST.get("req"),
                                      rev=-1 if rev is None else rev)
    except ValueError:
        return _json_error("bad_request", 400)
    if done is None:
        return _json_error("deleted", 404, counts=dataset.counts(), seq=time.time_ns())
    if done.get("stale"):  # changed since the page drew it: nothing written
        return _reply(request, done, label_filter, status=409, error="stale")
    return _label_reply(request, done, label_filter)


@require_POST
def dataset_check_json(request, clip_id):
    """Did label request ``req`` reach the clip? For the page when a reply never came.

    ``applied``: true with the label's reply (token and all), else false with
    the clip as it is; that "no" is final when ``rev`` (the revision the press
    carried) is given (see :func:`voice.dataset.check`). 404 ``deleted``;
    403 as for labelling.
    """
    if not is_admin(request):
        return _deny(request)
    label_filter = _filter(request.POST.get("filter", ""))
    done = dataset.check(clip_id, request.POST.get("req"), label_filter, rev=_rev(request.POST.get("rev")))
    if done is None:
        return _json_error("deleted", 404, counts=dataset.counts(), seq=time.time_ns())
    if done["applied"] and done["token"]:
        return _label_reply(request, done, label_filter)
    if done["applied"]:  # saved, but its Undo has gone (spent or expired)
        return _reply(request, done, label_filter, applied=True, final=True)
    return _reply(request, done, label_filter, applied=False, final=done["final"], bumped=done["bumped"])


@require_POST
def dataset_restore_json(request):
    """Undo a label from the page (compare-and-set, see :func:`voice.dataset.restore`).

    409 ``changed``: the clip changed after the label, nothing was written;
    404 ``deleted``: the clip is gone; 410 ``expired``: used, older than
    :data:`voice.dataset.UNDO_SECONDS` or unknown; 403 as for labelling.
    """
    if not is_admin(request):
        return _deny(request)
    label_filter = _filter(request.POST.get("filter", ""))
    asked = _clip_id(request.POST.get("id"))
    done = dataset.restore(request.POST.get("token", ""), label_filter, clip_id=asked or None,
                           req=request.POST.get("req"))
    if done["result"] == dataset.EXPIRED:
        return _json_error("expired", 410, undo_seconds=dataset.UNDO_SECONDS)
    if done["result"] == dataset.DELETED:
        return _reply(request, done, label_filter, status=404, error="deleted")
    if done["result"] == dataset.CHANGED:
        return _reply(request, done, label_filter, status=409, error="changed")
    return _reply(request, done, label_filter)


@require_GET
def dataset_zip(request):
    _admin_only(request)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    response = StreamingHttpResponse(dataset.zip_stream(), content_type="application/zip")
    response["Content-Disposition"] = f'attachment; filename="wake-word-clips-{stamp}.zip"'
    return response


AI_RESULTS = {  # (words, red?)
    "running": ("A review is already running.", False),
    "nothing": ("Every clip is labelled or already reviewed.", False),
    "no_key": (ai_review.NO_KEY, True),
}


@require_POST
def dataset_ai_review(request):
    """Start reviewing the unlabelled clips with AI (in the background)."""
    _admin_only(request)
    result = ai_review.start()
    back = {k: v for k, v in (("label", request.POST.get("filter", "")),
                              ("ai", result if result != "started" else "")) if v}
    return HttpResponseRedirect(reverse("voice_dataset") + ("?" + urlencode(back) if back else ""))


@require_GET
def dataset_ai_review_json(request):
    """The review's progress for the page's poll: plain words and codes only (no exception
    text). A 403 (``signed_out``) tells the page to stop polling."""
    if not is_admin(request):
        return _deny(request)
    return JsonResponse(ai_review.status())


# --- conversations (the assistant's record) -------------------------------------------

CONVERSATIONS_PAGE = 50
STAY_NAMES = {"guest": "Guest stay", "admin": "Admin stay", "none": "Between stays",
              "unknown": "Stay unknown"}


def _conversation_row(row, tz, header=None, always=False):
    row["started_local"] = _local(row.get("started_at"), tz, header, always, row.get("started_at") or "")
    row["stay_name"] = STAY_NAMES.get(row.get("stay"), row.get("stay") or "")
    row["end_label"] = end_label(row.get("end_reason"))
    cfg = config.current()
    expires = conversations.expires_at(row, cfg.transcript_guest_days, cfg.transcript_days).isoformat()
    row["expires_local"] = _local(expires, tz, header, always, expires)
    return row


@require_GET
def conversations_page(request):
    _admin_only(request)
    page = _page(request)
    tz = _tz()
    header = _header_zone(tz)
    items = [_conversation_row(r, tz, header)
             for r in conversations.rows(CONVERSATIONS_PAGE, (page - 1) * CONVERSATIONS_PAGE)]
    total = conversations.count()
    cfg = config.current()
    return render(request, "voice/settings_conversations.html", {
        "active": "voice", "items": items, "total": total, "page": page,
        "prev_page": page - 1 if page > 1 else None,
        "next_page": page + 1 if page * CONVERSATIONS_PAGE < total else None,
        "cfg": cfg, "tz_note": tz_note(tz),
    })


# The assistant's own tools (assistant.END_TOOL, assistant.OFF_TOOL), in words: (done, couldn't).
OWN_TOOLS = {"end_conversation": ("Ended the conversation", "Couldn't end the conversation"),
             "turn_off_assistant": ("Turned the voice assistant off", "Couldn't turn the voice assistant off")}


def tool_words(tool):
    """A tool call in a conversation's record as a sentence: "Used fireplace on (level 3)",
    "Ended the conversation", "Couldn't use fireplace on (level 3)"."""
    name, ok = tool.get("name") or "", bool(tool.get("ok"))
    if name in OWN_TOOLS:
        return OWN_TOOLS[name][0 if ok else 1]
    args = tool.get("args")
    what = " ".join(name.replace("_", " ").split()) or "a tool"
    if args is None:
        what += " (arguments it couldn't read)"
    elif isinstance(args, dict) and args:
        what += " (" + ", ".join(f"{' '.join(str(k).replace('_', ' ').split())} {v}" for k, v in args.items()) + ")"
    return ("Used " if ok else "Couldn't use ") + what


# Why a tool call failed, in plain words, from the error the assistant recorded (assistant._call,
# _switch_off, _run_tool). The raw text goes only in the page's "Details for support".
TOOL_TROUBLE = (("the hub refused", "the hub said no"),
                ("unavailable", "the hub didn't answer"),
                ("the tool is unavailable", "the hub didn't answer"),
                ("no tools are available", "this screen has no tools"),
                ("this conversation has ended", "the conversation had already ended"),
                ("the arguments were not valid", "the assistant's request was garbled"))


def tool_trouble(tool):
    """A failed tool call: (plain words, the raw text for support). Unknown errors read "Didn't
    work" and are logged by the tool's name only: an error can carry a request's data, which stays
    in the admin-only Details for support, never in the log."""
    error = str(tool.get("error") or "")
    why = next((words for start, words in TOOL_TROUBLE if error.startswith(start)), None)
    if why is None and error:
        name = re.sub(r"[^A-Za-z0-9_.-]", "?", str(tool.get("name") or "?"))[:40]
        log.info("conversation page: a %s error has no plain words (%d characters; see Details for support)", name, len(error))
    raw = json.dumps({k: tool.get(k) for k in ("name", "args", "error") if k in tool}, default=str, ensure_ascii=False)
    return ("Didn't work: " + why) if why else "Didn't work", raw


@require_GET
def conversation_page(request, conversation_id):
    _admin_only(request)
    rec = conversations.get(conversation_id)
    if rec is None:
        raise Http404
    tz = _tz()
    # One conversation, no page-wide note: every time carries its zone.
    rec = _conversation_row(rec, tz, always=True)
    for turn in rec["turns"]:
        turn["at_local"] = _local(turn.get("at"), tz, always=True, default=turn.get("at") or "")
        for tool in turn.get("tools") or ():
            tool["words"] = tool_words(tool)
            if not tool.get("ok"):
                tool["trouble"], tool["raw"] = tool_trouble(tool)
    return render(request, "voice/settings_conversation.html", {"active": "voice", "c": rec})