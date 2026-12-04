"""Settings → Voice (screens and detections) and Settings → Wake-word clips (admins only)."""
import re
from datetime import datetime, timezone
from urllib.parse import urlencode

from bdh_sdk.auth import is_admin
from django.http import FileResponse, Http404, HttpResponseRedirect, JsonResponse, StreamingHttpResponse
from django.shortcuts import render
from django.template.loader import render_to_string
from django.urls import reverse
from django.utils import timezone as dj_timezone
from django.views.decorators.http import require_GET, require_POST

from . import ai_review, clips, config, conversations, dataset
from .detector import WAKE_WORDS
from .listen import screens


def _admin_only(request):
    if not is_admin(request):
        raise Http404


def _now():
    return datetime.now(timezone.utc)


def _tz():
    """The hub's time zone (Settings → Location), else the site's default.

    The SDK answers ``datetime.timezone.utc`` when the hub has no (known) zone; a hub
    set to UTC gives ``ZoneInfo("UTC")``, which is kept.
    """
    try:
        from bdh_sdk.location import tzinfo

        tz = tzinfo()
    except Exception:
        tz = None
    if tz is None or tz is timezone.utc:
        tz = dj_timezone.get_default_timezone()
    return tz


def _fmt(when):
    hour = when.hour % 12 or 12
    return f"{when:%b} {when.day}, {hour}:{when:%M:%S} {'AM' if when.hour < 12 else 'PM'}"


def _offset(when):
    """``UTC-8``, ``UTC+5:30`` or ``UTC``: an aware datetime's offset from UTC."""
    minutes = round(when.utcoffset().total_seconds() / 60)
    if not minutes:
        return "UTC"
    sign, minutes = ("-" if minutes < 0 else "+"), abs(minutes)
    return f"UTC{sign}{minutes // 60}" + (f":{minutes % 60:02d}" if minutes % 60 else "")


def _zone(when):
    """The zone's short name at ``when`` ("PST", "MST"), or its offset when it has none ("-03")."""
    name = when.tzname() or ""
    return name if re.search(r"[A-Za-z]", name) else _offset(when)


def tz_note(tz, at=None):
    """"Times are PST (UTC-8).": the zone the page's times are in, as of ``at`` (now)."""
    when = (at or _now()).astimezone(tz)
    zone, offset = _zone(when), _offset(when)
    if offset == "UTC" or zone == offset:
        return f"Times are {offset}."
    return f"Times are {zone} ({offset})."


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
    try:
        return max(1, int(request.GET.get("page") or 1))
    except ValueError:
        return 1


def _shift(request):
    """Clips the page removed in place since it loaded (labelled out of the filter): the
    next page starts that many earlier, so none is skipped."""
    try:
        return max(0, int(request.GET.get("shift") or 0))
    except ValueError:
        return 0


def _short(iso, tz):
    """"8:20 PM": the clip's time of day, to name it in the Undo bar and button labels."""
    try:
        when = datetime.fromisoformat(iso).astimezone(tz)
    except (TypeError, ValueError):
        return ""
    return f"{when.hour % 12 or 12}:{when:%M} {'AM' if when.hour < 12 else 'PM'}"


def _row(row, tz, header):
    """An index row with what the page's row template shows."""
    row["at_local"] = _local(row["at"], tz, header, default=row.get("at") or "")
    row["at_short"] = _short(row["at"], tz)
    row["auto_name"] = AUTO_NAMES.get(row["auto_label"], row["auto_label"] or "")
    row["word_label"] = WAKE_WORDS.get(row["word"], ("", row["word"] or ""))[1]
    row["reason_text"] = reason_text(row)
    return row


def _filter(value):
    return value if value in dict(FILTERS) else ""


@require_GET
def dataset_page(request):
    _admin_only(request)
    label = _filter(request.GET.get("label", ""))
    page = _page(request)
    tz = _tz()
    header = _header_zone(tz)
    cfg = config.current()
    offset = max(0, (page - 1) * PAGE_SIZE - _shift(request))
    items = [_row(row, tz, header) for row in dataset.rows(label, PAGE_SIZE, offset)]
    # Without JS a label reloads the page: it goes back to the next row when the clip leaves
    # the filter (the previous one for the last row).
    for i, row in enumerate(items):
        near = items[i + 1] if i + 1 < len(items) else (items[i - 1] if i else None)
        row["next_id"] = near["id"] if near else ""
    total = dataset.count(label)
    counts = dataset.counts()
    return render(request, "voice/settings_dataset.html", {
        "active": "voice", "items": items, "label": label, "filters": FILTERS,
        "chips": [(key, name, counts.get(key or "all", 0)) for key, name in FILTERS],
        "counts": counts, "total": total, "page": page,
        "prev_page": page - 1 if page > 1 else None,
        "next_page": page + 1 if offset + PAGE_SIZE < total else None,
        "empty_text": EMPTY_TEXT.get(label, EMPTY_TEXT[""]), "shift": _shift(request),
        "cfg": cfg, "tz_note": tz_note(tz),
        "word_label": WAKE_WORDS.get(cfg.word, ("", ai_review.WAKE_PHRASE))[1],
        "pct": {"collect": round(cfg.collect_threshold * 100), "wake": round(cfg.threshold * 100)},
        "ai": ai_review.status(), "ai_result": AI_RESULTS.get(request.GET.get("ai", "")),
        "speech_key_set": bool(config.speech_key()),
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
    _admin_only(request)
    value = request.POST.get("label", "")
    label = {"true": "true", "false": "false", "": None, "unset": None}.get(value, "bad")
    if label == "bad" or not dataset.set_label(clip_id, label):
        raise Http404
    label_filter = _filter(request.POST.get("filter", ""))
    back = {k: v for k, v in (("label", label_filter),
                              ("page", request.POST.get("page", ""))) if v}
    url = reverse("voice_dataset") + ("?" + urlencode(back) if back else "")
    # Back to the clip if it's still listed, else to the row that took its place.
    near = request.POST.get("next", "")
    if not dataset.matches(clip_id, label_filter) and dataset.CLIP_ID.match(near):
        clip_id = near
    return HttpResponseRedirect(f"{url}#c-{clip_id}")


# --- the page's label and Undo requests (fetch, JSON) -------------------------------------

LABEL_NAMES = {"true": "True wake", "false": "False wake", None: "Cleared"}


def _json_error(error, status, **extra):
    return JsonResponse({"error": error, **extra}, status=status)


def _row_html(request, clip_id, label_filter):
    """The clip's table row as the page draws it (or "" if it's gone)."""
    row = dataset.get(clip_id)
    if row is None:
        return ""
    tz = _tz()
    row = _row(row, tz, _header_zone(tz))
    row["next_id"] = ""
    return render_to_string("voice/_dataset_row.html", {"c": row, "label": label_filter, "page": ""},
                            request=request)


def _dest(clip_id):
    """The filter a clip is now under, for the page to pulse: its label, else Needs you or
    Unlabelled."""
    row = dataset.get(clip_id) or {}
    if row.get("label") in ("true", "false"):
        return row["label"]
    return dataset.AI_NEEDS_REVIEW if row.get("ai_decision") == dataset.AI_NEEDS_REVIEW else "unlabelled"


@require_POST
def dataset_label_json(request, clip_id):
    """Label a clip from the page: the result, the new counts and an Undo token.

    Errors are told apart for the page: 403 ``signed_out`` (not a signed-in
    admin), 404 ``deleted`` (no such clip, e.g. pruned to make room) and 400
    ``bad_label``.
    """
    if not is_admin(request):
        return _json_error("signed_out", 403)
    value = request.POST.get("label", "")
    if value not in ("true", "false", "unset"):
        return _json_error("bad_label", 400)
    label = None if value == "unset" else value
    label_filter = _filter(request.POST.get("filter", ""))
    token = dataset.set_label_undoable(clip_id, label)
    if token is None:
        return _json_error("deleted", 404, counts=dataset.counts())
    tz = _tz()
    row = dataset.get(clip_id) or {}
    return JsonResponse({
        "token": token, "label": label, "label_name": LABEL_NAMES[label],
        "name": f"{_short(row.get('at'), tz)} clip".strip(),
        "stays": dataset.matches(clip_id, label_filter), "dest": _dest(clip_id),
        "counts": dataset.counts(), "row_html": _row_html(request, clip_id, label_filter),
    })


@require_POST
def dataset_restore_json(request):
    """Undo a label from the page (compare-and-set, see :func:`voice.dataset.restore`).

    409 ``changed``: the clip changed after the label, nothing was written;
    404 ``deleted``; 410 ``expired`` (used, too old or unknown); 403 ``signed_out``.
    """
    if not is_admin(request):
        return _json_error("signed_out", 403)
    result, clip_id = dataset.restore(request.POST.get("token", ""))
    label_filter = _filter(request.POST.get("filter", ""))
    if result == dataset.EXPIRED:
        return _json_error("expired", 410)
    if result == dataset.DELETED:
        return _json_error("deleted", 404, counts=dataset.counts())
    if result == dataset.CHANGED:
        return _json_error("changed", 409, counts=dataset.counts())
    return JsonResponse({
        "id": clip_id, "dest": _dest(clip_id), "counts": dataset.counts(),
        "stays": dataset.matches(clip_id, label_filter),
        "row_html": _row_html(request, clip_id, label_filter),
    })


@require_GET
def dataset_zip(request):
    _admin_only(request)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    response = StreamingHttpResponse(dataset.zip_stream(), content_type="application/zip")
    response["Content-Disposition"] = f'attachment; filename="wake-word-clips-{stamp}.zip"'
    return response


AI_RESULTS = {
    "running": "A review is already running.",
    "nothing": "Every clip is labelled or already reviewed.",
    "no_key": "Set the Azure Speech key in the Voice settings first.",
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
    _admin_only(request)
    return JsonResponse(ai_review.status())


# --- conversations (the assistant's record) -------------------------------------------

CONVERSATIONS_PAGE = 50
STAY_NAMES = {"guest": "Guest stay", "admin": "Admin stay", "none": "Between stays",
              "unknown": "Stay unknown"}


def _conversation_row(row, tz, header=None, always=False):
    row["started_local"] = _local(row.get("started_at"), tz, header, always, row.get("started_at") or "")
    row["stay_name"] = STAY_NAMES.get(row.get("stay"), row.get("stay") or "")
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
    return render(request, "voice/settings_conversation.html", {"active": "voice", "c": rec})