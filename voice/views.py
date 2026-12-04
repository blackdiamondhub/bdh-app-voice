"""Settings → Voice (screens and detections) and Settings → Wake-word clips (admins only)."""
import re
from datetime import datetime, timezone
from urllib.parse import urlencode

from bdh_sdk.auth import is_admin
from django.http import FileResponse, Http404, HttpResponseRedirect, JsonResponse, StreamingHttpResponse
from django.shortcuts import render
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


@require_GET
def dataset_page(request):
    _admin_only(request)
    label = request.GET.get("label", "")
    if label not in dict(FILTERS):
        label = ""
    page = _page(request)
    tz = _tz()
    header = _header_zone(tz)
    cfg = config.current()
    items = []
    for row in dataset.rows(label, PAGE_SIZE, (page - 1) * PAGE_SIZE):
        row["at_local"] = _local(row["at"], tz, header, default=row.get("at") or "")
        row["auto_name"] = AUTO_NAMES.get(row["auto_label"], row["auto_label"] or "")
        row["word_label"] = WAKE_WORDS.get(row["word"], ("", row["word"] or ""))[1]
        row["reason_text"] = reason_text(row)
        items.append(row)
    total = dataset.count(label)
    return render(request, "voice/settings_dataset.html", {
        "active": "voice", "items": items, "label": label, "filters": FILTERS,
        "counts": dataset.counts(), "total": total, "page": page,
        "prev_page": page - 1 if page > 1 else None,
        "next_page": page + 1 if page * PAGE_SIZE < total else None,
        "cfg": cfg, "tz_note": tz_note(tz),
        "word_label": WAKE_WORDS.get(cfg.word, ("", ai_review.WAKE_PHRASE))[1],
        "pct": {"collect": round(cfg.collect_threshold * 100), "wake": round(cfg.threshold * 100)},
        "ai": ai_review.status(), "ai_result": AI_RESULTS.get(request.GET.get("ai", "")),
        "speech_key_set": bool(config.speech_key()),
    })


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
    back = {k: v for k, v in (("label", request.POST.get("filter", "")),
                              ("page", request.POST.get("page", ""))) if v}
    url = reverse("voice_dataset") + ("?" + urlencode(back) if back else "")
    return HttpResponseRedirect(f"{url}#c-{clip_id}")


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