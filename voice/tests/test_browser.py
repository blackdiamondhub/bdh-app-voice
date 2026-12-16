"""The wake-word clips page in a real browser: labelling a "Needs you" clip and Undo (#26).

Set ``VD_SHOTS`` to a directory to also save the screenshots bdh-ux reviews
(kiosk 1920x1080 and phone 390x844), from fixture clips only.
"""
import copy
import importlib.util
import itertools
import json
import os
import pathlib
import threading
import time
from unittest.mock import patch

from django.conf import settings
from django.contrib.auth.models import User
from django.contrib.staticfiles.testing import StaticLiveServerTestCase
from django.test import override_settings, tag
from django.urls import reverse

from voice import ai_review, clips, config, dataset, views
from voice.tests.test_ai_review import SURE_WAKE
from voice.tests.test_voice import _DataDir, add_row, hub_zone, silence

SHOTS = os.environ.get("VD_SHOTS")
# Each test signs in under its own session cookie name, so nothing left over from an earlier test
# (a request or reply from its page, still in flight while the database is flushed) can read,
# replace or delete this test's sign-in.
_COOKIE_NAMES = (f"vd_session_{n}" for n in itertools.count(1))
NO_WORDS = {"wake": False, "confidence": None, "heard": "", "intelligible": False}
CLOSE = {"wake": False, "confidence": 0.62, "heard": "Hey Jennifer, turn it up.", "intelligible": True}
NOW = "2026-12-05T05:00:00+00:00"  # Dec 4, 9 PM Pacific
FIRST = "20261205T032028-aac0ae3d"  # newest Needs-you clip: today, 7:20 PM Pacific
SECOND = "20261204T021500-bbbbbbbb"  # yesterday, 6:15 PM
THIRD = "20261201T010500-cccccccc"  # Mon, Nov 30, 5:05 PM
LABELLED = "20261130T000100-dddddddd"  # the AI's True wake
REAL = "20261204T180512-eeeeeeee"  # real-length data (test_the_table_fits_its_card_at_every_width)

# The element that scrolls the page (the hub scrolls <body> or a box, not always the window).
SC = ("var sc = (function () { for (var n = document.getElementById('vd-pad').parentElement; n; n = n.parentElement) {"
      " var o = getComputedStyle(n).overflowY; if ((o === 'auto' || o === 'scroll') && n.scrollHeight > n.clientHeight)"
      " return n; } return document.scrollingElement; })();")

# The page gives a request 8 s; in tests that wait for it to give up, 1.5 s. Test-only: the shipped
# page has no knob for it.
SHORT_TIMEOUT = """
(function () {
    var st = window.setTimeout;
    window.setTimeout = function (f, ms) {
        var rest = Array.prototype.slice.call(arguments, 2);
        return st.apply(window, [f, ms === 8000 ? 1500 : ms].concat(rest));
    };
})();
"""

# Lets a test drop or stall the reply to a label request after the server has carried it out.
LOSE_REPLY = SHORT_TIMEOUT + """
(function () {
    var real = window.fetch;
    window.fetch = function (url) {
        var mode = window.vdLose;
        if (window.vdCheck && String(url).indexOf('/check.json') >= 0) {
            // The status check is refused: a CSRF-style 403 (not JSON), or the app's signed_out.
            var json = window.vdCheck === 'signed_out';
            window.vdCheck = null;
            return Promise.resolve(new Response(json ? '{"error": "signed_out"}' : 'Forbidden', {status: 403,
                headers: {'Content-Type': json ? 'application/json' : 'text/html'}}));
        }
        if (!mode || String(url).indexOf('/label.json') < 0) return real.apply(this, arguments);
        window.vdLose = null;
        return real.apply(this, arguments).then(function () {
            if (mode === 'drop') throw new TypeError('Failed to fetch');
            // 'stall': the headers arrive, then part of the body, then nothing.
            var body = new ReadableStream({start: function (c) { c.enqueue(new TextEncoder().encode('{"id": "')); }});
            return new Response(body, {status: 200, headers: {'Content-Type': 'application/json'}});
        });
    };
})();
"""


# The page as the hub shows it: in the hub's frame, served by the app's own runtime, whose layout
# (bdh_sdk/runtime/templates: base.html and hub_settings/_layout.html, .hst-embedded) has no section
# nav and one column. The test server renders the hub's own layout instead, with its 290 px nav, so
# the card was a different width from the real one below 1230 px. See ClipsReviewBrowserTests.in_the_hub.
RUNTIME = pathlib.Path(importlib.util.find_spec("bdh_sdk.runtime").submodule_search_locations[0])


def card_width(width):
    """The clips card's inner width in the hub's frame, ``width`` CSS px wide (the frame is as wide as
    the window). Measured on Mercer Island, 2026-12-05, /apps/voice/voice/dataset/ in Chromium at
    390-1920 px: the frame equals the window, and the card is width - 50 up to 760 px, then
    min(898, width - 58)."""
    return width - 50 if width <= 760 else min(898, width - 58)


# Whether the clips table fits: anything in it past the card's inner edges, a control past its row
# or past the window, a button whose words wrap or spill out of it, sideways scrolling.
FITS = """
function name(e) {
    return (e.id ? '#' + e.id : e.tagName.toLowerCase() + '.' + String(e.className && e.className.baseVal !== undefined
            ? e.className.baseVal : e.className).trim().split(/\\s+/).join('.'));
}
function past(r, l, rt) { return r.right > rt + 0.5 || r.left < l - 0.5; }
function shown(r) { return r.width > 0 && r.height > 0; }
var card = document.querySelector('.vd-wrap'), c = card.getBoundingClientRect();
var left = c.left + card.clientLeft, right = left + card.clientWidth, vw = document.documentElement.clientWidth;
var out = [], wrapped = [];
document.querySelectorAll('.vd-tbl, .vd-tbl *').forEach(function (e) {
    var r = e.getBoundingClientRect();
    if (shown(r) && past(r, left, right))
        out.push('card: ' + name(e) + ' ' + Math.round(r.left) + '-' + Math.round(r.right) + ' (card ' + Math.round(left) + '-' + Math.round(right) + ')');
});
document.querySelectorAll('.vd-tbl tr.vd-row').forEach(function (row) {
    var rr = row.getBoundingClientRect();
    row.querySelectorAll('button, audio, a, .vd-err').forEach(function (e) {
        var r = e.getBoundingClientRect();
        if (shown(r) && past(r, rr.left, rr.right))
            out.push('row: ' + name(e) + ' ' + Math.round(r.left) + '-' + Math.round(r.right) + ' (row ' + Math.round(rr.left) + '-' + Math.round(rr.right) + ')');
    });
});
document.querySelectorAll('.hst-main button, .hst-main a, .hst-main audio, .hst-main input, .hst-main select').forEach(function (e) {
    var r = e.getBoundingClientRect();
    if (shown(r) && past(r, 0, vw)) out.push('window: ' + name(e) + ' ' + Math.round(r.left) + '-' + Math.round(r.right) + ' (window 0-' + vw + ')');
});
var buttons = 0;
document.querySelectorAll('.vd-tbl button').forEach(function (b) {
    var br = b.getBoundingClientRect();
    if (!shown(br)) return;
    buttons++;
    var walk = document.createTreeWalker(b, NodeFilter.SHOW_TEXT), t;
    while ((t = walk.nextNode())) {
        if (!t.textContent.trim()) continue;
        var rg = document.createRange(); rg.selectNodeContents(t);
        var rs = [].filter.call(rg.getClientRects(), shown);
        if (rs.length > 1) wrapped.push(name(b) + ' "' + b.textContent.trim() + '" on ' + rs.length + ' lines');
        rs.forEach(function (r) {
            if (past(r, br.left, br.right)) wrapped.push(name(b) + ' "' + b.textContent.trim() + '" spills out of its button');
        });
    }
});
var sc = document.scrollingElement;
return {card: card.clientWidth, scroll: card.scrollWidth - card.clientWidth, page: sc.scrollWidth - sc.clientWidth,
        out: out.slice(0, 3), n: out.length, wrapped: wrapped.slice(0, 3), nw: wrapped.length, buttons: buttons,
        three: document.querySelectorAll('.vd-tbl .vd-acts.three').length,
        hide: [].filter.call(document.querySelectorAll('.vd-tbl .vd-hide'), function (b) { return b.offsetWidth; }).length,
        runtime: !!document.querySelector('.hst.hst-embedded') && !document.querySelector('.hst-nav'),
        cols: [].map.call(document.querySelectorAll('.vd-tbl thead th'), function (h) { return Math.round(h.getBoundingClientRect().width); })};
"""

# Whether everything on the page stays inside what holds it: each element and each line of text
# inside every card (.hst-card, the Undo bar) and every box that clips (overflow other than
# visible) it sits in, and inside the window. A control can be cut off by its card without the page
# scrolling sideways, so the page's scroll width alone doesn't show it.
CONTAINED = """
function name(e) {
    return (e.id ? '#' + e.id : e.tagName.toLowerCase() + '.' + String(e.className && e.className.baseVal !== undefined
            ? e.className.baseVal : e.className).trim().split(/\\s+/).join('.'));
}
function shown(r) { return r.width > 0.5 && r.height > 0.5; }
var main = document.querySelector('.hst-main') || document.body, vw = document.documentElement.clientWidth;
var holders = new Map();
function holdersOf(e) {  // the cards and clipping boxes around e, inside the page's main column
    if (holders.has(e)) return holders.get(e);
    var list = [];
    if (e !== main && e.parentElement) {
        var p = e.parentElement, cs = getComputedStyle(p);
        list = holdersOf(p).slice();
        if (p !== main && (p.classList.contains('hst-card') || p.classList.contains('vd-snack') || cs.overflowX !== 'visible'))
            list.push(p);
    }
    holders.set(e, list);
    return list;
}
function inner(h) {
    var r = h.getBoundingClientRect(), l = r.left + h.clientLeft;
    return {l: l, r: l + h.clientWidth};
}
var out = [], n = 0;
function check(what, r, e) {
    if (!shown(r)) return;
    if (r.left < -0.5 || r.right > vw + 0.5) {
        n++; if (out.length < 4) out.push('window: ' + what + ' ' + Math.round(r.left) + '-' + Math.round(r.right) + ' (window 0-' + vw + ')');
    }
    holdersOf(e).forEach(function (h) {
        var b = inner(h);
        if (r.left < b.l - 0.5 || r.right > b.r + 0.5) {
            n++; if (out.length < 4) out.push(name(h) + ': ' + what + ' ' + Math.round(r.left) + '-' + Math.round(r.right) + ' (' + name(h) + ' ' + Math.round(b.l) + '-' + Math.round(b.r) + ')');
        }
    });
}
function skip(e) {  // not shown, or on purpose outside the flow: screen-reader text, a leaving row
    return !e.getClientRects().length || getComputedStyle(e).visibility === 'hidden' || e.closest('.vd-sr, tr.out, tr.vd-shut, tr.coming, [aria-hidden="true"]');
}
var all = main.querySelectorAll('*'), controls = 0;
for (var i = 0; i < all.length; i++) {
    var e = all[i];
    if (skip(e)) continue;
    if (e.matches('button, a, audio, input:not([type=hidden]), select')) controls++;
    check(name(e), e.getBoundingClientRect(), e);
}
var walk = document.createTreeWalker(main, NodeFilter.SHOW_TEXT), t;
while ((t = walk.nextNode())) {
    if (!t.data.trim() || !t.parentElement || skip(t.parentElement)) continue;
    // Text cut off on purpose, with an ellipsis (a long display name): its box is checked, not the
    // letters it hides.
    var pcs = getComputedStyle(t.parentElement);
    if (pcs.textOverflow === 'ellipsis' && pcs.overflowX !== 'visible') continue;
    var rg = document.createRange(); rg.selectNodeContents(t);
    [].forEach.call(rg.getClientRects(), function (r) { check('text "' + t.data.trim().slice(0, 24) + '"', r, t.parentElement); });
}
return {n: n, out: out, controls: controls};
"""

# Whether ordinary words stay whole: in the short columns (time, room and IP, score, woke,
# suggested) and the AI card (plain words only, never a service's raw text) every word is on one
# line, and no line starts with punctuation; in free text (what was said, what the AI heard) only a
# word longer than 20 letters may break.
_WORDS = """
function shown(r) { return r.width > 0.5 && r.height > 0.5; }
var bad = [], n = 0, words = 0;
function words_in(el, freeText) {
    var walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT), t, prevTop = null, prevTok = null;
    while ((t = walk.nextNode())) {
        if (!t.parentElement || !t.parentElement.getClientRects().length) continue;
        var re = /\\S+/g, m;
        while ((m = re.exec(t.data))) {
            var rg = document.createRange(); rg.setStart(t, m.index); rg.setEnd(t, m.index + m[0].length);
            var tops = [];
            [].forEach.call(rg.getClientRects(), function (r) {
                if (shown(r) && !tops.some(function (y) { return Math.abs(y - r.top) < 2; })) tops.push(r.top);
            });
            if (!tops.length) continue;
            words++;
            var why = null;
            if (tops.length > 1 && !(freeText && m[0].length > 20)) why = 'on ' + tops.length + ' lines';
            else if (!freeText && /^[\\u00b7,.;:!?)\\]\\u201d\\u2019%]/.test(m[0]) && (prevTop === null || Math.abs(prevTop - tops[0]) > 2))
                why = 'starts a line';
            // A separator never ends a line (UpstairsGue… · / 192.168.10.195): it goes with what follows.
            if (!why && prevTok !== null && /\\u00b7$/.test(prevTok) && Math.abs(prevTop - tops[0]) > 2) why = 'follows a line ending in ' + JSON.stringify(prevTok);
            if (why) { n++; if (bad.length < 4) bad.push('"' + m[0] + '" ' + why + ' in ' + el.className); }
            prevTop = tops[tops.length - 1]; prevTok = m[0];
        }
    }
}
document.querySelectorAll('.vd-tbl td.vd-when, .vd-tbl td.vd-score, .vd-tbl td.vd-woke, .vd-tbl td.vd-sug').forEach(function (c) { words_in(c, false); });
document.querySelectorAll('.vd-ai .txt').forEach(function (c) { words_in(c, false); });  // plain words only
document.querySelectorAll('.vd-tbl td.vd-tx, .vd-tbl .vd-state').forEach(function (c) { words_in(c, true); });
// Pairs (a number and its unit, a time zone, the wake word, a date) in the short columns and the note under the title.
var pairs = [], np = 0;
document.querySelectorAll('.vd-tbl td.vd-when, .vd-tbl td.vd-score, .vd-tbl td.vd-woke, .hst-main .hst-head p').forEach(function (c) { np += pairs_in(c, pairs); });
return {n: n, bad: bad, words: words, np: np, pairs: pairs};
"""

# WORDS (with PAIRS) is put together after PAIRS, below.

# Keeps the Undo bar open (it closes after 6 s) while a test changes the window's size.
HOLD_SNACK = """
(function () {
    var st = window.setTimeout;
    window.setTimeout = function (fn, ms) {
        return st.apply(window, [fn, ms === 6000 ? 600000 : ms].concat([].slice.call(arguments, 2)));
    };
})();
"""
REAL_AI = "20261203T190233-ffffffff"  # real-length data, labelled by the AI (three buttons)
# Displays with long names (listen.py keeps up to 64 letters of a display's name): the reviewer's
# 27-letter one, 64 letters with spaces (labelled by the AI) and 64 letters with none.
NAMED = "20261204T171101-a1a1a1a1"
NAMED_AI = "20261203T171202-b2b2b2b2"
NAMED_LONG = "20261204T161303-c3c3c3c3"
NAME_27 = "UpstairsGuestBedroomDisplay"
NAME_64 = "Upstairs guest bedroom display, by the window over the back yard"
NAME_64_UNBROKEN = "UpstairsGuestBedroomDisplayByTheWindowOverlookingTheBackGardenXY"
assert len(NAME_27) == 27 and len(NAME_64) == len(NAME_64_UNBROKEN) == 64
# Whether each display name shows whole or stops with an ellipsis, with the whole name as its
# tooltip, and how many are cut short.
NAMES = """
var out = {names: 0, cut: 0, bad: []};
document.querySelectorAll('.vd-tbl .vd-scr').forEach(function (s) {
    if (!s.getClientRects().length || s.closest('tr.out, tr.vd-shut, tr.coming')) return;
    out.names++;
    if (s.scrollWidth > s.clientWidth + 0.5) out.cut++;
    if (s.getAttribute('title') !== s.textContent) out.bad.push(s.textContent.slice(0, 24) + ' (title "' + s.getAttribute('title') + '")');
});
return out;
"""
STARTED = "2026-12-05T04:00:00+00:00"


def run_status(running=True, done=1, total=4, pending=3, applied=0, needs_review=1, kinds=None, skipped=None,
               stop_kind=None, paused=False, wait_seconds=None, interrupted=False, started_at=STARTED):
    """ai_review.status() as the server would give it for a run like this."""
    kinds = dict(kinds or {})
    out = {"running": running, "interrupted": interrupted, "started_at": started_at,
           "finished_at": None if running else "2026-12-05T04:05:00+00:00", "total": total, "done": done,
           "applied": applied, "needs_review": needs_review, "not_checked": sum(kinds.values()), "kinds": kinds,
           "skipped": dict(skipped or {}), "stop_kind": stop_kind, "paused": paused, "wait_seconds": wait_seconds}
    out["message"] = ai_review.describe(out)
    out["summary"] = ai_review.summary(out)
    out["pending"] = pending
    return out


# The AI card's longest message: stopped, five kinds (three and "2 · Other reasons"), the longest
# advice, both kinds of skipped clip.
LONGEST = dict(kinds={ai_review.UNREACHABLE: 14, ai_review.UNEXPECTED: 12, ai_review.REFUSED: 11,
                      ai_review.SERVICE: 1, ai_review.KEY: 1},
               skipped={ai_review.CLIP_GONE: 12, ai_review.CLIP_DAMAGED: 13}, stop_kind=ai_review.UNREACHABLE,
               done=88, total=120, applied=37, needs_review=12)
OFFLINE = ("Can't get the review's progress right now. It may still be running; this page catches up when "
           "the Voice app answers.")
# Lets a test fail the AI card's poll ('down': no answer; '502': the hub's proxy; 'empty': a 200 with
# {}) and count it. With window.vdHold set, each poll is held in window.vdHeld until the test
# settles it with vdRelease(i, how): 'real' (the server's reply), 'down', or {status, body}. A held
# poll ignores its abort signal, like a reply already on its way.
POLL_STUB = """
(function () {
    var real = window.fetch;
    window.vdPolls = 0;
    window.vdHeld = [];
    window.vdRelease = function (i, how) {
        var h = window.vdHeld[i];
        if (how === 'real') real(h.url, {credentials: 'same-origin', cache: 'no-store'}).then(h.resolve, h.reject);
        else if (how === 'down') h.reject(new TypeError('Failed to fetch'));
        else h.resolve(new Response(how.body, {status: how.status, headers: {'Content-Type': 'application/json'}}));
    };
    window.fetch = function (url) {
        if (String(url).indexOf('ai-review.json') >= 0) {
            window.vdPolls++;
            if (window.vdPollFail === 'down') return Promise.reject(new TypeError('Failed to fetch'));
            if (window.vdPollFail === '502') return Promise.resolve(new Response('Bad gateway', {status: 502}));
            if (window.vdPollFail === 'empty') {
                return Promise.resolve(new Response('{}', {status: 200, headers: {'Content-Type': 'application/json'}}));
            }
            if (window.vdHold) {
                return new Promise(function (resolve, reject) {
                    window.vdHeld.push({url: url, resolve: resolve, reject: reject});
                });
            }
        }
        return real.apply(this, arguments);
    };
})();
"""


def real_length_clips():
    """Clips like Mercer Island's (b14 escaped with these): an end reason (max_seconds, shown as
    "time limit"), six turns, the display's IP as its name, a long transcript, a word longer than a
    column. One needs you, one the AI labelled (Confirm, the other label and Clear)."""
    transcript = ("Can you show me the seasonal pies available at Pagliacci? Okay, that's how you do it. "
                  "UW is better than Harvard for physics and computer science. "
                  "Pneumonoultramicroscopicsilicovolcanoconiosis.")
    add_row(REAL, "2026-12-04T18:05:12+00:00", fired=1, end_reason="max_seconds", user_turns=6, replies=6,
            screen="192.168.1.99", ip="192.168.1.99", word="hey_juniper", score=0.8, transcript=transcript)
    dataset.set_ai_verdict(REAL, CLOSE, ai_review.MODEL, None, dataset.AI_NEEDS_REVIEW, "close")
    add_row(REAL_AI, "2026-12-03T19:02:33+00:00", fired=1, end_reason="max_seconds", user_turns=6, replies=6,
            screen="192.168.1.99", ip="192.168.1.99", word="hey_juniper", score=0.93, transcript=transcript)
    dataset.set_ai_verdict(REAL_AI, SURE_WAKE, ai_review.MODEL, "true", dataset.AI_APPLIED)
    # Named displays: their names must not widen the table (b15 before round 3: 61-72 px too wide).
    for clip_id, at, name in ((NAMED, "2026-12-04T17:11:01+00:00", NAME_27),
                              (NAMED_AI, "2026-12-03T17:12:02+00:00", NAME_64),
                              (NAMED_LONG, "2026-12-04T16:13:03+00:00", NAME_64_UNBROKEN)):
        add_row(clip_id, at, fired=1, end_reason="max_seconds", user_turns=6, replies=6, screen=name,
                ip="192.168.10.195", word="hey_juniper", score=0.81, transcript=transcript)
        if clip_id == NAMED_AI:
            dataset.set_ai_verdict(clip_id, SURE_WAKE, ai_review.MODEL, "true", dataset.AI_APPLIED)
        else:
            dataset.set_ai_verdict(clip_id, CLOSE, ai_review.MODEL, None, dataset.AI_NEEDS_REVIEW, "close")


def fixture_clips():
    add_row(FIRST, "2026-12-05T03:20:28+00:00", fired=1, end_reason="idle", user_turns=0,
            transcript="")
    add_row(SECOND, "2026-12-04T02:15:00+00:00", fired=1, end_reason="done", user_turns=2, replies=1,
            transcript="Turn it up a bit.")
    add_row(THIRD, "2026-12-01T01:05:00+00:00", score=0.93)
    add_row(LABELLED, "2026-11-30T00:01:00+00:00", fired=1, end_reason="done", user_turns=1, replies=1,
            transcript="What's the weather?")
    dataset.set_ai_verdict(FIRST, NO_WORDS, ai_review.MODEL, None, dataset.AI_NEEDS_REVIEW, "no_words")
    dataset.set_ai_verdict(SECOND, CLOSE, ai_review.MODEL, None, dataset.AI_NEEDS_REVIEW, "close")
    dataset.set_ai_verdict(THIRD, CLOSE, ai_review.MODEL, None, dataset.AI_NEEDS_REVIEW, "detector")
    dataset.set_ai_verdict(LABELLED, SURE_WAKE, ai_review.MODEL, "true", dataset.AI_APPLIED)


AI_FIRST = "Not saved: the AI labelled it True wake first. Tap Confirm to make it yours."


def state(clip_id):
    row = dataset.get(clip_id)
    return {k: row[k] for k in dataset.LABEL_FIELDS}


class Gate:
    """Holds label requests on the server until :meth:`open` (or makes them fail), and counts
    how many are being handled at once."""

    def __init__(self, real):
        self.go = threading.Event()
        self.go.set()
        self.fail = False
        self.real = real
        self.lock = threading.Lock()
        self.calls = self.active = self.most = 0
        self.next_held = None  # an Event: holds only the next call
        self.held = []

    def __call__(self, *args, **kwargs):
        with self.lock:
            self.calls += 1
            self.active += 1
            self.most = max(self.most, self.active)
            wait, self.next_held = self.next_held or self.go, None
        try:
            wait.wait(20)
            if self.fail:
                raise RuntimeError("the hub went away")
            return self.real(*args, **kwargs)
        finally:
            with self.lock:
                self.active -= 1

    def hold(self):
        self.go.clear()

    def hold_next(self):
        """Hold the next call only (until :meth:`open`); later ones go straight through."""
        self.next_held = threading.Event()
        self.held.append(self.next_held)

    def open(self):
        self.go.set()
        for ev in self.held:
            ev.set()


@tag("selenium")
class ClipsReviewBrowserTests(_DataDir, StaticLiveServerTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from selenium import webdriver

        options = webdriver.ChromeOptions()
        for arg in ("--headless=new", "--no-sandbox", "--disable-dev-shm-usage", "--window-size=1920,1080",
                    "--autoplay-policy=no-user-gesture-required"):
            options.add_argument(arg)
        if os.environ.get("CHROME_BIN"):
            options.binary_location = os.environ["CHROME_BIN"]
        options.set_capability("goog:loggingPrefs", {"browser": "ALL"})
        cls.driver = webdriver.Chrome(options=options)
        # The hub chrome's display beacons (heartbeat, load) and alerts socket aren't under test and,
        # against the test's in-memory SQLite shared by every live-server thread, their concurrent
        # writes break each other's transactions (a stray 403 or 500). Keep them out.
        cls.driver.execute_cdp_cmd("Network.enable", {})
        cls.driver.execute_cdp_cmd("Network.setBlockedURLs", {"urls": ["*/display/api/*", "*/ws/*"]})

    @classmethod
    def tearDownClass(cls):
        cls.driver.quit()
        super().tearDownClass()

    def setUp(self):
        super().setUp()
        from selenium.webdriver.support.ui import WebDriverWait

        cookie_name = override_settings(SESSION_COOKIE_NAME=next(_COOKIE_NAMES))
        cookie_name.enable()
        self.addCleanup(cookie_name.disable)
        # Cleanups run before the database flush: leave the page first, so its timers, polls and
        # sockets stop while its session still exists (and can't send requests that find none).
        self.addCleanup(self.leave_page)
        self.expect_signed_in = False
        hub_zone(self, "America/Los_Angeles", now=NOW)
        fixture_clips()
        self.gate = Gate(dataset.label_undoable)  # label requests
        self.rgate = Gate(dataset.restore)  # Undo requests
        self.cgate = Gate(dataset.check)  # status checks
        for name, gate in (("label_undoable", self.gate), ("restore", self.rgate), ("check", self.cgate)):
            p = patch.object(dataset, name, side_effect=gate)
            p.start()
            self.addCleanup(p.stop)
            self.addCleanup(gate.open)
        self.wait = WebDriverWait(self.driver, 15)
        self.driver.execute_cdp_cmd("Animation.enable", {})
        self.driver.execute_cdp_cmd("Animation.setPlaybackRate", {"playbackRate": 1.0})
        self.viewport(1920, 1080)
        self.motion(reduce=False)
        self.clear_storage()
        self.sign_in()

    # --- helpers -------------------------------------------------------------------------

    def clear_storage(self):
        """Forget what earlier pages kept (Hide message's list) in this origin's localStorage."""
        self.driver.execute_cdp_cmd("Storage.clearDataForOrigin", {"origin": self.live_server_url,
                                                                    "storageTypes": "local_storage"})

    def leave_page(self):
        try:
            self.driver.get("about:blank")
        except Exception:  # noqa: BLE001 - a broken browser fails the next test's sign-in instead
            pass

    def sign_in(self):
        """Sign the browser in as the admin, without loading any page (a page load here would
        start requests that race the cookie being set)."""
        from django.middleware.csrf import CSRF_SESSION_KEY, _get_new_csrf_string

        admin = User.objects.filter(username="admin").first() or User.objects.create_user(
            "admin", password="pw", is_staff=True)
        self.client.force_login(admin)
        # The hub keeps the CSRF secret in the session (CSRF_USE_SESSIONS). A real sign-in stores
        # one; force_login doesn't, and then the page and the hub's own background requests each
        # create one and the last to save wins, so the page's form token goes stale (a 403).
        session = self.client.session
        session[CSRF_SESSION_KEY] = _get_new_csrf_string()
        session.save()
        name = settings.SESSION_COOKIE_NAME
        self.driver.execute_cdp_cmd("Network.clearBrowserCookies", {})
        done = self.driver.execute_cdp_cmd("Network.setCookie", {
            "name": name, "value": self.client.cookies[name].value, "url": self.live_server_url + "/",
            "path": "/", "httpOnly": True, "sameSite": "Lax"})
        self.assertTrue(done.get("success", True), f"the browser refused the sign-in cookie: {done}")
        self.expect_signed_in = True
        self.assertTrue(self.has_session_cookie(), "the sign-in cookie isn't in the browser")

    def sign_out(self):
        """Sign the browser out, as an expired session would."""
        self.driver.execute_cdp_cmd("Network.deleteCookies", {
            "name": settings.SESSION_COOKIE_NAME, "url": self.live_server_url + "/"})
        self.expect_signed_in = False
        self.assertFalse(self.has_session_cookie(), "still signed in")

    def has_session_cookie(self):
        cookies = self.driver.execute_cdp_cmd("Network.getCookies", {"urls": [self.live_server_url + "/"]})
        return any(c["name"] == settings.SESSION_COOKIE_NAME for c in cookies.get("cookies", []))

    def check_signed_in(self, when):
        """Fails at once, and says so, if the browser lost its sign-in: otherwise the symptom is a
        "Signed out" message or a 403 a long way from the cause."""
        if self.expect_signed_in and not self.has_session_cookie():
            raise AssertionError(f"the browser lost its sign-in cookie {when}")

    def viewport(self, width, height):
        self.driver.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {
            "width": width, "height": height, "deviceScaleFactor": 1, "mobile": width < 700})

    def motion(self, reduce):
        self.driver.execute_cdp_cmd("Emulation.setEmulatedMedia", {
            "features": [{"name": "prefers-reduced-motion", "value": "reduce" if reduce else "no-preference"}]})

    def open(self, label="needs_review"):
        self.driver.get(self.live_server_url + reverse("voice_dataset") + (f"?label={label}" if label else ""))
        self.loaded()
        self.check_signed_in("while loading the page")
        self.until(lambda d: d.execute_script("return !!document.getElementById('vd-filters')"),
                   f"the clips page (at {self.driver.current_url}, titled {self.driver.title!r})")
        # Phones show the settings menu first; start at the clip list, as someone reviewing would.
        self.js("if (innerWidth < 700) { document.getElementById('vd-filters').scrollIntoView();"
                " scrollBy(0, -64); }")  # below the sticky header

    def loaded(self):
        self.until(lambda d: d.execute_script("return document.readyState") == "complete", "page loaded")

    def js(self, script, *args):
        return self.driver.execute_script(script, *args)

    def until(self, cond, what, timeout=None):
        from selenium.common.exceptions import StaleElementReferenceException, TimeoutException
        from selenium.webdriver.support.ui import WebDriverWait

        # A row is redrawn (replaced) when its state changes, so an element found a moment ago can
        # be gone; that is "not yet", not an error.
        wait = WebDriverWait(self.driver, timeout or self.wait._timeout,
                             ignored_exceptions=(StaleElementReferenceException,))
        try:
            return wait.until(cond)
        except TimeoutException:
            d = self.driver
            logs = [e["message"] for e in d.get_log("browser")]
            signed_in = "present" if self.has_session_cookie() else "MISSING"
            raise AssertionError(f"timed out waiting for {what}; sign-in cookie {signed_in}; console: {logs}\n"
                                 f"{d.find_element('tag name', 'body').text[:2000]}\n"
                                 f"(timed out waiting for {what})") from None

    def safe_js(self, script, *args):
        """None while the page is navigating."""
        from selenium.common.exceptions import WebDriverException

        try:
            return self.js(script, *args)
        except WebDriverException:
            return None

    def ids_become(self, expected, what):
        from selenium.common.exceptions import WebDriverException

        def ok(d):
            try:
                return d.execute_script("return document.readyState") == "complete" and self.visible_ids() == expected
            except WebDriverException:  # mid-navigation
                return False
        self.until(ok, what)

    def shown(self, clip_id):
        """The row is on the page; False once it has left (hidden), not merely mid-collapse."""
        return self.js("var r = document.getElementById('c-' + arguments[0]); return !!r && !r.hidden;", clip_id)

    def visible_ids(self):
        return self.js("return Array.prototype.filter.call(document.querySelectorAll('#vd-list tr.vd-row'),"
                       "function (r) { return !r.hidden; }).map(function (r) { return r.dataset.id; });")

    def click(self, clip_id, value):
        self.check_signed_in(f"before pressing {value} on {clip_id}")
        self.driver.find_element("css selector", f"#c-{clip_id} .vd-b-{value}").click()

    def chip(self, key):
        return self.js("return document.querySelector('#vd-filters a[data-key=\"' + arguments[0] + '\"] small')"
                       ".textContent;", key)

    def snack(self):
        return self.driver.find_element("id", "vd-snack")

    def snack_text(self):
        return self.js("var s = document.getElementById('vd-snack'); return s.hidden ? null :"
                       " s.querySelector('.t').textContent;")

    def live(self):
        return self.js("return document.getElementById('vd-live').textContent")

    def focused_row(self):
        return self.js("var a = document.activeElement, r = a && a.closest && a.closest('tr.vd-row');"
                       "return r ? [r.dataset.id, a.tagName] : null;")

    def err(self, clip_id):
        return self.js("return document.querySelector('#c-' + arguments[0] + ' .vd-err').textContent", clip_id)

    def busy(self):
        return self.js("return window.voiceDatasetBusy()")

    def settled(self):
        """Wait until the page has stopped scrolling."""
        last = [None]

        def still(d):
            y = self.js(SC + "return sc.scrollTop")
            same, last[0] = y == last[0], y
            return same
        self.until(lambda d: (time.sleep(0.3), still(d))[1], "scrolling stops")

    def slow_motion(self, factor):
        """Stretch the page's timers and CSS transitions, so a screenshot can catch a moment."""
        self.js("var st = window.setTimeout, k = arguments[0];"
                "window.setTimeout = function (f, ms) { return st(f, (ms || 0) * k); };", factor)
        self.driver.execute_cdp_cmd("Animation.enable", {})
        self.driver.execute_cdp_cmd("Animation.setPlaybackRate", {"playbackRate": 1.0 / factor})

    def shot(self, name):
        if SHOTS:
            pathlib.Path(SHOTS).mkdir(parents=True, exist_ok=True)
            self.driver.save_screenshot(str(pathlib.Path(SHOTS) / f"{name}.png"))

    def tinted(self, clip_id):
        """Wait until the stamp's colour has faded in (on the row for cards, the cells for the table)."""
        self.until(lambda d: self.js(
            "var r = document.getElementById(arguments[0]);"
            "return [r, r.querySelector('td')].some(function (e) {"
            "  var m = getComputedStyle(e).backgroundColor.match(/rgba?\\(([^)]*)\\)/);"
            "  var p = m ? m[1].split(',') : []; return p.length == 4 && +p[3] >= 0.12; });",
            f"c-{clip_id}"), "tint")

    def keys(self, *keys, ctrl=False):
        from selenium.webdriver.common.action_chains import ActionChains
        from selenium.webdriver.common.keys import Keys

        chain = ActionChains(self.driver)
        if ctrl:
            chain = chain.key_down(Keys.CONTROL)
        chain = chain.send_keys(*keys)
        if ctrl:
            chain = chain.key_up(Keys.CONTROL)
        chain.perform()

    # --- tests ---------------------------------------------------------------------------

    def test_label_leaves_only_after_the_server_confirms_and_undo_restores_it(self):
        before = state(FIRST)
        self.open()
        self.assertEqual(self.visible_ids(), [FIRST, SECOND, THIRD])
        self.assertEqual(self.chip("needs_review"), "3")
        self.gate.hold()
        self.click(FIRST, "true")
        # Pressed at once, both buttons locked; the row stays while the server hasn't answered.
        self.until(lambda d: "pressed" in d.find_element("css selector", f"#c-{FIRST} .vd-b-true").get_attribute("class"),
                   "pressed state")
        self.assertTrue(self.js("return document.querySelector('#c-' + arguments[0] + ' .vd-b-false').disabled", FIRST))
        self.until(lambda d: "slow" in d.find_element("css selector", f"#c-{FIRST} .vd-b-true").get_attribute("class"),
                   "spinner after 250 ms")
        self.assertTrue(self.shown(FIRST))
        self.assertTrue(self.busy())  # the AI-review reload waits
        self.assertIsNone(dataset.get(FIRST)["label"])
        self.assertEqual(self.chip("needs_review"), "3")
        self.gate.open()
        # Confirmed: counts change, then the row leaves; the next clip's player has focus.
        self.until(lambda d: self.chip("needs_review") == "2", "counts updated")
        self.assertEqual(self.chip("true"), "2")
        self.until(lambda d: not self.shown(FIRST), "the row leaves")
        self.assertEqual(self.visible_ids(), [SECOND, THIRD])
        self.assertEqual(dataset.get(FIRST)["label"], "true")
        self.assertEqual(dataset.get(FIRST)["label_source"], "human")
        self.until(lambda d: self.focused_row() == [SECOND, "AUDIO"], "focus on the next clip's player")
        snack = self.snack()
        self.until(lambda d: snack.is_displayed(), "Undo bar")
        self.assertEqual(self.snack_text(), "7:20 PM clip → True wake")
        self.until(lambda d: self.live() == "7:20 PM clip labelled True wake. Undo with Control Z.", "announced")
        self.assertIsNone(snack.get_attribute("aria-live"))  # one live region, not two
        self.assertTrue(self.busy())  # an open Undo holds the reload too
        # Undo: the clip is back where it was, exactly as it was.
        snack.find_element("css selector", ".vd-undo").click()
        self.until(lambda d: self.shown(FIRST), "the row comes back")
        self.assertEqual(self.visible_ids(), [FIRST, SECOND, THIRD])
        self.assertEqual(state(FIRST), before)
        self.until(lambda d: self.snack_text() == "Back in Needs you", "Back in Needs you")
        self.until(lambda d: self.live() == "Undone. 7:20 PM clip is back in Needs you.", "Undo announced")
        self.assertEqual(self.chip("needs_review"), "3")
        self.assertEqual(self.chip("true"), "1")
        self.until(lambda d: not snack.is_displayed(), "the bar closes", timeout=6)
        self.until(lambda d: not self.busy(), "idle")

    def test_failures_keep_the_row(self):
        self.open()
        self.gate.fail = True
        self.click(SECOND, "false")
        # The page re-reads the clip and draws it as it is (a new row), with the message.
        self.until(lambda d: d.find_element("css selector", f"#c-{SECOND} .vd-err").is_displayed(), "inline error")
        err = self.driver.find_element("css selector", f"#c-{SECOND} .vd-err")
        # A 500 is no clear answer: the page asked the server, which said it wasn't saved.
        self.assertEqual(err.text, "Not saved. It still needs you; try again.")
        self.assertTrue(self.shown(SECOND))
        self.assertFalse(self.js("return document.querySelector('#c-' + arguments[0] + ' .vd-b-false').disabled", SECOND))
        self.assertEqual(self.chip("needs_review"), "3")
        self.assertFalse(self.snack().is_displayed())
        self.gate.fail = False
        # Deleted meanwhile (pruned): said so, and the row goes.
        dataset._query("DELETE FROM clips WHERE id = ?", (THIRD,))
        self.click(THIRD, "true")
        err = self.driver.find_element("css selector", f"#c-{THIRD} .vd-err")
        self.until(lambda d: err.text == "This clip was deleted to make room.", "deleted")
        self.until(lambda d: not self.shown(THIRD), "the deleted row leaves")
        self.assertEqual(self.chip("needs_review"), "2")
        self.until(lambda d: not self.busy(), "not left busy by the missing row")
        # Signed out: its own message with a Reload link, and nothing written.
        self.sign_out()
        self.click(SECOND, "true")
        err = self.driver.find_element("css selector", f"#c-{SECOND} .vd-err")
        self.until(lambda d: err.text == "Signed out. Reload the page and sign in. Reload", "signed out")
        self.assertTrue(self.js("var a = document.querySelector('#c-' + arguments[0] + ' .vd-err a');"
                                "return a.href === location.href", SECOND))
        self.assertTrue(self.shown(SECOND))
        self.assertIsNone(dataset.get(SECOND)["label"])

    def test_an_error_below_the_fold_scrolls_into_view(self):
        """Phone: the buttons sit at the bottom edge, so the message under them must be brought up."""
        self.viewport(390, 844)
        self.open()
        self.js(SC + "var r = document.querySelector('#c-' + arguments[0] + ' .vd-acts').getBoundingClientRect();"
                "sc.scrollBy(0, r.bottom - innerHeight + 4);", SECOND)
        self.settled()
        self.gate.fail = True
        self.click(SECOND, "false")
        # The page re-reads the clip and draws it as it is (a new row), with the message.
        self.until(lambda d: d.find_element("css selector", f"#c-{SECOND} .vd-err").is_displayed(), "inline error")
        err = self.driver.find_element("css selector", f"#c-{SECOND} .vd-err")
        self.settled()
        self.assert_clear_of_the_bottom(err, "the error")
        # Signed out: the message and its Reload link, clear of the scroll hint too.
        self.gate.fail = False
        self.js(SC + "var r = document.querySelector('#c-' + arguments[0] + ' .vd-acts').getBoundingClientRect();"
                "sc.scrollBy(0, r.bottom - innerHeight + 4);", THIRD)
        self.settled()
        self.sign_out()
        self.click(THIRD, "true")
        self.until(lambda d: "Signed out" in self.err(THIRD), "signed out")
        self.settled()
        self.assert_clear_of_the_bottom(self.driver.find_element("css selector", f"#c-{THIRD} .vd-err a"),
                                        "the Reload link")

    def test_a_changed_elsewhere_row_at_the_bottom_edge_brings_its_reason_up(self):
        """Phone: the "Changed elsewhere" stamp and its reason, for a row whose buttons sit at the
        bottom edge, are brought up clear of the scroll hint before the row leaves."""
        self.viewport(390, 844)
        self.open()
        self.js(SC + "var r = document.querySelector('#c-' + arguments[0] + ' .vd-acts').getBoundingClientRect();"
                "sc.scrollBy(0, r.bottom - innerHeight + 4);", SECOND)
        self.settled()
        dataset.set_label(SECOND, "false")  # another screen
        self.click(SECOND, "true")
        self.until(lambda d: self.js("return !!document.querySelector('#c-' + arguments[0] + '.stamp-changed')",
                                     SECOND), "changed elsewhere")
        time.sleep(0.3)
        self.assert_clear_of_the_bottom(self.driver.find_element("css selector", f"#c-{SECOND} .vd-err"),
                                        "the reason")
        self.assertTrue(self.driver.find_element("css selector", f"#c-{SECOND} .vd-state").is_displayed())

    def assert_clear_of_the_bottom(self, el, what):
        """On screen, under the header and at least 64 px above the bottom (the scroll hint's
        place), and the scroll hint is hidden while a row shows an error."""
        r = self.js("var b = arguments[0].getBoundingClientRect(); return {top: b.top, bottom: b.bottom};", el)
        self.assertLessEqual(r["bottom"], self.js("return innerHeight") - 64, f"{what} is at the bottom edge")
        self.assertGreaterEqual(r["top"], 72, f"{what} is under the header")
        self.assertTrue(self.js("return document.body.classList.contains('vd-err-on')"))
        self.assertTrue(self.js("return [].every.call(document.querySelectorAll('.hub-scroll-hint'), function (h) {"
                                " return getComputedStyle(h).display === 'none'; })"), "the scroll hint shows")

    def test_a_403_that_is_not_a_sign_out(self):
        """An expired form token (CSRF): a neutral reload message, not "Signed out"."""
        self.open()
        self.js("document.querySelector('#c-' + arguments[0] + ' input[name=csrfmiddlewaretoken]').value"
                " = 'x'.repeat(64)", FIRST)
        self.click(FIRST, "true")
        self.until(lambda d: self.err(FIRST) == "Not saved. Reload the page and try again. Reload", "403 message")
        self.assertTrue(self.shown(FIRST))
        self.assertIsNone(dataset.get(FIRST)["label"])

    def test_a_403_whose_follow_up_never_answers(self):
        """The 403 follow-up (signed out, or a stale page?) gets its own time limit: with no
        answer, the neutral message, and the queue moves on."""
        self.open()
        self.js(SHORT_TIMEOUT + "var real = window.fetch; window.fetch = function (url) {"
                " if (String(url).indexOf('/ai-review.json') >= 0) return new Promise(function () {});"
                " return real.apply(this, arguments); };")
        self.js("document.querySelector('#c-' + arguments[0] + ' input[name=csrfmiddlewaretoken]').value"
                " = 'x'.repeat(64)", FIRST)
        self.click(FIRST, "true")
        self.click(SECOND, "false")  # queued behind it
        self.until(lambda d: self.err(FIRST) == "Not saved. Reload the page and try again. Reload", "403 message",
                   timeout=10)
        self.until(lambda d: not self.shown(SECOND), "the next label isn't stuck behind it", timeout=10)
        self.assertEqual(dataset.get(SECOND)["label"], "false")
        self.assertIsNone(dataset.get(FIRST)["label"])
        self.until(lambda d: self.snack_text() == "Yesterday, 6:15 PM clip → False wake", "its Undo")

    def test_a_failed_csrf_check_reads_the_same_from_either_page(self):
        """Django's CSRF failure page (the app runtime) and the hub's JSON one (hub.csrf, when the
        app runs inside the hub) give the same messages: a stale form token is the neutral
        reload, a session that ended is "Signed out". Nothing is written either way."""
        from voice.tests.test_label_undo import CSRF_FAILURE_VIEWS

        for view in CSRF_FAILURE_VIEWS:
            with self.subTest(view), override_settings(CSRF_FAILURE_VIEW=view):
                self.sign_in()
                self.open()
                self.js("document.querySelector('#c-' + arguments[0] + ' input[name=csrfmiddlewaretoken]').value"
                        " = 'x'.repeat(64)", FIRST)
                self.click(FIRST, "true")
                self.until(lambda d: self.err(FIRST) == "Not saved. Reload the page and try again. Reload",
                           f"stale token message ({view})")
                self.sign_out()
                self.click(SECOND, "true")
                self.until(lambda d: self.err(SECOND) == "Signed out. Reload the page and sign in. Reload",
                           f"signed out message ({view})")
                self.assertIsNone(dataset.get(FIRST)["label"])
                self.assertIsNone(dataset.get(SECOND)["label"])

    def test_a_label_while_an_undo_is_on_its_way_same_row(self):
        """Undo is held at the server while the same clip is labelled again: the Undo redraws the
        row first, and the second label still shows its stamp and its own Undo."""
        self.open("")  # All: a labelled clip stays (redrawn in place)
        self.click(FIRST, "true")
        self.until(lambda d: self.snack_text() == "7:20 PM clip → True wake", "Undo bar")
        self.until(lambda d: not self.js("return !!document.querySelector('#c-' + arguments[0] + '.stamp')", FIRST),
                   "the row is redrawn")
        self.rgate.hold()
        self.snack().find_element("css selector", ".vd-undo").click()
        self.until(lambda d: self.rgate.calls == 1, "the Undo reaches the server")
        self.click(FIRST, "false")  # the same row again: waits its turn
        time.sleep(0.5)
        self.assertEqual(self.gate.calls, 1)
        self.js("var id = arguments[0]; window.vdStamped = false; new MutationObserver(function () {"
                " if (document.querySelector('#c-' + id + '.stamp-false')) window.vdStamped = true;"
                "}).observe(document.getElementById('vd-list'), {subtree: true, childList: true, attributes: true});",
                FIRST)
        self.rgate.open()
        self.until(lambda d: self.snack_text() == "7:20 PM clip → False wake", "the second label's Undo", timeout=10)
        self.assertTrue(self.js("return window.vdStamped"), "no stamp for the second label")
        self.assertEqual(dataset.get(FIRST)["label"], "false")
        self.assertEqual(self.gate.calls, 2)
        self.snack().find_element("css selector", ".vd-undo").click()
        self.until(lambda d: self.snack_text() == "Back in Needs you", "its Undo works")
        self.assertIsNone(dataset.get(FIRST)["label"])  # as the first Undo left it
        self.until(lambda d: not self.busy(), "idle", timeout=10)

    def test_an_undo_answered_late_never_replaces_a_newer_labels_undo(self):
        """Another row is labelled while an Undo waits at the server: the newer label keeps the
        bar and its Undo; the late Undo is announced, and its row comes back."""
        self.open()
        self.click(FIRST, "true")
        self.until(lambda d: self.snack_text() == "7:20 PM clip → True wake", "Undo bar")
        self.until(lambda d: not self.shown(FIRST), "the row leaves")
        self.gate.hold()
        self.click(SECOND, "false")
        self.until(lambda d: self.gate.calls == 2, "the second label reaches the server")
        self.rgate.hold()
        self.snack().find_element("css selector", ".vd-undo").click()  # waits behind the label
        self.gate.open()
        self.until(lambda d: self.snack_text() == "Yesterday, 6:15 PM clip → False wake", "the newer label's Undo")
        self.until(lambda d: self.rgate.calls == 1, "the Undo reaches the server")
        self.rgate.open()
        self.until(lambda d: self.shown(FIRST), "the first clip comes back")
        self.until(lambda d: self.live() == "Undone. 7:20 PM clip is back in Needs you.", "announced")
        time.sleep(0.5)
        self.assertEqual(self.snack_text(), "Yesterday, 6:15 PM clip → False wake")
        self.assertTrue(self.js("var b = document.querySelector('#vd-snack .vd-undo'); return !b.hidden && !b.disabled"))
        self.assertIsNone(dataset.get(FIRST)["label"])
        self.snack().find_element("css selector", ".vd-undo").click()
        self.until(lambda d: self.shown(SECOND), "the newer label's Undo works")
        self.assertIsNone(dataset.get(SECOND)["label"])
        self.ids_become([FIRST, SECOND, THIRD], "both back")

    def test_a_stale_undo_is_refused(self):
        self.open()
        self.click(FIRST, "true")
        self.until(lambda d: self.snack_text() == "7:20 PM clip → True wake", "Undo bar")
        dataset.set_label(FIRST, "false")  # changed since (another screen, or the no-script form)
        self.snack().find_element("css selector", ".vd-undo").click()
        self.until(lambda d: self.snack_text() == "Not undone: the clip changed since.", "refused")
        self.assertEqual(dataset.get(FIRST)["label"], "false")  # the later change stands
        self.assertFalse(self.shown(FIRST))

    def test_one_request_at_a_time_and_the_ai_reload_waits(self):
        run = {"running": True}

        def status():
            return run_status(running=run["running"])
        p = patch.object(ai_review, "status", side_effect=status)
        p.start()
        self.addCleanup(p.stop)
        self.open()
        self.js("window.vdMark = 1")
        self.gate.hold()
        self.click(FIRST, "true")
        self.click(SECOND, "false")
        dataset._query("DELETE FROM clips WHERE id = ?", (THIRD,))  # pruned meanwhile
        self.click(THIRD, "true")
        self.until(lambda d: self.gate.calls == 1, "the first request reaches the server")
        time.sleep(1)
        self.assertEqual(self.gate.calls, 1)  # the others wait their turn
        for clip_id, value in ((SECOND, "false"), (THIRD, "true")):
            self.assertIn("pressed", self.driver.find_element(
                "css selector", f"#c-{clip_id} .vd-b-{value}").get_attribute("class"))
        # The AI run ends while the first label is still with the server: no reload yet.
        run["running"] = False
        time.sleep(4)  # the poll runs every 3 s
        self.assertEqual(self.js("return window.vdMark"), 1)
        self.gate.open()
        self.until(lambda d: self.chip("needs_review") == "0", "counts after all three", timeout=20)
        self.until(lambda d: not self.visible_ids(), "every row left", timeout=20)
        self.assertEqual((self.chip("true"), self.chip("false")), ("2", "1"))  # never an older reply's counts
        self.assertEqual(self.gate.most, 1)
        self.assertEqual(self.gate.calls, 3)
        self.assertEqual(dataset.get(FIRST)["label"], "true")
        self.assertEqual(dataset.get(SECOND)["label"], "false")
        self.assertEqual(self.js("return window.vdMark"), 1)  # the Undo bar is still open
        # Once the bar has gone (and the missing row didn't leave it busy), the page reloads.
        self.until(lambda d: self.safe_js("return document.readyState === 'complete' && !window.vdMark"),
                   "the AI-review reload", timeout=25)

    def test_paging_by_position_while_rows_leave(self):
        p = patch.object(views, "PAGE_SIZE", 2)
        p.start()
        self.addCleanup(p.stop)
        self.open()
        self.assertEqual(self.visible_ids(), [FIRST, SECOND])
        older = self.driver.find_element("id", "vd-older")
        self.gate.hold()
        self.click(FIRST, "true")
        self.until(lambda d: older.get_attribute("aria-disabled") == "true", "Older waits")
        self.gate.open()
        self.until(lambda d: not self.shown(FIRST), "the row leaves")
        self.until(lambda d: older.get_attribute("aria-disabled") is None, "Older usable again")
        older.click()
        self.ids_become([THIRD], "the next page, nothing skipped")
        self.driver.find_element("id", "vd-newer").click()
        self.ids_become([SECOND], "newer than THIRD only: THIRD isn't shown twice")
        self.assertEqual(self.js("return document.getElementById('vd-newer')"), None)
        # Label it, Undo it, reload: still exactly this page.
        self.click(SECOND, "false")
        self.until(lambda d: not self.shown(SECOND), "the row leaves")
        self.snack().find_element("css selector", ".vd-undo").click()
        self.until(lambda d: self.shown(SECOND), "back")
        self.until(lambda d: not self.busy(), "idle", timeout=10)
        self.js("window.vdMark = 1; location.reload()")
        self.until(lambda d: self.safe_js("return document.readyState === 'complete' && !window.vdMark"), "reloaded")
        self.ids_become([SECOND], "the same page after a reload")
        self.driver.find_element("id", "vd-older").click()
        self.ids_become([THIRD], "and Older from it")
        # The page empties, but the list doesn't: say so.
        needs_you()
        self.open()
        for clip_id in (FIRST, SECOND):
            self.click(clip_id, "false")
            self.until(lambda d: not self.shown(clip_id), "the row leaves")
        empty = self.driver.find_element("id", "vd-empty")
        self.until(lambda d: empty.is_displayed(), "empty page")
        self.assertEqual(" ".join(empty.text.split()), "Nothing more on this page. 1 clip left in this list. Show them")
        empty.find_element("link text", "Show them").click()
        self.ids_become([THIRD], "the clip that was left")

    def test_a_lost_reply_is_checked_not_reported_as_not_saved(self):
        added = self.driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {"source": LOSE_REPLY})
        self.addCleanup(self.driver.execute_cdp_cmd, "Page.removeScriptToEvaluateOnNewDocument",
                        {"identifier": added["identifier"]})
        for mode, clip_id, name in (("drop", FIRST, "7:20 PM clip"), ("stall", SECOND, "Yesterday, 6:15 PM clip")):
            with self.subTest(mode=mode):
                self.open()
                self.js("window.vdLose = arguments[0]; window.vdErrs = [];"
                        "new MutationObserver(function () {"
                        "  document.querySelectorAll('.vd-err').forEach(function (e) {"
                        "    if (e.textContent) vdErrs.push(e.textContent); });"
                        "}).observe(document.body, {subtree: true, childList: true, characterData: true});", mode)
                self.click(clip_id, "true")
                self.until(lambda d: not self.shown(clip_id), "the row leaves", timeout=15)
                self.assertEqual(dataset.get(clip_id)["label"], "true")
                self.assertEqual(self.js("return window.vdErrs"), [])  # never "Not saved"
                self.assertEqual(self.snack_text(), f"{name} → True wake")
        self.assertEqual(self.gate.calls, 2)  # the check asked; it didn't label again
        # Undo works from the token the check returned.
        self.snack().find_element("css selector", ".vd-undo").click()
        self.until(lambda d: self.shown(SECOND), "the row comes back")
        self.assertIsNone(dataset.get(SECOND)["label"])

    def short_timeout(self, script=SHORT_TIMEOUT):
        added = self.driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {"source": script})
        self.addCleanup(self.driver.execute_cdp_cmd, "Page.removeScriptToEvaluateOnNewDocument",
                        {"identifier": added["identifier"]})

    def test_a_press_with_no_answer_at_all_never_overwrites_the_next_one(self):
        """The reviewer's repro: True's request and its status check are both held before the
        write (no answer at all), the page says it isn't sure, the admin presses False, then the
        held True arrives. Compare-and-set: False stands, with its Undo."""
        self.short_timeout()
        self.open()
        self.gate.hold_next()
        self.cgate.hold_next()
        self.click(FIRST, "true")
        self.until(lambda d: self.err(FIRST) == "It may not have saved. Reload the page to check. Reload",
                   "may not have saved", timeout=10)
        self.assertEqual((self.gate.active, self.cgate.active), (1, 1))  # both still on their way
        self.click(FIRST, "false")
        self.until(lambda d: self.snack_text() == "7:20 PM clip → False wake", "the newer label's Undo", timeout=10)
        self.assertEqual(dataset.get(FIRST)["label"], "false")
        self.gate.open()
        self.cgate.open()
        self.until(lambda d: self.gate.active == 0 and self.cgate.active == 0, "the held requests arrive")
        self.assertEqual(dataset.get(FIRST)["label"], "false")  # the old True changed nothing
        self.snack().find_element("css selector", ".vd-undo").click()
        self.until(lambda d: self.snack_text() == "Back in Needs you", "its Undo works")
        self.assertIsNone(dataset.get(FIRST)["label"])

    def test_a_refused_status_check_leaves_it_unknown(self):
        """The label saved but its reply was lost, and the status check got a 403 (a stale CSRF
        token, or signed out): the page says it isn't sure, never "Not saved"."""
        self.short_timeout(LOSE_REPLY)
        for check, clip_id, text in (
                ("forbidden", FIRST, "It may not have saved. Reload the page to check. Reload"),
                ("signed_out", SECOND,
                 "You're signed out, so it may not have saved. Reload the page and sign in to check. Reload")):
            with self.subTest(check):
                self.open()
                self.js("window.vdLose = 'drop'; window.vdCheck = arguments[0];", check)
                self.click(clip_id, "true")
                self.until(lambda d: self.err(clip_id) == text, "may not have saved", timeout=10)
                self.assertEqual(dataset.get(clip_id)["label"], "true")  # it did save
                self.assertIsNone(self.snack_text())
        # Reload shows the truth: both have left Needs you.
        self.driver.find_element("css selector", f"#c-{SECOND} .vd-err a").click()
        self.ids_become([THIRD], "the page as it is")

    def test_a_press_on_a_clip_that_changed_shows_it_as_it_is(self):
        """Another screen labels the clip first: the press is refused (409) and the row is redrawn
        as the clip is now, with why; if it already is what was pressed, nothing to complain of."""
        self.open("")
        dataset.set_label(FIRST, "false")  # another screen
        self.click(FIRST, "true")
        self.until(lambda d: self.err(FIRST) == "Not saved: it was changed elsewhere. It's labelled False wake now.",
                   "changed elsewhere")
        self.assertEqual(dataset.get(FIRST)["label"], "false")
        self.assertIsNone(self.snack_text())  # nothing to undo
        self.assertEqual(self.js("return document.querySelector('#c-' + arguments[0]).dataset.key", FIRST), "false")
        self.click(FIRST, "true")  # pressed again on the redrawn row (its new revision): saved
        self.until(lambda d: self.snack_text() == "7:20 PM clip → True wake", "saved this time")
        self.assertEqual(dataset.get(FIRST)["label"], "true")
        self.until(lambda d: not self.busy(), "idle", timeout=10)
        # Already what was pressed (another screen got there first): no error, no Undo.
        self.open()
        dataset.set_label(SECOND, "false")
        self.click(SECOND, "false")
        self.until(lambda d: not self.shown(SECOND), "it leaves Needs you")
        self.assertEqual(self.err(SECOND), "")
        self.assertIsNone(self.snack_text())
        self.until(lambda d: not self.busy(), "idle", timeout=10)
        # Changed elsewhere to something else, and out of this list: no buttons, a "Changed
        # elsewhere" stamp, then the row leaves and the bar keeps the reason (no Undo).
        dataset.set_label(THIRD, "true")
        self.click(THIRD, "false")
        self.changed_elsewhere(THIRD, "Mon, Nov 30, 5:05 PM clip", "It's labelled True wake now")
        self.assertEqual(dataset.get(THIRD)["label"], "true")

    def changed_elsewhere(self, clip_id, name, now):
        text = f"Not saved: it was changed elsewhere. {now}."
        self.until(lambda d: self.js("return !!document.querySelector('#c-' + arguments[0] + '.stamp-changed')",
                                     clip_id), "the Changed elsewhere stamp", timeout=10)
        self.assertEqual(self.js("return document.querySelector('#c-' + arguments[0] + ' .vd-stamp').textContent",
                                 clip_id), "Changed elsewhere")
        self.assertTrue(self.js("return Array.prototype.every.call(document.querySelectorAll("
                                "'#c-' + arguments[0] + ' .vd-acts button'), function (b) { return b.disabled; })",
                                clip_id))
        self.assertEqual(self.err(clip_id), text)
        self.until(lambda d: not self.shown(clip_id), "the row leaves", timeout=10)
        self.until(lambda d: self.snack_text() == f"{name}: {text}", "the reason stays in the bar")
        self.assertFalse(self.js("var b = document.querySelector('#vd-snack .vd-undo'); return !!b && !b.hidden"))
        self.until(lambda d: not self.busy(), "idle", timeout=10)

    def test_a_lost_reply_then_a_label_from_elsewhere_is_shown_as_changed(self):
        """The reviewer's repro: True saved but its reply was lost; before the page's status check
        runs, another screen labels the clip False. The check finds the clip's latest change isn't
        this press's: the page shows it as changed elsewhere, with no Undo (never "True wake")."""
        self.short_timeout(LOSE_REPLY.replace(SHORT_TIMEOUT, ""))
        self.open()
        self.js("window.vdLose = 'drop';")
        self.cgate.hold_next()
        self.click(FIRST, "true")
        self.until(lambda d: self.cgate.active == 1, "the status check is on its way")
        self.assertEqual(dataset.get(FIRST)["label"], "true")  # it did save
        dataset.set_label(FIRST, "false")  # another screen
        self.cgate.open()
        self.changed_elsewhere(FIRST, "7:20 PM clip", "It's labelled False wake now")
        self.assertEqual(dataset.get(FIRST)["label"], "false")
        self.assertEqual(self.gate.calls, 1)  # checked, not sent again

    def test_a_press_queued_behind_its_undo_is_refused_if_the_ai_wrote_in_between(self):
        """The reviewer's repro: label, Undo (held at the server), the next press queued behind it;
        the Undo answers; an AI verdict lands before the queued press is carried out. The press is
        on the Undo's revision, so it is refused and the AI's label stands."""
        self.open("")  # All: the row stays
        self.click(FIRST, "true")
        self.until(lambda d: self.snack_text() == "7:20 PM clip → True wake", "Undo bar")
        self.until(lambda d: not self.js("return !!document.querySelector('#c-' + arguments[0] + '.stamp')", FIRST),
                   "the row is redrawn")
        self.rgate.hold()
        self.snack().find_element("css selector", ".vd-undo").click()
        self.until(lambda d: self.rgate.calls == 1, "the Undo reaches the server")
        self.click(FIRST, "false")  # queued
        self.gate.hold_next()
        self.rgate.open()
        self.until(lambda d: self.gate.active == 1, "the queued press reaches the server")
        undone = dataset.get(FIRST)["label_rev"]
        self.assertIsNone(dataset.get(FIRST)["label"])
        dataset.set_ai_verdict(FIRST, SURE_WAKE, ai_review.MODEL, "true", dataset.AI_APPLIED)
        self.assertEqual(dataset.get(FIRST)["label_rev"], undone + 1)
        self.gate.open()
        self.until(lambda d: self.err(FIRST) == "Not saved: it was changed elsewhere. It's labelled True wake by the AI now.",
                   "refused", timeout=10)
        self.assertEqual((dataset.get(FIRST)["label"], dataset.get(FIRST)["label_source"]), ("true", "ai"))
        self.assertNotEqual(self.snack_text(), "7:20 PM clip → False wake")
        self.assertTrue(self.busy())  # an open conflict: settled by Hide message
        self.driver.find_element("css selector", f"#c-{FIRST} .vd-hide").click()
        self.until(lambda d: not self.busy(), "idle", timeout=10)

    def test_a_matching_ai_label_is_not_a_saved_human_label(self):
        """The reviewer's repro: Unlabelled, the AI applies True while the page is open, then True
        is pressed on the old row. It is refused and said (not silent); the row stays, redrawn
        with a Confirm button on the new revision; pressing it saves a human label, which a
        later stale-verdict migration doesn't clear."""
        from voice.tests.test_ai_review import raw, reopen
        self.open("unlabelled")
        dataset.set_ai_verdict(FIRST, SURE_WAKE, ai_review.MODEL, "true", dataset.AI_APPLIED)
        self.click(FIRST, "true")
        self.until(lambda d: self.err(FIRST) == AI_FIRST,
                   "refused, and said", timeout=10)
        self.assertEqual(dataset.get(FIRST)["label_source"], "ai")
        self.assertIsNone(self.snack_text())
        self.until(lambda d: not self.js("return document.querySelector('#c-' + arguments[0]).classList"
                                         ".contains('busy')", FIRST), "the press settled", timeout=10)
        self.assertTrue(self.busy())  # an open conflict holds the AI reload
        self.assertTrue(self.shown(FIRST))  # it stays, so it can be confirmed
        self.assertEqual(self.js("return document.querySelector('#c-' + arguments[0]).dataset.src", FIRST), "ai")
        self.click(FIRST, "true")  # the redrawn row's Confirm, on the new revision
        self.until(lambda d: self.snack_text() == "7:20 PM clip → True wake", "saved this time")
        self.until(lambda d: not self.shown(FIRST), "it leaves Unlabelled")
        self.assertEqual((dataset.get(FIRST)["label"], dataset.get(FIRST)["label_source"]), ("true", "human"))
        raw("UPDATE clips SET ai_version = NULL WHERE id = ?", (FIRST,))
        reopen()
        dataset.counts()
        self.assertEqual((dataset.get(FIRST)["label"], dataset.get(FIRST)["label_source"]), ("true", "human"))
        self.until(lambda d: not self.busy(), "idle", timeout=15)

    def test_the_ai_reload_waits_for_a_conflict_to_be_settled(self):
        """The reviewer's repro: Unlabelled while Review with AI runs. True is pressed on two rows
        (held at the server); the AI labels both True and its run ends, so the poll is waiting to
        reload when the 409s come back. Both rows stay with their reason and Confirm; the reload
        waits until one is confirmed (a human label) and the other's message is hidden, and the
        Undo bar has gone. A Confirm that fails or can't tell (its reply and the status check
        both lost) leaves the conflict open: the reload keeps waiting, during the request and
        after it."""
        run = {"running": True}

        def status():
            return run_status(running=run["running"])
        p = patch.object(ai_review, "status", side_effect=status)
        p.start()
        self.addCleanup(p.stop)
        self.open("unlabelled")
        self.js("window.vdMark = 1")
        self.gate.hold()
        self.click(FIRST, "true")
        self.click(SECOND, "true")
        self.until(lambda d: self.gate.calls == 1, "the first press reaches the server")
        for clip_id in (FIRST, SECOND):
            dataset.set_ai_verdict(clip_id, SURE_WAKE, ai_review.MODEL, "true", dataset.AI_APPLIED)
        run["running"] = False
        time.sleep(4)  # the poll (every 3 s) has seen the run end and is waiting to reload
        self.gate.open()
        for clip_id in (FIRST, SECOND):
            self.until(lambda d: self.err(clip_id) == AI_FIRST, "refused, and said why", timeout=10)
        self.until(lambda d: self.gate.calls == 2, "both sent")
        time.sleep(3)  # well past the reload's 1 s retry
        self.assertEqual(self.js("return window.vdMark"), 1)  # no reload: two conflicts are open
        for clip_id in (FIRST, SECOND):
            self.assertTrue(self.shown(clip_id))
            confirm = self.driver.find_element("css selector", f"#c-{clip_id} .vd-b-true")
            self.assertEqual((confirm.text, confirm.get_attribute("aria-label")), ("Confirm", "Confirm True wake"))
        self.click(FIRST, "true")  # Confirm
        self.until(lambda d: self.snack_text() == "7:20 PM clip → True wake", "saved this time")
        self.assertEqual((dataset.get(FIRST)["label"], dataset.get(FIRST)["label_source"]), ("true", "human"))
        self.until(lambda d: not self.shown(FIRST), "it leaves Unlabelled")
        # The reviewer's repro: Confirm during a connection drop, so the press and its status check
        # both fail (no answer), then back before the reload's next tick.
        self.gate.fail = self.cgate.fail = True
        self.gate.hold()
        sent = self.gate.calls
        self.click(SECOND, "true")  # Confirm
        self.until(lambda d: self.gate.calls == sent + 1, "the Confirm reaches the server")
        time.sleep(2.5)  # past the reload's 1 s retry, with the Confirm out
        self.assertTrue(self.busy())
        self.assertEqual(self.js("return window.vdMark"), 1)
        self.gate.open()
        self.until(lambda d: self.err(SECOND) == "It may not have saved. Reload the page to check. Reload",
                   "it can't tell", timeout=10)
        self.gate.fail = self.cgate.fail = False
        time.sleep(3)  # the reload would have run by now
        self.assertEqual(self.js("return window.vdMark"), 1)  # no reload: the conflict is still open
        self.assertTrue(self.busy())
        self.assertTrue(self.shown(SECOND))
        self.assertTrue(self.driver.find_element("css selector", f"#c-{SECOND} .vd-hide").is_displayed())
        self.assertEqual((dataset.get(SECOND)["label"], dataset.get(SECOND)["label_source"]), ("true", "ai"))
        self.driver.find_element("css selector", f"#c-{SECOND} .vd-hide").click()
        self.assertEqual(self.err(SECOND), "")
        self.assertTrue(self.js("return document.activeElement === document.querySelector("
                                "'#c-' + arguments[0] + ' .vd-b-true')", SECOND))
        self.assertEqual(self.js("return window.vdMark"), 1)  # the Undo bar is still open
        self.assertEqual(dataset.get(SECOND)["label_source"], "ai")  # its message hidden, not confirmed
        self.until(lambda d: self.safe_js("return document.readyState === 'complete' && !window.vdMark"),
                   "the AI-review reload, once both are settled", timeout=25)
        self.assertEqual((dataset.get(FIRST)["label"], dataset.get(FIRST)["label_source"]), ("true", "human"))

    def test_hide_message_is_ranked_like_clear(self):
        """ux: an open conflict's "Hide message" reads so, is muted and as wide as Clear (kiosk and
        phone), and on a phone the scroll that brings the message up brings it up too, 64 px clear
        of the bottom edge."""
        for width, height in ((1920, 1080), (390, 844)):
            with self.subTest(width=width):
                needs_you()
                self.viewport(width, height)
                self.open("unlabelled")
                if width < 700:  # the buttons at the bottom edge
                    self.js(SC + "var r = document.querySelector('#c-' + arguments[0] + ' .vd-acts')"
                            ".getBoundingClientRect(); sc.scrollBy(0, r.bottom - innerHeight + 4);", SECOND)
                    self.settled()
                hide = self.driver.find_element("css selector", f"#c-{SECOND} .vd-hide")
                self.assertFalse(hide.is_displayed())  # no message, no button
                dataset.set_ai_verdict(SECOND, SURE_WAKE, ai_review.MODEL, "true", dataset.AI_APPLIED)
                self.click(SECOND, "true")
                self.until(lambda d: self.err(SECOND) == AI_FIRST, "the AI got there first", timeout=10)
                self.settled()
                hide = self.driver.find_element("css selector", f"#c-{SECOND} .vd-hide")
                clear = self.driver.find_element("css selector", f"#c-{SECOND} .vd-b-unset")
                self.assertTrue(hide.is_displayed())
                self.assertEqual((hide.text, hide.get_attribute("aria-label")),
                                 ("Hide message", "Hide the message for the Yesterday, 6:15 PM clip"))
                look = ("var s = getComputedStyle(arguments[0]); return [s.color, s.fontWeight, s.fontSize,"
                        " arguments[0].getBoundingClientRect().width];")
                h, c = self.js(look, hide), self.js(look, clear)
                self.assertEqual(h[:3], c[:3], "styled like Clear")
                self.assertAlmostEqual(h[3], c[3], delta=1, msg="as wide as Clear")
                self.assertLessEqual(hide.size["height"], clear.size["height"] + 1, "Hide message on one line")
                self.assertTrue(self.js("return arguments[0].scrollWidth <= arguments[0].clientWidth", hide), "clipped")
                self.assertGreaterEqual(hide.size["height"], 48)
                if width < 700:
                    self.assert_clear_of_the_bottom(hide, "Hide message")
                hide.click()
                self.until(lambda d: not self.busy(), "idle", timeout=15)

    def test_keyboard_only(self):
        """Label with Enter, Undo with Ctrl+Z, dismiss with Esc; focus lands somewhere sensible."""
        from selenium.webdriver.common.keys import Keys

        self.open()
        self.js("document.querySelector('#c-' + arguments[0] + ' .vd-b-true').focus()", FIRST)
        self.keys(Keys.ENTER)
        self.until(lambda d: (self.snack_text() or "").startswith("7:20 PM clip → True wake"), "Undo bar")
        self.assertEqual(self.snack().find_element("css selector", "kbd").get_attribute("textContent"), "Ctrl+Z")
        self.until(lambda d: self.live() == "7:20 PM clip labelled True wake. Undo with Control Z.", "announced")
        self.until(lambda d: self.focused_row() == [SECOND, "AUDIO"], "focus on the next clip")
        self.keys("z", ctrl=True)
        self.until(lambda d: self.shown(FIRST), "Undo from the keyboard")
        self.assertIsNone(dataset.get(FIRST)["label"])
        self.until(lambda d: self.live() == "Undone. 7:20 PM clip is back in Needs you.", "Undo announced")
        self.until(lambda d: (self.focused_row() or [None])[0] == FIRST, "focus on the clip put back")
        # Label again, Tab to the Undo bar, Esc: the bar goes and focus returns to where it was.
        self.until(lambda d: self.snack_text() is None, "the bar closes", timeout=6)
        self.js("document.querySelector('#c-' + arguments[0] + ' .vd-b-false').focus()", FIRST)
        self.keys(Keys.ENTER)
        self.until(lambda d: (self.snack_text() or "").startswith("7:20 PM clip → False wake"), "Undo bar")
        self.until(lambda d: self.focused_row() == [SECOND, "AUDIO"], "focus on the next clip")
        last = None
        for _ in range(60):
            if self.js("return document.activeElement.classList.contains('vd-undo')"):
                break
            last = self.js("var a = document.activeElement; return a.closest('tr.vd-row') ? a : null")
            self.keys(Keys.TAB)
        self.assertTrue(self.js("return document.activeElement.classList.contains('vd-undo')"), "Tab reaches Undo")
        time.sleep(7)  # focus on the bar holds it open
        self.assertIsNotNone(self.snack_text())
        self.keys(Keys.ESCAPE)
        self.until(lambda d: self.snack_text() is None, "Esc dismisses")
        self.assertTrue(self.js("return document.activeElement === arguments[0]", last), "focus went back")
        self.assertEqual(dataset.get(FIRST)["label"], "false")

    def test_hover_and_focus_pause_the_undo_bar_separately(self):
        from selenium.webdriver.common.action_chains import ActionChains

        self.open()
        self.click(FIRST, "true")
        self.until(lambda d: self.snack_text(), "Undo bar")
        bar, filters = self.snack(), self.driver.find_element("id", "vd-filters")
        undo = bar.find_element("css selector", ".vd-undo")
        self.js("arguments[0].focus()", undo)  # while the row is still leaving
        self.until(lambda d: not self.shown(FIRST), "the row left")
        self.assertTrue(self.js("return document.activeElement === arguments[0]", undo),
                        "the row leaving took focus away from Undo")
        ActionChains(self.driver).move_to_element(bar).perform()
        ActionChains(self.driver).move_to_element(filters).perform()  # hover ends; focus still holds it
        time.sleep(7)
        self.assertIsNotNone(self.snack_text())
        self.js("document.querySelector('#c-' + arguments[0] + ' audio').focus()", SECOND)
        ActionChains(self.driver).move_to_element(bar).perform()  # focus ends; hover holds it
        time.sleep(7)
        self.assertIsNotNone(self.snack_text())
        ActionChains(self.driver).move_to_element(filters).perform()
        self.until(lambda d: self.snack_text() is None, "the bar closes once neither holds it", timeout=8)

    def test_the_row_stamps_then_leaves_smoothly(self):
        """At normal speed: the stamp shows first and the row keeps its height; then the rows below
        move up over several frames, without a reload. Kiosk table and phone cards."""
        for width, height in ((390, 844), (1920, 1080)):
            with self.subTest(width=width):
                needs_you()
                self.viewport(width, height)
                self.open()
                self.js(SC + "window.vdMark = 1; window.vdFrames = [];"
                        "var a = document.getElementById('c-' + arguments[0]),"
                        "    b = document.getElementById('c-' + arguments[1]);"
                        "(function tick() {"
                        "  vdFrames.push({t: performance.now(), c: a.className, h: a.hidden,"
                        "                 y: b.getBoundingClientRect().top + sc.scrollTop});"
                        "  if (!a.hidden || vdFrames.length < 3) requestAnimationFrame(tick);"
                        "})();", FIRST, SECOND)
                self.click(FIRST, "true")
                self.until(lambda d: not self.shown(FIRST), "the row leaves")
                frames = self.js("return vdFrames")
                self.assertEqual(self.js("return window.vdMark"), 1)  # never reloaded

                def first(word):
                    return next(i for i, f in enumerate(frames) if word in f["c"].split())
                pressed, stamped, out = first("busy"), first("stamp"), first("out")
                self.assertGreaterEqual(frames[out]["t"] - frames[stamped]["t"], 400, "the stamp shows before the exit")
                start = frames[pressed]["y"]
                for f in frames[pressed:out]:
                    self.assertAlmostEqual(f["y"], start, delta=0.5, msg="nothing moves until the collapse")
                end = frames[-1]["y"]
                self.assertLess(end, start - 40)
                between = {round(f["y"]) for f in frames[out:] if end + 1 < f["y"] < start - 1}
                trace = [(round(f["t"] - frames[0]["t"]), f["c"].replace("vd-row", "").strip(), round(f["y"], 1))
                         for f in frames]
                self.assertGreaterEqual(len(between), 3, f"the next row moves smoothly: {trace}")

    def test_phone_undo_bar_never_covers_the_next_card(self):
        self.viewport(390, 844)
        self.open()
        # The first card at the bottom of the screen: once it has gone, the next would sit under the bar.
        self.js(SC + "var r = document.getElementById('c-' + arguments[0]).getBoundingClientRect();"
                "sc.scrollBy(0, r.bottom - innerHeight + 4);", FIRST)
        self.settled()
        # The hub decides where its hint goes (it now steps aside from whole rows by itself), so a
        # stand-in hint checks this page's own rule: no hint at all while the bar shows.
        self.js("var h = document.createElement('div'); h.className = 'hub-scroll-hint on'; h.id = 'vd-probe-hint';"
                "document.body.appendChild(h);")
        self.assertNotEqual(self.js("return getComputedStyle(document.getElementById('vd-probe-hint')).display"),
                            "none")
        y0 = self.js(SC + "return sc.scrollTop")
        self.click(FIRST, "true")
        self.until(lambda d: not self.shown(FIRST) and self.snack_text(), "the row left, Undo bar")
        self.until(lambda d: not self.js("return document.getElementById('vd-list').classList.contains('moving')"),
                   "rows settled")
        self.settled()
        bar, acts, card = self.js(
            "var r = document.getElementById('c-' + arguments[0]);"
            "return [document.getElementById('vd-snack'), r.querySelector('.vd-acts'), r].map(function (e) {"
            "  var b = e.getBoundingClientRect(); return {top: b.top, bottom: b.bottom}; });", SECOND)
        self.assertGreater(self.js(SC + "return sc.scrollTop"), y0, "it had to scroll")
        gap = bar["top"] - acts["bottom"]
        self.assertGreaterEqual(gap, 11, "the bar covers the next card's buttons")
        self.assertLessEqual(gap, 14, "scrolled further than the overlap")
        self.assertGreaterEqual(card["top"], 0)
        self.assertTrue(self.js("return [].every.call(document.querySelectorAll('.hub-scroll-hint'),"
                                "function (h) { return getComputedStyle(h).display === 'none'; })"),
                        "the scroll hint steps aside for the bar")

    def test_last_clip_leaves_an_empty_state(self):
        dataset.set_label(SECOND, "false")
        dataset.set_label(THIRD, "false")
        self.open()
        self.click(FIRST, "false")
        empty = self.driver.find_element("id", "vd-empty")
        self.until(lambda d: empty.is_displayed(), "empty state")
        self.assertEqual(empty.text, "Nothing needs you. Every clip is labelled, or the AI was sure of it.")
        self.assertEqual(self.js("return document.activeElement.id"), "vd-empty")

    def test_reduced_motion_removes_the_row_in_one_step(self):
        self.motion(reduce=True)
        self.open()
        self.click(FIRST, "true")
        self.until(lambda d: "stamp" in d.find_element("id", f"c-{FIRST}").get_attribute("class"), "stamp")
        self.until(lambda d: not self.shown(FIRST), "removed")
        self.assertEqual(self.js("return document.querySelector('#c-' + arguments[0]).className", FIRST).split().count("out"), 0)

    def test_buttons_sit_side_by_side(self):
        """True wake / False wake on one line, >= 112x48, 12 px apart; full width on phones."""
        for width, height in ((1920, 1080), (390, 844)):
            with self.subTest(width=width):
                self.viewport(width, height)
                self.open()
                t, f, row, audio = self.js(
                    "var r = document.getElementById('c-' + arguments[0]);"
                    "return ['.vd-b-true', '.vd-b-false', null, 'audio'].map(function (s) {"
                    "  var b = (s ? r.querySelector(s) : r).getBoundingClientRect();"
                    "  return {x: b.left, y: b.top, w: b.width, h: b.height}; });", FIRST)
                self.assertEqual(round(t["y"]), round(f["y"]))
                self.assertAlmostEqual(f["x"] - (t["x"] + t["w"]), 12, delta=0.5)
                for b in (t, f):
                    self.assertGreaterEqual(b["w"], 112)
                    self.assertGreaterEqual(b["h"], 48)
                self.assertEqual(round(audio["h"]), 48)
                chips = self.js("return [].map.call(document.querySelectorAll('#vd-filters a'),"
                                "function (a) { return a.getBoundingClientRect().height; })")
                self.assertTrue(all(h >= 48 for h in chips), chips)
                if width < 700:  # the pair spans the card (14 px padding each side)
                    self.assertAlmostEqual(t["w"] + 12 + f["w"], row["w"] - 28, delta=1)
                    self.assertAlmostEqual(audio["w"], row["w"] - 28, delta=1)
                else:
                    # "Then you said" on one line; "7:20:28 PM" never broken.
                    heights = self.js("return [].map.call(document.querySelectorAll('.vd-tbl th'), function (t) {"
                                      "  return [t.textContent, t.getBoundingClientRect().height]; });")
                    heights = dict(heights)
                    self.assertAlmostEqual(heights["Then you said"], heights["Time"], delta=1)
                    self.assertTrue(self.js(
                        "return [].every.call(document.querySelectorAll('.vd-time'), function (e) {"
                        "  return e.getClientRects().length === 1; });"))
                    for label in ("needs_review", ""):  # every column filled: the widest table
                        self.open(label)
                        self.assertLessEqual(self.js("var w = document.querySelector('.vd-wrap');"
                                                     "return w.scrollWidth - w.clientWidth;"), 0, label)
                        self.assertTrue(self.js(
                            "var w = document.querySelector('.vd-wrap').getBoundingClientRect();"
                            "return [].every.call(document.querySelectorAll('.vd-acts .vd-b'), function (b) {"
                            "  var r = b.getBoundingClientRect(); return r.right <= w.right && r.left >= w.left; });"),
                            f"a label button sticks out of the card ({label or 'all'})")
                # An AI label has three buttons (True, False, Clear): True and False side by side,
                # Clear under True, and the column no wider than for two.
                self.open("ai")
                ai_row = self.js("return document.querySelector('tr.vd-row').id")
                t, f, c = self.js(
                    "var r = document.querySelector('tr.vd-row');"
                    "return ['.vd-b-true', '.vd-b-false', '.vd-b-unset'].map(function (s) {"
                    "  var b = r.querySelector(s).getBoundingClientRect();"
                    "  return {x: b.left, y: b.top, w: b.width, h: b.height}; });")
                self.assertEqual(round(t["y"]), round(f["y"]), ai_row)
                self.assertAlmostEqual(f["x"] - (t["x"] + t["w"]), 12, delta=0.5)
                self.assertAlmostEqual(c["x"], t["x"], delta=0.5)
                self.assertAlmostEqual(c["y"], t["y"] + t["h"] + 12, delta=0.5)
                for b in (t, f, c):
                    self.assertGreaterEqual(b["w"], 112)
                    self.assertGreaterEqual(b["h"], 48)
                self.assertLessEqual(self.js("var w = document.querySelector('.vd-wrap');"
                                             "return w.scrollWidth - w.clientWidth;"), 0, "ai")
                self.assertTrue(self.js(
                    "var w = document.querySelector('.vd-wrap').getBoundingClientRect();"
                    "return [].every.call(document.querySelectorAll('.vd-acts .vd-b'), function (b) {"
                    "  var r = b.getBoundingClientRect(); return r.right <= w.right && r.left >= w.left; });"),
                    "an AI row's button sticks out of the card")

    def in_the_hub(self):
        """Render the page as production does: with the app runtime's own templates and static
        files (base.html, hub_settings/_layout.html) ahead of the hub's, so the card has the real
        container (no settings nav, one column). The window then stands for the hub's frame,
        which is as wide as the browser window (measured on Mercer Island)."""
        templates = copy.deepcopy(settings.TEMPLATES)
        templates[0]["DIRS"] = [str(RUNTIME / "templates"), *templates[0].get("DIRS", [])]
        runtime = override_settings(TEMPLATES=templates,
                                    STATICFILES_DIRS=[str(RUNTIME / "static"), *settings.STATICFILES_DIRS])
        runtime.enable()
        self.addCleanup(runtime.disable)

    def desktop(self, width, zoom=1.0, height=1080):
        """A desktop browser ``width`` px wide at ``zoom`` (125% is 1.25): the page gets
        width / zoom CSS px, drawn at zoom device px each, as browser zoom does."""
        self.driver.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {
            "width": round(width / zoom), "height": round(height / zoom), "deviceScaleFactor": zoom,
            "mobile": False})

    def contained(self, where):
        """What on the page sticks out of its card, of a box that clips it, or of the window."""
        got = self.js(CONTAINED)
        return [f"{where}: {got['n']} things stick out of what holds them, e.g. {got['out']}"] if got["n"] else []

    def whole_words(self, where):
        """Which ordinary words are split over two lines, or which lines start with punctuation."""
        got = self.js(WORDS)
        out = [f"{where}: {got['n']} words split or misplaced, e.g. {got['bad']}"] if got["n"] else []
        if got["np"]:
            out.append(f"{where}: {got['np']} pairs split over lines, e.g. {got['pairs']}")
        return out

    def display_names(self, where, need=0):
        """Whether the display names show (at least ``need`` of them, ``need`` cut short with an
        ellipsis) with the whole name as their tooltip."""
        got = self.js(NAMES)
        out = [f"{where}: display names without the whole name as their tooltip: {got['bad']}"] if got["bad"] else []
        if got["names"] < need or got["cut"] < need:
            out.append(f"{where}: display names: {got['names']} shown, {got['cut']} cut short (wanted {need})")
        return out

    SIZES = ([(w, 1.0) for w in sorted(set(range(601, 1921, 80)) | {
        390, 640, 641, 700, 760, 761, 800, 880, 958, 959, 960, 961, 1024, 1280, 1366, 1440, 1536, 1680, 1920}
        | {w - 17 for w in (777, 976, 1280, 1440, 1680, 1920)})]  # 17 px less: a classic scrollbar
        + [(1920, 1.25), (1920, 1.5), (1680, 1.25), (1680, 1.5), (1440, 1.25), (1366, 1.25), (1280, 1.25), (1280, 1.5)])

    @staticmethod
    def where(state, width, zoom):
        return f"{state} at {width} px" + (f" {round(zoom * 100)}% ({round(width / zoom)} CSS px)" if zoom != 1 else "")

    @staticmethod
    def report(problems, states, sizes):
        summary = [f"{s}: {len({p.split(':')[0] for p in problems if p.startswith(s + ' at ')})} of "
                   f"{len(sizes)} sizes fail" for s in states]
        shown = [p for p in problems if ": could not set it up at " in p]
        shown += [p for s in states for p in [q for q in problems if q.startswith(s + " at ")][:8]]
        kinds = {"sideways": "scrolls sideways", "contained": "stick out of what holds", "words": "words split",
                 "buttons wrap": "words wrap or spill", "names": "display names", "setup": "could not set it up"}
        tally = ", ".join(f"{k} {sum(v in p for p in problems)}" for k, v in kinds.items())
        return "\n".join(summary + shown) + f"\n({len(problems)} problems in all: {tally})"

    def test_the_table_fits_its_card_at_every_width(self):
        """b14 escaped to Mercer Island with False wake cut off at the card's right edge, on a
        1920 px window. The page sits in the hub's frame in a card at most 898 px wide, and with
        real clips ("max_seconds", 6 turns; long transcripts) the columns' minimum widths added up
        to 926 px, so the label column was clipped; between 641 and 760 px nothing fitted.

        In the runtime's real layout, with real-length clips, sweep a phone-width window (390 px),
        the desktop widths (601-1920 px every 80 px, the common ones, both sides of each
        breakpoint, 17 px less for a classic scrollbar) and 125% and 150% zoom, for All, Needs you,
        Labelled by AI (three buttons) and an open conflict (Confirm, False wake, Clear, the message
        and Hide message, opened at 1920, 959 and 761 px). Nothing in the table may reach past the
        card, no control past its row; nothing on the page past its card, a box that clips it or the
        window; no button's words may wrap or spill; neither the card nor the page may scroll
        sideways; and the short columns' words stay whole (only a long word in what was said or
        heard may break), with no line starting with punctuation. Displays named at the 64-letter
        limit (and the reviewer's 27-letter "UpstairsGuestBedroomDisplay") stop with an ellipsis,
        the whole name in their tooltip, and never widen the table."""
        real_length_clips()
        self.in_the_hub()
        sizes = self.SIZES
        problems, states = [], []

        def sweep(state, setup, three=0, hide=0, start=1920):
            states.append(state)
            self.desktop(start)
            try:
                setup()
            except Exception as e:  # e.g. a button out of reach behind the card's edge
                problems.append(f"{state}: could not set it up at {start} px: {type(e).__name__}: "
                                f"{str(e).splitlines()[0] if str(e) else ''}")
                return
            for width, zoom in sizes:
                self.desktop(width, zoom)
                css = round(width / zoom)
                got = self.js(FITS)
                where = self.where(state, width, zoom)
                if not got["runtime"]:
                    problems.append(f"{where}: not the runtime's layout")
                if abs(got["card"] - card_width(css)) > 1:  # the test drifted from the hub's real container
                    problems.append(f"{where}: the card is {got['card']} px, the hub's is {card_width(css)} px")
                if got["n"] or got["scroll"] > 0 or got["page"] > 0:
                    problems.append(f"{where}: card {got['card']} px, scrolls sideways {got['scroll']} px "
                                    f"(page {got['page']} px), {got['n']} things stick out, e.g. {got['out']}, "
                                    f"columns {got['cols']}")
                if got["nw"]:
                    problems.append(f"{where}: {got['nw']} buttons' words wrap or spill, e.g. {got['wrapped']}")
                if got["buttons"] < 2 or got["three"] < three or got["hide"] < hide:
                    problems.append(f"{where}: missing what it checks ({got['buttons']} buttons, "
                                    f"{got['three']} three-button rows, {got['hide']} Hide message)")
                problems.extend(self.contained(where))
                problems.extend(self.whole_words(where))
                problems.extend(self.display_names(where, need=1))

        sweep("All", lambda: self.open(""))
        sweep("Needs you", lambda: self.open())
        sweep("Labelled by AI", lambda: self.open("ai"), three=2)

        def conflict():
            needs_you()
            self.open("unlabelled")
            dataset.set_ai_verdict(FIRST, SURE_WAKE, ai_review.MODEL, "true", dataset.AI_APPLIED)
            self.click(FIRST, "true")
            self.until(lambda d: self.err(FIRST) == AI_FIRST, "the AI got there first", timeout=10)
            self.settled()
        sweep("An open conflict", conflict, three=1, hide=1)
        # Hide message takes Clear's width when the message appears: open it where Clear is
        # widest (stacked) and narrowest, then sweep.
        sweep("A conflict opened at 959 px", conflict, three=1, hide=1, start=959)
        sweep("A conflict opened at 761 px", conflict, three=1, hide=1, start=761)
        if problems:
            self.fail(self.report(problems, states, sizes))

    def elapsed_time_shown(self, clip_id):
        """Whether Chromium's player for ``clip_id`` shows the elapsed time (it drops it, without
        a sign, when the player is narrower than about 144 px)."""
        self.driver.execute_cdp_cmd("DOM.getDocument", {"depth": 0})
        audio = self.driver.execute_cdp_cmd("Runtime.evaluate", {
            "expression": f"document.querySelector('#c-{clip_id} audio')"})["result"]["objectId"]
        node = self.driver.execute_cdp_cmd("DOM.describeNode", {"objectId": audio, "depth": -1, "pierce": True})["node"]

        def find(n):
            a = n.get("attributes", [])
            if "pseudo" in a and a[a.index("pseudo") + 1] == "-webkit-media-controls-current-time-display":
                return n
            for c in n.get("children", []) + n.get("shadowRoots", []):
                if (got := find(c)):
                    return got
        shown = find(node)
        if not shown:
            return False
        try:
            return self.driver.execute_cdp_cmd("DOM.getBoxModel", {"backendNodeId": shown["backendNodeId"]})["model"]["width"] > 0
        except Exception:  # no box: not shown
            return False

    def test_the_player_shows_the_elapsed_time_while_playing(self):
        """Narrowed to 136 px to fit the table, the player dropped the elapsed time while it
        played (it shows from about 144 px). At every layout it keeps it."""
        real_length_clips()
        self.in_the_hub()
        dataset.wav_path(REAL).write_bytes(clips.wav_bytes(silence(20)))
        missing = []
        for width in (390, 760, 761, 959, 960, 1280, 1920):
            self.desktop(width)
            self.open()
            self.js("var a = document.querySelector('#c-' + arguments[0] + ' audio'); a.muted = true; a.play();", REAL)
            self.until(lambda d: self.js("var a = document.querySelector('#c-' + arguments[0] + ' audio');"
                                         "return !a.paused && a.currentTime > 0.5", REAL), "playing", timeout=10)
            if not self.elapsed_time_shown(REAL):
                player = self.js("return document.querySelector('#c-' + arguments[0] + ' audio')"
                                 ".getBoundingClientRect().width", REAL)
                missing.append(f"{width} px (player {player} px)")
            self.js("document.querySelector('#c-' + arguments[0] + ' audio').pause();", REAL)
        self.assertEqual(missing, [], "the player hides the elapsed time while playing")

    def test_every_state_stays_in_its_cards(self):
        """Not just the table: the AI card (reviewing, stopped with its longest message, paused),
        the empty list, a "Not saved" message and the Undo bar keep everything inside its
        card and the window at every size, and the short columns keep their words whole. The
        check itself catches a control pushed past its card's edge without the page scrolling
        (the AI review button 30 px right at 601 px)."""
        real_length_clips()
        self.in_the_hub()
        sizes = self.SIZES
        problems, states = [], []
        # The checker sees what the page's scroll width doesn't.
        self.desktop(601)
        self.open()
        self.js("var b = document.getElementById('vd-ai-btn'); b.style.position = 'relative'; b.style.left = '30px';")
        caught = self.contained("the AI review button moved 30 px right at 601 px")
        self.assertTrue(caught and "#vd-ai-btn" in caught[0], caught)

        def status(running, **fields):
            return lambda: run_status(running=running, **fields)

        def sweep(state, setup, check=None, names=1):
            states.append(state)
            self.desktop(1920)
            try:
                setup()
            except Exception as e:
                problems.append(f"{state}: could not set it up at 1920 px: {type(e).__name__}: "
                                f"{str(e).splitlines()[0] if str(e) else ''}")
                return
            for width, zoom in sizes:
                self.desktop(width, zoom)
                # Crossing a breakpoint slides the Undo bar to its new place: measure where it stops.
                self.until(lambda d: self.js("return !document.getAnimations().some(function (a) {"
                                             " return a instanceof CSSTransition && a.playState === 'running'; })"),
                           "transitions end", timeout=5)
                where = self.where(state, width, zoom)
                if check and not check():
                    problems.append(f"{where}: missing what it checks")
                problems.extend(self.contained(where))
                problems.extend(self.whole_words(where))
                problems.extend(self.display_names(where, need=names))

        # While a run goes on, its message is redrawn from every poll: the longest one stays through
        # the sweep. Finished, the longest message with the "can't get the progress" line under it
        # (shown for the sweep; it is a running page's).
        with patch.object(ai_review, "status", side_effect=status(True, **LONGEST)):
            sweep("AI reviewing", lambda: self.open(),
                  lambda: self.driver.find_element("id", "vd-ai-bar").is_displayed()
                  and self.driver.find_element("css selector", "#vd-ai-msg .vd-ai-err").is_displayed())

        def longest():
            self.open()
            self.js("var p = document.getElementById('vd-ai-poll'); p.textContent = arguments[0]; p.hidden = false;",
                    OFFLINE)
        with patch.object(ai_review, "status", side_effect=status(False, **LONGEST)):
            sweep("AI stopped, the longest message", longest,
                  lambda: self.js("var m = document.getElementById('vd-ai-msg');"
                                  "var adv = m.querySelector('.vd-ai-adv').getBoundingClientRect().left;"
                                  "var lines = [].slice.call(m.querySelectorAll('.vd-ai-kinds li'));"
                                  # the reasons line up under the heading, as the advice does (the
                                  # hub's base.html styles every li as a centred, padded flex card)
                                  "return /2\\u00a0· Other reasons/.test(m.textContent) && m.querySelectorAll('.vd-ai-skip').length == 2"
                                  " && lines.length == 4 && lines.every(function (li) {"
                                  "     var r = document.createRange(); r.selectNodeContents(li);"
                                  "     return Math.abs(r.getBoundingClientRect().left - adv) < 1; })"
                                  " && !document.getElementById('vd-ai-poll').hidden"
                                  " && document.querySelector('.vd-ai-hide').offsetHeight >= 48"))
        with patch.object(ai_review, "status", side_effect=status(False, paused=True, wait_seconds=600,
                                                                   interrupted=True)):
            sweep("AI paused", lambda: self.open(),
                  lambda: len(self.driver.find_elements("css selector", "#vd-ai-msg .vd-ai-note")) == 2)
        sweep("Empty", lambda: self.open("false"), lambda: self.driver.find_element("id", "vd-empty").is_displayed(),
              names=0)

        def not_saved():
            needs_you()
            self.open()
            self.gate.fail = True
            try:
                self.click(REAL, "true")
                self.until(lambda d: d.find_element("css selector", f"#c-{REAL} .vd-err").is_displayed(), "error")
            finally:
                self.gate.fail = False
            self.settled()
        sweep("Not saved", not_saved, lambda: self.driver.find_element("css selector", f"#c-{REAL} .vd-err").is_displayed())
        # The Undo bar, held open while the sizes change (it closes after 6 s).
        added = self.driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {"source": HOLD_SNACK})
        self.addCleanup(self.driver.execute_cdp_cmd, "Page.removeScriptToEvaluateOnNewDocument",
                        {"identifier": added["identifier"]})

        def undo_bar():
            needs_you()
            self.open()
            self.click(REAL, "true")
            self.until(lambda d: self.snack_text(), "Undo bar", timeout=10)
            self.settled()
        sweep("The Undo bar", undo_bar, lambda: self.snack().is_displayed())
        if problems:
            self.fail(self.report(problems, states, sizes))

    # --- the AI card's message (#32) ------------------------------------------------------

    def ai_run(self, **fields):
        """Serve ai_review.status() for a run like ``fields`` (change self.ai_fields to change it);
        returns the mock, which counts the polls."""
        self.ai_fields = dict(fields)
        p = patch.object(ai_review, "status", side_effect=lambda: run_status(**self.ai_fields))
        mock = p.start()
        self.addCleanup(p.stop)
        return mock

    def stub_polls(self):
        added = self.driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {"source": POLL_STUB})
        self.addCleanup(self.driver.execute_cdp_cmd, "Page.removeScriptToEvaluateOnNewDocument",
                        {"identifier": added["identifier"]})

    def polls(self):
        return self.safe_js("return window.vdPolls") or 0

    def ai_heading(self):
        return self.js("var h = document.querySelector('#vd-ai-msg .vd-ai-err .vd-ai-h');"
                       "return h && !h.closest('.vd-ai-err').hidden ? h.textContent : null;")

    def test_the_message_stays_across_polls(self):
        """b15: the poll rewrote "So far" from the counts and dropped the run's error. It is
        redrawn whole from every poll (never gone between two), follows the counts, and stays
        once the run ends."""
        self.ai_run(kinds={ai_review.UNREACHABLE: 2}, done=2, total=9)
        self.stub_polls()
        self.open()
        heading = "2 clips not checked: couldn't reach Azure Speech."
        self.assertEqual(self.ai_heading(), heading)
        # Count every moment the message isn't on the page (a poll that drops it, even briefly).
        self.js("window.vdGone = 0; var box = document.getElementById('vd-ai-msg');"
                "new MutationObserver(function () { if (!box.querySelector('.vd-ai-err')) window.vdGone++; })"
                ".observe(box, {childList: true, subtree: true, characterData: true});")
        self.until(lambda d: self.polls() >= 4, "four polls", timeout=20)
        self.assertEqual(self.ai_heading(), heading)
        self.assertEqual(self.js("return document.getElementById('vd-ai-last').textContent"),
                         "So far: 0 labelled by AI, 1 need you, 2 not checked")
        self.ai_fields.update(kinds={ai_review.UNREACHABLE: 3}, done=3)
        self.until(lambda d: self.ai_heading() == "3 clips not checked: couldn't reach Azure Speech.",
                   "the next count", timeout=10)
        self.until(lambda d: self.js("return document.getElementById('vd-ai-state').textContent") == "Reviewing… 3 of 9",
                   "the progress")
        start = self.polls()
        self.until(lambda d: self.polls() >= start + 2, "two more polls", timeout=15)
        self.assertEqual(self.js("return window.vdGone"), 0)
        # The run ends (stopped): the page reloads and the message is still there.
        self.js("window.vdMark = 1")
        self.ai_fields.update(running=False, stop_kind=ai_review.UNREACHABLE)
        self.until(lambda d: self.safe_js("return document.readyState === 'complete' && !window.vdMark"),
                   "the reload", timeout=15)
        self.assertEqual(self.ai_heading(), "Stopped: couldn't reach Azure Speech (3 clips not checked).")
        self.assertEqual(self.js("return document.getElementById('vd-ai-last').textContent"),
                         "Last run: 0 labelled by AI, 1 need you, 3 not checked")
        time.sleep(4)
        self.assertEqual(self.polls(), 0)  # no poll once the run is over
        self.assertIsNotNone(self.ai_heading())

    def test_failed_polls_say_so_and_signed_out_stops_them(self):
        self.ai_run(kinds={ai_review.UNREACHABLE: 1}, done=1, total=9)
        self.stub_polls()
        self.open()
        poll_line = "return (function (p) { return p.hidden ? null : p.textContent; })(document.getElementById('vd-ai-poll'))"
        self.js("window.vdPollFail = 'down'")
        start = self.polls()
        self.until(lambda d: self.polls() >= start + 2, "two failed polls", timeout=15)
        self.assertIsNone(self.js(poll_line))  # two in a row: not yet
        self.until(lambda d: self.js(poll_line) == OFFLINE, "the third says so", timeout=10)
        self.assertGreaterEqual(self.polls(), start + 3)
        self.assertIsNotNone(self.ai_heading())  # the message stays meanwhile
        self.assertNotIn("vd-no", self.js("return document.getElementById('vd-ai-poll').className"))  # quiet, not red
        self.js("window.vdPollFail = '502'")  # the proxy answers, but not the app: still failing
        time.sleep(4)
        self.assertEqual(self.js(poll_line), OFFLINE)
        self.js("window.vdPollFail = null")
        self.until(lambda d: self.js(poll_line) is None, "a good reply clears it", timeout=10)
        # Signed out: the poll gets a 403, says so and stops asking.
        self.sign_out()
        self.until(lambda d: self.js(poll_line) == "Signed out. Reload the page and sign in.", "signed out",
                   timeout=10)
        self.assertIn("vd-no", self.js("return document.getElementById('vd-ai-poll').className"))
        stopped = self.polls()
        time.sleep(7)
        self.assertEqual(self.polls(), stopped)
        self.assertIsNotNone(self.ai_heading())  # the last message is still there

    def test_hide_message_is_remembered_per_run_and_message(self):
        self.ai_run(kinds={ai_review.UNREACHABLE: 2}, done=2, total=9)
        self.stub_polls()
        self.open()
        hide = self.driver.find_element("css selector", "#vd-ai-msg .vd-ai-hide")
        self.assertGreaterEqual(hide.size["height"], 48)
        self.assertEqual(hide.text, "Hide message")
        hide.click()
        self.until(lambda d: self.ai_heading() is None, "hidden")
        self.assertEqual(self.js("return document.activeElement.id"), "vd-ai-last")  # focus isn't lost
        start = self.polls()
        self.until(lambda d: self.polls() >= start + 2, "two polls", timeout=15)
        self.assertIsNone(self.ai_heading())  # the polls don't bring it back
        self.open()
        self.assertIsNone(self.ai_heading())  # nor does a reload
        # A higher count is a new message: it shows again.
        self.ai_fields.update(kinds={ai_review.UNREACHABLE: 3}, done=3)
        self.until(lambda d: self.ai_heading() == "3 clips not checked: couldn't reach Azure Speech.", "shown again",
                   timeout=10)
        self.driver.find_element("css selector", "#vd-ai-msg .vd-ai-hide").click()
        self.until(lambda d: self.ai_heading() is None, "hidden again")
        # The next run: its message shows, even in the same words.
        self.ai_fields.update(started_at="2026-12-05T05:00:00+00:00")
        self.until(lambda d: self.ai_heading() == "3 clips not checked: couldn't reach Azure Speech.", "a new run",
                   timeout=10)
        # Notes and skipped lines have no Hide button.
        self.ai_fields.update(kinds={}, skipped={ai_review.CLIP_GONE: 1}, paused=True)
        self.until(lambda d: self.js("return document.querySelectorAll('#vd-ai-msg .vd-ai-note, #vd-ai-msg .vd-ai-skip')"
                                     ".length") == 2, "a note and a skipped line", timeout=10)
        self.assertEqual(self.js("return document.querySelectorAll('#vd-ai-msg button').length"), 0)

    def test_one_poll_at_a_time_and_late_replies_are_ignored(self):
        """A slow poll overlapped the next, and an older reply could land last. Now one poll is out
        at a time; one with no answer in 10 s is a failed poll, and its reply, if it comes after
        all, is dropped. A reply the page can't draw ({}) is a failed poll, not a blank card.
        "Signed out" stays, whatever older polls do after it."""
        self.ai_run(kinds={ai_review.UNREACHABLE: 2}, done=2, total=9)
        self.stub_polls()
        self.open()
        state = "return document.getElementById('vd-ai-state').textContent"
        poll_line = "return (function (p) { return p.hidden ? null : p.textContent; })(document.getElementById('vd-ai-poll'))"
        held = lambda: self.js("return window.vdHeld.length")  # noqa: E731
        five = "5 clips not checked: couldn't reach Azure Speech."
        self.js("window.vdHold = true")
        self.until(lambda d: held() == 1, "a poll held", timeout=10)
        sent = self.polls()
        time.sleep(7)  # two more ticks: neither sends while the first is out
        self.assertEqual(self.polls(), sent)
        # No answer in 10 s: a failed poll (quietly: one isn't three); the next one goes out.
        self.until(lambda d: held() == 2, "the next poll, once the first gave up", timeout=10)
        self.assertIsNone(self.js(poll_line))
        self.ai_fields.update(kinds={ai_review.UNREACHABLE: 5}, done=5)
        self.js("vdRelease(1, 'real')")
        self.until(lambda d: self.ai_heading() == five, "the newer reply")
        # The first poll's reply comes after all, with older counts: dropped.
        older = json.dumps(run_status(kinds={ai_review.UNREACHABLE: 1}, done=1, total=9))
        self.js("vdRelease(0, {status: 200, body: arguments[0]})", older)
        time.sleep(1)
        self.assertEqual((self.ai_heading(), self.js(state)), (five, "Reviewing… 5 of 9"))
        # {} three times: the quiet line, and the card as it was.
        self.until(lambda d: held() == 3, "the next poll", timeout=10)
        self.js("window.vdPollFail = 'empty'; window.vdHold = false; vdRelease(2, 'real')")
        self.until(lambda d: self.js(poll_line) == OFFLINE, "three unusable replies", timeout=15)
        self.assertEqual((self.ai_heading(), self.js(state)), (five, "Reviewing… 5 of 9"))
        self.assertTrue(self.js("return !!document.getElementById('vd-ai-last').textContent.startsWith('So far: ')"))
        self.js("window.vdPollFail = null")
        self.until(lambda d: self.js(poll_line) is None, "a good reply clears it", timeout=10)
        # Two polls give up (two failures), then one says signed out; the two fail after that.
        n = held()
        self.js("window.vdHold = true")
        self.until(lambda d: held() == n + 3, "three polls, each after the last gave up", timeout=45)
        self.js("vdRelease(arguments[0], {status: 403, body: '{}'})", n + 2)
        self.until(lambda d: self.js(poll_line) == "Signed out. Reload the page and sign in.", "signed out")
        self.js("vdRelease(arguments[0], 'down'); vdRelease(arguments[1], {status: 502, body: 'Bad gateway'})",
                n, n + 1)
        stopped = self.polls()
        time.sleep(4)
        self.assertEqual(self.js(poll_line), "Signed out. Reload the page and sign in.")
        self.assertIn("vd-no", self.js("return document.getElementById('vd-ai-poll').className"))
        self.assertEqual(self.polls(), stopped)
        self.assertEqual(self.ai_heading(), five)

    def test_the_runs_end_shows_at_once_while_a_conflict_holds_the_reload(self):
        """The run ends while a label conflict (#26) is open: the reload that brings the rows up to
        date waits, but the card says how the run ended straight away (Stopped, Last run, the
        clips left), and the conflict keeps its reason and its buttons."""
        p = patch.object(config, "speech_key", return_value="k")
        p.start()
        self.addCleanup(p.stop)
        self.ai_run(kinds={ai_review.UNREACHABLE: 2}, done=2, total=9)
        self.stub_polls()
        self.open("unlabelled")
        self.js("window.vdMark = 1")
        self.gate.hold()
        self.click(FIRST, "true")
        self.until(lambda d: self.gate.calls == 1, "the press reaches the server")
        dataset.set_ai_verdict(FIRST, SURE_WAKE, ai_review.MODEL, "true", dataset.AI_APPLIED)
        self.gate.open()
        self.until(lambda d: self.err(FIRST) == AI_FIRST, "the conflict", timeout=10)
        self.assertTrue(self.busy())
        self.ai_fields.update(running=False, stop_kind=ai_review.UNREACHABLE, kinds={ai_review.UNREACHABLE: 3},
                              done=3, pending=2)
        stopped = "Stopped: couldn't reach Azure Speech (3 clips not checked)."
        self.until(lambda d: self.ai_heading() == stopped, "the final message, at once", timeout=10)
        self.assertEqual(self.js("return document.getElementById('vd-ai-last').textContent"),
                         "Last run: 0 labelled by AI, 1 need you, 3 not checked")
        self.assertEqual(self.js("return document.getElementById('vd-ai-state').textContent"),
                         "2 unlabelled clips not reviewed yet")
        self.assertFalse(self.js("return !!document.getElementById('vd-ai-bar')"))
        self.assertFalse(self.js("return document.getElementById('vd-ai-btn').disabled"))
        polls = self.polls()
        time.sleep(4)
        self.assertEqual(self.js("return window.vdMark"), 1)  # no reload while the conflict is open
        self.assertEqual(self.polls(), polls)  # and no more polls
        self.assertEqual(self.ai_heading(), stopped)
        self.assertEqual(self.err(FIRST), AI_FIRST)
        confirm = self.driver.find_element("css selector", f"#c-{FIRST} .vd-b-true")
        self.assertEqual((confirm.text, confirm.get_attribute("aria-label")), ("Confirm", "Confirm True wake"))
        self.assertTrue(self.driver.find_element("css selector", f"#c-{FIRST} .vd-hide").is_displayed())
        self.assertTrue(self.busy())
        # Settled: now the reload, and the same message from the server.
        self.driver.find_element("css selector", f"#c-{FIRST} .vd-hide").click()
        self.until(lambda d: self.safe_js("return document.readyState === 'complete' && !window.vdMark"),
                   "the reload", timeout=15)
        self.assertEqual(self.ai_heading(), stopped)

    def test_ai_card_screenshots(self):
        """For bdh-ux: the AI card's states (#32) at 1920x1080, 1440, 1280 and 390 px wide."""
        if not SHOTS:
            self.skipTest("set VD_SHOTS to save screenshots")
        self.in_the_hub()
        self.stub_polls()
        self.key = "k"
        p = patch.object(config, "speech_key", side_effect=lambda: self.key)
        p.start()
        self.addCleanup(p.stop)
        several = dict(running=False, kinds={ai_review.TIMEOUT: 4, ai_review.BUSY: 2, ai_review.SERVICE: 1,
                                             ai_review.KEY: 1},
                       skipped={ai_review.CLIP_GONE: 1}, done=40, total=40, applied=23, needs_review=9)
        states = [
            ("1-running", dict(kinds={ai_review.UNREACHABLE: 2}, done=6, total=40, applied=3, needs_review=1), "polls"),
            ("2-stopped-unreachable", dict(running=False, kinds={ai_review.UNREACHABLE: 3}, done=9, total=40,
                                           applied=4, needs_review=2, stop_kind=ai_review.UNREACHABLE), None),
            ("3-finished-several", several, None),
            ("4-paused", dict(running=False, paused=True, wait_seconds=600, done=12, total=40, applied=8,
                              needs_review=3), None),
            ("5-interrupted", dict(running=False, interrupted=True, done=17, total=40, applied=11, needs_review=4),
             None),
            ("6-poll-offline", dict(kinds={ai_review.UNREACHABLE: 2}, done=6, total=40, applied=3, needs_review=1),
             "offline"),
            ("7-no-key", dict(running=False, done=40, total=40, applied=30, needs_review=10), "no_key"),
            ("8-after-hide", several, "hide"),
            ("9-signed-out", dict(kinds={ai_review.UNREACHABLE: 2}, done=6, total=40, applied=3, needs_review=1),
             "signed_out"),
            ("10-longest", dict(running=False, **LONGEST), None),
        ]
        self.ai_run()
        for width in (1920, 1440, 1280, 390):
            for name, fields, how in states:
                self.ai_fields = dict(fields)
                self.key = "" if how == "no_key" else "k"
                if how == "signed_out" and not self.has_session_cookie():
                    self.sign_in()
                if width == 390:
                    self.viewport(390, 844)
                else:
                    self.desktop(width)
                self.clear_storage()
                self.open()
                if how == "polls":
                    self.until(lambda d: self.polls() >= 3, "three polls", timeout=20)
                elif how == "offline":
                    self.js("window.vdPollFail = 'down'")
                    self.until(lambda d: not self.js("return document.getElementById('vd-ai-poll').hidden"),
                               "the offline line", timeout=20)
                elif how == "hide":
                    self.driver.find_element("css selector", "#vd-ai-msg .vd-ai-hide").click()
                    self.until(lambda d: self.ai_heading() is None, "hidden")
                elif how == "signed_out":
                    self.sign_out()
                    self.until(lambda d: "Signed out" in self.js("return document.getElementById('vd-ai-poll').textContent"),
                               "signed out", timeout=10)
                self.js("document.getElementById('vd-ai').scrollIntoView({block: 'center'})")
                time.sleep(0.3)
                self.shot(f"ai-{width}-{name}")
                if how == "signed_out":
                    self.sign_in()

    def test_width_screenshots(self):
        """For bdh-ux: the page as the hub shows it at 760, 761, 959, 960, 1280, 1440, 1680 and
        1920 px and on a phone, with real-length clips: All, an AI label and an open conflict."""
        if not SHOTS:
            self.skipTest("set VD_SHOTS to save screenshots")
        real_length_clips()
        self.in_the_hub()
        for width in (1920, 1680, 1440, 1280, 960, 959, 761, 760, 390):
            if width == 390:
                self.viewport(390, 844)
            else:
                self.desktop(width)
            self.open("")
            self.js("document.getElementById('c-' + arguments[0]).scrollIntoView({block: 'center'})", REAL)
            self.shot(f"w{width}-all")
            self.js("document.getElementById('c-' + arguments[0]).scrollIntoView({block: 'start'})", NAMED)
            self.shot(f"w{width}-named")
            self.open("ai")
            self.js("document.getElementById('c-' + arguments[0]).scrollIntoView({block: 'center'})", REAL_AI)
            self.shot(f"w{width}-ai")
            needs_you()
            self.open("unlabelled")
            dataset.set_ai_verdict(FIRST, SURE_WAKE, ai_review.MODEL, "true", dataset.AI_APPLIED)
            self.click(FIRST, "true")
            self.until(lambda d: self.err(FIRST) == AI_FIRST, "the AI got there first", timeout=10)
            self.settled()
            self.js("document.getElementById('c-' + arguments[0]).scrollIntoView({block: 'center'})", FIRST)
            self.shot(f"w{width}-conflict")
            self.driver.find_element("css selector", f"#c-{FIRST} .vd-hide").click()
            self.until(lambda d: not self.busy(), "idle", timeout=15)
        # The AI card's states, for bdh-ux (test_ai_card_screenshots has them all).
        with patch.object(ai_review, "status", return_value=run_status(running=False, **LONGEST)):
            for width in (1920, 390):
                if width == 390:
                    self.viewport(390, 844)
                else:
                    self.desktop(width)
                self.open()
                self.js("document.getElementById('vd-ai').scrollIntoView({block: 'center'})")
                self.shot(f"w{width}-ai-error")

    def test_screenshots(self):
        """For bdh-ux: idle, pressed, stamp, exit, Undo bar, Undo restored, errors, empty, phone and
        reduced motion."""
        from selenium.webdriver.common.action_chains import ActionChains

        if not SHOTS:
            self.skipTest("set VD_SHOTS to save screenshots")
        for width, height, size in ((1920, 1080, "kiosk"), (390, 844, "phone")):
            self.viewport(width, height)
            self.motion(reduce=False)
            self.driver.execute_cdp_cmd("Animation.setPlaybackRate", {"playbackRate": 1.0})
            needs_you()
            self.open()
            self.js(SC + "sc.scrollTo(0, 0)")
            self.shot(f"{size}-0-top")
            self.open()
            self.shot(f"{size}-1-idle")
            self.js("document.getElementById('c-' + arguments[0]).scrollIntoView({block: 'center'})", THIRD)
            self.shot(f"{size}-1a-not-today")
            self.open("")
            self.shot(f"{size}-1b-idle-all")
            self.js("var s = [].filter.call(document.querySelectorAll('.vd-sec'), function (e) {"
                    "return /About/.test(e.textContent); })[0]; s.scrollIntoView();")
            self.shot(f"{size}-1c-about")
            self.open("ai")  # an AI label: True and False (confirm), Clear under them
            self.js("document.querySelector('tr.vd-row').scrollIntoView({block: 'center'})")
            self.shot(f"{size}-1d-ai-label")
            # Pressed (server held), stamp, exit start, mid-exit and the Undo bar: one row, slowed 12x.
            self.open()
            if size == "phone":  # the row at the bottom, so the bar would cover the next card
                self.js(SC + "var r = document.getElementById('c-' + arguments[0]).getBoundingClientRect();"
                        "sc.scrollBy(0, r.bottom - innerHeight + 4);", FIRST)
                self.settled()
            self.slow_motion(12)
            self.gate.hold()
            self.click(FIRST, "true")
            self.until(lambda d: "slow" in d.find_element("css selector", f"#c-{FIRST} .vd-b-true").get_attribute("class"),
                       "spinner")
            self.shot(f"{size}-2-pressed")
            self.gate.open()
            self.until(lambda d: "stamp" in d.find_element("id", f"c-{FIRST}").get_attribute("class"), "stamp")
            self.tinted(FIRST)
            self.shot(f"{size}-3-stamp")
            self.until(lambda d: "out" in d.find_element("id", f"c-{FIRST}").get_attribute("class").split(),
                       "exit", timeout=20)
            time.sleep(0.5)
            self.shot(f"{size}-4-exit-start")
            time.sleep(1.2)
            self.shot(f"{size}-4b-mid-exit")
            self.until(lambda d: not self.shown(FIRST), "gone", timeout=30)
            self.until(lambda d: self.snack_text(), "snack", timeout=20)
            self.until(lambda d: not self.js("return document.getElementById('vd-list').classList.contains('moving')"),
                       "settled", timeout=20)
            self.settled()
            self.shot(f"{size}-5-undo-bar")
            self.snack().find_element("css selector", ".vd-undo").click()
            self.until(lambda d: self.snack_text() == "Back in Needs you", "undone", timeout=20)
            self.until(lambda d: not self.js("return document.getElementById('vd-list').classList.contains('moving')"
                                             " || !!document.querySelector('tr.coming')"), "arrived", timeout=30)
            self.shot(f"{size}-5b-undo-restored")
            # Errors: not saved, signed out, then a stale page (403).
            self.driver.execute_cdp_cmd("Animation.setPlaybackRate", {"playbackRate": 1.0})
            needs_you()
            self.open()
            if size == "phone":  # the buttons at the bottom edge, where the scroll hint sits
                self.js(SC + "var r = document.querySelector('#c-' + arguments[0] + ' .vd-acts').getBoundingClientRect();"
                        "sc.scrollBy(0, r.bottom - innerHeight + 4);", SECOND)
                self.settled()
            self.gate.fail = True
            self.click(SECOND, "true")
            self.until(lambda d: d.find_element("css selector", f"#c-{SECOND} .vd-err").is_displayed(), "error")
            self.gate.fail = False
            self.settled()
            self.shot(f"{size}-6-error")
            self.sign_out()
            self.click(SECOND, "false")
            self.until(lambda d: "Signed out" in self.err(SECOND), "signed out")
            self.settled()
            self.shot(f"{size}-6b-signed-out")
            self.sign_in()
            # Another screen labelled the clip first, out of Needs you: refused, a "Changed
            # elsewhere" stamp with the reason, then the row leaves.
            needs_you()
            self.open()
            dataset.set_label(SECOND, "false")
            self.click(SECOND, "true")
            self.until(lambda d: self.js("return !!document.querySelector('#c-' + arguments[0] + '.stamp-changed')",
                                         SECOND), "changed elsewhere")
            self.shot(f"{size}-6c-changed-elsewhere")
            # The pointer rests where the tap was, which is where the bar appears on a phone: move it
            # off, or hovering would hold the bar open.
            ActionChains(self.driver).move_to_element(self.driver.find_element("id", "vd-filters")).perform()
            self.until(lambda d: not self.busy(), "idle", timeout=15)
            # The reply was lost and the status check found the session gone: it may not have saved.
            needs_you()
            lose = self.driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {"source": LOSE_REPLY})
            self.open()
            if size == "phone":
                self.js(SC + "var r = document.querySelector('#c-' + arguments[0] + ' .vd-acts').getBoundingClientRect();"
                        "sc.scrollBy(0, r.bottom - innerHeight + 4);", SECOND)
                self.settled()
            self.js("window.vdLose = 'drop'; window.vdCheck = 'signed_out';")
            self.click(SECOND, "true")
            self.until(lambda d: self.err(SECOND).startswith("You're signed out, so it may not have saved."),
                       "may not have saved", timeout=10)
            self.settled()
            self.shot(f"{size}-6d-may-not-have-saved")
            self.driver.execute_cdp_cmd("Page.removeScriptToEvaluateOnNewDocument", {"identifier": lose["identifier"]})
            # The AI labelled it True first: refused with why, Confirm, and Hide message under it.
            needs_you()
            self.open("unlabelled")
            dataset.set_ai_verdict(SECOND, SURE_WAKE, ai_review.MODEL, "true", dataset.AI_APPLIED)
            self.click(SECOND, "true")
            self.until(lambda d: self.err(SECOND) == AI_FIRST, "the AI got there first", timeout=10)
            self.settled()
            self.shot(f"{size}-6e-ai-first")
            self.driver.find_element("css selector", f"#c-{SECOND} .vd-hide").click()
            self.until(lambda d: not self.busy(), "idle", timeout=15)
            # Every clip newer than this page left the list: Newer stays empty and offers the newest.
            needs_you()
            with patch.object(views, "PAGE_SIZE", 1):
                self.open()
                self.driver.find_element("id", "vd-older").click()
                self.until(lambda d: self.shown(SECOND), "older page")
                dataset.set_label(FIRST, "true")
                self.driver.find_element("id", "vd-newer").click()
                self.until(lambda d: d.find_element("css selector", ".vd-gone").is_displayed(), "nothing newer")
                self.assertFalse(self.shown(SECOND))
                self.js("document.querySelector('.vd-gone').scrollIntoView({block: 'center'})")
                time.sleep(0.3)
                self.shot(f"{size}-7c-nothing-newer")
            # The last clip leaves: the empty text; a page labelled empty with more in the list.
            needs_you()
            for clip_id in (SECOND, THIRD):
                dataset.set_label(clip_id, "false")
            self.open()
            self.click(FIRST, "false")
            self.until(lambda d: d.find_element("id", "vd-empty").is_displayed(), "empty")
            time.sleep(0.4)
            self.shot(f"{size}-7-empty")
            needs_you()
            with patch.object(views, "PAGE_SIZE", 1):
                self.open()
                self.click(FIRST, "false")
                self.until(lambda d: d.find_element("id", "vd-empty").is_displayed(), "empty page")
                self.until(lambda d: self.js("return document.getElementById('vd-older').getAttribute('aria-disabled')") is None,
                           "Older is enabled again once the row has gone")
                time.sleep(0.4)
                self.shot(f"{size}-7b-more-in-list")
            # Reduced motion: the colour stamp, then the row goes in one step.
            needs_you()
            self.motion(reduce=True)
            self.open()
            self.slow_motion(8)
            self.click(FIRST, "false")
            self.until(lambda d: "stamp" in d.find_element("id", f"c-{FIRST}").get_attribute("class"), "stamp")
            self.tinted(FIRST)
            self.shot(f"{size}-8-reduced-motion-stamp")
            self.until(lambda d: not self.shown(FIRST), "gone", timeout=20)
            self.shot(f"{size}-8b-reduced-motion-after")
            self.driver.execute_cdp_cmd("Animation.setPlaybackRate", {"playbackRate": 1.0})


def needs_you():
    """Put the three fixture clips back in "Needs you", unlabelled."""
    for clip_id, verdict, reason in ((FIRST, NO_WORDS, "no_words"), (SECOND, CLOSE, "close"),
                                     (THIRD, CLOSE, "detector")):
        dataset.set_label(clip_id, None)
        dataset.set_ai_verdict(clip_id, verdict, ai_review.MODEL, None, dataset.AI_NEEDS_REVIEW, reason)


# --- the Status page (#36) ---------------------------------------------------------------

# Pairs that read as one word and must never break across lines: a number and its unit ("6 turns",
# "30 s", "-3 dBFS", "6:15 PM"), a time zone ("PST (UTC-8)", "UTC-8"), the wake word ("Hey Juniper")
# and a date ("Dec 3"). Text cut short with "…" is skipped. ``pairs_in(el, list)`` returns how many broke.
PAIRS = r"""
function pairs_in(el, list) {
    var walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT), t, broke = 0;
    var re = /-?\d+\s(?:turns?|s|dBFS|AM|PM)(?![\w-])|[A-Z]{2,5}\s\(UTC[-+]\d+(?::\d+)?\)|UTC[-+]\d+(?::\d+)?|Hey\s\S+|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s\d+/g;
    while ((t = walk.nextNode())) {
        if (!t.parentElement || !t.parentElement.getClientRects().length) continue;
        if (getComputedStyle(t.parentElement).textOverflow === 'ellipsis') continue;
        var m; re.lastIndex = 0;
        while ((m = re.exec(t.data))) {
            var rg = document.createRange(); rg.setStart(t, m.index); rg.setEnd(t, m.index + m[0].length);
            var tops = [];
            [].forEach.call(rg.getClientRects(), function (r) {
                if (r.width > 0.5 && r.height > 0.5 && !tops.some(function (y) { return Math.abs(y - r.top) < 2; })) tops.push(r.top);
            });
            if (tops.length > 1) { broke++; if (list.length < 4) list.push('"' + m[0] + '" on ' + tops.length + ' lines'); }
        }
    }
    return broke;
}
"""

# Every control on the page (link, button, field, player, a Details toggle) is a touch target at least
# ``minS`` px both ways: the 1920 view is the wall's touch screen. ``exempt`` (a selector: the hub's shared
# buttons) is reported apart only when its sole shortfall is the shared style's height ``sharedH``
# (at least that tall, at least ``minS`` wide); a narrow one fails like any other.
TOUCH = r"""
function touch(minS, exempt, sharedH) {
    var small = [], ex = [], n = 0;
    document.querySelectorAll('.hst-main a[href], .hst-main button, .hst-main input:not([type=hidden]), .hst-main select, .hst-main audio, .hst-main summary').forEach(function (b) {
        var r = b.getBoundingClientRect();
        if (!(r.width > 0.5 && r.height > 0.5) || getComputedStyle(b).visibility === 'hidden') return;
        if (r.width >= minS - 0.5 && r.height >= minS - 0.5) return;
        var what = b.tagName.toLowerCase() + (b.className ? '.' + String(b.className.baseVal !== undefined ? b.className.baseVal : b.className).trim().split(/\s+/).join('.') : '') +
            ' "' + (b.textContent || b.getAttribute('aria-label') || '').trim().slice(0, 16) + '" ' + Math.round(r.width) + 'x' + Math.round(r.height);
        if (exempt && b.matches(exempt) && r.width >= minS - 0.5 && r.height >= sharedH - 0.5) { if (ex.indexOf(what) < 0) ex.push(what); return; }
        n++; if (small.length < 6) small.push(what);
    });
    return {n: n, small: small, exempt: ex};
}
"""

# Each phone card has fixed lines: every field (a cell, by its v?-class) is on the same line of
# every card in its table, so a long value never pulls the next field up. Returns the fields found
# on more than one line: {field: [line numbers]}.
LINES = r"""
function lines() {
    var moved = {}, fields = 0;
    document.querySelectorAll('.hst-main .hst-card table').forEach(function (table, ti) {
        var at = {};
        table.querySelectorAll('tbody tr').forEach(function (tr) {
            // A card's lines: cells whose boxes overlap top to bottom share a line (a wrapped value or a
            // centred one sits on the line it shares); the next line starts below them all.
            var cells = [].map.call(tr.children, function (td) { return [td, td.getBoundingClientRect()]; });
            cells.sort(function (a, b) { return a[1].top - b[1].top; });
            var line = 0, bottom = -Infinity;
            cells.forEach(function (c) {
                if (c[1].top >= bottom - 0.5) line++;
                bottom = Math.max(bottom, c[1].bottom);
                var key = 'table ' + ti + ' ' + ([].filter.call(c[0].classList, function (k) { return /^v[a-z]-/.test(k) && k !== 'vo-hot'; })[0] || c[0].cellIndex);
                (at[key] = at[key] || []).indexOf(line) < 0 && at[key].push(line);
                fields++;
            });
        });
        Object.keys(at).forEach(function (k) { if (at[k].length > 1) moved[k] = at[k]; });
    });
    return {moved: moved, fields: fields};
}
"""

# Everything in each card of a page (Status, Conversations) stays inside the card: every element and every line
# of text, each table no wider than its card, the card never scrolling sideways; every control on
# the page at least ``arguments[0]`` px both ways (``arguments[1]``: the pager, reported apart); in every
# cell each word on one line (a display's name stops with "…" instead), and in the cards and the note
# under the title no pair (``PAIRS``) broken across lines; on phones each card's fields on fixed lines.
PAGE_FITS = PAIRS + TOUCH + LINES + r"""
function shown(r) { return r.width > 0.5 && r.height > 0.5; }
function name(e) { return e.tagName.toLowerCase() + (e.className ? '.' + String(e.className).trim().split(/\s+/).join('.') : ''); }
var out = [], n = 0, tables = 0, rows = 0, split = [], ns = 0, pairs = [], np = 0;
function bad(list, s) { if (list.length < 4) list.push(s); }
document.querySelectorAll('.hst-main .hst-card').forEach(function (card) {
    var c = card.getBoundingClientRect(), l = c.left + card.clientLeft, r = l + card.clientWidth;
    if (card.scrollWidth > card.clientWidth + 0.5) { n++; bad(out, 'card scrolls sideways ' + (card.scrollWidth - card.clientWidth) + ' px'); }
    card.querySelectorAll('table').forEach(function (t) {
        tables++;
        var w = t.getBoundingClientRect().width;
        if (w > card.clientWidth + 0.5) { n++; bad(out, 'table ' + Math.round(w) + ' px in a ' + card.clientWidth + ' px card'); }
    });
    rows += card.querySelectorAll('tbody tr').length;
    card.querySelectorAll('*').forEach(function (e) {
        var b = e.getBoundingClientRect();
        if (shown(b) && (b.left < l - 0.5 || b.right > r + 0.5)) {
            n++; bad(out, name(e) + ' ' + Math.round(b.left) + '-' + Math.round(b.right) + ' (card ' + Math.round(l) + '-' + Math.round(r) + ')');
        }
    });
    var walk = document.createTreeWalker(card, NodeFilter.SHOW_TEXT), t;
    while ((t = walk.nextNode())) {
        if (!t.data.trim() || !t.parentElement.getClientRects().length) continue;
        // Text cut off on purpose with "…" (a long display name): its box is checked, not the letters it hides.
        if (getComputedStyle(t.parentElement).textOverflow === 'ellipsis') continue;
        var rg = document.createRange(); rg.selectNodeContents(t);
        [].forEach.call(rg.getClientRects(), function (b) {
            if (shown(b) && (b.left < l - 0.5 || b.right > r + 0.5)) { n++; bad(out, 'text "' + t.data.trim().slice(0, 24) + '"'); }
        });
        // A version names a build and shows whole, so a segment longer than its field wraps
        // (test_the_version_is_whole_and_labels_never_wrap checks where a usual one breaks).
        if (t.parentElement.closest('.vo-nm, .vo-msg, .vc-msg, .vo-ver')) continue;
        var re = /\S+/g, m;
        while ((m = re.exec(t.data))) {
            var w = document.createRange(); w.setStart(t, m.index); w.setEnd(t, m.index + m[0].length);
            var tops = [];
            [].forEach.call(w.getClientRects(), function (b) {
                if (shown(b) && !tops.some(function (y) { return Math.abs(y - b.top) < 2; })) tops.push(b.top);
            });
            if (tops.length > 1) { ns++; bad(split, '"' + m[0] + '" on ' + tops.length + ' lines'); }
        }
    }
    np += pairs_in(card, pairs);
});
document.querySelectorAll('.hst-main .hst-head p').forEach(function (p) { np += pairs_in(p, pairs); });
// On a card (a grid row), everything in a field stays inside that field: a value that runs into the
// field beside it (Stay, Connected since) is cut off there even when the card still holds it.
var cellsOut = [];
document.querySelectorAll('.hst-main .hst-card tbody tr').forEach(function (tr) {
    if (getComputedStyle(tr).display !== 'grid') return;
    [].forEach.call(tr.children, function (td) {
        var c = td.getBoundingClientRect();
        if (!shown(c)) return;
        var walk = document.createTreeWalker(td, NodeFilter.SHOW_TEXT), t;
        while ((t = walk.nextNode())) {
            if (!t.data.trim() || !t.parentElement.getClientRects().length) continue;
            var pcs = getComputedStyle(t.parentElement);
            if (pcs.textOverflow === 'ellipsis' && pcs.overflowX !== 'visible') {
                var e = t.parentElement.getBoundingClientRect();
                if (shown(e) && (e.left < c.left - 0.5 || e.right > c.right + 0.5)) bad(cellsOut, td.className + ': "' + t.data.trim().slice(0, 20) + '" box past its field');
                continue;
            }
            var rg = document.createRange(); rg.selectNodeContents(t);
            [].forEach.call(rg.getClientRects(), function (b) {
                if (shown(b) && (b.left < c.left - 0.5 || b.right > c.right + 0.5))
                    bad(cellsOut, td.className + ': "' + t.data.trim().slice(0, 20) + '" ' + Math.round(b.left) + '-' + Math.round(b.right) + ' past its field ' + Math.round(c.left) + '-' + Math.round(c.right));
            });
        }
    });
});
var sc = document.scrollingElement, vw = document.documentElement.clientWidth;
return {n: n, out: out, tables: tables, rows: rows, ns: ns, split: split, np: np, pairs: pairs,
        touch: touch(arguments[0], arguments[1], arguments[2]), lines: lines(), cells: cellsOut,
        page: sc.scrollWidth - sc.clientWidth, plays: document.querySelectorAll('.vo-play').length,
        cards: [].every.call(document.querySelectorAll('.hst-main .hst-card tbody tr'), function (tr) { return getComputedStyle(tr).display === 'grid'; }),
        runtime: !!document.querySelector('.hst.hst-embedded') && !document.querySelector('.hst-nav'), vw: vw};
"""
WORDS = PAIRS + _WORDS
# The Conversations cards: the start links' colour and underline (against the hub's --acc2) and "›";
# each screen cell's name and mode on one line; the 64-letter name cut; the comma before "in progress".
CONVERSATION_CARDS = r"""
var probe = document.createElement('span'); probe.style.color = 'var(--acc2)'; document.querySelector('.hst-main').appendChild(probe);
var acc = getComputedStyle(probe).color; probe.remove();
var links = document.querySelectorAll('.vc-tbl td.vc-at a'), bad = [], arrows = 0;
links.forEach(function (a) {
    var cs = getComputedStyle(a);
    if (cs.color !== acc || cs.textDecorationLine !== 'none') bad.push(cs.color + ' ' + cs.textDecorationLine + ' (accent ' + acc + ')');
    if (getComputedStyle(a, '::after').content.indexOf('\u203a') >= 0) arrows++;
});
var lines = [], longCut = false, hidden = [], gaps = [];
document.querySelectorAll('.vc-tbl td.vc-scr').forEach(function (td) {
    var nm = td.querySelector('.vc-nm'), mode = td.querySelector('small');
    var a = nm.getBoundingClientRect(), b = mode.getBoundingClientRect();
    // A short name ("lobby") is shown whole; a long one at least its first letters. The mode stays in the cell.
    var cut = nm.scrollWidth > nm.clientWidth + 0.5, c = td.getBoundingClientRect();
    if (a.width < 20 || (nm.textContent.length <= 12 && cut)) hidden.push(nm.textContent.slice(0, 20) + ' ' + Math.round(a.width) + ' px (' + mode.textContent + ')');
    if (b.right > c.right + 0.5) hidden.push('"' + mode.textContent + '" past its field by ' + Math.round(b.right - c.right) + ' px');
    if (getComputedStyle(td).display === 'flex') {
        if (Math.abs(a.top - b.top) > 2) lines.push(nm.textContent.slice(0, 20) + ' / ' + mode.textContent);
    } else if (b.top - a.bottom > 4) gaps.push(nm.textContent.slice(0, 20) + ' / ' + mode.textContent + ' ' + Math.round(b.top - a.bottom) + ' px apart');
    // The 64-letter name: cut short with "…" (its whole name the tooltip), or, on its own line in a wide card, whole and inside.
    if (nm.textContent.length === 64) longCut = nm.title === nm.textContent && (nm.scrollWidth > nm.clientWidth + 0.5
        || nm.getBoundingClientRect().right <= td.getBoundingClientRect().right + 0.5);
});
var going = null, comma = false, finishedComma = 0;
document.querySelectorAll('.vc-tbl tbody tr').forEach(function (tr) {
    var td = tr.querySelector('td.vc-ended');
    var before = [].map.call(td.querySelectorAll('small'), function (s) { return getComputedStyle(s, '::before').content; });
    if (/in progress/.test(td.textContent)) { going = td.textContent.trim(); comma = before.some(function (c) { return c.indexOf(',') >= 0; }); }
    else if (before.some(function (c) { return c.indexOf(',') >= 0; })) finishedComma++;
});
return {links: links.length, bad_links: bad.slice(0, 3), arrows: arrows, screen_lines: lines.slice(0, 3), hidden: hidden.slice(0, 3), gaps: gaps.slice(0, 3),
        long_cut: longCut, going: going, comma: comma, finished_comma: finishedComma};
"""

# The Status page's screens: the IP shown with every named screen (in order: Screens, then
# Detections), whether it is under the name, and names cut short with room left in their column.
SCREEN_IDS = r"""
var ips = [], short = [], under = null;
document.querySelectorAll('.vo-tbl td.vo-scr, .vo-tbl td.vo-where').forEach(function (td) {
    var nm = td.querySelector('.vo-nm'), ip = td.querySelector('.vo-ip');
    if (!ip) return;
    var n = nm.getBoundingClientRect(), i = ip.getBoundingClientRect();
    if (i.width > 0.5) ips.push(ip.textContent);
    under = i.top > n.top + 2;
    if (nm.scrollWidth > nm.clientWidth + 0.5) {
        var cs = getComputedStyle(td), right = td.getBoundingClientRect().right - parseFloat(cs.paddingRight);
        var room = under ? right - n.right : right - i.right;
        if (room > 2) short.push(nm.textContent.slice(0, 20) + '… ' + Math.round(room) + ' px short');
    }
});
return {ips: ips, short: short.slice(0, 4), under: under};
"""# The hub's shared .hst-btn is 44 px tall: on the controls that use it as it is (the pager's Newer/Older,
# the clips page's Download dataset and Review with AI) that height is reported, not failed. Never a width,
# and never a control this app sizes.
SHARED = ".vc-pages a.hst-btn, a.hst-btn[download], #vd-ai-btn"
SHARED_H = 44# Phones (rule: at most 600 px wide or 500 px tall), portrait and landscape, as CSS px.
PHONES = ((390, 844), (360, 740), (320, 640), (844, 390), (740, 360), (667, 375))
SINCE = "2026-12-04T02:15:00+00:00"  # yesterday, 6:15 PM Pacific: a long date
# A valid app version at the 32-letter limit the kiosk may send (SemVer with build metadata).
LONG_VERSION = "1.12.0-beta.3+dev.20261206.abcdef"
# Valid versions at the limit with one long unbroken segment (reviewer on b17: with break-word the
# first made an 873 px table in a 743 px card at 761 px, the second a 786 px one).
UNBROKEN_VERSIONS = ("1.2.3+WWWWWWWWWWWWWWWWWWWWWWWWWW", "1234567890123456789012345678.1.0")


def status_screens():
    """Screens as listen.screens() gives them: an IP, a long name with spaces, 64 letters with
    none, a long kiosk version, the quietest and loudest levels."""
    return [
        {"id": "1", "ip": "192.168.1.99", "display": "192.168.1.99", "version": "0.9.12", "since": SINCE,
         "level": -80.0, "peak": 0.0, "conversation": None},
        {"id": "2", "ip": "192.168.10.195", "display": NAME_64, "version": LONG_VERSION,
         "since": "2026-12-05T03:20:28+00:00", "level": -3.2, "peak": 0.912, "conversation": None},
        {"id": "3", "ip": "192.168.10.196", "display": NAME_64_UNBROKEN, "version": "", "since": SINCE,
         "level": -45.6, "peak": 0.4, "conversation": None},
    ]


def status_detections():
    """Detections, newest first, as listen.py records them: with and without a saved clip, long
    screen names, two of them alike (the 64-letter one starts with the 27-letter one)."""
    out = []
    for i, (screen, ip, word, clip) in enumerate(((NAME_64_UNBROKEN, "192.168.10.196", "hey_juniper", True),
                                                   ("192.168.1.99", "192.168.1.99", "hey_jarvis", True),
                                                   (NAME_64, "192.168.10.195", "hey_juniper", False),
                                                   (NAME_27, "192.168.10.197", "hey_jarvis", True))):
        name = f"{i + 1}.wav" if clip else None
        if name:
            clips.save_clip(name, silence(0.1))
        out.append({"id": str(i + 1), "at": f"2026-12-0{4 + i % 2}T0{i}:20:28+00:00", "screen": screen, "ip": ip,
                    "word": word, "score": 0.5 + i / 10, "clip": name})
    return out


@tag("selenium")
class StatusPageBrowserTests(_DataDir, StaticLiveServerTestCase):
    """The Status page (Settings → Voice) in a real browser: its tables fit their cards (#36)."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from selenium import webdriver

        options = webdriver.ChromeOptions()
        for arg in ("--headless=new", "--no-sandbox", "--disable-dev-shm-usage", "--window-size=1920,1080"):
            options.add_argument(arg)
        if os.environ.get("CHROME_BIN"):
            options.binary_location = os.environ["CHROME_BIN"]
        options.set_capability("goog:loggingPrefs", {"browser": "ALL"})
        cls.driver = webdriver.Chrome(options=options)
        cls.driver.execute_cdp_cmd("Network.enable", {})
        cls.driver.execute_cdp_cmd("Network.setBlockedURLs", {"urls": ["*/display/api/*", "*/ws/*"]})

    @classmethod
    def tearDownClass(cls):
        cls.driver.quit()
        super().tearDownClass()

    def setUp(self):
        super().setUp()
        from selenium.webdriver.support.ui import WebDriverWait

        cookie_name = override_settings(SESSION_COOKIE_NAME=next(_COOKIE_NAMES))
        cookie_name.enable()
        self.addCleanup(cookie_name.disable)
        self.addCleanup(self.leave_page)
        self.expect_signed_in = False
        hub_zone(self, "America/Los_Angeles", now=NOW)
        p = patch.object(views, "screens", side_effect=status_screens)
        p.start()
        self.addCleanup(p.stop)
        for d in reversed(status_detections()):
            clips.record(d)
        self.wait = WebDriverWait(self.driver, 15)
        self.pager = set()  # the pager's 44 px .hst-btn sizes seen (the shared style; reported apart)
        self.in_the_hub()
        self.sign_in()

    # The clips page's helpers, shared (not inherited, so its tests don't run twice).
    leave_page = ClipsReviewBrowserTests.leave_page
    sign_in = ClipsReviewBrowserTests.sign_in
    has_session_cookie = ClipsReviewBrowserTests.has_session_cookie
    check_signed_in = ClipsReviewBrowserTests.check_signed_in
    viewport = ClipsReviewBrowserTests.viewport
    desktop = ClipsReviewBrowserTests.desktop
    loaded = ClipsReviewBrowserTests.loaded
    js = ClipsReviewBrowserTests.js
    until = ClipsReviewBrowserTests.until
    in_the_hub = ClipsReviewBrowserTests.in_the_hub
    shot = ClipsReviewBrowserTests.shot
    SIZES = ClipsReviewBrowserTests.SIZES
    where = staticmethod(ClipsReviewBrowserTests.where)

    def open_status(self):
        self.driver.get(self.live_server_url + reverse("voice_status"))
        self.loaded()
        self.check_signed_in("while loading the Status page")
        self.until(lambda d: d.execute_script("return document.querySelectorAll('.vo-tbl').length === 2"),
                   "the Status page's two tables")

    def fits(self, where, phone, tables=2, rows=7, plays=3):
        got = self.js(PAGE_FITS, 48, SHARED, SHARED_H)  # every control, every size: the 1920 view is the wall's touch screen
        self.pager.update(got["touch"]["exempt"])
        problems = []
        if not got["runtime"]:
            problems.append(f"{where}: not the runtime's layout")
        if got["tables"] != tables or got["rows"] != rows or got["plays"] != plays:
            problems.append(f"{where}: missing what it checks ({got['tables']} tables, {got['rows']} rows, "
                            f"{got['plays']} Play buttons)")
        if got["n"] or got["page"] > 0:
            problems.append(f"{where}: {got['n']} things stick out of their card (page scrolls sideways "
                            f"{got['page']} px), e.g. {got['out']}")
        if got["ns"]:
            problems.append(f"{where}: {got['ns']} words split over lines, e.g. {got['split']}")
        if got["np"]:
            problems.append(f"{where}: {got['np']} pairs split over lines, e.g. {got['pairs']}")
        if got["touch"]["n"]:
            problems.append(f"{where}: {got['touch']['n']} controls under 48x48, e.g. {got['touch']['small']}")
        if got["cells"]:
            problems.append(f"{where}: text runs out of its field on a card: {got['cells']}")
        if phone and not got["cards"]:
            problems.append(f"{where}: still a table, not one card per row")
        if phone and got["lines"]["moved"]:
            problems.append(f"{where}: fields on different lines on different cards: {got['lines']['moved']}")
        if phone and rows and not got["lines"]["fields"]:
            problems.append(f"{where}: no card fields measured")
        return problems

    def test_the_tables_fit_their_cards_on_phones(self):
        """Mercer Island, Dec 6: on a 390x844 phone the Screens listening table was 409 px and the
        detections table 385 px in a 340 px card, so Mic level and Play were cut off. On phones,
        portrait and landscape, each row is a card: nothing past its card, no sideways scroll,
        whole words, Play at least 48 px tall; long display names stop with "…"."""
        more = self.with_unbroken_versions()
        problems = []
        for width, height in PHONES:
            self.viewport(width, height)
            self.open_status()
            problems.extend(self.fits(f"phone {width}x{height}", phone=True, rows=7 + more))
            problems.extend(self.versions_shown(f"phone {width}x{height}"))
            names = self.js("return [].map.call(document.querySelectorAll('.vo-nm'), function (s) {"
                            " return [s.title === s.textContent, s.scrollWidth > s.clientWidth + 0.5]; });")
            # The whole name is always the tooltip; at portrait widths the 64-letter name can't fit, so is cut.
            if not all(ok for ok, _ in names) or (width <= 400 and not any(cut for _, cut in names)):
                problems.append(f"phone {width}x{height}: display names {names} (want the whole name as "
                                f"the tooltip and the 64-letter one cut short)")
        if problems:
            self.fail("\n".join(problems))

    def with_unbroken_versions(self):
        """Two more screens, each with a valid 32-letter version that has one long unbroken segment."""
        extra = [dict(status_screens()[0], id=f"v{i}", ip=f"192.168.1.{20 + i}", display=f"192.168.1.{20 + i}",
                      version=v) for i, v in enumerate(UNBROKEN_VERSIONS)]
        p = patch.object(views, "screens", side_effect=lambda: status_screens() + extra)
        p.start()
        self.addCleanup(p.stop)
        return 2

    def versions_shown(self, where):
        """Every screen's version as shown: the whole string, inside its field, nothing hidden."""
        got = self.js(r"""
            return [].map.call(document.querySelectorAll('.vo-ver'), function (v) {
                var r = v.getBoundingClientRect(), c = v.closest('td').getBoundingClientRect();
                return [v.textContent, v.scrollWidth <= v.clientWidth + 0.5 && r.left >= c.left - 0.5 && r.right <= c.right + 0.5];
            });
        """)
        texts = [t for t, _ in got]
        missing = [v for v in UNBROKEN_VERSIONS + (LONG_VERSION,) if v not in texts]
        cut = [t for t, ok in got if not ok]
        return [f"{where}: versions not shown whole: missing {missing}, cut {cut}"] if missing or cut else []

    def test_the_tables_fit_their_cards_at_every_width(self):
        """The width sweep (601-1920 px, zoom 125% and 150%; 1920x1080 is the wall touch screen): the tables
        (or cards, up to 760 px) fit, no wider than their card, and every control, Play included, is at
        least 48 px tall; every version shown whole, the long unbroken ones included."""
        more = self.with_unbroken_versions()
        problems = []
        for width, zoom in self.SIZES:
            self.desktop(width, zoom)
            self.open_status()
            where = self.where("Status", width, zoom)
            problems.extend(self.fits(where, phone=round(width / zoom) <= 760, rows=7 + more))
            problems.extend(self.versions_shown(where))
        if problems:
            self.fail("\n".join(problems[:12]) + f"\n({len(problems)} problems)")

    def seed_conversations(self):
        """Twelve finished conversations, one per end reason, one still going and one from a screen
        with a 64-letter name with no spaces."""
        from bdh_sdk.testing import FakeBroker

        from voice.plugin import spec
        from voice.tests.test_conversations import record
        from voice.tests.test_end_reasons import KNOWN

        broker = FakeBroker.for_plugin(spec, install=True)
        broker.start()
        self.addCleanup(broker.stop)
        for i, code in enumerate(sorted(KNOWN), 1):
            # Every mode the list shows: guest, admin, and none ("no gateway", the longest).
            mode = {1: "admin", 2: None}.get(i, "guest")
            record(self.recorder, f"c{i:02d}", summary={"end_reason": code, "seconds": 12.0 + i}, mode=mode)
        record(self.recorder, "c13", finish=False, mode=None)
        record(self.recorder, "c14", screen=NAME_64_UNBROKEN)  # the longest name, no spaces to break at

    def open_conversations(self):
        self.driver.get(self.live_server_url + reverse("voice_conversations"))
        self.loaded()
        self.check_signed_in("while loading Conversations")

    def test_the_conversations_table_fits_its_card(self):
        """Its table had the same fault: at 390x844 Ended and Record were cut off, so a phone never
        showed why a conversation ended. Phones (one card per conversation) and the width sweep;
        one conversation's page too. Every control at least 48 px tall at every size."""
        self.seed_conversations()
        problems = []
        for width, height in PHONES:
            self.viewport(width, height)
            self.open_conversations()
            problems.extend(self.fits(f"Conversations, phone {width}x{height}", phone=True,
                                      tables=1, rows=14, plays=0))
        for width, zoom in self.SIZES:
            self.desktop(width, zoom)
            self.open_conversations()
            problems.extend(self.fits(self.where("Conversations", width, zoom),
                                      phone=round(width / zoom) <= 760, tables=1, rows=14, plays=0))
        # One conversation: its cards fit and its back button is a 48 px target, on a phone and on the wall.
        for width, height in ((390, 844), (844, 390), (1920, 1080)):
            if width == 1920:
                self.desktop(width, height=height)
            else:
                self.viewport(width, height)
            self.driver.get(self.live_server_url + reverse("voice_conversation", args=["c01"]))
            self.loaded()
            problems.extend(self.fits(f"a conversation at {width}x{height}", phone=False, tables=0, rows=0, plays=0))
        if problems:
            self.fail("\n".join(problems[:12]) + f"\n({len(problems)} problems)")

    def test_conversation_cards_read_right(self):
        """The start time is a link in the accent colour, not underlined, and ends with "›" on a
        phone card; "lobby · guest" stays on one line and a 64-letter name stops with "…" before
        it; a conversation still going reads "in progress", with no comma before it. b17 after UX
        showed "Screen: · guest" on phones (the name squeezed to 0 px) and an empty line between
        "lobby" and "guest" on the wall; at 320 px "lobby" was cut beside "admin" and gone beside
        "no gateway", which ran 20 px out of its field. Guest, admin and no gateway, 320 px up."""
        self.seed_conversations()
        problems = []
        for width, height in ((320, 640), (360, 740), (390, 844), (844, 390), (1920, 1080)):
            phone = width < 1920
            if phone:
                self.viewport(width, height)
            else:
                self.desktop(width, height=height)
            self.open_conversations()
            where = f"Conversations at {width}x{height}"
            got = self.js(CONVERSATION_CARDS)
            if got["links"] != 14 or got["bad_links"]:
                problems.append(f"{where}: start links {got['links']}, not accent colour and plain: {got['bad_links']}")
            if got["arrows"] != (14 if phone else 0):
                problems.append(f"{where}: {got['arrows']} start links end with › (want {14 if phone else 0})")
            if got["screen_lines"]:
                problems.append(f"{where}: screen and mode not on one line: {got['screen_lines']}")
            if got["hidden"]:
                problems.append(f"{where}: the screen's name isn't shown: {got['hidden']}")
            if got["gaps"]:
                problems.append(f"{where}: an empty line between the screen's name and its mode: {got['gaps']}")
            if not got["long_cut"]:
                problems.append(f"{where}: the 64-letter name neither fits nor is cut short with its whole name as the tooltip")
            if got["going"] != "in progress" or got["comma"]:
                problems.append(f"{where}: the conversation still going reads {got['going']!r} (comma before: {got['comma']})")
            if phone and got["finished_comma"] != 13:
                problems.append(f"{where}: {got['finished_comma']} finished cards put ', ' before the duration (want 13)")
        if problems:
            self.fail("\n".join(problems))

    def test_detections_name_each_screen(self):
        """Mercer Island: two detections read "UpstairsGuestBedroomDisplay…" and
        "UpstairsGuestBedroomDisplay", different screens. Every detection and screen shows its IP
        (after the name on the wall, under it on a phone), and a long name is cut at its column's
        width, not at a fixed 220 px."""
        problems = []
        for width, height in ((390, 844), (1280, 800), (1920, 1080)):
            if width == 390:
                self.viewport(width, height)
            else:
                self.desktop(width, height=height)
            self.open_status()
            got = self.js(SCREEN_IDS)
            where = f"Status at {width}x{height}"
            if got["ips"] != ["192.168.10.195", "192.168.10.196", "192.168.10.196", "192.168.10.195",
                              "192.168.10.197"]:
                problems.append(f"{where}: IPs shown {got['ips']}")
            if got["short"]:
                problems.append(f"{where}: names cut short of their column: {got['short']}")
            if got["under"] != (width == 390):
                problems.append(f"{where}: IP under the name: {got['under']}")
        if problems:
            self.fail("\n".join(problems))

    def test_status_cards_line_up(self):
        """UX on b17: a detection card with no clip had "—" floating mid-row and its Score ended 22 px
        further right than on the other cards; "Connected since" broke as "Dec 3," / "6:15:00 PM"; and
        a valid 32-letter app version pushed the time out of its card (reviewer). On phones: "No clip"
        in Play's place, right-aligned; Score's right edge the same on every card; the time one piece,
        inside its field. (The long version: test_the_version_is_whole_and_labels_never_wrap.)"""
        problems = []
        for width, height in PHONES:
            self.viewport(width, height)
            self.open_status()
            got = self.js(r"""
                var rights = [], clip = [], since = [];
                document.querySelectorAll('.vo-dets tbody tr').forEach(function (tr) {
                    var s = tr.querySelector('td.vo-score'), rg = document.createRange(); rg.selectNodeContents(s);
                    var rs = rg.getClientRects(), sr = rs[rs.length - 1].right; rights.push(Math.round(sr));
                    var c = tr.querySelector('td.vo-clip > *'), r = c.getBoundingClientRect();
                    clip.push([c.textContent.trim(), Math.round(sr - r.right)]);  // Play / No clip ends where Score does
                });
                document.querySelectorAll('.vo-scrs td.vo-since').forEach(function (td) {
                    var v = td.querySelector('.vo-nw'), rg = document.createRange(); rg.selectNodeContents(v);
                    var tops = [].map.call(rg.getClientRects(), function (r) { return Math.round(r.top); })
                        .filter(function (y, i, a) { return a.indexOf(y) === i; });
                    var r = v.getBoundingClientRect(), c = td.getBoundingClientRect();
                    since.push([v.textContent, tops.length, r.right <= c.right + 0.5]);
                });
                return {rights: rights, clip: clip, since: since};
            """)
            where = f"Status at {width}x{height}"
            if max(got["rights"]) - min(got["rights"]) > 1:
                problems.append(f"{where}: Score ends at {got['rights']} (want one right edge)")
            labels = [t for t, _ in got["clip"]]
            if "No clip" not in labels or any(abs(gap) > 1 for _, gap in got["clip"]):
                problems.append(f"{where}: the clip slot {got['clip']} (want Play or No clip, right-aligned)")
            if any(lines != 1 or not inside for _, lines, inside in got["since"]):
                problems.append(f"{where}: Connected since {got['since']} (want one line, inside its field)")
        if problems:
            self.fail("\n".join(problems))

    def test_the_version_is_whole_and_labels_never_wrap(self):
        """UX on b17: a version names the build, so it is never cut ("1.12.0-b…" on phones,
        "1.12.0-beta.3+de…" on the wall; a tooltip can't be reached by touch), and a label never
        wraps ("Connected / since:"). The 32-letter test version shows whole, with no "…", breaking
        only after "+" or "-"; on phones every label is on one line."""
        problems = []
        for width, height in PHONES + ((1280, 800), (1920, 1080)):
            self.viewport(width, height)
            self.open_status()
            got = self.js(r"""
                var v = [].filter.call(document.querySelectorAll('.vo-ver'), function (e) { return e.textContent.length > 20; })[0];
                if (!v) return null;
                var cs = getComputedStyle(v), td = v.closest('td').getBoundingClientRect(), r = v.getBoundingClientRect();
                // Where each line starts: a line may only start after "+" or "-".
                var chars = [], walk = document.createTreeWalker(v, NodeFilter.SHOW_TEXT), t;
                while ((t = walk.nextNode())) for (var i = 0; i < t.data.length; i++) {
                    var rg = document.createRange(); rg.setStart(t, i); rg.setEnd(t, i + 1);
                    var b = rg.getClientRects()[0]; chars.push([t.data[i], b ? b.top : null]);
                }
                var breaks = [];
                for (var j = 1; j < chars.length; j++)
                    if (chars[j][1] - chars[j - 1][1] > 2) breaks.push(chars[j - 1][0] + '|' + chars[j][0]);
                var labels = [];
                if (getComputedStyle(v.closest('tr')).display === 'grid')
                    document.querySelectorAll('.vo-tbl td[data-l]').forEach(function (c) {
                        var s = document.createElement('span');
                        s.style.cssText = 'position:absolute;visibility:hidden;white-space:nowrap';
                        s.textContent = c.getAttribute('data-l') + ':\u00a0';
                        c.appendChild(s);
                        var w = s.getBoundingClientRect().width, cc = getComputedStyle(c);
                        var room = c.clientWidth - parseFloat(cc.paddingLeft) - parseFloat(cc.paddingRight);
                        c.removeChild(s);
                        if (w > room + 0.5) labels.push(c.getAttribute('data-l') + ' ' + Math.round(w) + ' px in ' + Math.round(room));
                    });
                return {text: v.textContent, ellipsis: cs.textOverflow === 'ellipsis', hidden: v.scrollWidth > v.clientWidth + 0.5,
                        inside: r.left >= td.left - 0.5 && r.right <= td.right + 0.5, breaks: breaks, labels: labels};
            """)
            where = f"Status at {width}x{height}"
            if got is None:
                problems.append(f"{where}: the long version isn't on the page")
                continue
            if got["text"] != LONG_VERSION or got["ellipsis"] or got["hidden"] or not got["inside"]:
                problems.append(f"{where}: the version shows {got['text']!r} (cut: {got['ellipsis'] or got['hidden']}, "
                                f"inside its field: {got['inside']}); want {LONG_VERSION!r} whole")
            if any(b[0] not in "+-" for b in got["breaks"]):
                problems.append(f"{where}: the version breaks at {got['breaks']} (only after + or -)")
            if got["labels"]:
                problems.append(f"{where}: labels that wrap: {got['labels']}")
        if problems:
            self.fail("\n".join(problems))

    def test_a_failed_tool_is_one_tinted_note(self):
        """UX on b17: "✕ Didn't work" was bare red text on the card. It is one red-tinted note with
        padding, "Details for support" inside it, under the words; its toggle at least 48 px."""
        from voice.tests.test_conversations import TOOL_CALLS, record
        record(self.recorder, "tools", tools=TOOL_CALLS)
        problems = []
        for width, height in ((390, 844), (1920, 1080)):
            self.viewport(width, height)
            self.driver.get(self.live_server_url + reverse("voice_conversation", args=["tools"]))
            self.loaded()
            got = self.js(r"""
                var n = document.querySelectorAll('.vc-note'), note = n[0];
                if (!note) return {notes: 0};
                var card = note.closest('.hst-card'), cs = getComputedStyle(note);
                var box = note.getBoundingClientRect(), fail = note.querySelector('.vc-fail'), sum = note.querySelector('summary');
                function inside(e) { var r = e.getBoundingClientRect(); return r.left >= box.left && r.right <= box.right && r.top >= box.top && r.bottom <= box.bottom; }
                return {notes: n.length, bg: cs.backgroundColor, card: getComputedStyle(card).backgroundColor,
                        pad: parseFloat(cs.paddingLeft), words: !!fail && inside(fail), details: !!sum && inside(sum),
                        under: !!fail && !!sum && sum.getBoundingClientRect().top >= fail.getBoundingClientRect().bottom - 0.5,
                        toggle: sum ? Math.round(sum.getBoundingClientRect().height) : 0};
            """)
            where = f"a failed tool call at {width}x{height}"
            transparent = got.get("bg") in (None, "transparent", "rgba(0, 0, 0, 0)") or got.get("bg") == got.get("card")
            if got["notes"] != 1 or transparent or got["pad"] < 8 or not (got["words"] and got["details"] and got["under"]) \
                    or got["toggle"] < 48:
                problems.append(f"{where}: {got} (want one tinted note, padded, the words then Details inside, toggle >= 48 px)")
        if problems:
            self.fail("\n".join(problems))

    def test_every_control_is_a_48px_target(self):
        """The wall screen is a touch screen: every link, button and player on Status, Clips and
        Conversations (with the pager: over 50 conversations) is at least 48x48 at every size, a
        Details toggle too. The hub's shared .hst-btn (pager Newer/Older, clips Download dataset and
        Review with AI) is 44 px tall: that height alone is reported apart, never a width. The pager is
        checked for on its own, so the test still passes once the shared style is 48 px."""
        from bdh_sdk.testing import FakeBroker

        from voice.plugin import spec
        from voice.tests.test_conversations import TOOL_CALLS, record

        broker = FakeBroker.for_plugin(spec, install=True)
        broker.start()
        self.addCleanup(broker.stop)
        real_length_clips()
        for i in range(views.CONVERSATIONS_PAGE + 5):
            record(self.recorder, f"p{i:03d}")
        record(self.recorder, "tools", tools=TOOL_CALLS)  # a failed call: its Details toggle
        pages = [("Status", reverse("voice_status")), ("Clips", reverse("voice_dataset")),
                 ("Conversations", reverse("voice_conversations")),
                 ("Conversations page 2", reverse("voice_conversations") + "?page=2"),
                 ("a conversation", reverse("voice_conversation", args=["p000"])),
                 ("a failed tool call", reverse("voice_conversation", args=["tools"]))]
        problems, pager = [], set()
        pages_seen = {}
        for width, height in ((390, 844), (844, 390), (1280, 800), (1920, 1080)):
            if width in (390, 844):
                self.viewport(width, height)
            else:
                self.desktop(width, height=height)
            for name, url in pages:
                self.driver.get(self.live_server_url + url)
                self.loaded()
                got = self.js(TOUCH + "var o = touch(arguments[0], arguments[1], arguments[2]);"
                              " o.pager = [].map.call(document.querySelectorAll('.vc-pages a[href]'), function (a) { return a.textContent.trim(); });"
                              " o.summaries = document.querySelectorAll('.hst-main summary').length; return o;", 48, SHARED, SHARED_H)
                pager.update(got["exempt"])
                pages_seen.setdefault(name, []).append((got["pager"], got["summaries"]))
                if got["n"]:
                    problems.append(f"{name} at {width}x{height}: {got['n']} controls under 48x48, e.g. {got['small']}")
        # The pager is there to measure (whatever its size): Older on page 1, Newer on page 2.
        for name, want in (("Conversations", "Older"), ("Conversations page 2", "Newer")):
            for links, _ in pages_seen[name]:
                if not any(want in t for t in links):
                    problems.append(f"{name}: no {want} link to measure ({links})")
        if not all(n == 1 for _, n in pages_seen["a failed tool call"]):
            problems.append(f"a failed tool call: Details toggles {pages_seen['a failed tool call']} (want 1 at each size)")
        # The check catches the class: a link 40 px tall and a button 40 px wide (that the old, height-only
        # check let through), and a shared-style pager link 40 px wide (the old exemption let any size
        # through), are all reported; a 44 px-tall shared one is the only thing set apart.
        self.driver.get(self.live_server_url + reverse("voice_conversations"))
        self.loaded()
        probe = self.js(
            "var m = document.querySelector('.hst-main');"
            " m.insertAdjacentHTML('beforeend', '<a href=\"#\" style=\"display:inline-block;width:120px;height:40px\">low</a>'"
            " + '<button style=\"width:40px;height:120px;min-width:0;min-height:0;padding:0\">thin</button>'"
            " + '<div class=\"vc-pages\"><a class=\"hst-btn ghost\" href=\"#\" style=\"width:40px;min-width:0;padding:0;height:44px;min-height:0\">narrow</a>'"
            " + '<a class=\"hst-btn ghost\" href=\"#\" style=\"width:120px;height:44px;min-height:0\">shared</a></div>');"
            " " + TOUCH + "return touch(48, arguments[0], arguments[1]);", SHARED, SHARED_H)
        caught = " ".join(probe["small"])
        if not all(w in caught for w in ("low", "thin", "narrow")) or "shared" in caught:
            problems.append(f"the check: failed {probe['small']}, set apart {probe['exempt']} (want low, thin and "
                            f"narrow failed, only shared set apart)")
        print(f"\nthe hub's shared .hst-btn at 44 px, not failed: {sorted(pager)}")
        if problems:
            self.fail("\n".join(problems))

    def test_screenshots(self):
        """For bdh-ux (#31, #36): Status, clips and Conversations (list and one conversation) at
        390x844 and 1920x1080, with one clip and one conversation per end reason."""
        from bdh_sdk.testing import FakeBroker

        from voice.plugin import spec
        from voice.tests.test_conversations import TOOL_CALLS, record
        from voice.tests.test_end_reasons import KNOWN

        if not SHOTS:
            self.skipTest("set VD_SHOTS to save screenshots")
        broker = FakeBroker.for_plugin(spec, install=True)
        broker.start()
        self.addCleanup(broker.stop)
        real_length_clips()
        for i, code in enumerate(sorted(KNOWN), 1):
            add_row(f"202611{i:02d}T180000-{i:08x}", f"2026-11-{i:02d}T18:00:00+00:00", fired=1,
                    end_reason=code, user_turns=i % 3 * 3, replies=1, screen="192.168.1.99",
                    ip="192.168.1.99", word="hey_juniper", score=0.8)
            record(self.recorder, f"c{i:02d}", summary={"end_reason": code, "seconds": 12.0 + i})
        record(self.recorder, "tools", tools=TOOL_CALLS, summary={"tool_calls": 2})  # one worked, one the hub refused
        for width, height, size in ((390, 844, "phone"), (1920, 1080, "kiosk")):
            if size == "phone":
                self.viewport(width, height)
            else:
                self.desktop(width, height=height)
            self.open_status()
            self.shot(f"{size}-status")
            self.js("document.getElementById('vo-detections').scrollIntoView({block: 'start'}); scrollBy(0, -80);")
            time.sleep(0.3)
            self.shot(f"{size}-status-detections")
            self.driver.get(self.live_server_url + reverse("voice_dataset"))
            self.loaded()
            self.js("document.getElementById('c-' + arguments[0]).scrollIntoView({block: 'start'}); scrollBy(0, -80);",
                    REAL)
            time.sleep(0.3)
            self.shot(f"{size}-clips")
            self.js("var r = document.querySelectorAll('#vd-list tr.vd-row'); r[r.length - 1].scrollIntoView({block: 'end'});")
            time.sleep(0.3)
            self.shot(f"{size}-clips-reasons")
            self.driver.get(self.live_server_url + reverse("voice_conversations"))
            self.loaded()
            self.shot(f"{size}-conversations")
            self.js("var r = document.querySelectorAll('.vc-tbl tbody tr'); r[r.length - 1].scrollIntoView({block: 'end'});")
            time.sleep(0.3)
            self.shot(f"{size}-conversations-end")
            self.driver.get(self.live_server_url + reverse("voice_conversation", args=["c12"]))
            self.loaded()
            self.shot(f"{size}-conversation")
            self.driver.get(self.live_server_url + reverse("voice_conversation", args=["tools"]))
            self.loaded()
            self.shot(f"{size}-conversation-tools")
            self.js("document.querySelector('details.vc-det').open = true;")
            time.sleep(0.2)
            self.shot(f"{size}-conversation-tools-details")