"""The wake-word clips page in a real browser: labelling a "Needs you" clip and Undo (#26).

Set ``VD_SHOTS`` to a directory to also save the screenshots bdh-ux reviews
(kiosk 1920x1080 and phone 390x844), from fixture clips only.
"""
import os
import pathlib
import threading
from unittest.mock import patch

from django.contrib.auth.models import User
from django.contrib.staticfiles.testing import StaticLiveServerTestCase
from django.test import tag
from django.urls import reverse

from voice import ai_review, dataset
from voice.tests.test_ai_review import SURE_WAKE
from voice.tests.test_voice import _DataDir, add_row, hub_zone

SHOTS = os.environ.get("VD_SHOTS")
NO_WORDS = {"wake": False, "confidence": None, "heard": "", "intelligible": False}
CLOSE = {"wake": False, "confidence": 0.62, "heard": "Hey Jennifer, turn it up.", "intelligible": True}
FIRST = "20261201T032028-aac0ae3d"  # newest Needs-you clip: 7:20 PM Pacific
SECOND = "20261201T021500-bbbbbbbb"  # 6:15 PM
THIRD = "20261201T010500-cccccccc"  # 5:05 PM
LABELLED = "20261201T000100-dddddddd"  # the AI's True wake


def fixture_clips():
    add_row(FIRST, "2026-12-01T03:20:28+00:00", fired=1, end_reason="idle", user_turns=0,
            transcript="")
    add_row(SECOND, "2026-12-01T02:15:00+00:00", fired=1, end_reason="model", user_turns=2, replies=1,
            transcript="Turn it up a bit.")
    add_row(THIRD, "2026-12-01T01:05:00+00:00", score=0.93)
    add_row(LABELLED, "2026-12-01T00:01:00+00:00", fired=1, end_reason="model", user_turns=1, replies=1,
            transcript="What's the weather?")
    dataset.set_ai_verdict(FIRST, NO_WORDS, ai_review.MODEL, None, dataset.AI_NEEDS_REVIEW, "no_words")
    dataset.set_ai_verdict(SECOND, CLOSE, ai_review.MODEL, None, dataset.AI_NEEDS_REVIEW, "close")
    dataset.set_ai_verdict(THIRD, CLOSE, ai_review.MODEL, None, dataset.AI_NEEDS_REVIEW, "detector")
    dataset.set_ai_verdict(LABELLED, SURE_WAKE, ai_review.MODEL, "true", dataset.AI_APPLIED)


def state(clip_id):
    row = dataset.get(clip_id)
    return {k: row[k] for k in dataset.LABEL_FIELDS}


class Gate:
    """Holds the label request on the server until :meth:`open` (or makes it fail)."""

    def __init__(self):
        self.go = threading.Event()
        self.go.set()
        self.fail = False
        self.real = dataset.set_label_undoable

    def __call__(self, *args, **kwargs):
        self.go.wait(20)
        if self.fail:
            raise RuntimeError("the hub went away")
        return self.real(*args, **kwargs)

    def hold(self):
        self.go.clear()

    def open(self):
        self.go.set()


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

        hub_zone(self, "America/Los_Angeles")
        fixture_clips()
        self.gate = Gate()
        p = patch.object(dataset, "set_label_undoable", side_effect=self.gate)
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(self.gate.open)
        self.wait = WebDriverWait(self.driver, 15)
        self.viewport(1920, 1080)
        self.motion(reduce=False)
        self.sign_in()

    # --- helpers -------------------------------------------------------------------------

    def sign_in(self):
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
        d = self.driver
        d.get(self.live_server_url + "/static/hub/alerts.css")  # any page on the host, for the cookie
        d.delete_all_cookies()
        d.add_cookie({"name": "sessionid", "value": self.client.cookies["sessionid"].value, "path": "/"})

    def viewport(self, width, height):
        self.driver.execute_cdp_cmd("Emulation.setDeviceMetricsOverride", {
            "width": width, "height": height, "deviceScaleFactor": 1, "mobile": width < 700})

    def motion(self, reduce):
        self.driver.execute_cdp_cmd("Emulation.setEmulatedMedia", {
            "features": [{"name": "prefers-reduced-motion", "value": "reduce" if reduce else "no-preference"}]})

    def open(self, label="needs_review"):
        self.driver.get(self.live_server_url + reverse("voice_dataset") + (f"?label={label}" if label else ""))
        self.until(lambda d: d.execute_script("return document.readyState") == "complete", "page loaded")
        # Phones show the settings menu first; start at the clip list, as someone reviewing would.
        self.js("if (innerWidth < 700) { document.getElementById('vd-filters').scrollIntoView();"
                " scrollBy(0, -64); }")  # below the sticky header

    def js(self, script, *args):
        return self.driver.execute_script(script, *args)

    def until(self, cond, what, timeout=None):
        from selenium.common.exceptions import TimeoutException
        from selenium.webdriver.support.ui import WebDriverWait

        try:
            return (WebDriverWait(self.driver, timeout) if timeout else self.wait).until(cond)
        except TimeoutException:
            d = self.driver
            logs = [e["message"] for e in d.get_log("browser")]
            raise AssertionError(f"timed out waiting for {what}; console: {logs}\n"
                                 f"{d.find_element('tag name', 'body').text[:2000]}\n"
                                 f"(timed out waiting for {what})") from None

    def shown(self, clip_id):
        """The row is on the page; False once it has left (hidden), not merely mid-collapse."""
        return self.js("var r = document.getElementById('c-' + arguments[0]); return !!r && !r.hidden;", clip_id)

    def visible_ids(self):
        return self.js("return Array.prototype.filter.call(document.querySelectorAll('#vd-list tr.vd-row'),"
                       "function (r) { return !r.hidden; }).map(function (r) { return r.dataset.id; });")

    def click(self, clip_id, value):
        self.driver.find_element("css selector", f"#c-{clip_id} .vd-b-{value}").click()

    def chip(self, key):
        return self.js("return document.querySelector('#vd-filters a[data-key=\"' + arguments[0] + '\"] small')"
                       ".textContent;", key)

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
        self.assertTrue(self.js("return window.voiceDatasetBusy()"))  # the AI-review reload waits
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
        self.until(lambda d: self.js("var a = document.activeElement; return a && a.tagName === 'AUDIO' && "
                                     "a.closest('tr').dataset.id") == SECOND, "focus on the next clip's player")
        snack = self.driver.find_element("id", "vd-snack")
        self.until(lambda d: snack.is_displayed(), "Undo bar")
        self.assertEqual(snack.find_element("css selector", ".t").text, "7:20 PM clip → True wake")
        self.assertTrue(self.js("return window.voiceDatasetBusy()"))  # an open Undo holds the reload too
        # Undo: the clip is back where it was, exactly as it was.
        snack.find_element("css selector", ".vd-undo").click()
        self.until(lambda d: self.shown(FIRST), "the row comes back")
        self.assertEqual(self.visible_ids(), [FIRST, SECOND, THIRD])
        self.assertEqual(state(FIRST), before)
        self.until(lambda d: snack.find_element("css selector", ".t").text == "Back in Needs you", "Back in Needs you")
        self.assertEqual(self.chip("needs_review"), "3")
        self.assertEqual(self.chip("true"), "1")
        self.until(lambda d: not snack.is_displayed(), "the bar closes", timeout=6)
        self.until(lambda d: not self.js("return window.voiceDatasetBusy()"), "idle")

    def test_failures_keep_the_row(self):
        self.open()
        self.gate.fail = True
        self.click(SECOND, "false")
        err = self.driver.find_element("css selector", f"#c-{SECOND} .vd-err")
        self.until(lambda d: err.is_displayed(), "inline error")
        self.assertEqual(err.text, "Not saved. It still needs you; try again.")
        self.assertTrue(self.shown(SECOND))
        self.assertFalse(self.js("return document.querySelector('#c-' + arguments[0] + ' .vd-b-false').disabled", SECOND))
        self.assertEqual(self.chip("needs_review"), "3")
        self.assertFalse(self.driver.find_element("id", "vd-snack").is_displayed())
        self.gate.fail = False
        # Deleted meanwhile (pruned): said so, and the row goes.
        dataset._query("DELETE FROM clips WHERE id = ?", (THIRD,))
        self.click(THIRD, "true")
        err = self.driver.find_element("css selector", f"#c-{THIRD} .vd-err")
        self.until(lambda d: err.text == "This clip was deleted to make room.", "deleted")
        self.until(lambda d: not self.shown(THIRD), "the deleted row leaves")
        self.assertEqual(self.chip("needs_review"), "2")
        # Signed out: its own message, and nothing written.
        self.driver.delete_cookie("sessionid")
        self.click(SECOND, "true")
        err = self.driver.find_element("css selector", f"#c-{SECOND} .vd-err")
        self.until(lambda d: err.text == "Signed out. Reload the page and sign in.", "signed out")
        self.assertTrue(self.shown(SECOND))
        self.assertIsNone(dataset.get(SECOND)["label"])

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
                if width < 700:  # the pair spans the card (14 px padding each side)
                    self.assertAlmostEqual(t["w"] + 12 + f["w"], row["w"] - 28, delta=1)
                    self.assertAlmostEqual(audio["w"], row["w"] - 28, delta=1)
                else:
                    for label in ("needs_review", ""):  # every column filled: the widest table
                        self.open(label)
                        self.assertLessEqual(self.js("var w = document.querySelector('.vd-wrap');"
                                                     "return w.scrollWidth - w.clientWidth;"), 0, label)
                        self.assertTrue(self.js(
                            "var w = document.querySelector('.vd-wrap').getBoundingClientRect();"
                            "return [].every.call(document.querySelectorAll('.vd-acts .vd-b'), function (b) {"
                            "  var r = b.getBoundingClientRect(); return r.right <= w.right && r.left >= w.left; });"),
                            f"a label button sticks out of the card ({label or 'all'})")

    def test_screenshots(self):
        """For bdh-ux: idle, pressed, stamp, mid-exit, Undo bar, error, empty, phone and reduced motion."""
        import time

        if not SHOTS:
            self.skipTest("set VD_SHOTS to save screenshots")
        for width, height, size in ((1920, 1080, "kiosk"), (390, 844, "phone")):
            self.viewport(width, height)
            self.motion(reduce=False)
            needs_you()
            self.open()
            self.shot(f"{size}-1-idle")
            self.open("")
            self.shot(f"{size}-1b-idle-all")
            self.js("var s = [].filter.call(document.querySelectorAll('.vd-sec'), function (e) {"
                    "return /About/.test(e.textContent); })[0]; s.scrollIntoView();")
            self.shot(f"{size}-1c-about")
            # Pressed (server held), stamp, mid-exit and the Undo bar, slowed down 12x.
            self.open()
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
            self.until(lambda d: "out" in d.find_element("id", f"c-{FIRST}").get_attribute("class"), "exit", timeout=20)
            time.sleep(1.2)
            self.shot(f"{size}-4-mid-exit")
            self.until(lambda d: not self.shown(FIRST), "gone", timeout=30)
            self.until(lambda d: d.find_element("id", "vd-snack").is_displayed(), "snack", timeout=20)
            time.sleep(0.6)
            self.shot(f"{size}-5-undo-bar")
            # Errors: not saved, then signed out.
            needs_you()
            self.open()
            self.gate.fail = True
            self.click(SECOND, "true")
            self.until(lambda d: d.find_element("css selector", f"#c-{SECOND} .vd-err").is_displayed(), "error")
            self.gate.fail = False
            self.shot(f"{size}-6-error")
            self.driver.delete_cookie("sessionid")
            self.click(SECOND, "false")
            self.until(lambda d: "Signed out" in d.find_element("css selector", f"#c-{SECOND} .vd-err").text,
                       "signed out")
            self.shot(f"{size}-6b-signed-out")
            self.sign_in()
            # The last clip leaves: the empty text.
            needs_you()
            for clip_id in (SECOND, THIRD):
                dataset.set_label(clip_id, "false")
            self.open()
            self.click(FIRST, "false")
            self.until(lambda d: d.find_element("id", "vd-empty").is_displayed(), "empty")
            time.sleep(0.4)
            self.shot(f"{size}-7-empty")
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


def needs_you():
    """Put the three fixture clips back in "Needs you", unlabelled."""
    for clip_id, verdict, reason in ((FIRST, NO_WORDS, "no_words"), (SECOND, CLOSE, "close"),
                                     (THIRD, CLOSE, "detector")):
        dataset.set_label(clip_id, None)
        dataset.set_ai_verdict(clip_id, verdict, ai_review.MODEL, None, dataset.AI_NEEDS_REVIEW, reason)
