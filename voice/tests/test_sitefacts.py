"""The assistant's site name and place come from the hub, never from app code (#35).

The bug: the instructions said "Black Diamond Lodge … Sun Peaks, British Columbia" at
every site, Mercer Island included. ``SourceScanTests`` fails on any site name or place
in the app's code, templates or static files.
"""
import re
import threading
import time
from pathlib import Path
from unittest.mock import patch

from django.test import SimpleTestCase

from voice import assistant, config, sitefacts

SUN_PEAKS = ({"name": "Black Diamond Lodge", "subtitle": "Sun Peaks · BC"},
             {"name": "Sun Peaks", "region": "British Columbia", "country": "Canada",
              "latitude": 50.88, "longitude": -119.91, "timezone": "America/Vancouver"})
MERCER_ISLAND = ({"name": "Slivinski Hub", "subtitle": "Mercer Island"},
                 {"name": "Mercer Island", "region": "Washington", "country": "United States",
                  "latitude": 47.57, "longitude": -122.22, "timezone": "America/Los_Angeles"})
# Every site's facts; none may appear in app code. Case-insensitive.
SITE_WORDS = ("Black Diamond Lodge", "Sun Peaks", "British Columbia", "Mercer Island", "Slivinski",
              "Washington", "Canada", "United States", r"\blodge\b", "ski-in", "ski-out", "vacation home")
ALLOWED = ("bdh-ai-lodge",)  # the Azure resource's name in the default endpoint, not a place


def first_line(text):
    return text.splitlines()[0]


class _Site(SimpleTestCase):
    def setUp(self):
        super().setUp()
        sitefacts.reset()
        self.addCleanup(sitefacts.reset)

    def hub(self, brand, where, error=None):
        """Make the site's brand ``brand`` (None: not given) and Settings → Location ``where``."""
        def lookup(app, key, default=None):
            if error:
                raise error
            return where if (app, key) == ("hub", "location") and where else default

        for p in (patch("bdh_sdk.location.app_setting", side_effect=lookup),
                  patch("bdh_sdk.location._legacy", return_value=None)):
            p.start()
            self.addCleanup(p.stop)
        s = self.settings(HUB_BRAND=brand or {})
        s.enable()
        self.addCleanup(s.disable)

    def said(self):
        return first_line(assistant.instructions(config.Config()))


class SiteTests(_Site):
    def test_sun_peaks(self):
        self.hub(*SUN_PEAKS)
        self.assertEqual(self.said(), "You are the voice assistant on a wall screen at Black Diamond Lodge "
                                      "in Sun Peaks, British Columbia, Canada. You talk with the family and "
                                      "guests who stay here.")

    def test_mercer_island(self):
        self.hub(*MERCER_ISLAND)
        self.assertIn("at Slivinski Hub in Mercer Island, Washington, United States.", self.said())

    def test_never_names_the_other_site(self):
        """The class of bug: one site's facts in another site's instructions."""
        for here, other in ((SUN_PEAKS, MERCER_ISLAND), (MERCER_ISLAND, SUN_PEAKS)):
            with self.subTest(site=here[0]["name"]):
                sitefacts.reset()
                self.hub(*here)
                text = assistant.instructions(config.Config())
                for fact in (other[0]["name"], other[1]["name"], other[1]["region"], other[1]["country"]):
                    self.assertNotIn(fact, text)
                self.assertIn(here[0]["name"], text)
                self.assertIn(here[1]["name"], text)

    def test_a_site_that_moves_is_followed(self):
        self.hub(*SUN_PEAKS)
        self.assertIn("Sun Peaks", self.said())
        self.hub(*MERCER_ISLAND)
        self.assertIn("Mercer Island", self.said())

    def test_an_explicit_place_wins(self):
        self.hub(*SUN_PEAKS)
        self.assertIn("at Testhaus.", first_line(assistant.instructions(config.Config(), place="Testhaus")))


class FallbackTests(_Site):
    def test_name_only(self):
        self.hub(SUN_PEAKS[0], None)
        with self.assertLogs("voice.sitefacts", "INFO") as logs:
            self.assertIn("at Black Diamond Lodge. You talk", self.said())
        self.assertIn("no location set", logs.output[0])

    def test_place_only(self):
        self.hub(None, MERCER_ISLAND[1])
        with self.assertLogs("voice.sitefacts", "INFO") as logs:
            self.assertIn("at a home in Mercer Island, Washington, United States. You talk", self.said())
        self.assertIn("no site name", logs.output[0])

    def test_the_sdks_default_brand_is_not_a_site(self):
        from bdh_sdk.branding import DEFAULT_NAME

        self.hub({"name": DEFAULT_NAME}, None)
        with self.assertLogs("voice.sitefacts", "WARNING"):
            self.assertIn("at a home. You talk", self.said())

    def test_nothing_known_is_neutral_and_logged_once(self):
        self.hub(None, None)
        with self.assertLogs("voice.sitefacts", "WARNING") as logs:
            self.assertIn("at a home. You talk", self.said())
            self.said()
        self.assertEqual(len(logs.output), 1, logs.output)
        self.assertIn("no site name or location", logs.output[0])

    def test_a_location_with_only_a_time_zone_names_no_place(self):
        self.hub(None, {"timezone": "America/Los_Angeles"})
        with self.assertLogs("voice.sitefacts", "WARNING"):
            self.assertIn("at a home. You talk", self.said())

    def test_an_unreachable_broker_never_raises(self):
        self.hub(SUN_PEAKS[0], SUN_PEAKS[1], error=RuntimeError("broker down"))
        with self.assertLogs("voice.sitefacts", "WARNING") as logs:
            self.assertEqual(sitefacts.place(), "Black Diamond Lodge")
        self.assertIn("can't read the hub's location (RuntimeError)", logs.output[0])

    def test_unreadable_brand_never_raises(self):
        self.hub(None, MERCER_ISLAND[1])
        with patch("bdh_sdk.branding.brand", side_effect=ValueError("bad")), \
                self.assertLogs("voice.sitefacts", "INFO") as logs:
            self.assertEqual(sitefacts.place(), "a home in Mercer Island, Washington, United States")
        self.assertIn("can't read the site's name (ValueError)", logs.output[0])

    def test_names_are_tidied(self):
        self.hub({"name": "  The\n Cabin  " + "x" * 200}, None)
        with self.assertLogs("voice.sitefacts", "INFO"):
            got = sitefacts.place()
        self.assertTrue(got.startswith("The Cabin x"))
        self.assertLessEqual(len(got), sitefacts.MAX_PART)
        self.assertNotIn("\n", got)


class LookupTests(_Site):
    """One bounded read of the Location gives a conversation its zone and its place."""

    def slow_hub(self, brand, where):
        """The broker answers only after ``release`` is set; ``reads`` counts the calls."""
        self.release, self.reads = threading.Event(), []
        self.addCleanup(self.release.set)

        def slow(app, key, default=None):
            self.reads.append(key)
            self.release.wait(10)
            return where

        for p in (patch("bdh_sdk.location.app_setting", side_effect=slow),
                  patch("bdh_sdk.location._legacy", return_value=None)):
            p.start()
            self.addCleanup(p.stop)
        s = self.settings(HUB_BRAND=brand, TIME_ZONE="America/Los_Angeles")
        s.enable()
        self.addCleanup(s.disable)

    def test_one_read_gives_zone_and_place(self):
        self.hub(*SUN_PEAKS)
        reads = []
        real = sitefacts.localtime.read_location
        with patch.object(sitefacts.localtime, "read_location",
                          side_effect=lambda: reads.append(1) or real()):
            tz, where = sitefacts.lookup()
        self.assertEqual(len(reads), 1)
        self.assertEqual(str(tz), SUN_PEAKS[1]["timezone"])
        self.assertEqual(where, "Black Diamond Lodge in Sun Peaks, British Columbia, Canada")

    def test_a_slow_read_is_bounded_and_falls_back(self):
        self.slow_hub(SUN_PEAKS[0], SUN_PEAKS[1])
        started = time.monotonic()
        with self.assertLogs("voice.sitefacts", "WARNING") as logs:
            tz, where = sitefacts.lookup(0.3)
        self.assertLess(time.monotonic() - started, 2)
        self.assertEqual(str(tz), "America/Los_Angeles")  # the zone the hub gave at install
        self.assertEqual(where, "Black Diamond Lodge")
        self.assertIn("took over 0.3 s", logs.output[0])

    def test_wakes_during_a_slow_read_share_it(self):
        self.slow_hub(SUN_PEAKS[0], SUN_PEAKS[1])
        with self.assertLogs("voice.sitefacts", "WARNING") as logs:
            sitefacts.lookup(0.2)
            sitefacts.lookup(0.2)
        self.assertEqual(self.reads, ["location"], "one read in flight, not one per wake")
        self.assertEqual(len([line for line in logs.output if "took over" in line]), 1, logs.output)
        # The read lands after the wakes gave up; it is kept for the next one.
        self.release.set()
        sitefacts._pending.result(5)
        self.assertEqual(str(sitefacts.localtime.zone_of(sitefacts._last)), SUN_PEAKS[1]["timezone"])

    def test_a_failed_read_uses_the_last_good_one(self):
        self.hub(*MERCER_ISLAND)
        self.assertEqual(str(sitefacts.lookup()[0]), MERCER_ISLAND[1]["timezone"])
        sitefacts._said.clear()
        sitefacts.localtime.reset()
        with patch("bdh_sdk.location.app_setting", side_effect=RuntimeError("broker down")), \
                self.assertLogs("voice.localtime", "WARNING"):
            tz, where = sitefacts.lookup()
        self.assertEqual(str(tz), MERCER_ISLAND[1]["timezone"])
        self.assertEqual(where, "Slivinski Hub in Mercer Island, Washington, United States")


class SourceScanTests(SimpleTestCase):
    """No site name or place in the app's code, templates or static files (tests excepted)."""

    ROOT = Path(__file__).resolve().parents[1]
    PATTERN = re.compile("|".join(w if w.startswith("\\") else re.escape(w) for w in SITE_WORDS), re.I)

    def files(self):
        for path in sorted(self.ROOT.rglob("*")):
            if path.is_file() and path.suffix in (".py", ".html", ".js", ".css", ".txt", ".json", ".svg") \
                    and "tests" not in path.relative_to(self.ROOT).parts:
                yield path.relative_to(self.ROOT).as_posix(), path.read_text(encoding="utf-8", errors="replace")

    def hits(self, files):
        found = []
        for name, text in files:
            for allowed in ALLOWED:
                text = text.replace(allowed, "")
            for n, line in enumerate(text.splitlines(), 1):
                for m in self.PATTERN.finditer(line):
                    found.append(f"{name}:{n}: {m.group(0)!r}")
        return found

    def test_scan_sees_the_app(self):
        names = {n for n, _ in self.files()}
        self.assertTrue({"assistant.py", "sitefacts.py", "views.py"} <= names, names)
        self.assertTrue(any(n.startswith("templates/") for n in names), names)

    def test_no_site_facts_in_the_app(self):
        self.assertEqual(self.hits(self.files()), [], "site facts come from the hub (voice.sitefacts)")

    def test_the_scan_catches_the_old_text(self):
        old = ('INSTRUCTIONS = """You are the voice assistant on a wall screen at Black Diamond Lodge, '
               'a ski-in ski-out \\\nvacation home in Sun Peaks, British Columbia.\n'
               '(nothing to do with the lodge or your last reply)"""\n')
        found = self.hits([("old.py", old)])
        for want in ("old.py:1: 'Black Diamond Lodge'", "old.py:1: 'ski-in'", "old.py:2: 'Sun Peaks'",
                     "old.py:2: 'British Columbia'", "old.py:2: 'vacation home'", "old.py:3: 'lodge'"):
            self.assertIn(want, found)

    def test_the_endpoint_allowance_is_narrow(self):
        self.assertEqual(self.hits([("x.py", "https://bdh-ai-lodge.openai.azure.com")]), [])
        self.assertEqual(len(self.hits([("x.py", "the lodge-house")])), 1)

    def test_the_placeholder_passes_the_scan_with_no_allowance(self):
        from voice.plugin import ABOUT_EXAMPLE, spec
        row = next(s for s in spec.settings if s.key == "site_description")
        self.assertEqual(row.placeholder, ABOUT_EXAMPLE)
        self.assertEqual(ABOUT_EXAMPLE,
                         "e.g. A family cabin where friends and guests stay. Many visitors don't know the area.")
        self.assertEqual(ALLOWED, ("bdh-ai-lodge",), "the scan allows nothing else")
        self.assertEqual(self.hits([("plugin.py", f'ABOUT_EXAMPLE = "{ABOUT_EXAMPLE}"')]), [])
        self.assertEqual(row.default, "")

    def test_the_placeholder_never_reaches_the_prompt(self):
        from zoneinfo import ZoneInfo

        from voice import assistant, config
        from voice.plugin import ABOUT_EXAMPLE
        for about in ("", "A cabin."):
            got = assistant.instructions(config.Config(site_description=about), place="Somewhere",
                                         tz=ZoneInfo("UTC"))
            self.assertNotIn(ABOUT_EXAMPLE, got)
            self.assertNotIn("family cabin", got)
