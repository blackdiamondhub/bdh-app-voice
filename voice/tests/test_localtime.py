"""The assistant's (and the pages') local time comes from the hub's time zone (#27).

Covers both sites' zones in summer and winter, America/Los_Angeles across its DST
changes, and a missing, unknown or unreadable zone (fall back, log once, never raise).
``SourceScanTests`` guards the class of bug: no module may hard-code a UTC offset or
read the container's local time.
"""
import ast
from datetime import datetime, timezone
from pathlib import Path
from unittest import skipUnless
from unittest.mock import patch
from zoneinfo import ZoneInfo

from django.test import SimpleTestCase

from voice import assistant, config, localtime, views
from voice.tests.test_voice import hub_zone

WINTER = datetime(2026, 12, 24, 20, 5, tzinfo=timezone.utc)
SUMMER = datetime(2026, 7, 4, 19, 35, tzinfo=timezone.utc)


def _bc_is_permanent_utc_minus_7():
    """Whether this zone database has BC's permanent UTC-7 (from 2026-11-01)."""
    return WINTER.astimezone(ZoneInfo("America/Vancouver")).utcoffset().total_seconds() == -7 * 3600


def told(text):
    """The time line of the instructions: everything after "The current local time here"."""
    line = [ln for ln in text.splitlines() if "current local time" in ln]
    assert len(line) == 1, text
    return line[0]


class _Zone(SimpleTestCase):
    def setUp(self):
        super().setUp()
        localtime.reset()
        self.addCleanup(localtime.reset)

    def say(self, zone, at, default="UTC"):
        """The instructions' time line with the hub set to ``zone`` (None: not set)."""
        hub_zone(self, zone)
        with self.settings(TIME_ZONE=default):
            return told(assistant.instructions(config.Config(), at))


class SiteZoneTests(_Zone):
    def test_mercer_island_winter_and_summer(self):
        self.assertEqual(self.say("America/Los_Angeles", WINTER),
                         "- The current local time here (PST (UTC-8)) is Thursday, December 24, 2026, 12:05 PM.")
        self.assertEqual(self.say("America/Los_Angeles", SUMMER),
                         "- The current local time here (PDT (UTC-7)) is Saturday, July 4, 2026, 12:35 PM.")

    def test_sun_peaks_console_zone_winter_and_summer(self):
        """America/Phoenix (the UniFi workaround for BC's UTC-7) is UTC-7 all year."""
        self.assertEqual(self.say("America/Phoenix", WINTER),
                         "- The current local time here (MST (UTC-7)) is Thursday, December 24, 2026, 1:05 PM.")
        self.assertEqual(self.say("America/Phoenix", SUMMER),
                         "- The current local time here (MST (UTC-7)) is Saturday, July 4, 2026, 12:35 PM.")

    def test_sun_peaks_hub_zone_follows_the_zone_database(self):
        """The Sun Peaks hub reports America/Vancouver: whatever the zone database says, is said."""
        for at in (WINTER, SUMMER):
            local = at.astimezone(ZoneInfo("America/Vancouver"))
            line = self.say("America/Vancouver", at)
            self.assertIn(f"({localtime.describe(local)})", line)
            self.assertIn(assistant._say_time(local), line)
        self.assertIn("(PDT (UTC-7)) is Saturday, July 4, 2026, 12:35 PM", self.say("America/Vancouver", SUMMER))

    @skipUnless(_bc_is_permanent_utc_minus_7(), "this zone database predates BC's permanent UTC-7")
    def test_sun_peaks_winter_is_utc_minus_7(self):
        self.assertIn("(UTC-7)) is Thursday, December 24, 2026, 1:05 PM", self.say("America/Vancouver", WINTER))

    def test_the_two_sites_differ_in_winter(self):
        """The bug: both sites were told UTC-7. In winter Mercer Island is an hour behind."""
        self.assertNotEqual(self.say("America/Los_Angeles", WINTER), self.say("America/Phoenix", WINTER))

    def test_the_zone_is_read_each_time(self):
        """A hub that moves (Settings → Location) is followed without a restart."""
        self.assertIn("PST (UTC-8)", self.say("America/Los_Angeles", WINTER))
        self.assertIn("MST (UTC-7)", self.say("America/Phoenix", WINTER))

    def test_an_explicit_zone_wins(self):
        hub_zone(self, "America/Los_Angeles")
        text = assistant.instructions(config.Config(), WINTER, tz=ZoneInfo("Asia/Kolkata"))
        self.assertIn("(IST (UTC+5:30)) is Friday, December 25, 2026, 1:35 AM", told(text))


class DstTests(_Zone):
    ZONE = "America/Los_Angeles"

    def test_spring_forward(self):
        """2026-03-08 02:00 PST → 03:00 PDT (10:00 UTC)."""
        self.assertIn("(PST (UTC-8)) is Sunday, March 8, 2026, 1:59 AM",
                      self.say(self.ZONE, datetime(2026, 3, 8, 9, 59, tzinfo=timezone.utc)))
        self.assertIn("(PDT (UTC-7)) is Sunday, March 8, 2026, 3:00 AM",
                      self.say(self.ZONE, datetime(2026, 3, 8, 10, 0, tzinfo=timezone.utc)))

    def test_fall_back(self):
        """2026-11-01 02:00 PDT → 01:00 PST (09:00 UTC): 1:30 AM happens twice."""
        self.assertIn("(PDT (UTC-7)) is Sunday, November 1, 2026, 1:30 AM",
                      self.say(self.ZONE, datetime(2026, 11, 1, 8, 30, tzinfo=timezone.utc)))
        self.assertIn("(PST (UTC-8)) is Sunday, November 1, 2026, 1:30 AM",
                      self.say(self.ZONE, datetime(2026, 11, 1, 9, 30, tzinfo=timezone.utc)))


class FallbackTests(_Zone):
    def test_no_zone_set_uses_the_installed_zone(self):
        """No Settings → Location zone: the zone the hub gave at install (BDH_TIME_ZONE)."""
        with self.assertLogs("voice.localtime", "INFO") as logs:
            line = self.say(None, WINTER, default="America/Los_Angeles")
        self.assertIn("(PST (UTC-8)) is Thursday, December 24, 2026, 12:05 PM", line)
        self.assertIn("no time zone set", logs.output[0])

    def test_no_zone_anywhere_is_utc_and_says_so(self):
        with self.assertLogs("voice.localtime", "INFO"):
            line = self.say(None, WINTER, default="UTC")
        self.assertEqual(line, "- The current local time here (UTC) is Thursday, December 24, 2026, 8:05 PM.")

    def test_an_explicit_utc_hub_is_kept(self):
        line = self.say("UTC", WINTER, default="America/Los_Angeles")
        self.assertIn("(UTC) is Thursday, December 24, 2026, 8:05 PM", line)

    def test_an_unknown_zone_falls_back_and_is_logged_once(self):
        with self.assertLogs("voice.localtime", "WARNING") as logs:
            first = self.say("Not/AZone", WINTER, default="America/Los_Angeles")
            self.say("Not/AZone", WINTER, default="America/Los_Angeles")
            views._tz()
        self.assertIn("PST (UTC-8)", first)
        self.assertEqual(len(logs.output), 1, logs.output)
        self.assertIn("'Not/AZone' isn't known", logs.output[0])

    def test_garbage_zone_values_never_raise(self):
        for bad in ("", "   ", "../../etc/passwd", "America/", "UTC+7", "\x00"):
            with self.subTest(zone=bad), self.assertNoLogs("voice.localtime", "ERROR"):
                line = self.say(bad or None, WINTER, default="America/Los_Angeles")
                self.assertIn("PST (UTC-8)", line)

    def test_an_unreachable_broker_falls_back(self):
        """The location lookup raising (broker down, permission) never stops a conversation."""
        with self.settings(TIME_ZONE="America/Los_Angeles"), \
                patch("bdh_sdk.location.app_setting", side_effect=RuntimeError("broker down")), \
                patch("bdh_sdk.location._legacy", return_value=None), \
                self.assertLogs("voice.localtime", "WARNING") as logs:
            text = assistant.instructions(config.Config(), WINTER)
            self.assertEqual(views._tz(), ZoneInfo("America/Los_Angeles"))
        self.assertIn("(PST (UTC-8)) is Thursday", told(text))
        self.assertEqual(len(logs.output), 1, logs.output)
        self.assertIn("can't read the hub's time zone (RuntimeError)", logs.output[0])

    def test_an_unusable_default_ends_at_utc(self):
        hub_zone(self, None)
        with patch("django.utils.timezone.get_default_timezone", side_effect=ValueError("bad TIME_ZONE")), \
                self.assertLogs("voice.localtime", "INFO") as logs:
            self.assertIs(localtime.hub_tz(), timezone.utc)
            text = assistant.instructions(config.Config(), WINTER)
        self.assertIn("(UTC) is Thursday, December 24, 2026, 8:05 PM", told(text))
        self.assertTrue(any("using UTC" in line for line in logs.output), logs.output)

    def test_a_failing_default_is_logged_once_per_cause(self):
        """Each failure carries its own message; logging it per message logged every wake."""
        hub_zone(self, None)
        errors = [ValueError(f"bad TIME_ZONE {n}") for n in range(3)]
        with patch("django.utils.timezone.get_default_timezone", side_effect=errors), \
                self.assertLogs("voice.localtime", "INFO") as logs:
            for _ in errors:
                localtime.hub_tz()
        failed = [line for line in logs.output if "no usable default" in line]
        self.assertEqual(failed, ["WARNING:voice.localtime:no usable default time zone (ValueError)"])


class PagesAgreeTests(_Zone):
    def test_pages_and_assistant_use_the_same_zone(self):
        for zone in ("America/Los_Angeles", "America/Phoenix", "America/Vancouver"):
            hub_zone(self, zone)
            self.assertEqual(views._tz(), localtime.hub_tz())
            self.assertEqual(views._tz(), ZoneInfo(zone))


class SourceScanTests(SimpleTestCase):
    """No app module hard-codes a UTC offset or reads the container's local time.

    Local time must come from :mod:`voice.localtime`. Allowed: ``datetime.now(timezone.utc)``
    (an instant), ``timezone.utc``.
    """

    ROOT = Path(__file__).resolve().parents[1]
    LOCAL_CLOCKS = {("datetime", "now"), ("datetime", "utcnow"), ("datetime", "today"), ("date", "today"),
                    ("time", "localtime"), ("time", "ctime"), ("time", "mktime"), ("time", "strftime"),
                    ("datetime", "fromtimestamp")}

    def sources(self):
        for path in sorted(self.ROOT.rglob("*.py")):
            if "tests" not in path.relative_to(self.ROOT).parts:
                yield path, ast.parse(path.read_text(encoding="utf-8"), str(path))

    def test_scan_sees_the_modules(self):
        names = {p.name for p, _ in self.sources()}
        self.assertTrue({"assistant.py", "views.py", "localtime.py"} <= names, names)

    def test_no_fixed_offsets_or_local_clocks(self):
        found = []
        for path, tree in self.sources():
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                f = node.func
                where = f"{path.name}:{node.lineno}"
                # timezone(timedelta(hours=-7), ...) or any fixed-offset zone.
                if (isinstance(f, ast.Name) and f.id == "timezone") or \
                        (isinstance(f, ast.Attribute) and f.attr == "timezone"
                         and isinstance(f.value, ast.Name) and f.value.id == "datetime"):
                    found.append(f"{where}: fixed-offset timezone(...)")
                if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) \
                        and (f.value.id, f.attr) in self.LOCAL_CLOCKS:
                    aware = [a for a in list(node.args) + [k.value for k in node.keywords if k.arg == "tz"]
                             if not (isinstance(a, ast.Constant) and a.value is None)]
                    if f.attr == "now" and aware:
                        continue  # datetime.now(<tz>)
                    if f.attr == "fromtimestamp" and len(node.args) + len(node.keywords) >= 2:
                        continue
                    if f.value.id == "time" and f.attr == "strftime" and len(node.args) >= 2:
                        continue  # time.strftime(fmt, <struct>)
                    found.append(f"{where}: {f.value.id}.{f.attr}() reads the container's clock zone")
        self.assertEqual(found, [], "use voice.localtime for local time")

    def test_the_scan_catches_the_old_bug(self):
        old = ("from datetime import datetime, timedelta, timezone\n"
               "OFF = timedelta(hours=-7)\n"
               "def f(now=None):\n"
               "    return (now or datetime.now()).astimezone(timezone(OFF, 'PT'))\n")
        with patch.object(self, "sources", return_value=[(Path("old.py"), ast.parse(old))]):
            with self.assertRaises(AssertionError) as caught:
                self.test_no_fixed_offsets_or_local_clocks()
        self.assertIn("old.py:4: fixed-offset timezone(...)", str(caught.exception))
        self.assertIn("old.py:4: datetime.now() reads the container's clock zone", str(caught.exception))


class LogQuietTests(_Zone):
    def test_a_good_zone_logs_nothing(self):
        hub_zone(self, "America/Los_Angeles")
        with self.assertNoLogs("voice.localtime", "DEBUG"):
            localtime.hub_tz()
            localtime.hub_tz()
