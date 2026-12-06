"""How a conversation ended, in plain words, on every page that shows it (#31).

The bug: the clips page's Woke cell, the Conversations list's Ended column and a
conversation's "Ended" line printed the stored code (``max_seconds``, ``switched_off``).
``views.END_REASONS`` is the one label map; ``WriterScanTests`` finds every code the app
can store by reading the code that stores them, and fails on one without a label.
"""
import ast
import re
from pathlib import Path
from unittest.mock import patch

from bdh_sdk.testing import FakeBroker
from django.contrib.auth.models import User
from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from voice import views
from voice.plugin import spec
from voice.tests.test_conversations import record
from voice.tests.test_voice import _DataDir, add_row

APP = Path(views.__file__).resolve().parent
# Where end reasons are written: the conversation itself, the listen socket that ends it,
# and the record that closes a conversation left open.
WRITERS = ("assistant.py", "listen.py", "conversations.py")
# What the writers store today. The scan must find at least these, so it can't go blind.
KNOWN = {"idle", "done", "max_seconds", "switched_off", "switched off", "disabled", "ended",
         "disconnected", "session_ended", "error", "stopped", "lost"}
LABELS = {"idle": "went quiet", "done": "assistant ended it", "max_seconds": "time limit",
          "switched_off": "turned off by voice", "switched off": "assistant turned off",
          "disabled": "listening off", "ended": "screen stopped it", "disconnected": "screen disconnected",
          "session_ended": "hub ended it", "error": "error", "stopped": "interrupted", "lost": "interrupted"}


def stored_codes(sources):
    """Every end reason the code in ``sources`` ({file name: source}) can store:
    - the reason given to ``end(screen, reason)`` and ``.stop(reason)``, by position or as
      ``reason=``, and any ``end_reason=`` keyword;
    - what a function that sets ``self.reason`` assigns to ``reason`` or ``self.reason``;
    - what ``_converse`` returns (``run`` stores it);
    - the value of an ``"end_reason"`` key in a dict literal.
    Module-level string constants (``SESSION_ENDED``) are followed. Returns {code: [where]}."""
    found = {}
    for name, src in sources.items():
        tree = ast.parse(src)
        consts = {t.id: n.value.value for n in tree.body if isinstance(n, ast.Assign)
                  and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)
                  for t in n.targets if isinstance(t, ast.Name)}

        def values(e):
            if isinstance(e, ast.Constant) and isinstance(e.value, str):
                return [e.value]
            if isinstance(e, ast.Name) and e.id in consts:
                return [consts[e.id]]
            if isinstance(e, ast.IfExp):
                return values(e.body) + values(e.orelse)
            if isinstance(e, ast.BoolOp):
                return [v for x in e.values for v in values(x)]
            return []

        def add(e, node):
            for v in values(e):
                if v:
                    found.setdefault(v, []).append(f"{name}:{node.lineno}")

        def is_reason(t):
            return (isinstance(t, ast.Name) and t.id == "reason") or (
                isinstance(t, ast.Attribute) and t.attr == "reason"
                and isinstance(t.value, ast.Name) and t.value.id == "self")

        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            nodes = list(ast.walk(fn))
            sets_reason = any(isinstance(n, ast.Assign) and any(
                isinstance(t, ast.Attribute) and is_reason(t) for t in n.targets) for n in nodes)
            for n in nodes:
                if isinstance(n, ast.Call):
                    f = n.func
                    called = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
                    if called == "end" and len(n.args) >= 2:
                        add(n.args[1], n)
                    elif called == "stop" and n.args:
                        add(n.args[0], n)
                    for kw in n.keywords:
                        if kw.arg == "end_reason" or (kw.arg == "reason" and called in ("end", "stop")):
                            add(kw.value, n)
                elif isinstance(n, ast.Assign) and sets_reason and any(is_reason(t) for t in n.targets):
                    add(n.value, n)
                elif isinstance(n, ast.Return) and fn.name == "_converse" and n.value is not None:
                    add(n.value, n)
                elif isinstance(n, ast.Dict):
                    for k, v in zip(n.keys, n.values):
                        if isinstance(k, ast.Constant) and k.value == "end_reason":
                            add(v, n)
    return found


def writers():
    return {name: (APP / name).read_text(encoding="utf-8") for name in WRITERS}


class LabelTests(SimpleTestCase):
    def test_the_designed_words(self):
        self.assertEqual(views.END_REASONS, LABELS)

    def test_every_label_is_plain_words(self):
        for code, label in views.END_REASONS.items():
            with self.subTest(code=code):
                self.assertTrue(label.strip())
                self.assertRegex(label, r"^[a-z ]+$")  # lowercase words, no "_" or code

    def test_no_reason_is_blank(self):
        self.assertEqual((views.end_label(None), views.end_label("")), ("", ""))

    def test_an_unknown_code_is_other_and_logged_once(self):
        with patch.object(views, "_unlabelled", set()):
            with self.assertLogs("voice.views", "WARNING") as logs:
                self.assertEqual(views.end_label("kicked_out"), "other")
            self.assertIn("kicked_out", logs.output[0])
            with self.assertNoLogs("voice.views", "WARNING"):
                self.assertEqual(views.end_label("kicked_out"), "other")


class WriterScanTests(SimpleTestCase):
    def test_every_stored_code_has_a_label(self):
        found = stored_codes(writers())
        self.assertLessEqual(KNOWN, set(found), "the scan no longer finds what the writers store")
        missing = {code: where for code, where in found.items() if code not in views.END_REASONS}
        self.assertEqual(missing, {}, "end reasons stored with no label in views.END_REASONS")

    def test_the_scan_catches_a_new_code(self):
        """Each way a code gets stored, written with a new code, is found and has no label."""
        src = '''
GONE = "gone_away"
async def end(screen, reason): ...
class Conversation:
    async def run(self):
        reason = "error"
        try:
            reason = await self._converse()
        except TimeoutError:
            reason = "too_long"
        finally:
            self.reason = self.reason or reason
    async def _converse(self):
        return GONE if self.x else "idle"
async def socket(screen, assistant, conv):
    await assistant.end(screen, "kicked out")
    await conv.stop("preempted")
    await assistant.end(screen, reason="network_lost")
    await conv.stop(reason="replaced")
    save(row, end_reason="evicted")
    log.info("x", reason="not_an_end")  # not end() or stop(): not a reason
def close():
    return {"end_reason": "abandoned" if True else "idle", "x": 1}
def issue(err):
    reason = err.get("code") or "unknown"  # not an end reason: this function never sets self.reason
'''
        found = stored_codes({"new.py": src})
        new = {c for c in found if c not in views.END_REASONS}
        self.assertEqual(new, {"gone_away", "too_long", "kicked out", "preempted", "abandoned",
                               "network_lost", "replaced", "evicted"})

    def test_templates_show_reasons_only_through_the_map(self):
        for path in (APP / "templates").rglob("*.html"):
            with self.subTest(template=path.name):
                self.assertNotIn("end_reason", path.read_text(encoding="utf-8"))


PHONE_COMMA = '<span class="vd-ph">, </span>'  # shown only on phones, where the cell is one line


def text(html):
    return " ".join(re.sub(r"<[^>]+>", "", re.sub(r"<br\s*/?>", " ", html)).split())


class PageTests(_DataDir, TestCase):
    """The three pages, seeded with one row per code (and an unknown one), show only words."""

    def setUp(self):
        super().setUp()
        broker = FakeBroker.for_plugin(spec, install=True)
        broker.start()
        self.addCleanup(broker.stop)
        p = patch.object(views, "_unlabelled", set())
        p.start()
        self.addCleanup(p.stop)
        self.codes = sorted(KNOWN) + ["kicked_out"]
        for i, code in enumerate(self.codes, 1):
            add_row(f"202611{i:02d}T180000-{i:08x}", f"2026-11-{i:02d}T18:00:00+00:00", fired=1,
                    end_reason=code, user_turns=6, replies=6)
            record(self.recorder, f"c{i}", summary={"end_reason": code})
        add_row("20261130T180000-0000ffff", "2026-11-30T18:00:00+00:00", fired=1)  # woke, no reason yet
        add_row("20261130T190000-0000fffe", "2026-11-30T19:00:00+00:00", fired=1, end_reason="idle",
                user_turns=1)
        self.client.force_login(User.objects.create_user("admin", password="pw", is_staff=True))

    def expected(self, code):
        return views.END_REASONS.get(code, "other")

    def assert_no_codes(self, body):
        for code in self.codes:
            if "_" in code or code == "switched off":
                self.assertNotIn(code, body)

    def test_clips_woke_cells(self):
        with self.assertLogs("voice.views", "WARNING"):
            body = self.client.get(reverse("voice_dataset")).content.decode()
        cells = {m.group(1): text(m.group(2).replace(PHONE_COMMA, "")) for m in re.finditer(
            r'<tr id="c-([^"]+)".*?<td class="vd-woke">(.*?)</td>', body, re.S)}
        for i, code in enumerate(self.codes, 1):
            with self.subTest(code=code):
                self.assertEqual(cells[f"202611{i:02d}T180000-{i:08x}"], f"Yes {self.expected(code)}, 6 turns")
        self.assertEqual(cells["20261130T180000-0000ffff"], "Yes")
        self.assertEqual(cells["20261130T190000-0000fffe"], "Yes went quiet, 1 turn")
        self.assertNotIn("_", "".join(cells.values()))
        self.assert_no_codes(body)

    def test_conversations_ended_column(self):
        with self.assertLogs("voice.views", "WARNING"):
            body = self.client.get(reverse("voice_conversations")).content.decode()
        rows = {m.group(1): m.group(2) for m in re.finditer(
            r'/conversations/(c\d+)/".*?</td>(.*?)</tr>', body, re.S)}
        for i, code in enumerate(self.codes, 1):
            with self.subTest(code=code):
                cells = re.findall(r"<td[^>]*>(.*?)</td>", rows[f"c{i}"], re.S)
                ended = text(cells[-2])  # Ended, then Record
                self.assertEqual(ended, f"{self.expected(code)} 30 s")
                self.assertNotIn("_", ended)
        self.assert_no_codes(body)

    def test_a_conversations_ended_line(self):
        for i, code in enumerate(self.codes, 1):
            with self.subTest(code=code):
                body = self.client.get(reverse("voice_conversation", args=[f"c{i}"])).content.decode()
                ended = text(re.search(r"<dt>Ended</dt><dd>(.*?)</dd>", body, re.S).group(1))
                self.assertEqual(ended, f"{self.expected(code)} after 30 s")
                self.assert_no_codes(body)
