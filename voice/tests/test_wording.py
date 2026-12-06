"""Words on the admin pages (#36 UX review): no "Kiosk", and a conversation's page in plain words.

A conversation's page said "1 replies", "Gateway session", a ✓ the wall screen's font lacks and
the raw call ``→ end_conversation {}``.
"""
import ast
import re
from html import unescape
from pathlib import Path

from bdh_sdk.testing import FakeBroker
from django.contrib.auth.models import User
from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from voice import assistant, views
from voice.plugin import spec
from voice.tests.test_conversations import T0, record
from voice.tests.test_voice import _DataDir

APP = Path(views.__file__).resolve().parent
BANNED = re.compile(r"\bkiosks?\b", re.I)  # say "screen" or "App", never "kiosk" (UX rule 19)
GLYPHS = "✓✔✗✘⚠"  # not in the wall screen's font


def shown_text(html):
    """What a template can put in front of someone: its text and attribute values outside
    <script>/<style>, plus the string literals in its scripts (labels built in JS). Comments,
    template tags and CSS are not shown."""
    html = re.sub(r"<!--.*?-->|{#.*?#}|{%.*?%}", " ", html, flags=re.S)
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, re.S)
    html = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.S)
    out = [re.sub(r"<[^>]+>", " ", html)]
    out += re.findall(r'\s(?:title|aria-label|placeholder|alt|data-l)="([^"]*)"', html)
    for js in scripts:
        js = re.sub(r"/\*.*?\*/|(?<![:'\"\w])//[^\n]*", " ", js, flags=re.S)
        out += [a or b for a, b in re.findall(r"'((?:[^'\\\n]|\\.)*)'|\"((?:[^\"\\\n]|\\.)*)\"", js)]
    return "\n".join(out)


def python_strings(src):
    """The string constants in Python source, without docstrings."""
    tree = ast.parse(src)
    docs = {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    return [n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs]


def kiosk_words(sources):
    """{where: [the banned words]} in ``sources`` ({name: text}); a .py file's strings, a template's shown text."""
    found = {}
    for name, src in sources.items():
        text = "\n".join(python_strings(src)) if name.endswith(".py") else shown_text(src)
        hits = BANNED.findall(text)
        if hits:
            found[name] = hits
    return found


class KioskWordTests(SimpleTestCase):
    def test_no_page_or_setting_says_kiosk(self):
        sources = {p.name: p.read_text(encoding="utf-8") for p in (APP / "templates").rglob("*.html")}
        for name in ("views.py", "plugin.py", "config.py"):
            sources[name] = (APP / name).read_text(encoding="utf-8")
        self.assertEqual(kiosk_words(sources), {})

    def test_the_scan_catches_the_old_status_labels(self):
        """b17's Status page: a "Kiosk" column built in JS and its phone card label."""
        old = ("<script>\nvar h = '<th>Screen</th><th>Kiosk</th>';\n"
               "var c = '</td><td class=\"vo-kiosk\" data-l=\"Kiosk\">';\n</script>")
        self.assertEqual(kiosk_words({"settings_voice.html": old}),
                         {"settings_voice.html": ["Kiosk", "kiosk", "Kiosk"]})
        self.assertEqual(kiosk_words({"plugin.py": 'LABEL = "Kiosk volume"\n'}), {"plugin.py": ["Kiosk"]})

    def test_comments_are_not_shown(self):
        src = "<!-- the kiosk -->{# kiosk #}<script>\n// the kiosk's width\nvar a = 'Screen'; /* kiosk */\n</script>"
        self.assertEqual(kiosk_words({"x.html": src, "y.py": '"""The kiosk."""\n# kiosk\nA = "screen"\n'}), {})


class ToolWordsTests(SimpleTestCase):
    def test_the_assistants_own_tools(self):
        self.assertEqual(set(views.OWN_TOOLS), {assistant.END_TOOL, assistant.OFF_TOOL})
        self.assertEqual(views.tool_words({"name": "end_conversation", "args": {}, "ok": True}),
                         "Ended the conversation")
        self.assertEqual(views.tool_words({"name": "turn_off_assistant", "args": {}, "ok": False}),
                         "Couldn't turn the voice assistant off")

    def test_a_hub_tool(self):
        self.assertEqual(views.tool_words({"name": "fireplace_on", "args": {"level": 3}, "ok": True}),
                         "Used fireplace on (level 3)")
        self.assertEqual(views.tool_words({"name": "set_temp", "args": {"room_name": "den", "to": 21}, "ok": False}),
                         "Couldn't use set temp (room name den, to 21)")
        self.assertEqual(views.tool_words({"name": "lights_off", "args": {}, "ok": True}), "Used lights off")
        self.assertEqual(views.tool_words({"name": "lights_off", "args": None, "ok": False}),
                         "Couldn't use lights off (arguments it couldn't read)")
        self.assertEqual(views.tool_words({"args": {}, "ok": True}), "Used a tool")


def text(html):
    """The page's words: no tags, scripts or styles."""
    html = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.S)
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", html)).split())


class ConversationPageTests(_DataDir, TestCase):
    def setUp(self):
        super().setUp()
        broker = FakeBroker.for_plugin(spec, install=True)
        broker.start()
        self.addCleanup(broker.stop)
        self.client.force_login(User.objects.create_user("admin", password="pw", is_staff=True))

    def page(self, conversation_id):
        return self.client.get(reverse("voice_conversation", args=[conversation_id])).content.decode()

    def turns_line(self, body):
        return text(re.search(r"<dt>Turns</dt><dd>(.*?)</dd>", body, re.S).group(1))

    def test_one_of_each_is_singular(self):
        record(self.recorder, "c1", turns=1)
        self.assertEqual(self.turns_line(self.page("c1")), "1 (1 spoken, 1 reply, 1 tool call)")

    def test_more_are_plural(self):
        record(self.recorder, "c2", turns=2)
        self.assertEqual(self.turns_line(self.page("c2")), "2 (2 spoken, 2 replies, 2 tool calls)")
        record(self.recorder, "c0", turns=1, summary={"replies": 0, "tool_calls": 0})
        self.assertEqual(self.turns_line(self.page("c0")), "1 (1 spoken, 0 replies, 0 tool calls)")

    def test_plain_words_only(self):
        """No "Gateway session", no glyph the wall's font lacks, no raw call."""
        self.recorder.started("c3", {"screen": "lobby", "ip": "192.168.10.50", "sid": "s-c3", "mode": "guest",
                                     "model": "m", "stay": "none", "stay_key": "k", "stay_checkout": "",
                                     "started_at": T0.isoformat()})
        self.recorder.turn("c3", {"seq": 1, "at": T0.isoformat(), "user": "fire on", "assistant": "Done.",
                                  "tools": [{"name": "fireplace_on", "args": {"level": 3}, "ok": True,
                                             "result": '{"ok": true}'},
                                            {"name": "lights_off", "args": {}, "ok": False,
                                             "error": "the hub refused the request"},
                                            {"name": "end_conversation", "args": {}, "ok": True}],
                                  "issues": [{"kind": "realtime", "reason": "rate_limited"}]},
                           {"screen": "lobby", "ip": "192.168.10.50", "sid": "s-c3", "mode": "guest", "model": "m"})
        self.assertTrue(self.recorder.flush())
        body = self.page("c3")
        shown = text(body)
        self.assertNotIn("Gateway session", shown)
        self.assertNotIn("s-c3", shown)
        for glyph in GLYPHS:
            self.assertNotIn(glyph, body)
        self.assertNotIn("end_conversation", shown)
        self.assertNotIn("{}", shown)
        self.assertIn("Tool Used fireplace on (level 3)", shown)
        self.assertIn("Tool Couldn't use lights off: the hub refused the request", shown)
        self.assertIn("Tool Ended the conversation", shown)
        self.assertIn("Problem realtime: rate_limited", shown)
