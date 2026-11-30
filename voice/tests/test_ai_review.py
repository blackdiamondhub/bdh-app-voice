import asyncio
import json
import sqlite3
from unittest.mock import patch

import numpy as np
from django.contrib.auth.models import User
from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from voice import ai_review, clips, config, dataset
from voice.tests.test_voice import _DataDir, add_row

CLIP = "20261128T154407-9fa5e636"
SURE_WAKE = {"wake": True, "confidence": 0.97, "heard": "Hey Juniper, what's the weather?",
             "intelligible": True}


def answer(verdict, prefix=""):
    """Realtime events for an answer streamed as text deltas."""
    text = prefix + json.dumps(verdict)
    return [{"type": "session.updated"}, {"type": "response.created"},
            {"type": "response.output_text.delta", "delta": text[:10]},
            {"type": "response.output_text.delta", "delta": text[10:]},
            {"type": "response.done", "response": {"status": "completed"}}]


class FakeSocket:
    def __init__(self, events):
        self.events = list(events)
        self.sent = []

    async def send(self, message):
        self.sent.append(json.loads(message))

    async def recv(self):
        if not self.events:
            await asyncio.sleep(3600)
        return json.dumps(self.events.pop(0))

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class FakeConnect:
    """Stands in for ``websockets.connect``: one answer (events or an exception) per call."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []
        self.sockets = []

    def __call__(self, url, **kwargs):
        self.calls.append((url, kwargs))
        ans = self.answers.pop(0)
        if isinstance(ans, Exception):
            raise ans
        ws = FakeSocket(ans)
        self.sockets.append(ws)
        return ws


class ParseTests(SimpleTestCase):
    def test_stray_prefix_and_suffix(self):
        v = ai_review.parse('`{"wake": true, "confidence": 0.93, "heard": "Hey Juniper", '
                            '"intelligible": true} done')
        self.assertEqual(v, {"wake": True, "confidence": 0.93, "heard": "Hey Juniper",
                             "intelligible": True})

    def test_skips_braces_that_are_not_the_verdict(self):
        v = ai_review.parse('{oops} {"note": 1} {"wake": "false", "confidence": "0.4", "heard": "music"}')
        self.assertFalse(v["wake"])
        self.assertEqual(v["confidence"], 0.4)
        self.assertFalse(v["intelligible"])  # not said: not trusted

    def test_missing_opening_brace(self):
        v = ai_review.parse('"wake": false, "confidence": 0.99, "heard": "we can see", "intelligible": true}')
        self.assertEqual((v["wake"], v["confidence"], v["heard"]), (False, 0.99, "we can see"))

    def test_confidence_is_clamped(self):
        self.assertEqual(ai_review.parse('{"wake": false, "confidence": 7, "heard": ""}')["confidence"], 1.0)

    def test_unreadable_answers(self):
        for text in ("", "I heard Hey Juniper", '{"wake": maybe}', '{"wake": "yes", "confidence": 1}',
                     '{"wake": true, "confidence": "high"}'):
            with self.assertRaises(ai_review.ReviewError, msg=text):
                ai_review.parse(text)


class DecideTests(SimpleTestCase):
    def decide(self, **kw):
        return ai_review.decide(dict(SURE_WAKE, **kw))

    def test_confident_verdicts_are_applied(self):
        self.assertEqual(self.decide(), ("true", dataset.AI_APPLIED))
        self.assertEqual(self.decide(wake=False, confidence=0.9, heard="Can you pass the salt?"),
                         ("false", dataset.AI_APPLIED))

    def test_everything_else_needs_review(self):
        for kw in (
            {"confidence": 0.89},  # not sure enough
            {"intelligible": False},
            {"wake": False, "heard": "no audio"},
            {"wake": False, "heard": "Silence, maybe a fan"},
            {"wake": False, "heard": "very quiet murmur"},
            {"wake": False, "heard": "You are Juniper, get up now."},  # the movie-clip lesson
            {"wake": False, "heard": "TV dialogue, unintelligible", "intelligible": False},
            {"wake": True, "heard": "Hey Jupiter"},  # a wake that it didn't hear
            {"wake": False, "heard": ""},
        ):
            self.assertEqual(self.decide(**kw), (None, dataset.AI_NEEDS_REVIEW), kw)


class ReviewTests(_DataDir, SimpleTestCase):
    def setUp(self):
        super().setUp()
        self.cfg = config.Config(endpoint="https://lodge.openai.azure.com")
        add_row(CLIP, "2026-11-28T15:44:07+00:00", fired=1)
        # A quiet clip: peak 1000 of 32767.
        tone = (1000 * np.sin(np.arange(16000) / 5)).astype(np.int16)
        dataset.wav_path(CLIP).write_bytes(clips.wav_bytes(tone))

    def test_audio_is_24k_and_quiet_clips_are_boosted(self):
        pcm = np.frombuffer(ai_review.pcm24k(dataset.wav_path(CLIP)), dtype="<i2")
        self.assertAlmostEqual(len(pcm), 24000, delta=2)
        self.assertGreater(np.abs(pcm).max(), 19000)  # gain 20, not 30x
        self.assertLessEqual(np.abs(pcm).max(), 20000)
        dataset.wav_path(CLIP).write_bytes(clips.wav_bytes(np.full(1600, 31000, dtype=np.int16)))
        self.assertEqual(np.abs(np.frombuffer(ai_review.pcm24k(dataset.wav_path(CLIP)),
                                              dtype="<i2")).max(), 31000)  # loud: never turned down

    def test_a_confident_wake_labels_the_clip(self):
        connect = FakeConnect(answer(SURE_WAKE, prefix="."))
        self.assertEqual(ai_review.review_clip(CLIP, self.cfg, "k3y", connect), dataset.AI_APPLIED)
        url, kwargs = connect.calls[0]
        self.assertEqual(url, "wss://lodge.openai.azure.com/openai/v1/realtime?model=gpt-realtime-2.1")
        self.assertEqual(kwargs["additional_headers"], {"api-key": "k3y"})
        session, item, create = connect.sockets[0].sent
        self.assertEqual(session["type"], "session.update")
        self.assertEqual(session["session"]["output_modalities"], ["text"])
        self.assertEqual(session["session"]["audio"]["input"],
                         {"format": {"type": "audio/pcm", "rate": 24000}, "turn_detection": None})
        self.assertIn("clearly and intelligibly", session["session"]["instructions"])
        self.assertEqual(item["item"]["content"][0]["type"], "input_audio")
        self.assertEqual(create, {"type": "response.create"})
        row = dataset.get(CLIP)
        self.assertEqual((row["label"], row["label_source"], row["ai_decision"]), ("true", "ai", "applied"))
        self.assertEqual((row["ai_wake"], row["ai_confidence"], row["ai_model"]), (1, 0.97, "gpt-realtime-2.1"))
        self.assertEqual(row["ai_heard"], SURE_WAKE["heard"])
        self.assertNotIn(CLIP, dataset.to_review())

    def test_answer_only_in_response_done(self):
        done = {"type": "response.done", "response": {"status": "completed", "output": [
            {"content": [{"type": "output_text", "text": json.dumps(
                {"wake": False, "confidence": 0.3, "heard": "TV, unintelligible", "intelligible": False})}]}]}}
        connect = FakeConnect([done])
        self.assertEqual(ai_review.review_clip(CLIP, self.cfg, "k", connect), dataset.AI_NEEDS_REVIEW)
        row = dataset.get(CLIP)
        self.assertIsNone(row["label"])
        self.assertEqual((row["ai_decision"], row["ai_wake"]), ("needs_review", 0))
        self.assertEqual(dataset.count(dataset.AI_NEEDS_REVIEW), 1)
        self.assertNotIn(CLIP, dataset.to_review())  # waits for a human, not another review

    def test_garbled_answer_is_asked_again(self):
        connect = FakeConnect(answer({"nothing": "useful"}),
                              answer({"wake": False, "confidence": 0.97, "heard": "you got this",
                                      "intelligible": True}))
        self.assertEqual(ai_review.review_clip(CLIP, self.cfg, "k", connect), dataset.AI_APPLIED)
        self.assertEqual(len(connect.calls), 2)
        self.assertEqual(dataset.get(CLIP)["label"], "false")

    def test_errors_leave_the_clip_unlabelled_for_a_retry(self):
        for answers in ([[{"type": "error", "error": {"code": "deployment_not_found", "message": "nope"}}]],
                        [answer({"nothing": "useful"})] * 2,
                        [OSError("network is unreachable")]):
            self.assertEqual(ai_review.review_clip(CLIP, self.cfg, "k", FakeConnect(*answers)),
                             dataset.AI_ERROR)
            row = dataset.get(CLIP)
            self.assertIsNone(row["label"])
            self.assertEqual(row["ai_decision"], "error")
            self.assertTrue(row["ai_error"])
            self.assertIn(CLIP, dataset.to_review())
        self.assertIn("network is unreachable", dataset.get(CLIP)["ai_error"])
        # The retry succeeds and clears the error.
        ai_review.review_clip(CLIP, self.cfg, "k", FakeConnect(answer(SURE_WAKE)))
        self.assertEqual((dataset.get(CLIP)["label"], dataset.get(CLIP)["ai_error"]), ("true", None))

    def test_human_labels_win(self):
        dataset.set_label(CLIP, "false")
        self.assertEqual(dataset.get(CLIP)["label_source"], "human")
        label, decision = ai_review.decide(SURE_WAKE)
        dataset.set_ai_verdict(CLIP, SURE_WAKE, "gpt-realtime-2.1", label, decision)
        row = dataset.get(CLIP)
        self.assertEqual((row["label"], row["label_source"], row["ai_decision"]), ("false", "human", "skipped"))
        self.assertEqual(row["ai_wake"], 1)  # the verdict is still kept
        dataset.set_ai_error(CLIP, "boom", "gpt-realtime-2.1")
        self.assertEqual(dataset.get(CLIP)["ai_decision"], "skipped")

    def test_relabelling_an_ai_label(self):
        ai_review.review_clip(CLIP, self.cfg, "k", FakeConnect(answer(SURE_WAKE)))
        dataset.set_label(CLIP, "false")
        self.assertEqual((dataset.get(CLIP)["label"], dataset.get(CLIP)["label_source"]), ("false", "human"))
        dataset.set_label(CLIP, None)
        row = dataset.get(CLIP)
        self.assertEqual((row["label"], row["label_source"], row["ai_decision"]), (None, None, "needs_review"))

    def test_run_reviews_unlabelled_clips_only(self):
        add_row("20261129T052603-4de12bee", "2026-11-29T05:26:03+00:00")
        add_row("20261129T072241-e0249937", "2026-11-29T07:22:41+00:00", label="false")
        ids = dataset.to_review()
        self.assertEqual(ids, [CLIP, "20261129T052603-4de12bee"])
        self.assertTrue(ai_review._claim(len(ids)))
        self.assertFalse(ai_review._claim(1))  # one run at a time
        connect = FakeConnect(answer(SURE_WAKE), answer(
            {"wake": False, "confidence": 0.6, "heard": "You are Juniper, get up now.", "intelligible": False}))
        tally = ai_review.run(ids, self.cfg, "k", connect, pause=0)
        self.assertEqual(tally, {"done": 2, "applied": 1, "needs_review": 1, "errors": 0})
        self.assertEqual(len(connect.calls), 2)
        self.assertIsNone(dataset.get("20261129T052603-4de12bee")["label"])
        st = ai_review.status()
        self.assertFalse(st["running"])
        self.assertEqual((st["done"], st["total"], st["applied"], st["needs_review"], st["pending"]), (2, 2, 1, 1, 0))
        self.assertEqual(ai_review.start(self.cfg, "k"), "nothing")
        self.assertEqual(ai_review.start(self.cfg, ""), "no_key")

    def test_run_stops_after_repeated_errors(self):
        for i in range(4):
            add_row(f"2026113{i}T000000-0000000{i}", f"2026-11-3{i}T00:00:00+00:00")
        ids = dataset.to_review()
        connect = FakeConnect(*[OSError("down")] * 5)
        tally = ai_review.run(ids, self.cfg, "k", connect, pause=0)
        self.assertEqual((tally["errors"], tally["done"]), (3, 3))
        self.assertIn("down", ai_review.status()["last_error"])
        self.assertEqual(len(dataset.to_review()), 5)  # all still waiting


class MigrationTests(_DataDir, SimpleTestCase):
    def test_old_index_gets_the_new_columns(self):
        path = dataset.root() / "index.sqlite3"
        path.parent.mkdir(parents=True)
        db = sqlite3.connect(str(path))
        db.execute("CREATE TABLE clips (id TEXT PRIMARY KEY, at TEXT, auto_label TEXT, label TEXT, "
                   "labelled_at TEXT)")
        db.executemany("INSERT INTO clips (id, at, label) VALUES (?, ?, ?)",
                       [("20261101T000000-00000001", "2026-11-01", "true"),
                        ("20261101T000000-00000002", "2026-11-02", None)])
        db.commit()
        db.close()
        dataset._migrated.discard(str(path))
        rows = {r["id"][-1]: r for r in dataset.rows()}
        self.assertEqual(rows["1"]["label_source"], "human")
        self.assertIsNone(rows["2"]["label_source"])
        self.assertIn("ai_decision", rows["2"])
        self.assertEqual(dataset.to_review(), ["20261101T000000-00000002"])


class AiReviewPageTests(_DataDir, TestCase):
    def setUp(self):
        super().setUp()
        self.admin = User.objects.create_user("owner", password="pw", is_staff=True)
        add_row("20261127T224449-67a682f5", "2026-11-27T22:44:49+00:00", fired=1)
        add_row("20261129T052603-4de12bee", "2026-11-29T05:26:03+00:00", fired=1)
        add_row("20261129T072241-e0249937", "2026-11-29T07:22:41+00:00")
        dataset.set_ai_verdict("20261127T224449-67a682f5", SURE_WAKE, "gpt-realtime-2.1", "true", "applied")
        dataset.set_ai_verdict("20261129T052603-4de12bee",
                               {"wake": False, "confidence": 0.4, "heard": "garbled movie audio",
                                "intelligible": False}, "gpt-realtime-2.1", None, "needs_review")

    def test_owner_only(self):
        self.client.force_login(User.objects.create_user("dash", password="pw"))
        with patch.object(ai_review, "start") as start:
            self.assertEqual(self.client.post(reverse("voice_dataset_ai_review")).status_code, 404)
            self.assertEqual(self.client.get(reverse("voice_dataset_ai_review_json")).status_code, 404)
            self.client.logout()
            self.assertIn(self.client.post(reverse("voice_dataset_ai_review")).status_code, (403, 404))
        start.assert_not_called()

    def test_owner_starts_a_review(self):
        self.client.force_login(self.admin)
        self.assertEqual(self.client.get(reverse("voice_dataset_ai_review")).status_code, 405)
        with patch.object(ai_review, "start", return_value="started") as start:
            resp = self.client.post(reverse("voice_dataset_ai_review"), {"filter": "needs_review"})
        start.assert_called_once()
        self.assertEqual(resp.status_code, 302)
        self.assertTrue(resp["Location"].endswith("?label=needs_review"))
        with patch.object(ai_review, "start", return_value="no_key"):
            resp = self.client.post(reverse("voice_dataset_ai_review"))
        self.assertContains(self.client.get(resp["Location"]), "Set the Azure OpenAI API key")
        data = self.client.get(reverse("voice_dataset_ai_review_json")).json()
        self.assertEqual((data["running"], data["pending"]), (False, 1))

    def test_badges_and_filters(self):
        self.client.force_login(self.admin)
        page = self.client.get(reverse("voice_dataset"))
        self.assertContains(page, "Review with AI")
        self.assertContains(page, "1 unlabelled clip not reviewed yet")
        self.assertContains(page, 'class="vd-badge ai"', count=1)
        self.assertContains(page, 'class="vd-badge you"', count=1)
        self.assertContains(page, "97%: “Hey Juniper, what&#x27;s the weather?”")
        self.assertContains(page, "no wake), 40%: “garbled movie audio”")
        page = self.client.get(reverse("voice_dataset") + "?label=needs_review")
        self.assertContains(page, "4de12bee")
        self.assertNotContains(page, "67a682f5")
        page = self.client.get(reverse("voice_dataset") + "?label=ai")
        self.assertContains(page, "67a682f5")
        self.assertNotContains(page, "4de12bee")

    def test_export_has_label_source(self):
        import io
        import zipfile

        dataset.set_label("20261129T072241-e0249937", "false")
        self.client.force_login(self.admin)
        resp = self.client.get(reverse("voice_dataset_zip"))
        zf = zipfile.ZipFile(io.BytesIO(b"".join(resp.streaming_content)))
        meta = {m["id"]: m for m in map(json.loads, zf.read("metadata.jsonl").decode().splitlines())}
        self.assertEqual(meta["20261127T224449-67a682f5"]["label_source"], "ai")
        self.assertEqual(meta["20261127T224449-67a682f5"]["file"], "positive/20261127T224449-67a682f5.wav")
        self.assertEqual(meta["20261129T072241-e0249937"]["label_source"], "human")
        self.assertIsNone(meta["20261129T052603-4de12bee"]["label_source"])
        self.assertEqual(meta["20261129T052603-4de12bee"]["ai_decision"], "needs_review")
