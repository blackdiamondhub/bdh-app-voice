"""Labelling from the review page without a reload: the JSON label and Undo requests (#26)."""
import re
import time
from unittest.mock import patch

from django.contrib.auth.models import User
from django.test import Client, SimpleTestCase, TestCase
from django.urls import reverse

from voice import ai_review, dataset, views
from voice.tests.test_ai_review import SURE_WAKE, raw, reopen, v1_verdict
from voice.tests.test_voice import _DataDir, add_row, hub_zone

NEEDS = "20261201T032028-aac0ae3d"  # Needs you (7:20 PM Pacific)
AI_TRUE = "20261201T040000-bbbbbbbb"  # labelled True wake by the AI
PLAIN = "20261201T050000-cccccccc"  # unlabelled, not reviewed
NO_WORDS = {"wake": False, "confidence": None, "heard": "", "intelligible": False}


def state(clip_id):
    row = dataset.get(clip_id)
    return None if row is None else {k: row[k] for k in dataset.LABEL_FIELDS}


def fixtures():
    add_row(NEEDS, "2026-12-01T03:20:28+00:00", fired=1)
    add_row(AI_TRUE, "2026-12-01T04:00:00+00:00", fired=1)
    add_row(PLAIN, "2026-12-01T05:00:00+00:00")
    dataset.set_ai_verdict(NEEDS, NO_WORDS, ai_review.MODEL, None, dataset.AI_NEEDS_REVIEW, "no_words")
    dataset.set_ai_verdict(AI_TRUE, SURE_WAKE, ai_review.MODEL, "true", dataset.AI_APPLIED)


class UndoStoreTests(_DataDir, SimpleTestCase):
    """voice.dataset's undoable label and compare-and-set restore."""

    def setUp(self):
        super().setUp()
        fixtures()

    def roundtrip(self, clip_id, label):
        before = state(clip_id)
        token = dataset.set_label_undoable(clip_id, label)
        self.assertIsNotNone(token)
        self.assertNotEqual(state(clip_id), before)
        self.assertEqual(dataset.restore(token), (dataset.RESTORED, clip_id))
        self.assertEqual(state(clip_id), before)  # every field, not a generic "clear"

    def test_undo_restores_exactly(self):
        self.roundtrip(NEEDS, "true")  # back to Needs you, verdict and all
        self.roundtrip(NEEDS, "false")
        self.roundtrip(PLAIN, "true")
        self.roundtrip(AI_TRUE, "false")  # back to the AI's label: label_source "ai", its labelled_at
        self.roundtrip(AI_TRUE, None)  # Clear sent it to Needs you; Undo gives the AI label back
        self.assertEqual(state(AI_TRUE)["label_source"], "ai")
        self.assertEqual(dataset.get(AI_TRUE)["ai_decision"], dataset.AI_APPLIED)

    def test_undo_restores_a_verdict_that_clear_dropped(self):
        # An admin's label, then the AI's verdict arrived (skipped); Clear drops that verdict.
        dataset.set_label(PLAIN, "true")
        dataset.set_ai_verdict(PLAIN, SURE_WAKE, ai_review.MODEL, "true", dataset.AI_APPLIED)
        self.assertEqual(dataset.get(PLAIN)["ai_decision"], dataset.AI_SKIPPED)
        before = state(PLAIN)
        token = dataset.set_label_undoable(PLAIN, None)
        self.assertIsNone(dataset.get(PLAIN)["ai_heard"])
        self.assertEqual(dataset.restore(token)[0], dataset.RESTORED)
        self.assertEqual(state(PLAIN), before)

    def test_undo_restores_an_old_release_verdict(self):
        v1_verdict(PLAIN, "false", source="human")
        reopen()  # a human label over a v1 verdict survives the migration
        before = state(PLAIN)
        token = dataset.set_label_undoable(PLAIN, None)  # Clear drops the stale verdict
        self.assertEqual(dataset.get(PLAIN)["ai_reset"], 1)
        self.assertEqual(dataset.restore(token)[0], dataset.RESTORED)
        self.assertEqual(state(PLAIN), before)

    def test_a_stale_restore_is_rejected(self):
        """Compare-and-set: Undo writes nothing once the clip changed after the label."""
        cases = {
            "another label": lambda: dataset.set_label(NEEDS, "false"),
            "a clear": lambda: dataset.set_label(NEEDS, None),
            "an AI verdict": lambda: dataset.set_ai_verdict(NEEDS, SURE_WAKE, ai_review.MODEL, "true",
                                                            dataset.AI_APPLIED),
            "an AI error": lambda: raw("UPDATE clips SET ai_error = 'x' WHERE id = ?", (NEEDS,)),
        }
        for name, change in cases.items():
            with self.subTest(name):
                token = dataset.set_label_undoable(NEEDS, "true")
                change()
                after = state(NEEDS)
                self.assertEqual(dataset.restore(token), (dataset.CHANGED, NEEDS))
                self.assertEqual(state(NEEDS), after)
                raw("UPDATE clips SET label = NULL, labelled_at = NULL, label_source = NULL, ai_error = NULL, "
                    "ai_decision = ? WHERE id = ?", (dataset.AI_NEEDS_REVIEW, NEEDS))

    def test_a_token_works_once(self):
        token = dataset.set_label_undoable(NEEDS, "true")
        self.assertEqual(dataset.restore(token)[0], dataset.RESTORED)
        self.assertEqual(dataset.restore(token), (dataset.EXPIRED, None))
        self.assertEqual(dataset.get(NEEDS)["label"], None)

    def test_tokens_expire(self):
        token = dataset.set_label_undoable(NEEDS, "true")
        self.assertEqual(dataset.restore(token, now=time.time() + dataset.UNDO_SECONDS + 1)[0], dataset.EXPIRED)
        self.assertEqual(dataset.get(NEEDS)["label"], "true")
        # Old tokens are pruned on the next label.
        old = dataset.set_label_undoable(PLAIN, "true", now=time.time() - dataset.UNDO_SECONDS - 1)
        dataset.set_label_undoable(AI_TRUE, "false")
        self.assertEqual(dataset.restore(old), (dataset.EXPIRED, None))
        for bad in ("", "nope", None, 5, "../" * 11):
            self.assertEqual(dataset.restore(bad), (dataset.EXPIRED, None))

    def test_deleted(self):
        self.assertIsNone(dataset.set_label_undoable("20261201T000000-00000000", "true"))
        token = dataset.set_label_undoable(NEEDS, "true")
        raw("DELETE FROM clips WHERE id = ?", (NEEDS,))  # pruned to make room
        self.assertEqual(dataset.restore(token), (dataset.DELETED, NEEDS))

    def test_matches(self):
        self.assertTrue(dataset.matches(NEEDS, dataset.AI_NEEDS_REVIEW))
        self.assertFalse(dataset.matches(AI_TRUE, dataset.AI_NEEDS_REVIEW))
        self.assertTrue(dataset.matches(AI_TRUE, "ai"))
        self.assertTrue(dataset.matches(PLAIN, ""))
        self.assertFalse(dataset.matches("20261201T000000-00000000", ""))


class LabelJsonTests(_DataDir, TestCase):
    def setUp(self):
        super().setUp()
        hub_zone(self, "America/Los_Angeles")
        fixtures()
        self.admin = User.objects.create_user("admin", password="pw", is_staff=True)
        self.client.force_login(self.admin)

    def label(self, clip_id, value, flt=dataset.AI_NEEDS_REVIEW, client=None):
        return (client or self.client).post(reverse("voice_dataset_label_json", args=(clip_id,)),
                                            {"label": value, "filter": flt})

    def restore(self, token, flt=dataset.AI_NEEDS_REVIEW, client=None):
        return (client or self.client).post(reverse("voice_dataset_restore_json"), {"token": token, "filter": flt})

    def test_label_a_needs_you_clip(self):
        before = dataset.counts()
        resp = self.label(NEEDS, "true")
        self.assertEqual(resp.status_code, 200)
        d = resp.json()
        self.assertEqual((d["label"], d["label_name"], d["name"]), ("true", "True wake", "7:20 PM clip"))
        self.assertFalse(d["stays"])  # it leaves "Needs you"...
        self.assertEqual(d["dest"], "true")  # ...for "True wake"
        self.assertEqual(d["counts"][dataset.AI_NEEDS_REVIEW], before[dataset.AI_NEEDS_REVIEW] - 1)
        self.assertEqual(d["counts"]["true"], before["true"] + 1)
        self.assertIn(f'id="c-{NEEDS}"', d["row_html"])
        row = dataset.get(NEEDS)
        self.assertEqual((row["label"], row["label_source"]), ("true", "human"))  # a human label
        self.assertEqual(row["ai_decision"], dataset.AI_NEEDS_REVIEW)  # the verdict is kept apart

    def test_human_label_semantics(self):
        d = self.label(AI_TRUE, "false", flt="").json()
        self.assertTrue(d["stays"])  # "All" keeps it
        self.assertEqual(dataset.get(AI_TRUE)["label_source"], "human")  # "Your labels always win"
        self.assertNotIn('class="vd-badge ai"', d["row_html"])
        # Clearing a label sends an AI-reviewed clip to "Needs you", not back to the AI.
        d = self.label(AI_TRUE, "unset", flt="").json()
        self.assertEqual((d["label"], d["label_name"], d["dest"]), (None, "Cleared", dataset.AI_NEEDS_REVIEW))
        self.assertIsNone(dataset.get(AI_TRUE)["label"])
        self.assertEqual(self.label(PLAIN, "unset", flt="").json()["dest"], "unlabelled")
        self.assertEqual(self.label(NEEDS, "maybe").status_code, 400)
        self.assertEqual(self.label(NEEDS, "").status_code, 400)
        self.assertIsNone(dataset.get(NEEDS)["label"])

    def test_undo(self):
        before = state(NEEDS)
        counts = dataset.counts()
        token = self.label(NEEDS, "false").json()["token"]
        resp = self.restore(token)
        self.assertEqual(resp.status_code, 200)
        d = resp.json()
        self.assertEqual((d["id"], d["dest"], d["stays"]), (NEEDS, dataset.AI_NEEDS_REVIEW, True))
        self.assertEqual(d["counts"], counts)
        self.assertIn('class="vd-badge you"', d["row_html"])
        self.assertEqual(state(NEEDS), before)
        self.assertEqual(self.restore(token).json(), {"error": "expired"})
        self.assertEqual(self.restore(token).status_code, 410)

    def test_stale_undo_is_rejected(self):
        token = self.label(NEEDS, "true").json()["token"]
        self.label(NEEDS, "false")  # another tab, or a second tap after a reload
        resp = self.restore(token)
        self.assertEqual(resp.status_code, 409)
        self.assertEqual(resp.json()["error"], "changed")
        self.assertEqual(dataset.get(NEEDS)["label"], "false")

    def test_deleted_and_signed_out_are_told_apart(self):
        gone = "20261201T000000-00000000"
        resp = self.label(gone, "true")
        self.assertEqual(resp.status_code, 404)
        self.assertEqual(resp.json()["error"], "deleted")
        self.assertIn("counts", resp.json())
        token = self.label(NEEDS, "true").json()["token"]
        raw("DELETE FROM clips WHERE id = ?", (NEEDS,))
        resp = self.restore(token)
        self.assertEqual((resp.status_code, resp.json()["error"]), (404, "deleted"))

        token = self.label(PLAIN, "true").json()["token"]
        for who in ("signed out", "not an admin"):
            with self.subTest(who):
                client = Client()
                if who == "not an admin":
                    client.force_login(User.objects.create_user("dash", password="pw"))
                for resp in (self.label(PLAIN, "false", client=client), self.restore(token, client=client),
                             self.label(gone, "false", client=client)):  # a missing clip says nothing either
                    self.assertEqual(resp.status_code, 403)
                    self.assertEqual(resp.json(), {"error": "signed_out"})
        self.assertEqual(dataset.get(PLAIN)["label"], "true")  # nothing written
        self.assertEqual(self.restore(token).status_code, 200)  # the token still works for the admin

    def test_post_only_and_csrf(self):
        self.assertEqual(self.client.get(reverse("voice_dataset_label_json", args=(NEEDS,))).status_code, 405)
        self.assertEqual(self.client.get(reverse("voice_dataset_restore_json")).status_code, 405)
        client = Client(enforce_csrf_checks=True)
        client.force_login(self.admin)
        self.assertEqual(self.label(NEEDS, "true", client=client).status_code, 403)
        self.assertIsNone(dataset.get(NEEDS)["label"])
        page = client.get(reverse("voice_dataset") + "?label=needs_review").content.decode()
        token = re.search(r'name="csrfmiddlewaretoken" value="([^"]+)"', page).group(1)
        resp = client.post(reverse("voice_dataset_label_json", args=(NEEDS,)),
                           {"label": "true", "filter": dataset.AI_NEEDS_REVIEW}, HTTP_X_CSRFTOKEN=token)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(client.post(reverse("voice_dataset_restore_json"), {"token": resp.json()["token"]}).status_code, 403)
        self.assertEqual(dataset.get(NEEDS)["label"], "true")

    def test_without_js_the_form_returns_to_the_next_row(self):
        url = reverse("voice_dataset_label", args=(NEEDS,))
        resp = self.client.post(url, {"label": "true", "filter": dataset.AI_NEEDS_REVIEW, "next": PLAIN})
        self.assertTrue(resp["Location"].endswith(f"?label=needs_review#c-{PLAIN}"), resp["Location"])
        resp = self.client.post(url, {"label": "false", "filter": "", "next": PLAIN})  # still listed
        self.assertTrue(resp["Location"].endswith(f"#c-{NEEDS}"), resp["Location"])
        resp = self.client.post(url, {"label": "unset", "filter": "true", "next": "../x"})
        self.assertTrue(resp["Location"].endswith(f"#c-{NEEDS}"), resp["Location"])

    def test_page_markup(self):
        body = self.client.get(reverse("voice_dataset") + "?label=needs_review").content.decode()
        self.assertIn('aria-label="Mark the 7:20 PM clip as true wake"', body)
        self.assertIn('aria-label="Mark the 7:20 PM clip as false wake"', body)
        self.assertIn(f'data-json="{reverse("voice_dataset_label_json", args=(NEEDS,))}"', body)
        self.assertIn('name="next" value=""', body)  # the only row
        self.assertIn('data-key="needs_review" class="on" aria-current="page">Needs you <small>1</small>', body)
        self.assertIn("window.voiceDatasetBusy", body)
        self.assertRegex(body, r'id="vd-empty" tabindex="-1" hidden')
        # The words after the wake are the conversation, not the clip (Stefan, #26).
        self.assertIn("<th>Then you said</th>", body)
        self.assertNotIn("What was said", body)
        self.assertIn("<b>Then you said</b> is what was asked after the wake, not part of the clip.", body)

    def test_empty_text_per_filter(self):
        dataset.set_label(NEEDS, "true")
        texts = set()
        for key, _ in views.FILTERS:
            with self.subTest(key):
                body = self.client.get(reverse("voice_dataset") + (f"?label={key}" if key else "")).content.decode()
                heading, line = views.EMPTY_TEXT[key]
                texts.add(heading)
                if dataset.count(key):
                    self.assertRegex(body, r'id="vd-empty" tabindex="-1" hidden><b>')
                else:
                    self.assertIn(f'id="vd-empty" tabindex="-1"><b>', body)
                self.assertIn(heading, body)
        self.assertEqual(len(texts), len(views.FILTERS))  # each filter says its own thing
        body = self.client.get(reverse("voice_dataset") + "?label=needs_review").content.decode()
        self.assertIn("<b>Nothing needs you.</b> Every clip is labelled, or the AI was sure of it.", body)

    def test_older_page_after_in_place_removals(self):
        with patch.object(views, "PAGE_SIZE", 2):
            body = self.client.get(reverse("voice_dataset")).content.decode()
            self.assertIn('data-shift="0" href="?page=2"', body)
            self.assertNotIn(f"c-{NEEDS}", body)  # the oldest, on page 2
            body = self.client.get(reverse("voice_dataset") + "?page=2").content.decode()
            self.assertIn(f"c-{NEEDS}", body)
            # Page 1 removed one row in place: page 2 starts one earlier, so nothing is skipped.
            body = self.client.get(reverse("voice_dataset") + "?page=2&shift=1").content.decode()
            self.assertIn(f"c-{AI_TRUE}", body)
            self.assertIn(f"c-{NEEDS}", body)
            body = self.client.get(reverse("voice_dataset") + "?page=2&shift=-5").content.decode()
            self.assertNotIn(f"c-{AI_TRUE}", body)
