"""Labelling from the review page without a reload: the JSON label, check and Undo requests (#26)."""
import re
import time
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

from django.contrib.auth.models import User
from django.test import Client, SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from voice import ai_review, dataset, views
from voice.tests.test_ai_review import SURE_WAKE, raw, reopen, v1_verdict
from voice.tests.test_voice import _DataDir, add_row, hub_zone

# The pages a failed CSRF check can get: Django's own (the app runtime), and the hub's when the
# app runs inside the hub (hub.csrf answers a fetch with JSON). The page must read both alike.
CSRF_FAILURE_VIEWS = ["django.views.csrf.csrf_failure"]
try:
    from hub import csrf as _hub_csrf  # noqa: F401  (only importable inside the hub)
except ImportError:
    pass
else:
    CSRF_FAILURE_VIEWS.append("hub.csrf.csrf_failure")

NEEDS = "20261201T032028-aac0ae3d"  # Needs you (Nov 30, 7:20 PM Pacific)
AI_TRUE = "20261201T040000-bbbbbbbb"  # labelled True wake by the AI
PLAIN = "20261201T050000-cccccccc"  # unlabelled, not reviewed
GONE = "20261201T000000-00000000"
NO_WORDS = {"wake": False, "confidence": None, "heard": "", "intelligible": False}
NOW = "2026-12-01T05:30:00+00:00"  # Nov 30, 9:30 PM Pacific: the fixtures are from "Today"
REQ = "0123456789abcdef0123456789abcdef"
REQ2 = "fedcba9876543210fedcba9876543210"


def state(clip_id):
    row = dataset.get(clip_id)
    return None if row is None else {k: row[k] for k in dataset.LABEL_FIELDS}


def rev_of(clip_id):
    """The clip's revision as a freshly drawn row carries it (``data-rev``, the form's ``rev``)."""
    row = dataset.get(clip_id)
    return (row and row["label_rev"]) or 0


def fixtures():
    add_row(NEEDS, "2026-12-01T03:20:28+00:00", fired=1)
    add_row(AI_TRUE, "2026-12-01T04:00:00+00:00", fired=1)
    add_row(PLAIN, "2026-12-01T05:00:00+00:00")
    dataset.set_ai_verdict(NEEDS, NO_WORDS, ai_review.MODEL, None, dataset.AI_NEEDS_REVIEW, "no_words")
    dataset.set_ai_verdict(AI_TRUE, SURE_WAKE, ai_review.MODEL, "true", dataset.AI_APPLIED)


def needs_you(n):
    """``n`` clips under Needs you, newest first: ids ending in a, b, c, ..."""
    ids = []
    for i in range(n):
        clip_id = f"2026120{5 - i // 10}T0{9 - i % 10}0000-{chr(97 + i) * 8}"
        add_row(clip_id, f"2026-12-0{5 - i // 10}T0{9 - i % 10}:00:00+00:00", fired=1)
        dataset.set_ai_verdict(clip_id, NO_WORDS, ai_review.MODEL, None, dataset.AI_NEEDS_REVIEW, "no_words")
        ids.append(clip_id)
    return ids


class UndoStoreTests(_DataDir, SimpleTestCase):
    """voice.dataset's undoable label and compare-and-set restore."""

    def setUp(self):
        super().setUp()
        fixtures()

    def undoable(self, clip_id, label, **kw):
        done = dataset.label_undoable(clip_id, label, **kw)
        return done and done["token"]

    def restore(self, token, **kw):
        done = dataset.restore(token, **kw)
        return done["result"], done["clip_id"]

    def roundtrip(self, clip_id, label):
        before = state(clip_id)
        token = self.undoable(clip_id, label)
        self.assertIsNotNone(token)
        self.assertNotEqual(state(clip_id), before)
        self.assertEqual(self.restore(token), (dataset.RESTORED, clip_id))
        self.assertEqual(state(clip_id), before)  # every field, not a generic "clear"

    def test_undo_restores_exactly(self):
        self.roundtrip(NEEDS, "true")  # back to Needs you, verdict and all
        self.roundtrip(NEEDS, "false")
        self.roundtrip(PLAIN, "true")
        self.roundtrip(AI_TRUE, "false")  # back to the AI's label: label_source "ai", its labelled_at
        self.roundtrip(AI_TRUE, None)  # Clear sent it to Needs you; Undo gives the AI label back
        row = dataset.get(AI_TRUE)
        self.assertEqual((row["label_source"], row["ai_decision"]), ("ai", dataset.AI_APPLIED))
        self.assertEqual(row["ai_confidence"], SURE_WAKE["confidence"])  # kept and put back

    def test_undo_restores_a_verdict_that_clear_dropped(self):
        # An admin's label, then the AI's verdict arrived (skipped); Clear drops that verdict.
        dataset.set_label(PLAIN, "true")
        dataset.set_ai_verdict(PLAIN, SURE_WAKE, ai_review.MODEL, "true", dataset.AI_APPLIED)
        self.assertEqual(dataset.get(PLAIN)["ai_decision"], dataset.AI_SKIPPED)
        before = state(PLAIN)
        token = self.undoable(PLAIN, None)
        self.assertIsNone(dataset.get(PLAIN)["ai_heard"])
        self.assertIsNone(dataset.get(PLAIN)["ai_confidence"])
        self.assertEqual(self.restore(token)[0], dataset.RESTORED)
        self.assertEqual(state(PLAIN), before)
        self.assertEqual(dataset.get(PLAIN)["ai_confidence"], SURE_WAKE["confidence"])

    def test_undo_restores_an_old_release_verdict(self):
        v1_verdict(PLAIN, "false", source="human")
        reopen()  # a human label over a v1 verdict survives the migration
        before = state(PLAIN)
        token = self.undoable(PLAIN, None)  # Clear drops the stale verdict
        self.assertEqual(dataset.get(PLAIN)["ai_reset"], 1)
        self.assertEqual(self.restore(token)[0], dataset.RESTORED)
        self.assertEqual(state(PLAIN), before)

    def test_a_stale_restore_is_rejected(self):
        """Compare-and-set: Undo writes nothing once the clip changed after the label."""
        cases = {
            "another label": lambda: dataset.set_label(NEEDS, "false"),
            "a clear": lambda: dataset.set_label(NEEDS, None),
            "the same label again (the form, no JS)": lambda: dataset.set_label(NEEDS, "true"),
            "an AI verdict": lambda: dataset.set_ai_verdict(NEEDS, SURE_WAKE, ai_review.MODEL, "true",
                                                            dataset.AI_APPLIED),
            "an AI error": lambda: raw("UPDATE clips SET ai_error = 'x' WHERE id = ?", (NEEDS,)),
        }
        for name, change in cases.items():
            with self.subTest(name):
                token = self.undoable(NEEDS, "true")
                change()
                after = state(NEEDS)
                self.assertEqual(self.restore(token), (dataset.CHANGED, NEEDS))
                self.assertEqual(state(NEEDS), after)
                raw("UPDATE clips SET label = NULL, labelled_at = NULL, label_source = NULL, ai_error = NULL, "
                    "ai_decision = ? WHERE id = ?", (dataset.AI_NEEDS_REVIEW, NEEDS))

    def test_an_old_undo_never_overwrites_a_later_change_that_looks_the_same(self):
        """Clear, mark False, Clear again, then the first Clear's Undo.

        After both Clears the clip's fields are identical, so only the
        revision tells them apart. The old Undo must not bring back the AI's
        True wake over the admin's later False wake; the newer Undo restores
        the admin's False wake.
        """
        first = self.undoable(AI_TRUE, None)
        dataset.set_label(AI_TRUE, "false")  # the form path counts too
        false_wake = state(AI_TRUE)
        second = self.undoable(AI_TRUE, None)
        self.assertEqual(json_fields(dataset._query("SELECT after FROM label_undo WHERE token = ?", (first,))),
                         json_fields(dataset._query("SELECT after FROM label_undo WHERE token = ?", (second,))))
        cleared = state(AI_TRUE)
        self.assertEqual(self.restore(first), (dataset.CHANGED, AI_TRUE))
        self.assertEqual(state(AI_TRUE), cleared)  # nothing written
        self.assertEqual(self.restore(second), (dataset.RESTORED, AI_TRUE))
        self.assertEqual(state(AI_TRUE), false_wake)
        self.assertEqual(dataset.get(AI_TRUE)["label_source"], "human")
        self.assertEqual(self.restore(first), (dataset.EXPIRED, AI_TRUE))  # spent

    def test_every_label_clear_and_undo_bumps_the_revision(self):
        def rev():
            return dataset.get(NEEDS)["label_rev"] or 0
        steps = [lambda: dataset.set_label(NEEDS, "true"), lambda: dataset.set_label(NEEDS, None),
                 lambda: self.undoable(NEEDS, "false")]
        for step in steps:
            before = rev()
            step()
            self.assertEqual(rev(), before + 1)
        token = self.undoable(NEEDS, "true")
        before = rev()
        self.assertEqual(self.restore(token)[0], dataset.RESTORED)
        self.assertEqual(rev(), before + 1)

    def test_a_repeated_request_labels_once(self):
        """A retry after a lost reply carries the same request id: answered, not applied again."""
        first = dataset.label_undoable(NEEDS, "true", req=REQ)
        rev = dataset.get(NEEDS)["label_rev"]
        again = dataset.label_undoable(NEEDS, "true", req=REQ)
        self.assertEqual((first["token"], first["replay"]), (REQ, False))
        self.assertEqual((again["token"], again["replay"]), (REQ, True))
        self.assertEqual(dataset.get(NEEDS)["label_rev"], rev)
        self.assertEqual(dataset.undo_records(), 1)
        self.assertEqual(again["row"]["label"], "true")
        with self.assertRaises(ValueError):  # one request id, one clip
            dataset.label_undoable(PLAIN, "true", req=REQ)
        # Not a request id: a fresh token each time.
        a = dataset.label_undoable(PLAIN, "true", req="nope")["token"]
        self.assertNotEqual(a, dataset.label_undoable(PLAIN, "false", req="nope")["token"])

    def test_check_tells_whether_a_request_got_through(self):
        rev = rev_of(NEEDS)
        seen = dataset.check(NEEDS, REQ2)  # without the press's revision: "not yet", nothing written
        self.assertEqual((seen["applied"], seen["final"], rev_of(NEEDS)), (False, False, rev))
        self.assertFalse(dataset.check(NEEDS, "../x")["applied"])
        self.assertIsNone(dataset.check(GONE, REQ))
        dataset.label_undoable(NEEDS, "false", label_filter=dataset.AI_NEEDS_REVIEW, req=REQ)
        seen = dataset.check(NEEDS, REQ, dataset.AI_NEEDS_REVIEW)
        self.assertEqual((seen["applied"], seen["token"], seen["stays"]), (True, REQ, False))
        self.assertEqual(seen["row"]["label"], "false")
        self.assertFalse(dataset.check(PLAIN, REQ)["applied"])  # another clip's request
        self.assertEqual(dataset.label_undoable(NEEDS, "true", req=REQ)["row"]["label"], "false")  # replayed

    def test_a_replay_after_someone_else_labelled_it_is_not_ours(self):
        """The reviewer's repro: a press's reply is lost, another screen labels the clip, then
        the press is replayed and checked. Ownership is the clip's stored request id, never
        its revision: the replay and the check both say "not yours", with no Undo."""
        rev = rev_of(NEEDS)
        mine = dataset.label_undoable(NEEDS, "true", label_filter=dataset.AI_NEEDS_REVIEW, req=REQ, rev=rev)
        self.assertEqual((mine["token"], dataset.get(NEEDS)["label_req"]), (REQ, REQ))
        dataset.set_label(NEEDS, "false")  # another screen, no JS
        self.assertIsNone(dataset.get(NEEDS)["label_req"])
        again = dataset.label_undoable(NEEDS, "true", label_filter=dataset.AI_NEEDS_REVIEW, req=REQ, rev=rev)
        self.assertEqual((again["stale"], again["token"], again["row"]["label"]), (True, None, "false"))
        seen = dataset.check(NEEDS, REQ, dataset.AI_NEEDS_REVIEW, rev=rev)
        self.assertEqual((seen["applied"], seen["final"], seen["token"]), (False, True, None))
        self.assertEqual(seen["row"]["label"], "false")
        self.assertEqual(self.restore(REQ), (dataset.CHANGED, NEEDS))
        self.assertEqual(dataset.get(NEEDS)["label"], "false")
        # The same with a JSON press from another tab (its own request id) in between.
        mine = dataset.label_undoable(PLAIN, "true", req=REQ2, rev=rev_of(PLAIN))
        other = "a" * 32
        dataset.label_undoable(PLAIN, "true", req=other, rev=rev_of(PLAIN))  # same label, not ours
        self.assertFalse(dataset.check(PLAIN, REQ2)["applied"])
        self.assertIsNone(dataset.label_undoable(PLAIN, "true", req=REQ2)["token"])

    def test_ai_writes_move_the_revision_and_the_owner_on(self):
        """Every change to what a label press would see bumps the revision, AI ones too, and
        leaves the clip owned by no request."""
        writes = {
            "an AI verdict": lambda c: dataset.set_ai_verdict(c, SURE_WAKE, ai_review.MODEL, "true",
                                                               dataset.AI_APPLIED),
            "an AI error": lambda c: dataset.set_ai_error(c, "boom", ai_review.MODEL),
            "an AI clear (stale verdict)": lambda c: (raw("UPDATE clips SET ai_version = 0 WHERE id = ?", (c,)),
                                                      reopen()),
        }
        for name, write in writes.items():
            with self.subTest(name):
                raw("UPDATE clips SET label = NULL, labelled_at = NULL, label_source = NULL, ai_error = NULL, "
                    "ai_decision = ?, ai_version = NULL WHERE id = ?", (dataset.AI_NEEDS_REVIEW, PLAIN))
                if name.startswith("an AI clear"):
                    dataset.set_ai_verdict(PLAIN, SURE_WAKE, ai_review.MODEL, "true", dataset.AI_APPLIED)
                rev = rev_of(PLAIN)
                dataset.label_undoable(PLAIN, None, req=REQ, rev=rev)  # owned by this press
                rev += 1
                write(PLAIN)
                self.assertEqual(rev_of(PLAIN), rev + 1)
                self.assertIsNone(dataset.get(PLAIN)["label_req"])
                self.assertFalse(dataset.check(PLAIN, REQ)["applied"])
                late = dataset.label_undoable(PLAIN, "false", req=REQ2, rev=rev)  # drawn before the AI wrote
                self.assertEqual((late["stale"], late["token"]), (True, None))
                raw("DELETE FROM label_undo")

    def _late(self, label, req, rev):
        """A label request on its way: started, and held before its transaction (the caller
        holds the write lock). Returns (thread, result dict)."""
        import threading

        arrived = {}
        late = threading.Thread(target=lambda: arrived.update(done=dataset.label_undoable(
            NEEDS, label, label_filter=dataset.AI_NEEDS_REVIEW, req=req, rev=rev)))
        late.start()
        time.sleep(0.2)
        self.assertTrue(late.is_alive())
        return late, arrived

    def test_a_press_whose_check_never_ran_cant_overwrite_a_newer_label(self):
        """The reviewer's repro: the label and its status check both time out before reaching the
        write transaction (no check ever commits); the admin presses False on the same row (the
        same revision); then the old True gets the lock. Compare-and-set: the newer False stands."""
        rev = dataset.get(NEEDS)["label_rev"] or 0
        dataset._db_lock.acquire()
        try:
            late, arrived = self._late("true", REQ, rev)
            newer = dataset.label_undoable(NEEDS, "false", label_filter=dataset.AI_NEEDS_REVIEW, req=REQ2, rev=rev)
            self.assertEqual((newer["row"]["label"], newer["token"]), ("false", REQ2))
        finally:
            dataset._db_lock.release()
        late.join(5)
        self.assertTrue(arrived["done"]["stale"])
        self.assertIsNone(arrived["done"]["token"])  # no Undo for a label that never happened
        self.assertEqual(arrived["done"]["row"]["label"], "false")  # the clip as it is, for the page
        self.assertEqual(dataset.get(NEEDS)["label"], "false")
        self.assertEqual(dataset.get(NEEDS)["label_rev"], newer["row"]["label_rev"])
        self.assertEqual(dataset.undo_records(), 1)
        self.assertEqual(self.restore(REQ2)[0], dataset.RESTORED)  # the newer label's Undo still works

    def test_a_check_that_says_no_is_final(self):
        """The check reaches the transaction first: its "no" moves the revision on, so the press
        (still on its way) fails its compare-and-set; a press made on the check's revision works."""
        rev = dataset.get(NEEDS)["label_rev"] or 0
        dataset._db_lock.acquire()
        try:
            late, arrived = self._late("true", REQ, rev)
            seen = dataset.check(NEEDS, REQ, dataset.AI_NEEDS_REVIEW, rev=rev)  # the page asks: no
            self.assertEqual((seen["applied"], seen["final"]), (False, True))
            self.assertEqual(seen["row"]["label_rev"], rev + 1)  # what the page redraws with
            self.assertIsNone(seen["row"]["label"])  # nothing else changed
        finally:
            dataset._db_lock.release()
        late.join(5)
        self.assertTrue(arrived["done"]["stale"])
        self.assertIsNone(dataset.get(NEEDS)["label"])
        self.assertFalse(dataset.check(NEEDS, REQ, rev=rev)["applied"])  # still no; past rev, no bump
        self.assertEqual(dataset.get(NEEDS)["label_rev"], rev + 1)
        again = dataset.label_undoable(NEEDS, "true", label_filter=dataset.AI_NEEDS_REVIEW, req=REQ2, rev=rev + 1)
        self.assertEqual(again["row"]["label"], "true")
        self.assertTrue(dataset.check(NEEDS, REQ2, rev=rev + 1)["applied"])  # a "yes" writes nothing
        self.assertEqual(dataset.get(NEEDS)["label_rev"], rev + 2)

    def test_the_form_path_is_compare_and_set_too(self):
        rev = dataset.get(NEEDS)["label_rev"] or 0
        self.assertTrue(dataset.set_label(NEEDS, "false", rev=rev))
        self.assertEqual(dataset.set_label(NEEDS, "true", rev=rev), dataset.STALE)  # an older page's form
        self.assertEqual(dataset.get(NEEDS)["label"], "false")
        self.assertFalse(dataset.set_label(GONE, "true", rev=0))

    def test_the_snapshot_is_one_read(self):
        done = dataset.label_undoable(NEEDS, "true", label_filter=dataset.AI_NEEDS_REVIEW)
        self.assertEqual(done["counts"], dataset.counts())
        self.assertEqual(done["row"], dataset.get(NEEDS))
        self.assertFalse(done["stays"])
        later = dataset.label_undoable(PLAIN, "true")
        self.assertGreater(later["seq"], done["seq"])

    def test_a_token_works_once(self):
        token = self.undoable(NEEDS, "true")
        self.assertEqual(self.restore(token)[0], dataset.RESTORED)
        self.assertEqual(self.restore(token), (dataset.EXPIRED, NEEDS))
        self.assertEqual(dataset.get(NEEDS)["label"], None)

    def test_tokens_expire_and_are_deleted(self):
        token = self.undoable(NEEDS, "true")
        self.assertEqual(self.restore(token, now=time.time() + dataset.UNDO_SECONDS + 1)[0], dataset.EXPIRED)
        self.assertEqual(dataset.get(NEEDS)["label"], "true")
        self.assertEqual(dataset.undo_records(), 0)  # an expired record is deleted, not kept
        # Old records are deleted by the next label...
        old = self.undoable(PLAIN, "true", now=time.time() - dataset.UNDO_SECONDS - 1)
        self.undoable(AI_TRUE, "false")
        self.assertEqual(self.restore(old)[0], dataset.EXPIRED)
        self.assertEqual(dataset.undo_records(), 1)
        # ...and by the routine clean-up.
        self.undoable(PLAIN, "false", now=time.time() - dataset.UNDO_SECONDS - 1)
        self.assertEqual(dataset.undo_records(), 2)
        self.assertEqual(dataset.prune(max_clips=100), 0)
        self.assertEqual(dataset.undo_records(), 1)
        for bad in ("", "nope", None, 5, "../" * 11):
            self.assertEqual(self.restore(bad), (dataset.EXPIRED, None))

    def test_deleted(self):
        self.assertIsNone(dataset.label_undoable(GONE, "true"))
        token = self.undoable(NEEDS, "true")
        raw("DELETE FROM clips WHERE id = ?", (NEEDS,))
        self.assertEqual(self.restore(token), (dataset.DELETED, NEEDS))

    def test_pruning_a_clip_deletes_its_undo(self):
        token = self.undoable(PLAIN, None)  # still unlabelled: pruned first
        keep = self.undoable(NEEDS, "true")
        self.assertEqual(dataset.prune(max_clips=2), 1)
        self.assertIsNone(dataset.get(PLAIN))
        self.assertEqual(dataset.undo_records(), 1)
        # The page names the clip, so a gone clip says "deleted" (404), not "too late" (410).
        self.assertEqual(self.restore(token, clip_id=PLAIN), (dataset.DELETED, PLAIN))
        self.assertEqual(self.restore(token), (dataset.EXPIRED, None))
        self.assertEqual(self.restore(keep, clip_id=PLAIN), (dataset.EXPIRED, NEEDS))  # not that clip's
        self.assertEqual(self.restore(keep, clip_id=NEEDS)[0], dataset.RESTORED)

    def test_old_indexes_gain_the_new_columns(self):
        db = dataset._connect()
        db.execute("DROP TABLE label_undo")
        db.execute("CREATE TABLE label_undo (token TEXT PRIMARY KEY, clip_id TEXT, before TEXT, after TEXT, "
                   "created REAL)")
        db.commit()
        db.close()
        reopen()
        token = self.undoable(NEEDS, "true")
        self.assertEqual(self.restore(token)[0], dataset.RESTORED)

    def test_matches(self):
        self.assertTrue(dataset.matches(NEEDS, dataset.AI_NEEDS_REVIEW))
        self.assertFalse(dataset.matches(AI_TRUE, dataset.AI_NEEDS_REVIEW))
        self.assertTrue(dataset.matches(AI_TRUE, "ai"))
        self.assertTrue(dataset.matches(PLAIN, ""))
        self.assertFalse(dataset.matches(GONE, ""))


def json_fields(rows):
    import json

    return json.loads(rows[0]["after"])


class PageByPositionTests(_DataDir, SimpleTestCase):
    """dataset.page: Older and Newer by position, whatever was labelled out meanwhile."""

    def test_cursor_pages(self):
        a, b, c, d, e, f = needs_you(6)
        key = dataset.AI_NEEDS_REVIEW
        ids = lambda found: [r["id"] for r in found[0]]  # noqa: E731
        self.assertEqual(dataset.page(key, 2), ([dataset.get(a), dataset.get(b)], False, True))
        dataset.set_label(a, "true")  # labelled out of the filter on page 1
        self.assertEqual(ids(dataset.page(key, 2, before=b)), [c, d])  # C isn't skipped
        dataset.set_label(c, "true")
        self.assertEqual(ids(dataset.page(key, 2, before=d)), [e, f])
        self.assertEqual(dataset.page(key, 2, before=d)[1:], (True, False))
        self.assertEqual(ids(dataset.page(key, 2, after=e)), [b, d])
        self.assertEqual(dataset.page(key, 2, after=e)[1:], (False, True))
        raw("DELETE FROM clips WHERE id = ?", (d,))  # the cursor clip itself was pruned
        self.assertEqual(ids(dataset.page(key, 2, before=d)), [e, f])
        dataset.set_label(e, "false")
        dataset.set_label(f, "false")
        self.assertEqual(dataset.page(key, 2, before=d), ([], True, False))  # empty, but B is newer

    def test_a_cursor_keeps_the_exact_boundary(self):
        """Clips recorded in the same second (``at`` has microseconds): a cursor carries the exact
        time and id, so neither sibling is skipped or repeated, even once the cursor clip is gone."""
        key = dataset.AI_NEEDS_REVIEW
        x, y, z = "20261205T090000-0000000a", "20261205T090000-0000000f", "20261205T080000-00000001"
        for clip_id, at in ((x, "2026-12-05T09:00:00.500000+00:00"), (y, "2026-12-05T09:00:00.200000+00:00"),
                            (z, "2026-12-05T08:00:00.900000+00:00")):
            add_row(clip_id, at, fired=1)
            dataset.set_ai_verdict(clip_id, NO_WORDS, ai_review.MODEL, None, dataset.AI_NEEDS_REVIEW, "no_words")
        ids = lambda found: [r["id"] for r in found[0]]  # noqa: E731
        first = dataset.page(key, 1)[0][0]
        self.assertEqual(first["id"], x)
        cur = dataset.cursor(first)
        self.assertEqual(cur, f"2026-12-05T09:00:00.500000+00:00|{x}")
        self.assertEqual(dataset.parse_cursor(cur), ("2026-12-05T09:00:00.500000+00:00", x))
        raw("DELETE FROM clips WHERE id = ?", (x,))  # the cursor clip pruned
        self.assertEqual(ids(dataset.page(key, 1, before=dataset.parse_cursor(cur))), [y])  # not skipped
        y_cur = dataset.parse_cursor(dataset.cursor(dataset.get(y)))
        raw("DELETE FROM clips WHERE id = ?", (y,))
        self.assertEqual(ids(dataset.page(key, 5, before=y_cur)), [z])
        self.assertEqual(dataset.page(key, 5, after=y_cur), ([], False, True))  # nothing newer
        z_cur = dataset.parse_cursor(dataset.cursor(dataset.get(z)))
        add_row(y, "2026-12-05T09:00:00.200000+00:00", fired=1)  # back (say, from a backup)
        dataset.set_ai_verdict(y, NO_WORDS, ai_review.MODEL, None, dataset.AI_NEEDS_REVIEW, "no_words")
        self.assertEqual(ids(dataset.page(key, 5, after=z_cur)), [y])  # Newer: only what is newer
        for bad in ("", "x", "nope|" + y, "2026-12-05T09:00:00|../x", "|" * 3, None, "a" * 200):
            self.assertIsNone(dataset.parse_cursor(bad), bad)
        self.assertEqual(dataset.parse_cursor(y), (None, y))  # a bare id (older links)


class LabelJsonTests(_DataDir, TestCase):
    def setUp(self):
        super().setUp()
        hub_zone(self, "America/Los_Angeles", now=NOW)
        fixtures()
        self.admin = User.objects.create_user("admin", password="pw", is_staff=True)
        self.client.force_login(self.admin)

    def label(self, clip_id, value, flt=dataset.AI_NEEDS_REVIEW, client=None, req=None, rev=None, **extra):
        """A press on the page; ``rev`` defaults to the clip's revision now (a freshly drawn row)."""
        data = {"label": value, "filter": flt, "rev": rev_of(clip_id) if rev is None else rev}
        if rev is False:
            del data["rev"]
        if req:
            data["req"] = req
        return (client or self.client).post(reverse("voice_dataset_label_json", args=(clip_id,)), data, **extra)

    def restore(self, token, flt=dataset.AI_NEEDS_REVIEW, client=None, clip_id=None):
        data = {"token": token, "filter": flt}
        if clip_id:
            data["id"] = clip_id
        return (client or self.client).post(reverse("voice_dataset_restore_json"), data)

    def check(self, clip_id, req, flt=dataset.AI_NEEDS_REVIEW, rev=None):
        data = {"req": req, "filter": flt}
        if rev is not None:
            data["rev"] = rev
        return self.client.post(reverse("voice_dataset_check_json", args=(clip_id,)), data)

    def test_label_a_needs_you_clip(self):
        before = dataset.counts()
        resp = self.label(NEEDS, "true")
        self.assertEqual(resp.status_code, 200)
        d = resp.json()
        self.assertEqual((d["id"], d["label"], d["label_name"], d["name"]), (NEEDS, "true", "True wake", "7:20 PM clip"))
        self.assertFalse(d["stays"])  # it leaves "Needs you"...
        self.assertEqual(d["dest"], "true")  # ...for "True wake"
        self.assertEqual(d["counts"][dataset.AI_NEEDS_REVIEW], before[dataset.AI_NEEDS_REVIEW] - 1)
        self.assertEqual(d["counts"]["true"], before["true"] + 1)
        self.assertEqual(d["undo_seconds"], dataset.UNDO_SECONDS)
        self.assertIsInstance(d["seq"], int)
        self.assertIn(f'id="c-{NEEDS}"', d["row_html"])
        row = dataset.get(NEEDS)
        self.assertEqual((row["label"], row["label_source"]), ("true", "human"))  # a human label
        self.assertEqual(row["ai_decision"], dataset.AI_NEEDS_REVIEW)  # the verdict is kept apart

    def test_replies_are_ordered(self):
        seqs = [self.label(c, "true", flt="").json()["seq"] for c in (NEEDS, PLAIN, AI_TRUE)]
        self.assertEqual(seqs, sorted(seqs))
        self.assertEqual(len(set(seqs)), 3)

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

    def test_a_retried_label_is_harmless_and_check_finds_it(self):
        self.assertEqual(self.check(NEEDS, REQ2).json()["applied"], False)
        first = self.label(NEEDS, "true", req=REQ).json()
        rev = dataset.get(NEEDS)["label_rev"]
        again = self.label(NEEDS, "true", req=REQ).json()
        self.assertEqual((first["token"], again["token"], again["replay"]), (REQ, REQ, True))
        self.assertEqual(dataset.get(NEEDS)["label_rev"], rev)
        seen = self.check(NEEDS, REQ)
        self.assertEqual(seen.status_code, 200)
        d = seen.json()
        self.assertEqual((d["token"], d["label_name"], d["stays"], d["name"]), (REQ, "True wake", False, "7:20 PM clip"))
        self.assertEqual(self.label(PLAIN, "true", req=REQ).status_code, 400)  # another clip's id
        self.assertIsNone(dataset.get(PLAIN)["label"])
        self.assertEqual(self.check(GONE, REQ).json()["error"], "deleted")
        self.assertEqual(self.restore(REQ, clip_id=NEEDS).status_code, 200)

    def test_check_says_saved_when_its_undo_has_gone(self):
        """The press saved and is still the clip's latest change, but its Undo record has gone
        (pruned after 10 minutes): "saved", final, with no Undo (never "may not have saved")."""
        self.label(NEEDS, "true", req=REQ)
        raw("DELETE FROM label_undo")
        d = self.check(NEEDS, REQ, rev=0).json()
        self.assertEqual((d["applied"], d["final"], d.get("token")), (True, True, None))
        self.assertIn('data-key="true"', d["row_html"])

    def test_check_tells_the_page_when_it_stopped_the_press_itself(self):
        """``bumped``: only this check moved the revision (the clip is as drawn: "try again"); a
        check that finds another change says "changed elsewhere" instead."""
        rev = rev_of(NEEDS)
        d = self.check(NEEDS, REQ, rev=rev).json()
        self.assertEqual((d["applied"], d["final"], d["bumped"]), (False, True, True))
        self.label(NEEDS, "false", req=REQ2, rev=rev + 1)
        d = self.check(NEEDS, "1" * 32, rev=rev + 1).json()  # a press drawn before REQ2 landed
        self.assertEqual((d["applied"], d["final"], d["bumped"]), (False, True, False))

    def test_a_label_that_arrives_after_check_said_no_changes_nothing(self):
        rev = rev_of(NEEDS)
        seen = self.check(NEEDS, REQ, rev=rev).json()
        self.assertEqual((seen["applied"], seen["final"]), (False, True))
        self.assertIn(f'data-rev="{rev + 1}"', seen["row_html"])  # the page redraws the row with it
        self.label(NEEDS, "false", req=REQ2, rev=rev + 1)  # the admin's next press
        resp = self.label(NEEDS, "true", req=REQ, rev=rev)  # the first press, late
        self.assertEqual((resp.status_code, resp.json()["error"]), (409, "stale"))
        self.assertIn('data-key="false"', resp.json()["row_html"])  # with the clip as it is
        self.assertEqual(dataset.get(NEEDS)["label"], "false")
        self.assertEqual(self.check(NEEDS, REQ, rev=rev).json()["applied"], False)

    def test_a_late_press_never_overwrites_a_newer_label(self):
        """No status check at all: two presses made on the same revision; the later-arriving one
        is refused with the clip's current state, whichever order they're sent in."""
        rev = rev_of(NEEDS)
        self.assertEqual(self.label(NEEDS, "false", req=REQ2, rev=rev).status_code, 200)
        resp = self.label(NEEDS, "true", req=REQ, rev=rev)
        self.assertEqual((resp.status_code, resp.json()["error"], resp.json().get("token")), (409, "stale", None))
        self.assertEqual(dataset.get(NEEDS)["label"], "false")
        # A page from before revisions (no rev) can't write either.
        resp = self.label(NEEDS, "unset", rev=False)
        self.assertEqual((resp.status_code, resp.json()["error"]), (409, "stale"))
        self.assertEqual(dataset.get(NEEDS)["label"], "false")

    def test_a_lost_reply_then_a_foreign_label_is_not_reported_as_ours(self):
        """The reviewer's repro over HTTP: True's reply is lost; another screen labels False;
        the page's replay and its status check both answer with the clip as it is (False),
        and neither offers an Undo."""
        rev = rev_of(NEEDS)
        self.assertEqual(self.label(NEEDS, "true", req=REQ, rev=rev).status_code, 200)  # reply lost
        self.client.post(reverse("voice_dataset_label", args=(NEEDS,)),
                         {"label": "false", "filter": "", "rev": rev + 1})  # another screen, no JS
        resp = self.label(NEEDS, "true", req=REQ, rev=rev)  # the replay
        self.assertEqual((resp.status_code, resp.json()["error"], resp.json().get("token")), (409, "stale", None))
        self.assertIn('data-key="false"', resp.json()["row_html"])
        d = self.check(NEEDS, REQ, rev=rev).json()
        self.assertEqual((d["applied"], d["final"], d.get("token")), (False, True, None))
        self.assertIn('data-key="false"', d["row_html"])
        self.assertEqual(self.restore(REQ, clip_id=NEEDS).status_code, 409)
        self.assertEqual(dataset.get(NEEDS)["label"], "false")

    def test_a_press_queued_behind_its_undo_fails_if_the_ai_wrote_in_between(self):
        """The reviewer's repro: label, Undo (held), the next press queued; the Undo returns its
        revision; then an AI verdict lands before the queued press is sent. The press goes on
        the Undo's revision, so it is refused (409) and the AI's write stands."""
        token = self.label(PLAIN, "true", flt="", req=REQ).json()["token"]
        undone = self.client.post(reverse("voice_dataset_restore_json"),
                                  {"token": token, "filter": "", "id": PLAIN, "req": REQ2}).json()
        self.assertEqual(undone["rev"], rev_of(PLAIN))
        self.assertEqual(dataset.get(PLAIN)["label_req"], REQ2)  # the Undo's own write
        dataset.set_ai_verdict(PLAIN, SURE_WAKE, ai_review.MODEL, "true", dataset.AI_APPLIED)
        self.assertEqual(rev_of(PLAIN), undone["rev"] + 1)
        resp = self.label(PLAIN, "false", flt="", rev=undone["rev"])  # the queued press
        self.assertEqual((resp.status_code, resp.json()["error"]), (409, "stale"))
        self.assertEqual((dataset.get(PLAIN)["label"], dataset.get(PLAIN)["label_source"]), ("true", "ai"))
        # With nothing in between, the queued press works on the Undo's revision.
        token = self.label(NEEDS, "true", req="1" * 32).json()["token"]
        undone = self.restore(token, clip_id=NEEDS).json()
        self.assertEqual(self.label(NEEDS, "false", rev=undone["rev"]).status_code, 200)

    def test_undo(self):
        before = state(NEEDS)
        counts = dataset.counts()
        token = self.label(NEEDS, "false").json()["token"]
        resp = self.restore(token, clip_id=NEEDS)
        self.assertEqual(resp.status_code, 200)
        d = resp.json()
        self.assertEqual((d["id"], d["dest"], d["stays"]), (NEEDS, dataset.AI_NEEDS_REVIEW, True))
        self.assertEqual(d["counts"], counts)
        self.assertIn('class="vd-badge you"', d["row_html"])
        self.assertEqual(state(NEEDS), before)
        resp = self.restore(token, clip_id=NEEDS)
        self.assertEqual(resp.status_code, 410)
        self.assertEqual(resp.json(), {"error": "expired", "undo_seconds": 600})

    def test_stale_undo_is_rejected(self):
        token = self.label(NEEDS, "true").json()["token"]
        self.label(NEEDS, "false")  # another tab, or a second tap after a reload
        resp = self.restore(token)
        self.assertEqual(resp.status_code, 409)
        self.assertEqual(resp.json()["error"], "changed")
        self.assertIn("counts", resp.json())
        self.assertEqual(dataset.get(NEEDS)["label"], "false")

    def test_deleted_expired_and_forbidden_are_told_apart(self):
        resp = self.label(GONE, "true")
        self.assertEqual(resp.status_code, 404)
        self.assertEqual(resp.json()["error"], "deleted")
        self.assertIn("counts", resp.json())
        token = self.label(NEEDS, "true").json()["token"]
        raw("DELETE FROM clips WHERE id = ?", (NEEDS,))
        resp = self.restore(token, clip_id=NEEDS)
        self.assertEqual((resp.status_code, resp.json()["error"]), (404, "deleted"))
        dataset.prune(max_clips=0)  # the clip and its Undo are gone: still "deleted"
        self.assertEqual(self.restore(token, clip_id=NEEDS).status_code, 404)

    def test_signed_out_and_not_an_admin(self):
        fixtures_token = self.label(PLAIN, "true").json()["token"]
        for who, error in (("signed out", "signed_out"), ("not an admin", "forbidden")):
            with self.subTest(who):
                client = Client()
                if who == "not an admin":
                    client.force_login(User.objects.create_user("dash", password="pw"))
                for resp in (self.label(PLAIN, "false", client=client),
                             self.restore(fixtures_token, client=client),
                             client.post(reverse("voice_dataset_check_json", args=(PLAIN,)), {"req": REQ}),
                             self.label(GONE, "false", client=client)):  # a missing clip says nothing either
                    self.assertEqual(resp.status_code, 403)
                    self.assertEqual(resp.json(), {"error": error})
        self.assertEqual(dataset.get(PLAIN)["label"], "true")  # nothing written
        self.assertEqual(self.restore(fixtures_token).status_code, 200)  # the token still works for the admin

    def assert_not_the_apps_answer(self, resp):
        """A failed CSRF check reaches the page as something it reads as "not the app's answer"
        (settings_dataset.html post()): Django's HTML page (the app runtime) or the hub's JSON
        {"error": "csrf"} (hub.csrf, when the app runs inside the hub). Never one of the app's
        own errors, which the page would take at its word."""
        if resp.get("Content-Type", "").startswith("application/json"):
            self.assertEqual(resp.json().get("error"), "csrf", resp.content)
        else:
            self.assertNotIn(b'"error"', resp.content)

    def test_post_only_and_csrf(self):
        self.assertEqual(self.client.get(reverse("voice_dataset_label_json", args=(NEEDS,))).status_code, 405)
        self.assertEqual(self.client.get(reverse("voice_dataset_restore_json")).status_code, 405)
        self.assertEqual(self.client.get(reverse("voice_dataset_check_json", args=(NEEDS,))).status_code, 405)
        client = Client(enforce_csrf_checks=True)
        client.force_login(self.admin)
        for view in CSRF_FAILURE_VIEWS:
            with self.subTest(view), override_settings(CSRF_FAILURE_VIEW=view):
                resp = self.label(NEEDS, "true", client=client, HTTP_ACCEPT="application/json")
                self.assertEqual(resp.status_code, 403)
                self.assert_not_the_apps_answer(resp)
                self.assertIsNone(dataset.get(NEEDS)["label"])
        page = client.get(reverse("voice_dataset") + "?label=needs_review").content.decode()
        token = re.search(r'name="csrfmiddlewaretoken" value="([^"]+)"', page).group(1)
        resp = client.post(reverse("voice_dataset_label_json", args=(NEEDS,)),
                           {"label": "true", "filter": dataset.AI_NEEDS_REVIEW, "rev": rev_of(NEEDS)}, HTTP_X_CSRFTOKEN=token)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(client.post(reverse("voice_dataset_restore_json"), {"token": resp.json()["token"]}).status_code, 403)
        self.assertEqual(dataset.get(NEEDS)["label"], "true")

    def test_without_js_the_form_returns_to_the_next_row_on_the_same_page(self):
        url = reverse("voice_dataset_label", args=(NEEDS,))
        post = lambda **form: self.client.post(url, {"rev": rev_of(NEEDS), **form})  # noqa: E731
        resp = post(label="true", filter=dataset.AI_NEEDS_REVIEW, next=PLAIN)
        self.assertTrue(resp["Location"].endswith(f"?label=needs_review#c-{PLAIN}"), resp["Location"])
        resp = post(label="false", filter="", next=PLAIN)  # still listed
        self.assertTrue(resp["Location"].endswith(f"#c-{NEEDS}"), resp["Location"])
        resp = post(label="unset", filter="true", next="../x")
        self.assertTrue(resp["Location"].endswith(f"#c-{NEEDS}"), resp["Location"])
        # The page's position goes back with it.
        resp = post(label="true", filter="", before=AI_TRUE, after="x")
        self.assertTrue(resp["Location"].endswith(f"?before={AI_TRUE}#c-{NEEDS}"), resp["Location"])
        resp = post(label="true", filter="true", after=PLAIN)
        self.assertTrue(resp["Location"].endswith(f"?label=true&after={PLAIN}#c-{NEEDS}"), resp["Location"])

    def test_without_js_a_form_from_before_a_change_is_refused_and_says_so(self):
        """Still listed (All): the redirect lands on the row, which says what happened."""
        url = reverse("voice_dataset_label", args=(NEEDS,))
        old = rev_of(NEEDS)
        self.label(NEEDS, "false", flt="")  # another screen
        resp = self.client.post(url, {"label": "true", "filter": "", "next": PLAIN, "rev": old})
        self.assertEqual(dataset.get(NEEDS)["label"], "false")
        self.assertTrue(resp["Location"].endswith(f"#c-{NEEDS}"), resp["Location"])
        self.assertNotIn("stale=", resp["Location"])
        body = self.client.get(resp["Location"]).content.decode()  # the redirect, followed
        row = body.split(f'id="c-{NEEDS}"')[1].split("</tr>")[0]
        self.assertIn("Not saved: it was changed elsewhere. It's labelled False wake now.", row)
        self.assertIn(f'name="rev" value="{rev_of(NEEDS)}"', row)  # pressing again works
        self.assertNotIn('id="vd-stale"', body)  # the row says it; no banner as well
        again = self.client.get(resp["Location"]).content.decode()  # a flash: once
        row = again.split(f'id="c-{NEEDS}"')[1].split("</tr>")[0]
        self.assertNotIn("changed elsewhere", row)
        self.assertEqual(self.client.post(url, {"label": "unset"}).status_code, 302)  # no rev: refused too
        self.assertEqual(dataset.get(NEEDS)["label"], "false")

    def test_without_js_a_refused_form_says_so_when_the_clip_left_the_filter(self):
        """The reviewer's repro: the default filter (Needs you), another screen labels the clip
        False, then this page's form posts True. The clip is no longer listed, so the message
        rides the redirect as a flash and shows as a banner."""
        url = reverse("voice_dataset_label", args=(NEEDS,))
        old = rev_of(NEEDS)
        self.label(NEEDS, "false")  # another screen; out of Needs you
        resp = self.client.post(url, {"label": "true", "filter": dataset.AI_NEEDS_REVIEW, "next": PLAIN,
                                      "rev": old}, follow=True)
        self.assertEqual(dataset.get(NEEDS)["label"], "false")
        self.assertEqual(len(resp.redirect_chain), 1)
        where, status = resp.redirect_chain[0]
        self.assertEqual(status, 302)
        self.assertTrue(where.endswith("?label=needs_review#vd-stale"), where)
        body = resp.content.decode()
        self.assertNotIn(f'id="c-{NEEDS}"', body)
        self.assertRegex(body, r'<div [^>]*id="vd-stale" role="alert"')
        banner = body.split('id="vd-stale"')[1].split("</div>")[0]
        self.assertIn("<b>7:20 PM clip</b> wasn't saved: it was changed elsewhere. It&#x27;s labelled False wake now.",
                      banner)
        self.assertNotIn("vd-confirm", banner)  # a human label: nothing to confirm
        self.assertNotIn('id="vd-stale"', self.client.get(where).content.decode())  # shown once

    def test_without_js_a_form_refused_but_already_what_was_pressed_says_nothing(self):
        url = reverse("voice_dataset_label", args=(NEEDS,))
        old = rev_of(NEEDS)
        self.label(NEEDS, "false")  # another screen, the same label
        resp = self.client.post(url, {"label": "false", "filter": dataset.AI_NEEDS_REVIEW, "next": PLAIN,
                                      "rev": old}, follow=True)
        self.assertTrue(resp.redirect_chain[0][0].endswith(f"?label=needs_review#c-{PLAIN}"), resp.redirect_chain)
        self.assertNotIn('id="vd-stale"', resp.content.decode())

    def assert_confirms_as_human(self, clip_id):
        """The clip is a human label now, and a stale-verdict migration leaves it alone."""
        row = dataset.get(clip_id)
        self.assertEqual((row["label"], row["label_source"]), ("true", "human"))
        raw("UPDATE clips SET ai_version = NULL WHERE id IN (?, ?)", (clip_id, AI_TRUE))  # an older verdict
        reopen()
        dataset.counts()  # the next process opens the index: it migrates
        self.assertIsNone(dataset.get(AI_TRUE)["label"])  # an AI-only label is dropped...
        self.assertEqual((dataset.get(clip_id)["label"], dataset.get(clip_id)["label_source"]),
                         ("true", "human"))  # ...a confirmed one stays

    def test_a_matching_ai_label_is_not_a_saved_human_label(self):
        """The reviewer's repro over JSON, on All and on Unlabelled: the page is open, the AI applies
        True, then True is pressed on the old row. Compare-and-set refuses it; the reply says so
        (not silent), and the redrawn row has a True wake button on the new revision, so the
        press can be made again to confirm the AI's label as a human one."""
        ids = needs_you(2)
        for flt in ("", "unlabelled"):
            with self.subTest(flt or "All"):
                clip_id = ids[0 if flt else 1]
                old = rev_of(clip_id)
                dataset.set_ai_verdict(clip_id, SURE_WAKE, ai_review.MODEL, "true", dataset.AI_APPLIED)
                resp = self.label(clip_id, "true", flt=flt, rev=old)
                self.assertEqual((resp.status_code, resp.json()["error"], resp.json().get("token")), (409, "stale", None))
                self.assertEqual(dataset.get(clip_id)["label_source"], "ai")
                html = resp.json()["row_html"]
                self.assertIn('data-key="true" data-src="ai"', html)
                self.assertIn('data-now="It\'s labelled True wake by the AI now"', html)
                self.assertIn('aria-label="Confirm True wake"><svg', html)  # the confirm button
                self.assertIn("<span>Confirm</span>", html)
                self.assertIn('aria-label="Mark the', html)  # False wake is unchanged
                self.assertIn(f'name="rev" value="{rev_of(clip_id)}"', html)
                resp = self.label(clip_id, "true", flt=flt)  # pressed again, on the new revision
                self.assertEqual(resp.status_code, 200)
                self.assertTrue(resp.json()["token"])
                self.assertEqual(resp.json()["stays"], not flt)
        self.assert_confirms_as_human(clip_id)

    def test_without_js_a_matching_ai_label_is_not_a_saved_human_label(self):
        """The same repro without JS, following the real redirect. On All the row says it and has
        its True wake button; on Unlabelled (the clip left the list) the banner says it and offers
        Confirm True wake, which saves a human label."""
        url = reverse("voice_dataset_label", args=(PLAIN,))
        old = rev_of(PLAIN)
        dataset.set_ai_verdict(PLAIN, SURE_WAKE, ai_review.MODEL, "true", dataset.AI_APPLIED)
        resp = self.client.post(url, {"label": "true", "filter": "", "rev": old}, follow=True)
        self.assertTrue(resp.redirect_chain[0][0].endswith(f"#c-{PLAIN}"), resp.redirect_chain)
        row = resp.content.decode().split(f'id="c-{PLAIN}"')[1].split("</tr>")[0]
        self.assertIn("Not saved: the AI labelled it True wake first. Tap Confirm to make it yours.", row)
        self.assertIn('value="true" aria-label="Confirm True wake"', row)
        self.assertIn(f'name="rev" value="{rev_of(PLAIN)}"', row)
        self.assertEqual(dataset.get(PLAIN)["label_source"], "ai")
        # Unlabelled: out of the list, so the banner.
        resp = self.client.post(url, {"label": "true", "filter": "unlabelled", "rev": old}, follow=True)
        where = resp.redirect_chain[0][0]
        self.assertTrue(where.endswith("?label=unlabelled#vd-stale"), where)
        banner = resp.content.decode().split('id="vd-stale"')[1].split("</div>")[0]
        self.assertIn("wasn't saved: it was changed elsewhere. It&#x27;s labelled True wake by the AI now.", banner)
        self.assertIn(f'action="{url}"', banner)
        self.assertIn(f'name="rev" value="{rev_of(PLAIN)}"', banner)
        self.assertIn('name="filter" value="unlabelled"', banner)
        self.assertIn('<button class="hst-btn ghost vd-b" name="label" value="true">Confirm True wake</button>', banner)
        # The banner's button, as the browser would post it.
        resp = self.client.post(url, {"label": "true", "filter": "unlabelled", "before": "", "after": "",
                                      "rev": rev_of(PLAIN)}, follow=True)
        self.assertNotIn('id="vd-stale"', resp.content.decode())
        self.assert_confirms_as_human(PLAIN)

    def test_page_markup(self):
        body = self.client.get(reverse("voice_dataset") + "?label=needs_review").content.decode()
        self.assertIn('aria-label="Mark the 7:20 PM clip as true wake"', body)
        self.assertIn('aria-label="Mark the 7:20 PM clip as false wake"', body)
        self.assertIn(f'data-json="{reverse("voice_dataset_label_json", args=(NEEDS,))}"', body)
        self.assertIn(f'data-check="{reverse("voice_dataset_check_json", args=(NEEDS,))}"', body)
        self.assertIn('name="next" value=""', body)  # the only row
        self.assertIn('data-key="needs_review" class="on" aria-current="page">Needs you <small>1</small>', body)
        self.assertIn("window.voiceDatasetBusy", body)
        self.assertNotIn("vdTestTimeoutMs", body)  # no test knob in the shipped page
        self.assertRegex(body, r'id="vd-empty" tabindex="-1" hidden')
        self.assertIn('<span class="vd-day">Today</span><br><span class="vd-time">7:20:28 PM</span>', body)
        self.assertIn('id="vd-live" role="status" aria-live="polite"', body)
        self.assertIn('aria-keyshortcuts="Control+Z Meta+Z">Undo</button>', body)
        # The words after the wake are the conversation, not the clip (Stefan, #26).
        self.assertIn('<th class="vd-tx-h">Then you said</th>', body)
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
                    self.assertRegex(body, r'id="vd-empty" tabindex="-1" hidden>')
                else:
                    self.assertRegex(body, r'id="vd-empty" tabindex="-1">\s*<span class="vd-none"><b>')
                self.assertIn(heading, body)
        self.assertEqual(len(texts), len(views.FILTERS))  # each filter says its own thing
        body = self.client.get(reverse("voice_dataset") + "?label=needs_review").content.decode()
        self.assertIn("<b>Nothing needs you.</b> Every clip is labelled, or the AI was sure of it.", body)

    def test_older_and_newer_by_position(self):
        from urllib.parse import quote

        a, b, c, d, e, f = needs_you(6)
        dataset.set_label(NEEDS, "true")  # only the six
        page = reverse("voice_dataset")
        cur = lambda clip_id: dataset.cursor(dataset.get(clip_id))  # noqa: E731
        q = lambda clip_id: quote(cur(clip_id), safe="")  # noqa: E731
        rows = lambda body: re.findall(r'<tr id="c-([^"]+)"', body)  # noqa: E731
        with patch.object(views, "PAGE_SIZE", 2):
            body = self.client.get(page + "?label=needs_review").content.decode()
            self.assertIn(f'id="vd-older" style="text-decoration:none" href="?label=needs_review&amp;before={q(b)}"', body)
            self.assertNotIn('id="vd-newer"', body)
            self.label(a, "true")  # labelled out of the filter in place
            body = self.client.get(page + f"?label=needs_review&before={q(b)}").content.decode()
            self.assertEqual(rows(body), [c, d])  # C isn't skipped
            self.assertIn(f'href="?label=needs_review&amp;after={q(c)}">‹ Newer', body)
            self.assertIn(f'name="before" value="{cur(b)}"', body)  # the form goes back to this page
            self.label(c, "true")
            body = self.client.get(page + f"?label=needs_review&before={q(d)}").content.decode()
            self.assertEqual(rows(body), [e, f])
            self.assertNotIn('id="vd-older"', body)
            body = self.client.get(page + f"?label=needs_review&after={q(e)}").content.decode()
            self.assertEqual(rows(body), [b, d])  # back at the top
            # Bare ids (links from before cursors carried the time) still work.
            body = self.client.get(page + f"?label=needs_review&before={d}").content.decode()
            self.assertEqual(rows(body), [e, f])
            # Everything on a page labelled: not "Nothing needs you", but what's left.
            dataset.set_label(e, "false")
            dataset.set_label(f, "false")
            body = self.client.get(page + f"?label=needs_review&before={q(d)}").content.decode()
            self.assertNotIn("<tr id=", body)
            self.assertRegex(body, r'<span class="vd-none" hidden>')
            self.assertIn('<b>Nothing more on this page.</b> <span class="vd-more-n">2</span> '
                          '<span class="vd-more-w">clips</span> left in this list. '
                          '<a href="?label=needs_review">Show them</a>', body)
            # Junk cursors are ignored.
            body = self.client.get(page + "?label=needs_review&before=../x").content.decode()
            self.assertEqual(rows(body), [b, d])

    def test_newer_never_repeats_a_clip(self):
        """The reviewer's repro: four clips, two a page. Older shows C/D; A is labelled out
        elsewhere; Newer from C shows B alone, not B/C."""
        a, b, c, d = needs_you(4)
        dataset.set_label(NEEDS, "true")
        page = reverse("voice_dataset")
        rows = lambda body: re.findall(r'<tr id="c-([^"]+)"', body)  # noqa: E731
        with patch.object(views, "PAGE_SIZE", 2):
            older = re.search(r'id="vd-older"[^>]*href="\?([^"]+)"', self.client.get(page + "?label=needs_review")
                              .content.decode()).group(1).replace("&amp;", "&")
            body = self.client.get(page + "?" + older).content.decode()
            self.assertEqual(rows(body), [c, d])
            self.label(a, "true")
            newer = re.search(r'id="vd-newer"[^>]*href="\?([^"]+)"', body).group(1).replace("&amp;", "&")
            body = self.client.get(page + "?" + newer).content.decode()
            self.assertEqual(rows(body), [b])  # strictly newer than C, even though it's short
            self.assertNotIn('id="vd-newer"', body)
            self.assertIn('id="vd-older"', body)

    def test_an_empty_newer_page_stays_on_its_side_of_the_cursor(self):
        """The reviewer's repro: two a page, A/B then Older to C/D; A and B are labelled
        elsewhere; the Newer link (and a reload of it) shows no clips and offers the newest,
        never C/D again under Newer's cursor."""
        a, b, c, d = needs_you(4)
        dataset.set_label(NEEDS, "true")
        page = reverse("voice_dataset")
        rows = lambda body: re.findall(r'<tr id="c-([^"]+)"', body)  # noqa: E731
        with patch.object(views, "PAGE_SIZE", 2):
            older = re.search(r'id="vd-older"[^>]*href="\?([^"]+)"', self.client.get(page + "?label=needs_review")
                              .content.decode()).group(1).replace("&amp;", "&")
            body = self.client.get(page + "?" + older).content.decode()
            self.assertEqual(rows(body), [c, d])
            newer = re.search(r'id="vd-newer"[^>]*href="\?([^"]+)"', body).group(1).replace("&amp;", "&")
            self.label(a, "true")
            self.label(b, "false")
            for _ in range(2):  # the click, then the page's reload of the same URL
                body = self.client.get(page + "?" + newer).content.decode()
                self.assertEqual(rows(body), [])
                self.assertIn('<span class="vd-gone"><b>Nothing newer.</b> The newer clips have left this list. '
                              '<a href="?label=needs_review">Show newest</a></span>', body)
                self.assertIn('<span class="vd-none" hidden>', body)  # not "Nothing needs you"
                self.assertIn('<span class="vd-more" hidden>', body)
            top = self.client.get(page + "?label=needs_review").content.decode()
            self.assertEqual(rows(top), [c, d])  # where Show newest goes

    def test_page_n_links_become_a_cursor_so_the_form_keeps_its_place(self):
        """A legacy ?page=2 link: the page is served by position, and a label posted from it (no
        JS) comes back to the same page, not page 1."""
        a, b, c, d, e = needs_you(5)
        dataset.set_label(NEEDS, "true")
        page = reverse("voice_dataset")
        rows = lambda body: re.findall(r'<tr id="c-([^"]+)"', body)  # noqa: E731
        with patch.object(views, "PAGE_SIZE", 2):
            resp = self.client.get(page + "?label=needs_review&page=2")
            self.assertEqual(resp.status_code, 302)
            resp = self.client.get(resp["Location"])
            self.assertEqual(rows(resp.content.decode()), [c, d])
            body = resp.content.decode()
            form = dict(re.findall(r'<input type="hidden" name="(filter|before|after|next|rev)" value="([^"]*)"',
                                   body.split(f'id="c-{c}"')[1])[:5])
            self.assertEqual(form["rev"], str(rev_of(c)))
            done = self.client.post(reverse("voice_dataset_label", args=(c,)), {"label": "true", **form})
            self.assertEqual(dataset.get(c)["label"], "true")
            back = self.client.get(done["Location"].split("#")[0])
            self.assertEqual(rows(back.content.decode()), [d, e])  # still page 2, by position
            self.assertTrue(done["Location"].endswith(f"#c-{d}"), done["Location"])
            # Past the end: the top.
            resp = self.client.get(page + "?label=needs_review&page=9")
            self.assertEqual(resp["Location"], page + "?label=needs_review")


class DatesTests(SimpleTestCase):
    """Rule 16: "Today", "Yesterday", "Mon, Nov 30" in the hub's zone, in the row and the Undo bar."""

    def when(self, iso, zone, now="2026-12-05T05:00:00+00:00"):
        tz = ZoneInfo(zone)
        today = datetime.fromisoformat(now).astimezone(tz).date()
        return views._when(iso, tz, views._zone(datetime.fromisoformat(now).astimezone(tz)), today)

    def test_days_at_both_sites(self):
        la, sun_peaks = "America/Los_Angeles", "America/Phoenix"  # Sun Peaks is UTC-7 in winter
        cases = [  # (UTC time, zone) -> (day, time, name)
            ("2026-12-05T03:20:28+00:00", la, ("Today", "7:20:28 PM", "7:20 PM")),
            ("2026-12-04T02:15:00+00:00", la, ("Yesterday", "6:15:00 PM", "Yesterday, 6:15 PM")),
            ("2026-12-01T01:05:00+00:00", la, ("Mon, Nov 30", "5:05:00 PM", "Mon, Nov 30, 5:05 PM")),
            ("2025-12-01T01:05:00+00:00", la, ("Sun, Nov 30, 2025", "5:05:00 PM", "Sun, Nov 30, 2025, 5:05 PM")),
            ("2026-07-01T03:20:28+00:00", la, ("Tue, Jun 30", "8:20:28 PM PDT", "Tue, Jun 30, 8:20 PM PDT")),
            # The same instant falls on different days at the two sites.
            ("2026-12-04T07:30:00+00:00", la, ("Yesterday", "11:30:00 PM", "Yesterday, 11:30 PM")),
            ("2026-12-04T07:30:00+00:00", sun_peaks, ("Today", "12:30:00 AM", "12:30 AM")),
            ("2026-12-05T03:20:28+00:00", sun_peaks, ("Today", "8:20:28 PM", "8:20 PM")),
            ("2026-12-01T01:05:00+00:00", sun_peaks, ("Mon, Nov 30", "6:05:00 PM", "Mon, Nov 30, 6:05 PM")),
        ]
        for iso, zone, want in cases:
            with self.subTest(iso=iso, zone=zone):
                self.assertEqual(self.when(iso, zone), want)
        self.assertEqual(self.when("junk", la), ("", "junk", ""))


class PageDatesTests(_DataDir, TestCase):
    def test_rows_and_undo_name_use_the_hubs_day(self):
        admin = User.objects.create_user("admin", password="pw", is_staff=True)
        self.client.force_login(admin)
        add_row("20261204T073000-aaaaaaaa", "2026-12-04T07:30:00+00:00", fired=1)
        add_row("20261201T010500-bbbbbbbb", "2026-12-01T01:05:00+00:00", fired=1)
        for zone, first, name in (("America/Los_Angeles", "Yesterday", "Yesterday, 11:30 PM clip"),
                                  ("America/Phoenix", "Today", "12:30 AM clip")):
            with self.subTest(zone):
                hub_zone(self, zone, now="2026-12-05T05:00:00+00:00")
                body = self.client.get(reverse("voice_dataset")).content.decode()
                self.assertIn(f'<span class="vd-day">{first}</span>', body)
                self.assertIn('<span class="vd-day">Mon, Nov 30</span>', body)
                self.assertIn(f'aria-label="Mark the {name} as true wake"', body)
                d = self.client.post(reverse("voice_dataset_label_json", args=("20261204T073000-aaaaaaaa",)),
                                     {"label": "true", "rev": rev_of("20261204T073000-aaaaaaaa")}).json()
                self.assertEqual(d["name"], name)
                dataset.set_label("20261204T073000-aaaaaaaa", None)
