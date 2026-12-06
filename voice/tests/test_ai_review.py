import asyncio
import contextlib
import io
import json
import math
import os
import sqlite3
import threading
import time
import zipfile
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import websockets.datastructures
import websockets.exceptions
import websockets.http11
from django.contrib.auth.models import User
from django.test import SimpleTestCase, TestCase
from django.urls import reverse
from django.utils.html import escape

from voice import ai_review, clips, config, dataset, views
from voice.detector import SAMPLE_RATE, read_wav
from voice.redaction import REDACTED, redact
from voice.tests import speech_live
from voice.tests.test_voice import _DataDir, add_row, hub_zone

CLIP = "20261128T154407-9fa5e636"
# Verdicts as review() stores them (the migration and page tests write them directly).
SURE_WAKE = {"wake": True, "confidence": 0.71, "heard": "Hey Juniper, what's the weather?", "intelligible": True}
SURE_NOT = {"wake": False, "confidence": 0.62, "heard": "Can you pass the salt?", "intelligible": True}


def tone(amplitude, seconds=3.0):
    """A 440 Hz tone: 3000 is a clip with sound (about -24 dBFS), 60 a very quiet one (-55 dBFS)."""
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.int16)


LOUD, QUIET, SILENT = tone(3000), tone(60), tone(0)


# --- a stub Azure Speech -----------------------------------------------------------------

def phrase_msg(body):
    return ("X-RequestId: 1\r\nContent-Type: application/json; charset=utf-8\r\nPath: speech.phrase\r\n\r\n"
            + (body if isinstance(body, str) else json.dumps(body)))


class Raw(tuple):
    """A call's messages, verbatim."""


TURN_START = "X-RequestId: 1\r\nPath: turn.start\r\n\r\n{}"
TURN_END = "X-RequestId: 1\r\nPath: turn.end\r\n\r\n{}"
BARE_TURN = Raw((TURN_START, TURN_END))  # a turn with no result at all
MALFORMED = [  # speech.phrase bodies that aren't a usable result
    "not json", "[1, 2]", "null", '{"RecognitionStatus": "Success", "NBest": "x"}',
    '{"RecognitionStatus": "Success", "NBest": ["x"]}',
    '{"RecognitionStatus": "Success", "NBest": [{"Display": "hi", "Confidence": "high"}]}',
    '{"RecognitionStatus": "Success", "NBest": [{"Display": 7}]}',
    '{"RecognitionStatus": "Error"}', '{"RecognitionStatus": "BabbleTimeout"}', "{}",
]
# Well-formed JSON with a known status, but no transcript the client can trust: never "no words".
SHAPELESS = [
    {"RecognitionStatus": "Success"},  # no transcript at all
    {"RecognitionStatus": "Success", "NBest": []},
    {"RecognitionStatus": "Success", "NBest": [{"Confidence": 0.9}]},  # a best result without its text
    {"RecognitionStatus": "Success", "NBest": [{"Display": 0}]},
    {"RecognitionStatus": "Success", "NBest": [{"Display": None}]},
    {"RecognitionStatus": "Success", "DisplayText": 0},
    {"RecognitionStatus": "Success", "DisplayText": None},
    {"RecognitionStatus": "Success", "NBest": [{"Display": "hi", "Confidence": True}]},
    {"RecognitionStatus": "NoMatch", "NBest": "x"},
    {"RecognitionStatus": "NoMatch", "NBest": [1]},
    {"RecognitionStatus": "NoMatch", "DisplayText": 5},
    {"RecognitionStatus": "NoMatch", "DisplayText": "Hey Juniper"},  # "no match" with words
    {"RecognitionStatus": "InitialSilenceTimeout", "NBest": [{"Display": "hey"}]},
    # Fields that disagree on whether there were words: not an explicit "no words".
    {"RecognitionStatus": "Success", "DisplayText": "Hey Juniper", "NBest": [{"Display": "", "Confidence": 0.0}]},
    {"RecognitionStatus": "Success", "DisplayText": "", "NBest": [{"Display": "Hey Juniper", "Confidence": 0.8}]},
    {"RecognitionStatus": "Success", "DisplayText": "", "NBest": [{"Display": "", "Lexical": "hey juniper"}]},
    {"RecognitionStatus": "Success", "NBest": [{"Display": " ", "ITN": "hey juniper"}]},
    # Words the labeller would miss if only some fields were checked.
    {"RecognitionStatus": "Success", "DisplayText": "Hey Juniper", "NBest": [{"Display": "...", "Confidence": 0.5}]},
    {"RecognitionStatus": "NoMatch", "NBest": [{"Display": "", "Lexical": "hey juniper"}]},
    {"RecognitionStatus": "InitialSilenceTimeout", "NBest": [{"Display": "", "MaskedITN": "hey juniper"}]},
    {"RecognitionStatus": "Success", "NBest": [{"Display": "", "MaskedITN": "hey juniper"}]},
    {"RecognitionStatus": "Success", "NBest": [{"Display": "Hey Juniper", "Lexical": 7}]},
]
# Explicit "no words" results.
EMPTY = [
    {"RecognitionStatus": "Success", "DisplayText": ""},
    {"RecognitionStatus": "Success", "DisplayText": "", "NBest": [{"Display": "", "Confidence": 0.0}]},
    {"RecognitionStatus": "Success", "NBest": [{"Display": " "}]},
    {"RecognitionStatus": "NoMatch"},
    {"RecognitionStatus": "NoMatch", "DisplayText": "", "NBest": []},
    {"RecognitionStatus": "InitialSilenceTimeout"},
    {"RecognitionStatus": "Success", "DisplayText": "...",  # punctuation only, in every field
     "NBest": [{"Display": "...", "Lexical": "", "ITN": "", "MaskedITN": "", "Confidence": 0.1}]},
    {"RecognitionStatus": "NoMatch", "DisplayText": " - ", "NBest": [{"Display": "?", "Lexical": ""}]},
]
# The total rule, field by field: (body, what _phrase gives: a (text, confidence) or None for an error).
RULE_TABLE = [
    # no words: an explicit no-speech status, or Success with no letter/digit in any field
    ({"RecognitionStatus": "NoMatch"}, ("", None)),
    ({"RecognitionStatus": "InitialSilenceTimeout", "DisplayText": "",
      "NBest": [{"Confidence": 0.0, "Lexical": "", "ITN": "", "MaskedITN": "", "Display": ""}]}, ("", None)),
    ({"RecognitionStatus": "Success", "DisplayText": "",
      "NBest": [{"Display": "", "Lexical": "", "ITN": "", "MaskedITN": ""}]}, ("", None)),
    ({"RecognitionStatus": "Success", "DisplayText": "…", "NBest": [{"Display": "…"}]}, ("", None)),
    # words: every field has some (MaskedITN may be empty, as the live service sends it)
    ({"RecognitionStatus": "Success", "DisplayText": "Hey, Jarvis.", "NBest": [
        {"Confidence": 0.87, "Lexical": "hey jarvis", "ITN": "hey jarvis", "MaskedITN": "",
         "Display": "Hey, Jarvis."}]}, ("Hey, Jarvis.", 0.87)),
    ({"RecognitionStatus": "Success", "DisplayText": "7.", "NBest": [{"Display": "7.", "Lexical": "seven"}]},
     ("7.", None)),
    ({"RecognitionStatus": "Success", "DisplayText": "Jünípér", "NBest": [{"Display": "Jünípér"}]},
     ("Jünípér", None)),  # letters in any script are words
    # errors: words in the transcript (DisplayText, best entry) under a no-speech status
    ({"RecognitionStatus": "NoMatch", "DisplayText": "hey"}, None),
    ({"RecognitionStatus": "NoMatch", "NBest": [{"Display": "", "Lexical": "hey"}]}, None),
    ({"RecognitionStatus": "NoMatch", "NBest": [{"Display": "", "ITN": "7"}]}, None),
    ({"RecognitionStatus": "InitialSilenceTimeout", "NBest": [{"Display": "", "MaskedITN": "hey"}]}, None),
    ({"RecognitionStatus": "InitialSilenceTimeout", "NBest": [{"Display": "hey"}, {"Display": "hey"}]}, None),
    # other guesses after the best entry are not the transcript (the live service sends them)
    ({"RecognitionStatus": "NoMatch", "NBest": [{"Display": ""}, {"Display": "hey"}]}, ("", None)),
    ({"RecognitionStatus": "Success", "NBest": [{"Display": "Hi"}, {"Display": ""}]}, ("Hi", None)),
    # errors: fields that disagree
    ({"RecognitionStatus": "Success", "DisplayText": "Hey Juniper", "NBest": [{"Display": "..."}]}, None),
    ({"RecognitionStatus": "Success", "DisplayText": "...", "NBest": [{"Display": "Hey Juniper"}]}, None),
    ({"RecognitionStatus": "Success", "DisplayText": "Hi", "NBest": [{"Display": "Hi", "Lexical": ""}]}, None),
    ({"RecognitionStatus": "Success", "DisplayText": "Hi", "NBest": [{"Display": "Hi", "ITN": "-"}]}, None),
    ({"RecognitionStatus": "Success", "NBest": [{"Display": "", "MaskedITN": "hi"}]}, None),
    # errors: a field of the wrong type in any entry, or no transcript
    ({"RecognitionStatus": "Success", "NBest": [{"Display": "Hi", "MaskedITN": None}]}, None),
    ({"RecognitionStatus": "NoMatch", "NBest": [{"Lexical": 0}]}, None),
    ({"RecognitionStatus": "InitialSilenceTimeout", "NBest": [{"Display": ""}, {"Display": 7}]}, None),
    ({"RecognitionStatus": "InitialSilenceTimeout", "NBest": [{"Display": ""}, {"Display": "hey",
                                                                                 "Confidence": "low"}]}, None),
    ({"RecognitionStatus": "Success"}, None),
]

# What _phrase/transcribe make of each recorded live call (speech_live.LIVE, verbatim): the transcript, its
# confidence, and the other guesses (every form with words, once each). The guesses are never the transcript.
LIVE_READS = {
    "20261201T020032-f382dc8f": ("", None, ()),
    "20261201T032028-aac0ae3d": ("Hey, Juniper.", 0.71444356, ("Hey Juniper hey", "hey juniper hey")),
    "20261204T021700-18de45fd": ("Hey, Jupiter.", 0.8518784, ("hey jupiter and",)),
    "20261202T033409-bf2bded2": ("", None, ("OK", "ok", "the", "m", "hey")),
    "20261204T222848-fcb58ad1": ("", None, ("yeah",)),
    "20261201T022121-c5dec8ce": ("", None, ("hey cortana", "hey")),
    "20261201T030250-a0cf7bf6": ("30 outside.", 0.07912228,
                                 ("thirty nine", "thirty eight outside", "thirty one time", "thirty on time")),
}


def live_messages(clip_id):
    """A recorded live call's messages, as the service sent them."""
    return Raw(f"X-RequestId: 1\r\nContent-Type: application/json; charset=utf-8\r\nPath: {path}\r\n\r\n{body}"
               for path, body in speech_live.LIVE[clip_id][1])


def live_result(clip_id):
    """A recorded live call's first speech.phrase body, as a dict."""
    return json.loads(next(b for p, b in speech_live.LIVE[clip_id][1] if p == "speech.phrase"))


def live_with_guesses(clip_id, *guesses):
    """A recorded live call with its other guesses replaced by ``guesses`` (NBest entries)."""
    result = live_result(clip_id)
    result["NBest"] = result["NBest"][:1] + list(guesses)
    return Raw((TURN_START, phrase_msg(result), phrase_msg(END_OF_DICTATION), TURN_END))


END_OF_DICTATION = {"Id": "7b9296d0ea6648ec901ff29ba31a87dd", "RecognitionStatus": "EndOfDictation",
                    "Offset": 30000000, "Duration": 0, "Channel": 0}  # as live


def answers(script):
    """The service's messages for one call: ``script`` is a transcript, a list of them, a raw status dict,
    or ``Raw(messages)`` for exactly those messages."""
    if isinstance(script, Raw):
        return list(script)
    msgs = ["X-RequestId: 1\r\nPath: turn.start\r\n\r\n{}",
            "X-RequestId: 1\r\nPath: speech.startDetected\r\n\r\n{}", b"\x00\x00"]
    if isinstance(script, dict):
        msgs.append(phrase_msg(script))
    else:
        for i, text in enumerate([script] if isinstance(script, str) else script):
            if text:
                msgs.append(phrase_msg({"RecognitionStatus": "Success", "DisplayText": text,
                                        "NBest": [{"Confidence": 0.7 - i / 10, "Display": text}]}))
            else:
                msgs.append(phrase_msg({"RecognitionStatus": "InitialSilenceTimeout"}))
    msgs.append(phrase_msg({"RecognitionStatus": "EndOfDictation"}))  # as the service ends every turn
    msgs.append("X-RequestId: 1\r\nPath: turn.end\r\n\r\n{}")
    return msgs


class FakeSocket:
    def __init__(self, script, during=None):
        self.script, self.during, self.sent = script, during, []
        self.hang_on_close = isinstance(script, HangOnClose)

    async def __aenter__(self):
        if isinstance(self.script, BaseException):
            raise self.script
        self.inbox = [] if self.script in (HANG, CLOSED) else answers(
            self.script.script if self.hang_on_close else self.script)
        return self

    async def __aexit__(self, *exc):
        if self.hang_on_close:
            await asyncio.Event().wait()  # the close handshake never finishes
        return False

    async def send(self, message):
        self.sent.append(message)

    async def recv(self):
        if self.during:  # something else happens while the clip is being transcribed
            self.during()
            self.during = None
        if self.script is HANG:
            await asyncio.Event().wait()  # connected, but never answers
        if self.script is CLOSED:
            raise websockets.exceptions.ConnectionClosedError(None, None)
        return self.inbox.pop(0)


HANG, CLOSED = object(), object()  # scripts: a service that never answers, or drops the socket


class HangOnClose:
    """A script whose answer arrives but whose socket never closes."""

    def __init__(self, script):
        self.script = script


class SlowClose:
    """A socket that never answers and whose close takes ``seconds`` even when cancelled.

    ``on_abort=True``: like a real socket, dropping the transport ends the close at once."""

    def __init__(self, seconds, on_abort=False):
        self.seconds, self.on_abort, self.aborted, self.sent = seconds, on_abort, False, []
        self.dropped = asyncio.Event()
        self.transport = self

    def abort(self):
        self.aborted = True
        if self.on_abort:
            self.dropped.set()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        end = time.monotonic() + self.seconds
        while time.monotonic() < end and not self.dropped.is_set():
            try:
                await asyncio.wait_for(self.dropped.wait(), end - time.monotonic())
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass  # a stubborn close handshake: cancelling doesn't end it
        return False

    async def send(self, message):
        self.sent.append(message)

    async def recv(self):
        await asyncio.Event().wait()


class FakeSpeech:
    """Each call (one websocket) gets the next script: a transcript or an exception to fail with."""

    def __init__(self, *scripts, during=None):
        self.scripts, self.during, self.calls = list(scripts), during, []

    def __call__(self, url, additional_headers=None, open_timeout=None, close_timeout=None):
        sock = FakeSocket(self.scripts.pop(0) if self.scripts else "", self.during)
        self.during = None
        self.calls.append({"url": url, "headers": additional_headers, "sock": sock})
        return sock


def http_error(code, retry_after=None):
    """An HTTP error; ``retry_after`` a value, or a list of them for a repeated header."""
    headers = websockets.datastructures.Headers()
    for value in (retry_after if isinstance(retry_after, list) else [retry_after]):
        if value is not None:
            headers["Retry-After"] = str(value)  # Headers adds: a second one repeats the header
    return websockets.exceptions.InvalidStatus(websockets.http11.Response(code, "Nope", headers))


class FakeClock:
    """Sleeps take no time but count, on top of the real time that passes."""

    def __init__(self):
        self.sleeps = []
        self.start = time.monotonic()

    def sleep(self, seconds):
        self.sleeps.append(seconds)

    def now(self):
        return time.monotonic() - self.start + sum(self.sleeps)


class _Fast:
    def setUp(self):
        super().setUp()
        self.clock = FakeClock()
        p = patch.object(ai_review, "clock", self.clock)
        p.start()
        self.addCleanup(p.stop)


def index_path():
    return dataset.root() / "index.sqlite3"


def raw(sql, args=()):
    """Write to the index behind dataset's back (as another process or an older release would)."""
    db = sqlite3.connect(str(index_path()))
    try:
        with db:
            db.execute(sql, args)
    finally:
        db.close()


def reopen():
    """The next process to open the index (it migrates again)."""
    dataset._migrated.clear()


def v1_verdict(clip_id, label, decision=dataset.AI_APPLIED, heard="Hey Jennifer", wake=0,
               source="ai"):
    """An AI verdict as 0.3.0b11 left it (no ai_version)."""
    raw("UPDATE clips SET label = ?, label_source = ?, labelled_at = CASE WHEN ? IS NULL THEN NULL "
        "ELSE '2026-12-01T00:00:00+00:00' END, ai_wake = ?, ai_confidence = 0.97, ai_heard = ?, "
        "ai_intelligible = 1, ai_model = 'gpt-realtime-2.1', ai_at = '2026-12-01T00:00:00+00:00', "
        "ai_decision = ?, ai_version = NULL WHERE id = ?",
        (label, source if label else None, label, wake, heard, decision, clip_id))


# The 0.3.0b11 writers, verbatim: an older release after a rollback.
B11_SET_AI_VERDICT = (
    "UPDATE clips SET ai_wake = ?, ai_confidence = ?, ai_heard = ?, "
    "ai_intelligible = ?, ai_model = ?, ai_at = ?, ai_error = NULL, "
    "ai_decision = CASE WHEN label IS NULL THEN ? ELSE ? END, "
    "labelled_at = CASE WHEN label IS NULL AND ? IS NOT NULL THEN ? ELSE labelled_at END, "
    "label_source = CASE WHEN label IS NULL AND ? IS NOT NULL THEN 'ai' ELSE label_source END, "
    "label = CASE WHEN label IS NULL THEN ? ELSE label END "
    "WHERE id = ?")
B11_SET_AI_ERROR = ("UPDATE clips SET ai_decision = ?, ai_error = ?, ai_model = ?, ai_at = ? "
                    "WHERE id = ? AND label IS NULL")


def b11_verdict(clip_id, label="false", decision="applied"):
    at = "2026-12-05T00:00:00+00:00"
    raw(B11_SET_AI_VERDICT, (0, 0.97, "Hey Jennifer", 1, "gpt-realtime-2.1", at, decision, "skipped",
                             label, at, label, label, clip_id))


def b11_error(clip_id):
    raw(B11_SET_AI_ERROR, ("error", "boom", "gpt-realtime-2.1", "2026-12-05T00:00:00+00:00", clip_id))


class DecideTests(SimpleTestCase):
    def decide(self, heard, loud=True, **kw):
        return ai_review.decide(heard, phrase="Hey Juniper", loud=loud, **kw)

    def test_the_wake_phrase(self):
        for heard in ("Hey, Juniper.", "hey juniper what's the weather", "Okay. Hey Juniper!"):
            self.assertEqual(self.decide(heard), ("true", None), heard)
        self.assertEqual(self.decide("Hey, Juniper.", loud=False), (None, ai_review.QUIET))

    def test_near_misses_go_to_an_admin(self):
        """The class of bug: "Hey Jennifer" became a negative label and taught the model to miss real wakes."""
        for heard in ("Hey, Jennifer.", "Hey, Jupiter.", "Juniper", "hey junipers", "Hey Jenny, Piper."):
            for loud in (True, False):
                self.assertEqual(self.decide(heard, loud=loud, score=0.4), (None, ai_review.CLOSE), heard)

    def test_a_greeting_and_a_name_that_starts_like_the_wake_word_goes_to_an_admin(self):
        """Spelled too differently for the similarity test, but still probably the wake word misheard."""
        for heard in ("Hey Junebug.", "Hey, Juno.", "Hi Jen.", "Okay, Jude, turn it up.", "Hello, Joan?",
                      "So hey, Jake."):
            self.assertEqual(self.decide(heard, score=0.3, fired=False, user_turns=0), (None, ai_review.CLOSE),
                             heard)

    def test_the_greeting_check_uses_the_clips_own_wake_phrase(self):
        decide = ai_review.decide
        self.assertEqual(decide("Hey Jamie.", phrase="Hey Jarvis", loud=True, score=0.3), (None, ai_review.CLOSE))
        self.assertEqual(decide("Hey Mike.", phrase="Hey Mycroft", loud=True, score=0.3), (None, ai_review.CLOSE))
        self.assertEqual(decide("Hey Jamie.", phrase="Hey Mycroft", loud=True, score=0.3), ("false", None))
        self.assertEqual(decide("Hey Alex.", phrase="Alexa", loud=True, score=0.3), (None, ai_review.CLOSE))
        self.assertEqual(decide("Hey Andy.", phrase="Alexa", loud=True, score=0.3), ("false", None))

    def test_clean_negatives_are_still_labelled(self):
        for heard in ("Thirty outside.", "Can you pass the salt?", "Hey, how are you?", "Hey Google.",
                      "OK, see you tomorrow.", "Jump in the car."):
            self.assertEqual(self.decide(heard, score=0.3, fired=False, user_turns=0), ("false", None), heard)

    def test_a_clip_with_sound_and_no_words_is_not_trusted_as_a_false_wake(self):
        """The class of bug: "no audio" about a clip with clear speech was trusted and labelled false."""
        for heard in ("", " ", "...", "?"):
            # False only when everything else says so: a low score, no wake, no conversation.
            self.assertEqual(self.decide(heard, fired=False, score=0.3, user_turns=None), ("false", None), heard)
            self.assertEqual(self.decide(heard, fired=False, score=0.49, user_turns=0), ("false", None), heard)

    def test_sound_and_no_words_with_a_score_of_half_or_more(self):
        for score in (0.5, 0.7, 0.89):
            self.assertEqual(self.decide("", score=score), (None, ai_review.NO_WORDS), score)

    def test_sound_and_no_words_without_a_score(self):
        self.assertEqual(self.decide("", score=None), (None, ai_review.NO_WORDS))

    def test_sound_and_no_words_that_woke_the_assistant(self):
        self.assertEqual(self.decide("", fired=True, score=0.3, user_turns=0), (None, ai_review.NO_WORDS))
        self.assertEqual(self.decide("", fired=True, score=0.3, user_turns=None), (None, ai_review.NO_WORDS))

    def test_sound_and_no_words_with_a_conversation_after(self):
        self.assertEqual(self.decide("", fired=False, score=0.3, user_turns=1), (None, ai_review.NO_WORDS))
        self.assertEqual(self.decide("", fired=True, score=0.3, user_turns=2), (None, ai_review.DETECTOR))

    def test_the_detector(self):
        self.assertEqual(self.decide("", score=0.97), (None, ai_review.DETECTOR))
        self.assertEqual(self.decide("Thirty outside.", score=0.95), (None, ai_review.DETECTOR))
        self.assertEqual(self.decide("Thirty outside.", fired=True, user_turns=2), (None, ai_review.DETECTOR))
        self.assertEqual(self.decide("", loud=False, fired=True, user_turns=1), (None, ai_review.DETECTOR))

    def test_false_wakes(self):
        self.assertEqual(self.decide("30 outside.", score=0.6), ("false", None))
        self.assertEqual(self.decide("Can you pass the salt?", fired=True, user_turns=0), ("false", None))
        self.assertEqual(self.decide("", loud=False, score=0.49), ("false", None))  # near silence, nothing for it
        self.assertEqual(self.decide("", loud=False, score=0.5), (None, ai_review.NO_WORDS))

    def test_no_words_in_a_quiet_clip_that_woke_the_assistant(self):
        """f382dc8f: score 0.70, woke the assistant, nothing heard in a quiet clip: b12 labelled it false."""
        for loud in (True, False):
            self.assertEqual(self.decide("", loud=loud, fired=True, score=0.704, user_turns=0),
                             (None, ai_review.NO_WORDS), loud)
            self.assertEqual(self.decide("", loud=loud, fired=True, score=0.3, user_turns=None),
                             (None, ai_review.NO_WORDS), loud)
            self.assertEqual(self.decide("", loud=loud, fired=False, score=0.3, user_turns=1),
                             (None, ai_review.NO_WORDS), loud)
            self.assertEqual(self.decide("", loud=loud, fired=False, score=None), (None, ai_review.NO_WORDS), loud)
            self.assertEqual(self.decide("", loud=loud, fired=False, score=0.49, user_turns=0), ("false", None), loud)

    def test_an_other_guess_that_is_the_wake_word_keeps_a_clip_from_a_negative(self):
        for alternates in (("Hey Juniper",), ("hey", "hey jennifer"), ("Hey Junebug",)):
            self.assertEqual(self.decide("", score=0.3, alternates=alternates), (None, ai_review.CLOSE), alternates)
            self.assertEqual(self.decide("Thirty outside.", score=0.3, alternates=alternates),
                             (None, ai_review.CLOSE), alternates)
        for alternates in ((), ("hey cortana", "hey"), ("OK", "the", "m", "hey"), ("39", "38 outside")):
            self.assertEqual(self.decide("", score=0.3, alternates=alternates), ("false", None), alternates)
            self.assertEqual(self.decide("Thirty outside.", score=0.3, alternates=alternates), ("false", None))
        # A true wake stays one, whatever the other guesses.
        self.assertEqual(self.decide("Hey, Juniper.", alternates=("hey cortana",)), ("true", None))

    def test_other_wake_words(self):
        self.assertEqual(ai_review.decide("Hey Jarvis.", phrase="Hey Jarvis", loud=True), ("true", None))
        # Another wake phrase that starts like this one goes to an admin too (the greeting check is generous).
        self.assertEqual(ai_review.decide("Hey, Juniper.", phrase="Hey Jarvis", loud=True, score=0.5),
                         (None, ai_review.CLOSE))
        self.assertEqual(ai_review.decide("Hey, Mycroft.", phrase="Hey Jarvis", loud=True, score=0.5),
                         ("false", None))
        self.assertEqual(ai_review.decide("Alexis", phrase="Alexa", loud=True), (None, ai_review.CLOSE))

    def test_phrase_list(self):
        self.assertEqual(ai_review.phrases("Hey Juniper"), ["Hey Juniper", "Juniper"])
        self.assertEqual(ai_review.phrases("Alexa"), ["Alexa"])


class LoudnessTests(SimpleTestCase):
    def test_levels(self):
        self.assertEqual(ai_review.loudness_dbfs(SILENT), float("-inf"))
        self.assertEqual(ai_review.loudness_dbfs([]), float("-inf"))
        self.assertGreater(ai_review.loudness_dbfs(LOUD), ai_review.LOUD_DBFS)
        self.assertLess(ai_review.loudness_dbfs(QUIET), ai_review.LOUD_DBFS)
        # A short loud word in a quiet clip counts: the loudest 100 ms.
        word = SILENT.copy()
        word[8000:9600] = LOUD[:1600]
        self.assertGreater(ai_review.loudness_dbfs(word), ai_review.LOUD_DBFS)


class ProtocolTests(SimpleTestCase):
    def call(self, script, hints=("Hey Juniper", "Juniper"), wav=None):
        speech = FakeSpeech(script)
        wav = wav or clips.wav_bytes(LOUD)
        out = asyncio.run(ai_review.transcribe(wav, "s3cret", "westus3", hints, speech))
        return out, speech.calls[0]

    def test_the_live_inventory_is_complete(self):
        """Every one of the 28 recorded calls is in one shape, and every shape has a verbatim fixture."""
        clips_ = [c for shape in speech_live.INVENTORY.values() for c in shape[0].split()]
        self.assertEqual((len(clips_), len(set(clips_))), (28, 28))
        covered = {shape for shape, _ in speech_live.LIVE.values()}
        self.assertEqual(covered, set(speech_live.INVENTORY))

        def has(entry):
            return "".join(k[0] for k in ai_review.TRANSCRIPT_FIELDS if ai_review.words(entry[k])) or "-"

        for clip_id, (shape, messages) in speech_live.LIVE.items():
            with self.subTest(clip_id):
                listed, paths, status, best, guesses = speech_live.INVENTORY[shape]
                self.assertIn(clip_id.split("-")[1], listed.split())
                self.assertEqual(tuple(p for p, _ in messages), paths)
                first, last = [json.loads(b) for p, b in messages if p == "speech.phrase"]
                self.assertEqual(last["RecognitionStatus"], "EndOfDictation")
                for entry in first["NBest"]:
                    self.assertEqual(set(entry), {"Confidence", *ai_review.TRANSCRIPT_FIELDS})
                    self.assertEqual(entry["MaskedITN"], "")
                self.assertEqual((first["RecognitionStatus"], has(first["NBest"][0]),
                                  [has(e) for e in first["NBest"][1:]]), (status, best, guesses))

    def test_every_recorded_live_call_parses(self):
        """The protocol rules hold for what the service really sends, replayed message by message."""
        self.assertEqual(set(LIVE_READS), set(speech_live.LIVE))
        for clip_id, (text, confidence, alternates) in LIVE_READS.items():
            with self.subTest(clip_id):
                parsed = ai_review._phrase(json.dumps(live_result(clip_id)))
                self.assertEqual((tuple(parsed), parsed.alternates), ((text, confidence), alternates))
                out = self.call(live_messages(clip_id))[0]
                self.assertEqual((tuple(out), out.alternates), ((text, confidence), alternates))

    def test_every_form_of_an_other_guess_is_kept(self):
        for field in ai_review.TRANSCRIPT_FIELDS:
            with self.subTest(field):
                guess = {"Confidence": 0.04, "Display": "", "Lexical": "", "ITN": "", "MaskedITN": "",
                         field: "hey juniper"}
                parsed = ai_review._phrase(json.dumps(dict(live_result("20261201T020032-f382dc8f"),
                                                           NBest=[live_result("20261201T020032-f382dc8f")
                                                                  ["NBest"][0], guess])))
                self.assertEqual((tuple(parsed), parsed.alternates), (("", None), ("hey juniper",)))

    def test_what_is_sent(self):
        wav = clips.wav_bytes(LOUD)
        _, call = self.call("Hey, Juniper.", wav=wav)
        self.assertTrue(call["url"].startswith("wss://westus3.stt.speech.microsoft.com/"))
        self.assertIn("language=en-US", call["url"])
        self.assertEqual(call["headers"]["Ocp-Apim-Subscription-Key"], "s3cret")
        sent = call["sock"].sent
        texts = [m for m in sent if isinstance(m, str)]
        self.assertEqual([ai_review._parse(m)[0] for m in texts], ["speech.config", "speech.context"])
        context = json.loads(ai_review._parse(texts[1])[1])
        self.assertEqual([i["Text"] for i in context["dgi"]["Groups"][0]["Items"]], ["Hey Juniper", "Juniper"])
        audio = [m for m in sent if isinstance(m, bytes)]
        bodies = []
        for m in audio:
            n = int.from_bytes(m[:2], "big")
            self.assertIn(b"Path: audio", m[2:2 + n])
            bodies.append(m[2 + n:])
        self.assertEqual(b"".join(bodies), wav)  # the whole WAV, header first
        self.assertTrue(bodies[0].startswith(b"RIFF"))
        self.assertEqual(bodies[-1], b"")  # the end of the audio

    def test_no_hints_no_context(self):
        _, call = self.call("hello", hints=())
        self.assertEqual([ai_review._parse(m)[0] for m in call["sock"].sent if isinstance(m, str)],
                         ["speech.config"])

    def test_results(self):
        self.assertEqual(self.call("Hey, Juniper.")[0], ("Hey, Juniper.", 0.7))
        self.assertEqual(self.call(["Hey, Juniper.", "What's the weather?"])[0],
                         ("Hey, Juniper. What's the weather?", 0.6))
        self.assertEqual(self.call("")[0], ("", None))
        self.assertEqual(self.call({"RecognitionStatus": "NoMatch"})[0], ("", None))
        # What the service sent in a live check (format=detailed): a result, then the end-of-audio marker.
        live = Raw((TURN_START, phrase_msg({
            "Id": "52d6", "RecognitionStatus": "Success", "Offset": 700000, "Duration": 11600000, "Channel": 0,
            "DisplayText": "Hey, Jarvis.",
            "NBest": [{"Confidence": 0.8687811, "Lexical": "Hey Jarvis", "ITN": "Hey Jarvis", "MaskedITN": "",
                       "Display": "Hey, Jarvis."}]}),
            phrase_msg({"Id": "8011", "RecognitionStatus": "EndOfDictation", "Offset": 19800000, "Duration": 0,
                        "Channel": 0}), TURN_END))
        self.assertEqual(self.call(live)[0], ("Hey, Jarvis.", 0.8687811))
        silence = Raw((TURN_START, phrase_msg({
            "Id": "6fa6", "RecognitionStatus": "InitialSilenceTimeout", "Offset": 0, "Duration": 30000000,
            "Channel": 0, "DisplayText": "",
            "NBest": [{"Confidence": 0.0, "Lexical": "", "ITN": "", "MaskedITN": "", "Display": ""}]}),
            phrase_msg({"Id": "f9df", "RecognitionStatus": "EndOfDictation", "Offset": 30000000, "Duration": 0,
                        "Channel": 0}), TURN_END))
        self.assertEqual(self.call(silence)[0], ("", None))

    def test_a_failed_recognition_is_an_error_not_silence(self):
        with self.assertRaisesRegex(ai_review.ReviewError, "BadRequest"):
            self.call({"RecognitionStatus": "BadRequest"})

    def test_a_turn_without_a_result_is_an_error_not_silence(self):
        """Fail closed: only an explicit NoMatch/InitialSilenceTimeout (or a Success result) is "no words"."""
        with self.assertRaisesRegex(ai_review.ReviewError, "without a result"):
            self.call(BARE_TURN)
        with self.assertRaisesRegex(ai_review.ReviewError, "without a result"):  # other messages aren't results
            self.call(Raw((TURN_START, "Path: speech.hypothesis\r\n\r\n{\"Text\": \"hey\"}", b"\x00", TURN_END)))
        with self.assertRaisesRegex(ai_review.ReviewError, "without a result"):  # nor is the end-of-audio marker
            self.call(Raw((phrase_msg({"RecognitionStatus": "EndOfDictation"}), TURN_END)))
        self.assertEqual(self.call(Raw((phrase_msg({"RecognitionStatus": "Success", "NBest": [{"Display": ""}]}),
                                        TURN_END)))[0], ("", None))

    def test_malformed_results_are_errors(self):
        for body in MALFORMED:
            with self.assertRaises(ai_review.ReviewError, msg=body):
                self.call(Raw((phrase_msg(body), TURN_END)))

    def test_a_result_without_a_trustworthy_transcript_is_an_error_not_silence(self):
        """A missing or wrong-typed field is never read as an empty transcript."""
        for body in SHAPELESS:
            with self.assertRaises(ai_review.ReviewError, msg=body):
                self.call(Raw((phrase_msg(body), TURN_END)))
        for body in EMPTY:
            self.assertEqual(self.call(Raw((phrase_msg(body), TURN_END)))[0], ("", None), body)
        self.assertEqual(self.call(Raw((phrase_msg({"RecognitionStatus": "Success", "DisplayText": "Hey Juniper."}),
                                        TURN_END)))[0], ("Hey Juniper.", None))

    def test_every_failure_of_a_call_is_a_review_error(self):
        """_call turns whatever the protocol throws up into a ReviewError (one clip's failure, not the run's)."""
        wav = clips.wav_bytes(LOUD)
        for script in [Raw((phrase_msg(b), TURN_END)) for b in MALFORMED] + [
                BARE_TURN, Raw((TURN_START,)), OSError("reset"), RuntimeError("odd"), KeyError("x"),
                http_error(500)]:
            with self.assertRaises(ai_review.ReviewError, msg=repr(script)):
                ai_review._call(wav, "k", "westus3", (), FakeSpeech(script))

    def test_a_service_that_never_answers_or_never_closes_is_bounded(self):
        wav = clips.wav_bytes(LOUD)
        for script in (HANG, HangOnClose("Hey, Juniper.")):
            began = time.monotonic()
            with self.assertRaisesRegex(ai_review.ReviewError, "didn't answer within"):
                ai_review._call(wav, "k", "westus3", (), FakeSpeech(script), timeout=0.3)
            self.assertLess(time.monotonic() - began, 3)
        with self.assertRaisesRegex(ai_review.ReviewError, "ConnectionClosed"):
            ai_review._call(wav, "k", "westus3", (), FakeSpeech(CLOSED))

    def test_a_timed_out_call_does_not_wait_for_a_slow_close(self):
        """A call that never answers and whose close handshake drags on still ends near its deadline."""
        wav = clips.wav_bytes(LOUD)
        with patch.object(ai_review, "TEARDOWN", 0.2):
            for sock, aborts_close in ((SlowClose(5.0), False), (SlowClose(5.0, on_abort=True), True)):
                began = time.monotonic()
                with self.assertRaisesRegex(ai_review.ReviewError, "didn't answer within"):
                    ai_review._call(wav, "k", "westus3", (), lambda *a, **k: sock, timeout=0.2)
                took = time.monotonic() - began
                self.assertTrue(sock.aborted)  # the socket was dropped, not closed politely
                self.assertLess(took, 0.2 + 0.2 + 0.3)  # timeout + teardown, with slack; not 5 s
                if aborts_close:
                    self.assertLess(took, 0.2 + 0.15)

    def test_a_rate_limit_keeps_its_retry_after(self):
        wav = clips.wav_bytes(LOUD)
        for header, want in (("30", 30.0), ("0", 0.0), (None, None), ("Wed, 21 Oct 2026 07:28:00 GMT", 0.0),
                             ("-1", math.inf), ("soon", math.inf), ("nan", math.inf),
                             (["30", "30"], math.inf), (["5", "600"], math.inf)):  # repeated: ambiguous
            with self.assertRaises(ai_review.ReviewError) as caught:
                ai_review._call(wav, "k", "westus3", (), FakeSpeech(http_error(429, header)))
            self.assertEqual(caught.exception.retry_after, want, header)
        future = "Fri, 01 Jan 2100 00:00:00 GMT"  # an HTTP date still to come: wait until then
        with self.assertRaises(ai_review.ReviewError) as caught:
            ai_review._call(wav, "k", "westus3", (), FakeSpeech(http_error(429, future)))
        self.assertGreater(caught.exception.retry_after, 365 * 86400)

    def test_an_odd_retry_after_never_raises(self):
        class Odd:
            def get_all(self, name):
                raise RuntimeError("odd headers")

        class Response:
            headers = Odd()

        class Err(Exception):
            response = Response()

        self.assertEqual(ai_review._retry_after(Err()), math.inf)
        self.assertIsNone(ai_review._retry_after(OSError("no response")))

    def test_the_no_words_rule(self):
        for body, want in RULE_TABLE:
            with self.subTest(body=body):
                if want is None:
                    with self.assertRaises(ai_review.ReviewError):
                        ai_review._phrase(json.dumps(body))
                else:
                    self.assertEqual(ai_review._phrase(json.dumps(body)), want)
                    # and the labeller agrees: "no words" exactly when the transcript has none
                    self.assertEqual(bool(ai_review.words(want[0])), bool(want[0]))

    def test_parse(self):
        self.assertEqual(ai_review._parse("X-RequestId: 1\r\npath:Speech.Phrase\r\n\r\n{\"a\": 1}"),
                         ("speech.phrase", '{"a": 1}'))


class RegionTests(SimpleTestCase):
    def test_region_goes_into_a_host_name(self):
        for value, want in (("westus3", "westus3"), (" EastUS ", "eastus"), ("", "westus3"),
                            ("evil.com/x", "westus3"), ("west us", "westus3"), (None, "westus3")):
            with patch.object(config, "app_setting", return_value=value):
                self.assertEqual(config._region(), want, value)


class _Clips(_Fast, _DataDir):
    def setUp(self):
        super().setUp()
        self.cfg = config.Config(speech_region="westus3")

    def clip(self, clip_id, samples=LOUD, **fields):
        add_row(clip_id, "2026-11-28T15:44:07+00:00", **{"word": "hey_juniper", **fields})
        dataset.wav_path(clip_id).write_bytes(clips.wav_bytes(samples))
        return clip_id

    def review(self, *scripts, clip_id=CLIP, **kw):
        speech = FakeSpeech(*scripts, **kw)
        return ai_review.review_clip(clip_id, self.cfg, "k3y", speech), speech

    def row(self, clip_id=CLIP):
        r = dataset.get(clip_id)
        return r["label"], r["label_source"], r["ai_decision"], r["ai_reason"]


class ReviewTests(_Clips, SimpleTestCase):

    def test_the_clips_b12_failed_are_reviewed(self):
        """c5dec8ce, bf2bded2, 9087b304, fbd71586: "no speech" with other guesses was an error in b12.
        Their recorded calls, replayed (fbd71586's has private speech; it has bf2bded2's shape)."""
        cases = [  # (fields, recorded call, what follows)
            ({"score": 0.684, "fired": 1, "user_turns": 0}, "20261201T022121-c5dec8ce",
             (None, None, "needs_review", ai_review.NO_WORDS)),
            ({"score": 0.616, "fired": 1, "user_turns": 0}, "20261202T033409-bf2bded2",
             (None, None, "needs_review", ai_review.NO_WORDS)),
            ({"score": 0.307, "fired": 0}, "20261202T033409-bf2bded2", ("false", "ai", "applied", None)),
            ({"score": 0.734, "fired": 1, "user_turns": 2}, "20261202T033409-bf2bded2",
             (None, None, "needs_review", ai_review.DETECTOR)),
        ]
        for i, (fields, recorded, want) in enumerate(cases):
            clip_id = self.clip(f"2026112{i}T000000-0000000{i}", **fields)
            decision, speech = self.review(live_messages(recorded), clip_id=clip_id)
            self.assertEqual((self.row(clip_id), len(speech.calls)), (want, 1), clip_id)
            self.assertEqual(dataset.get(clip_id)["ai_heard"], "")

    def test_a_quiet_clip_with_no_words_that_woke_the_assistant(self):
        """f382dc8f: score 0.704, fired, nobody spoke after, a quiet clip Speech heard nothing in.
        b12 labelled it false (its no-words check only looked at loud clips)."""
        self.clip(CLIP, QUIET, score=0.704, fired=1, user_turns=0)
        self.review(live_messages("20261201T020032-f382dc8f"))
        self.assertEqual(self.row(), (None, None, "needs_review", ai_review.NO_WORDS))
        self.assertEqual(dataset.folder(dataset.get(CLIP)), "unlabelled")

    def test_the_wake_word_in_any_form_of_an_other_guess_stops_a_negative(self):
        """The reviewer's case: the wake phrase only in an other guess's Lexical, on a loud, low-score clip
        that didn't wake the assistant. Each form, under no speech and under other words."""
        for i, field in enumerate(ai_review.TRANSCRIPT_FIELDS):
            for j, recorded in enumerate(("20261201T020032-f382dc8f", "20261201T030250-a0cf7bf6")):
                with self.subTest(field=field, recorded=recorded):
                    clip_id = self.clip(f"2026112{i}T00000{j}-000000{i}{j}", score=0.3)
                    guess = {"Confidence": 0.04, "Display": "", "Lexical": "", "ITN": "", "MaskedITN": "",
                             field: "hey jennifer" if j else "hey juniper"}
                    self.review(live_with_guesses(recorded, guess), clip_id=clip_id)
                    self.assertEqual(self.row(clip_id), (None, None, "needs_review", ai_review.CLOSE))
                    r = dataset.get(clip_id)  # the guess is not what was heard, nor a wake
                    self.assertEqual((r["ai_heard"], r["ai_wake"]), ("30 outside." if j else "", 0))
                    self.assertEqual(dataset.folder(r), "unlabelled")

    def test_other_guesses_that_arent_the_wake_word_change_nothing(self):
        """Control: the recorded guesses ("hey cortana", "OK", "thirty nine"...) leave a negative a negative."""
        for i, recorded in enumerate(("20261201T022121-c5dec8ce", "20261202T033409-bf2bded2",
                                      "20261204T222848-fcb58ad1", "20261201T030250-a0cf7bf6")):
            with self.subTest(recorded):
                clip_id = self.clip(f"2026112{i}T000000-0000000{i}", score=0.3)
                self.review(live_messages(recorded), clip_id=clip_id)
                self.assertEqual(self.row(clip_id), ("false", "ai", "applied", None))

    def test_an_other_guess_never_makes_or_changes_a_decision_otherwise(self):
        wake = {"Confidence": 0.3, "Display": "Hey Juniper", "Lexical": "hey juniper", "ITN": "hey juniper",
                "MaskedITN": ""}
        cases = [  # (fields, recorded call, what follows)
            ({"score": 0.95, "fired": 1, "user_turns": 2}, "20261201T020032-f382dc8f",  # never a true wake
             (None, None, "needs_review", ai_review.DETECTOR)),
            ({"score": 0.704, "fired": 1, "user_turns": 0}, "20261201T020032-f382dc8f",
             (None, None, "needs_review", ai_review.NO_WORDS)),
            ({"score": 0.825, "fired": 1, "user_turns": 1}, "20261204T021700-18de45fd",
             (None, None, "needs_review", ai_review.CLOSE)),
            ({"score": 0.974, "fired": 1, "user_turns": 1}, "20261201T032028-aac0ae3d", ("true", "ai", "applied", None)),
        ]
        for i, (fields, recorded, want) in enumerate(cases):
            with self.subTest(recorded):
                clip_id = self.clip(f"2026112{i}T000000-0000000{i}", **fields)
                self.review(live_with_guesses(recorded, wake), clip_id=clip_id)
                self.assertEqual(self.row(clip_id), want)
                self.assertEqual(dataset.get(clip_id)["ai_wake"], int(want[0] == "true"))
    def test_a_wake(self):
        """aac0ae3d: a clear "Hey Juniper" that the realtime model called "no audio"."""
        self.clip(CLIP, fired=1, score=0.974, user_turns=2)
        decision, speech = self.review("Hey, Juniper.")
        self.assertEqual(decision, dataset.AI_APPLIED)
        self.assertEqual(self.row(), ("true", "ai", "applied", None))
        r = dataset.get(CLIP)
        self.assertEqual((r["ai_heard"], r["ai_wake"], r["ai_model"], r["ai_version"]),
                         ("Hey, Juniper.", 1, ai_review.MODEL, dataset.AI_VERSION))
        self.assertEqual(len(speech.calls), 1)

    def test_a_loud_clip_with_an_empty_transcript_is_not_trusted(self):
        for i, script in enumerate(("", {"RecognitionStatus": "NoMatch"},
                                    {"RecognitionStatus": "InitialSilenceTimeout"})):
            clip_id = self.clip(f"2026112{i}T000000-0000000{i}", score=0.6)
            decision, speech = self.review(script, clip_id=clip_id)
            self.assertEqual(self.row(clip_id), (None, None, "needs_review", ai_review.NO_WORDS), script)
            self.assertEqual(dataset.folder(dataset.get(clip_id)), "unlabelled")
            self.assertEqual(len(speech.calls), 1)  # not asked again either: the transcript is final
        self.assertEqual(self.clock.sleeps, [])

    def test_a_loud_clip_with_no_words_and_nothing_else_for_it(self):
        low = self.clip("20261120T000000-00000001", score=0.3)  # low score, no wake, no conversation
        woke = self.clip("20261121T000000-00000002", score=0.3, fired=1, user_turns=0)
        self.review("", clip_id=low)
        self.review("", clip_id=woke)
        self.assertEqual(self.row(low), ("false", "ai", "applied", None))
        self.assertEqual(self.row(woke), (None, None, "needs_review", ai_review.NO_WORDS))

    def test_a_silent_clip_is_a_false_wake(self):
        self.clip(CLIP, SILENT, score=0.4)
        self.review("")
        self.assertEqual(self.row(), ("false", "ai", "applied", None))

    def test_a_near_miss_needs_an_admin(self):
        """84d01a5b: "Hey Jennifer" at a detector score of 0.97 was labelled false."""
        self.clip(CLIP, fired=1, score=0.97, user_turns=1)
        self.review("Hey, Jennifer.")
        self.assertEqual(self.row(), (None, None, "needs_review", ai_review.CLOSE))
        self.clip("20261129T000000-18de45fd", score=0.6)
        self.review("Hey, Jupiter.", clip_id="20261129T000000-18de45fd")
        self.assertEqual(self.row("20261129T000000-18de45fd"), (None, None, "needs_review", ai_review.CLOSE))

    def test_one_call_per_clip(self):
        ids = [self.clip(f"2026112{i}T000000-0000000{i}", samples, score=score)
               for i, (samples, score) in enumerate(((LOUD, 0.4), (LOUD, 0.4), (LOUD, 0.6), (SILENT, 0.4),
                                                     (QUIET, 0.4)))]
        speech = FakeSpeech("Hey, Juniper.", "30 outside.", "", "", "Hey Juniper")
        stats = {}
        tally = ai_review.run(ids, self.cfg, "k", speech, pause=0, stats=stats)
        self.assertEqual((len(speech.calls), stats["calls"]), (5, 5))
        self.assertEqual(tally, {"done": 5, "applied": 3, "needs_review": 2, "errors": 0})
        self.assertEqual([self.row(i)[0::2] for i in ids],
                         [("true", "applied"), ("false", "applied"), (None, "needs_review"),
                          ("false", "applied"), (None, "needs_review")])
        self.assertEqual(dataset.get(ids[4])["ai_reason"], ai_review.QUIET)
        self.assertEqual(dataset.to_review(), [])
        self.assertEqual(self.clock.sleeps, [])

    def test_a_bare_turn_end_is_an_error_with_no_label(self):
        self.clip(CLIP, score=0.3)  # would be a false wake if the turn were taken as "no words"
        decision, speech = self.review(BARE_TURN, BARE_TURN, BARE_TURN)
        self.assertEqual(decision, dataset.AI_ERROR)
        self.assertEqual(len(speech.calls), 1 + len(ai_review.RETRY_WAITS))
        r = dataset.get(CLIP)
        self.assertEqual((r["label"], r["ai_decision"], r["ai_version"]), (None, "error", None))
        self.assertRegex(r["ai_error"], r"^kind=unexpected connection=[0-9A-F]{32} url=wss://")  # for support
        self.assertIn(CLIP, dataset.to_review())

    def test_a_malformed_result_is_one_clips_error_and_the_run_goes_on(self):
        ids = [self.clip(f"2026112{i}T000000-0000000{i}", score=0.3) for i in range(3)]
        bad = Raw((phrase_msg('{"RecognitionStatus": "Success", "NBest": ["x"]}'), TURN_END))
        speech = FakeSpeech(bad, bad, bad, "Hey, Juniper.", "30 outside.")
        tally = ai_review.run(ids, self.cfg, "k", speech, pause=0)
        self.assertEqual(tally, {"done": 3, "applied": 2, "needs_review": 0, "errors": 1})
        self.assertEqual([self.row(i)[0::2] for i in ids], [(None, "error"), ("true", "applied"),
                                                             ("false", "applied")])
        self.assertTrue(dataset.get(ids[0])["ai_error"].startswith("kind=unexpected "))  # for support
        self.assertEqual(dataset.get(ids[0])["ai_error_kind"], ai_review.UNEXPECTED)
        status = ai_review.status()  # one error, shown, but the run went on
        self.assertEqual((status["stop_kind"], status["kinds"]), (None, {ai_review.UNEXPECTED: 1}))
        self.assertEqual(status["message"]["error"]["heading"], "1 clip not checked: Azure Speech's answer couldn't be read.")

    def test_malformed_results_still_stop_a_run_after_errors_in_a_row(self):
        ids = [self.clip(f"2026112{i}T000000-0000000{i}") for i in range(5)]
        speech = FakeSpeech(*[Raw((phrase_msg("not json"), TURN_END))] * 20)
        tally = ai_review.run(ids, self.cfg, "k", speech, pause=0)
        self.assertEqual((tally["errors"], tally["done"]), (ai_review.MAX_ERRORS_IN_A_ROW, ai_review.MAX_ERRORS_IN_A_ROW))
        self.assertEqual(ai_review.status()["stop_kind"], ai_review.UNEXPECTED)

    def test_only_failed_calls_are_repeated(self):
        self.clip(CLIP)
        decision, speech = self.review(OSError("reset"), http_error(429), "Hey Juniper")
        self.assertEqual(decision, dataset.AI_APPLIED)
        self.assertEqual(len(speech.calls), 3)
        self.assertEqual(self.clock.sleeps, list(ai_review.RETRY_WAITS))

    def test_results_without_a_trustworthy_transcript_are_never_labelled(self):
        """A loud, low-score clip would be a false wake on "no words": a shapeless result must not get there."""
        for i, body in enumerate(SHAPELESS):
            clip_id = self.clip(f"201{i:02d}101T000000-0000{i:04d}", score=0.3)
            bad = Raw((phrase_msg(body), TURN_END))
            decision, speech = self.review(bad, bad, bad, "never", clip_id=clip_id)
            self.assertEqual((decision, len(speech.calls)), (dataset.AI_ERROR, 1 + len(ai_review.RETRY_WAITS)), body)
            r = dataset.get(clip_id)
            self.assertEqual((r["label"], r["label_source"], r["ai_decision"], r["ai_version"]),
                             (None, None, "error", None), body)
            self.assertIn(clip_id, dataset.to_review())
        for i, body in enumerate(EMPTY):  # an explicit "no words" is a result
            clip_id = self.clip(f"202{i:02d}101T000000-0000{i:04d}", score=0.3)
            decision, speech = self.review(Raw((phrase_msg(body), TURN_END)), clip_id=clip_id)
            self.assertEqual((decision, len(speech.calls), self.row(clip_id)[0]), (dataset.AI_APPLIED, 1, "false"),
                             body)

    def test_a_rate_limit_waits_as_long_as_azure_asks(self):
        self.clip(CLIP)
        decision, speech = self.review(http_error(429, 30), OSError("reset"), "Hey Juniper")
        self.assertEqual((decision, len(speech.calls)), (dataset.AI_APPLIED, 3))
        self.assertEqual(self.clock.sleeps, [30.0, ai_review.RETRY_WAITS[1]])

    def test_a_rate_limit_longer_than_a_clip_may_take_stops_the_run(self):
        ids = [self.clip(f"2026112{i}T000000-0000000{i}") for i in range(3)]
        speech = FakeSpeech(http_error(429, 600), "Hey Juniper", "Hey Juniper")
        tally = ai_review.run(ids, self.cfg, "k", speech, pause=0)
        self.assertEqual((len(speech.calls), self.clock.sleeps), (1, []))  # no 10-minute sleep
        self.assertEqual((tally["done"], tally["errors"]), (1, 0))  # paused on it, not "not checked"
        status = ai_review.status()
        self.assertFalse(status["running"])
        self.assertEqual((status["paused"], status["wait_seconds"], status["not_checked"]), (True, 600, 0))
        self.assertEqual(status["message"], {"notes": [
            "Paused: Azure Speech asked the hub to wait about 10 minutes. Press Review with AI again after that."],
            "error": None, "skipped": [], "key": None})
        self.assertEqual(status["pending"], 3)  # all three wait for the next run, none labelled
        self.assertEqual([self.row(i)[0] for i in ids], [None, None, None])

    def test_a_rate_limit_on_the_last_try_stops_the_run(self):
        """Told to wait on its last allowed try, a clip stops the run: the next clip is not sent."""
        ids = [self.clip(f"2026112{i}T000000-0000000{i}", score=0.3) for i in range(2)]
        later = "Paused: Azure Speech asked the hub to wait. Press Review with AI again later."
        for header, shown in (("600", "Paused: Azure Speech asked the hub to wait about 10 minutes. Press Review "
                                      "with AI again after that."),
                              ("Fri, 01 Jan 2100 00:00:00 GMT", later), ("garbage", later), (["30", "30"], later)):
            with self.subTest(header):
                speech = FakeSpeech(OSError("reset"), OSError("reset"), http_error(429, header), "Hey Juniper")
                tally = ai_review.run(ids, self.cfg, "k", speech, pause=0)
                self.assertEqual(len(speech.calls), 3)  # the second clip never went to Azure
                self.assertEqual(self.clock.sleeps[-2:], list(ai_review.RETRY_WAITS))
                self.assertEqual((tally["done"], tally["errors"]), (1, 0))
                status = ai_review.status()
                self.assertFalse(status["running"])
                self.assertEqual(status["message"]["notes"], [shown])
                self.assertIsNone(status["message"]["error"])
                self.assertEqual([self.row(i)[0] for i in ids], [None, None])

    def test_a_repeated_retry_after_stops_the_run_without_a_crash(self):
        """Two Retry-After headers (websockets raises on .get()): this clip is a retryable error, the next not sent."""
        ids = [self.clip(f"2026112{i}T000000-0000000{i}", score=0.3) for i in range(2)]
        speech = FakeSpeech(http_error(429, ["30", "600"]), "Hey Juniper")
        tally = ai_review.run(ids, self.cfg, "k", speech, pause=0)
        self.assertEqual((len(speech.calls), self.clock.sleeps), (1, []))
        self.assertEqual((tally["done"], tally["errors"]), (1, 0))
        r = dataset.get(ids[0])
        self.assertEqual((r["label"], r["ai_decision"], r["ai_error_kind"]), (None, "error", ai_review.BUSY))
        self.assertIn("kind=busy status=429 class=InvalidStatus", r["ai_error"])
        self.assertEqual(set(ids) & set(dataset.to_review()), set(ids))  # both waiting for the next press
        status = ai_review.status()
        self.assertFalse(status["running"])
        self.assertEqual(status["message"]["notes"],
                         ["Paused: Azure Speech asked the hub to wait. Press Review with AI again later."])

    def test_a_short_retry_after_on_the_last_try_still_stops_the_run(self):
        ids = [self.clip(f"2026112{i}T000000-0000000{i}") for i in range(2)]
        speech = FakeSpeech(OSError("reset"), OSError("reset"), http_error(429, 1), "Hey Juniper")
        ai_review.run(ids, self.cfg, "k", speech, pause=0)
        self.assertEqual(len(speech.calls), 3)
        ids2 = [self.clip("20261130T000000-00000009")]  # without a Retry-After, the run goes on as before
        speech = FakeSpeech(OSError("reset"), OSError("reset"), http_error(429), "Hey Juniper")
        tally = ai_review.run(ids2 + [ids[1]], self.cfg, "k", speech, pause=0)
        self.assertEqual((len(speech.calls), tally["done"]), (4, 2))

    def test_a_service_that_never_answers_is_bounded_per_clip(self):
        self.clip(CLIP)
        with patch.object(ai_review, "CALL_TIMEOUT", 0.2):
            decision, speech = self.review(HANG, HANG, HANG, "never")
        self.assertEqual((decision, len(speech.calls)), (dataset.AI_ERROR, 3))
        self.assertIn("kind=timeout class=TimeoutError", dataset.get(CLIP)["ai_error"])
        self.assertEqual(self.clock.sleeps, list(ai_review.RETRY_WAITS))

    def test_the_clip_budget_includes_the_waits(self):
        self.clip(CLIP)
        with patch.object(ai_review, "CALL_TIMEOUT", 0.2), patch.object(ai_review, "CLIP_BUDGET", 4.0):
            decision, speech = self.review(HangOnClose("Hey Juniper"), HANG, "never")
        # A 0.2 s call that never closes, a 2 s wait, a 0.2 s call; no time for a 5 s wait and a third call.
        self.assertEqual((decision, len(speech.calls), self.clock.sleeps), (dataset.AI_ERROR, 2, [2.0]))
        self.assertIsNone(self.row()[0])

    def test_a_clip_pruned_while_it_is_read_is_skipped(self):
        """The dataset writer can delete a clip between the checks and the read: it is skipped
        (not an error) and the run goes on."""
        ids = [self.clip(f"2026112{i}T000000-0000000{i}", score=0.3) for i in range(2)]
        real = ai_review._read_clip

        def read_clip(path):
            if ids[0] in str(path):
                raise FileNotFoundError(2, "No such file", str(path))
            return real(path)

        speech = FakeSpeech("Hey Juniper")
        with patch.object(ai_review, "_read_clip", read_clip):
            tally = ai_review.run(ids, self.cfg, "k", speech, pause=0)
        self.assertEqual(tally, {"done": 2, "applied": 1, "needs_review": 0, "errors": 0})
        r = dataset.get(ids[0])
        self.assertEqual((r["ai_decision"], r["ai_error_kind"]), (dataset.AI_NO_AUDIO, ai_review.CLIP_GONE))
        self.assertEqual(r["ai_error"], "kind=clip_gone class=FileNotFoundError")
        self.assertEqual(self.row(ids[1])[0], "true")
        status = ai_review.status()
        self.assertFalse(status["running"])
        self.assertEqual(status["skipped"], {ai_review.CLIP_GONE: 1})
        self.assertEqual(status["message"]["skipped"], ["1 clip skipped: its audio is no longer on the hub."])
        other = self.clip("20261130T000000-0000000a")
        denied = PermissionError(13, "denied")
        with patch.object(ai_review, "_read_clip", side_effect=denied):
            self.assertEqual(self.review("Hey Juniper", clip_id=other)[0], dataset.AI_NO_AUDIO)
            self.assertEqual(dataset.get(other)["ai_error_kind"], ai_review.CLIP_DAMAGED)  # there, unreadable
            self.assertIn(other, dataset.to_review())  # a read error isn't cached: the next run tries again
        self.assertEqual(self.review("Hey Juniper", clip_id=other)[0], dataset.AI_APPLIED)  # readable again

    def test_every_call_failed(self):
        self.clip(CLIP)
        decision, speech = self.review(http_error(401), http_error(401), http_error(401), "never")
        self.assertEqual(decision, dataset.AI_ERROR)
        self.assertEqual(len(speech.calls), 1 + len(ai_review.RETRY_WAITS))
        r = dataset.get(CLIP)
        self.assertEqual((r["label"], r["ai_decision"], r["ai_version"]), (None, "error", None))
        self.assertEqual(r["ai_error_kind"], ai_review.KEY)
        self.assertIn("kind=key status=401 class=InvalidStatus", r["ai_error"])  # for support (never shown)
        self.assertNotIn("k3y", r["ai_error"])
        self.assertIn(CLIP, dataset.to_review())  # tried again on the next run

    def test_missing_or_bad_audio(self):
        self.clip(CLIP)
        dataset.wav_path(CLIP).unlink()
        decision, speech = self.review("Hey Juniper")
        self.assertEqual((decision, len(speech.calls)), (dataset.AI_NO_AUDIO, 0))
        self.assertEqual(dataset.get(CLIP)["ai_error_kind"], ai_review.CLIP_GONE)
        self.clip(CLIP)
        dataset.wav_path(CLIP).write_bytes(b"RIFF nope")
        self.assertEqual(self.review("Hey Juniper")[0], dataset.AI_NO_AUDIO)
        self.assertEqual(dataset.get(CLIP)["ai_error_kind"], ai_review.CLIP_DAMAGED)

    def test_human_labels_are_never_touched(self):
        human = self.clip("20261120T000000-00000001", label="false")
        racing = self.clip("20261121T000000-00000002")
        ids = [human, racing]
        # An admin labels the second clip while it is being transcribed.
        speech = FakeSpeech("30 outside.", during=lambda: dataset.set_label(racing, "true"))
        tally = ai_review.run(ids, self.cfg, "k", speech, pause=0)
        self.assertEqual(len(speech.calls), 1)  # the labelled clip isn't sent at all
        self.assertEqual(self.row(human), ("false", "human", None, None))
        self.assertEqual(self.row(racing)[:3], ("true", "human", "skipped"))
        self.assertEqual(tally["applied"], 0)
        self.assertNotIn(human, dataset.to_review())

    def test_a_run_stops_after_errors_in_a_row(self):
        ids = [self.clip(f"2026112{i}T000000-0000000{i}") for i in range(5)]
        speech = FakeSpeech(*[OSError("down")] * 20)
        tally = ai_review.run(ids, self.cfg, "k", speech, pause=0)
        self.assertEqual(tally["errors"], ai_review.MAX_ERRORS_IN_A_ROW)
        self.assertEqual(len(speech.calls), ai_review.MAX_ERRORS_IN_A_ROW * (1 + len(ai_review.RETRY_WAITS)))
        status = ai_review.status()
        self.assertFalse(status["running"])
        self.assertEqual(status["stop_kind"], ai_review.UNREACHABLE)
        self.assertEqual(status["message"]["error"]["heading"], "Stopped: couldn't reach Azure Speech (3 clips not checked).")
        self.assertEqual(status["pending"], 5)

    def test_start(self):
        self.assertEqual(ai_review.start(self.cfg, ""), "no_key")
        self.assertEqual(ai_review.start(self.cfg, "k"), "nothing")
        with patch.object(config, "speech_key", return_value=""):
            self.assertEqual(ai_review.start(self.cfg), "no_key")
        self.clip(CLIP)
        speech = FakeSpeech("Hey Juniper")
        with patch.object(threading.Thread, "start", lambda t: t.run()):
            self.assertEqual(ai_review.start(self.cfg, "k", speech), "started")
        self.assertEqual(self.row(), ("true", "ai", "applied", None))
        self.assertEqual((ai_review.status()["applied"], ai_review.status()["pending"]), (1, 0))


# A raw failure as Azure's SDKs and websockets word it: what the page must never show.
DETAIL = ("ServiceRequestError: Cannot connect to host westus3.stt.speech.microsoft.com:443 "
          "wss://westus3.stt.speech.microsoft.com/speech/recognition/conversation/cognitiveservices/v1 "
          "ConnectionId: 4f1c2d9e8b7a4c3d9e8f7a6b5c4d3e2f")
RAW_TEXT = [  # what raw text looks like (the design's scan)
    r"https?://", r"wss?://", r"(?i)connection\s*id", r"\b[A-Z]\w*(Error|Exception)\b", r"\bHTTP \d{3}\b",
    r"\b[0-9a-f]{32}\b", r"Traceback", r"(?i)errno", r"speech\.microsoft\.com", r"\bstt\b",
]
# A failure of each kind as one clip meets it (a call's failure is tried three times).
FAILURES = {
    ai_review.KEY: [http_error(401)] * 3,
    ai_review.REFUSED: [http_error(403)] * 3,
    ai_review.BUSY: [http_error(429)] * 3,
    ai_review.UNREACHABLE: [OSError(DETAIL)] * 3,
    ai_review.SERVICE: [http_error(503)] * 3,
    ai_review.UNEXPECTED: [RuntimeError(DETAIL)] * 3,
}


def ids_for(n, tag="c"):
    return [f"202611{20 + i // 10}T0000{i % 10}0-{tag}{i:07d}" for i in range(n)]


class ErrorKindTests(_Clips, SimpleTestCase):
    """Every failure gets a kind, and the words shown come from the kind only."""

    def assertKind(self, scripts, kind, decision=dataset.AI_ERROR):
        clip_id = self.clip(CLIP)
        got, _ = self.review(*scripts)
        r = dataset.get(clip_id)
        self.assertEqual((got, r["ai_decision"], r["ai_error_kind"]), (decision, decision, kind))

    def test_each_failure_has_its_kind(self):
        import socket
        import ssl
        cases = [  # (a call's failure, the kind)
            (http_error(401), ai_review.KEY),
            (http_error(403), ai_review.REFUSED),  # F0 out of its monthly allowance (or a key the region refuses)
            (http_error(404), ai_review.UNEXPECTED),
            (http_error(429), ai_review.BUSY),
            (http_error(500), ai_review.SERVICE), (http_error(503), ai_review.SERVICE),
            (socket.gaierror(-2, "Name or service not known"), ai_review.UNREACHABLE),
            (ConnectionRefusedError(111, "Connection refused"), ai_review.UNREACHABLE),
            (ssl.SSLError(1, "CERTIFICATE_VERIFY_FAILED"), ai_review.UNREACHABLE),
            (OSError(DETAIL), ai_review.UNREACHABLE),
            (CLOSED, ai_review.UNREACHABLE),  # the socket dropped mid-call
            (Raw((phrase_msg("not json"), TURN_END)), ai_review.UNEXPECTED),
            (BARE_TURN, ai_review.UNEXPECTED),
            (RuntimeError(DETAIL), ai_review.UNEXPECTED),
            ({"RecognitionStatus": "Forbidden"}, ai_review.REFUSED),  # the SDK: F0 quota used up
            ({"RecognitionStatus": "TooManyRequests"}, ai_review.BUSY),
            ({"RecognitionStatus": "BadRequest"}, ai_review.UNEXPECTED),
            ({"RecognitionStatus": "Error"}, ai_review.SERVICE),
            ({"RecognitionStatus": 7}, ai_review.UNEXPECTED),
        ]
        for script, kind in cases:
            with self.subTest(script=repr(script), kind=kind):
                self.assertKind([script] * 3, kind)

    def test_a_call_that_never_answers_is_a_timeout(self):
        with patch.object(ai_review, "CALL_TIMEOUT", 0.2):
            self.assertKind([HANG] * 3, ai_review.TIMEOUT)
        with patch.object(ai_review, "CLIP_BUDGET", 0.0):  # no time left for even one call
            self.assertKind(["Hey Juniper"], ai_review.TIMEOUT)

    def test_a_clip_with_no_audio_is_skipped(self):
        self.clip(CLIP)
        dataset.wav_path(CLIP).unlink()
        got, speech = self.review("Hey Juniper")
        self.assertEqual((got, dataset.get(CLIP)["ai_error_kind"], speech.calls),
                         (dataset.AI_NO_AUDIO, ai_review.CLIP_GONE, []))
        self.clip(CLIP)
        dataset.wav_path(CLIP).write_bytes(b"RIFF nope")
        got, speech = self.review("Hey Juniper")
        self.assertEqual((got, dataset.get(CLIP)["ai_error_kind"], speech.calls),
                         (dataset.AI_NO_AUDIO, ai_review.CLIP_DAMAGED, []))
        self.clip(CLIP)
        with patch.object(ai_review, "_read_clip", side_effect=FileNotFoundError(2, "gone", DETAIL)):
            self.assertEqual(self.review("Hey Juniper")[0], dataset.AI_NO_AUDIO)
        self.assertEqual(dataset.get(CLIP)["ai_error_kind"], ai_review.CLIP_GONE)

    def test_a_crash_is_its_own_kind(self):
        ids = [self.clip(i) for i in ids_for(2)]
        with patch.object(dataset, "get", side_effect=RuntimeError(DETAIL)), self.assertLogs("voice.ai_review") as logs:
            ai_review.run(ids, self.cfg, "k", FakeSpeech(), pause=0)
        logged = "\n".join(logs.output)
        self.assertIn("kind=crashed class=RuntimeError at ", logged)  # the class and where, for support
        self.assertNotIn(DETAIL, logged)  # never its text
        status = ai_review.status()
        self.assertEqual((status["running"], status["stop_kind"]), (False, ai_review.CRASHED))
        self.assertEqual(status["message"]["error"], {
            "heading": "Stopped: something went wrong in the Voice app.", "lines": [],
            "advice": "Press Review with AI to carry on."})

    def test_the_message_for_one_kind_and_for_several(self):
        run = {"started_at": "2026-12-05T01:00:00+00:00", "kinds": {ai_review.UNREACHABLE: 3},
               "stop_kind": ai_review.UNREACHABLE}
        self.assertEqual(ai_review.describe(run)["error"], {
            "heading": "Stopped: couldn't reach Azure Speech (3 clips not checked).", "lines": [],
            "advice": "Check the hub's internet connection and “Azure Speech region” in Settings → Voice, "
                      "then press Review with AI again."})
        run = {"kinds": {ai_review.KEY: 1}}
        self.assertEqual(ai_review.describe(run)["error"]["heading"],
                         "1 clip not checked: Azure Speech didn't accept the key.")
        run = {"started_at": "s", "kinds": {ai_review.TIMEOUT: 4, ai_review.SERVICE: 2, ai_review.BUSY: 2,
                                            ai_review.UNEXPECTED: 1, ai_review.KEY: 1},
               "skipped": {ai_review.CLIP_GONE: 2, ai_review.CLIP_DAMAGED: 1}}
        m = ai_review.describe(run)
        self.assertEqual(m["error"], {
            "heading": "10 clips not checked:",
            "lines": ["4\u00a0· Azure Speech didn't answer in time", "2\u00a0· Azure Speech was too busy",
                      "2\u00a0· Azure Speech had a problem on its side", "2\u00a0· Other reasons"],
            "advice": "Press Review with AI again. If it keeps happening, check the hub's internet connection."})
        # One kind left over: its own line, not "1 · Other reasons" (four lines at most).
        four = ai_review.describe({"kinds": {ai_review.TIMEOUT: 4, ai_review.SERVICE: 2, ai_review.BUSY: 2,
                                             ai_review.KEY: 1}})
        self.assertEqual(four["error"]["lines"][3], "1\u00a0· Azure Speech didn't accept the key")
        self.assertEqual(len(four["error"]["lines"]), 4)
        for counts in ({ai_review.TIMEOUT: 4, ai_review.SERVICE: 2, ai_review.BUSY: 2, ai_review.UNEXPECTED: 1,
                        ai_review.KEY: 1}, {k: 1 for k in ai_review.KINDS if k not in ai_review.SKIP_KINDS
                                            and k != ai_review.CRASHED}):
            lines = ai_review.describe({"kinds": counts})["error"]["lines"]
            self.assertLessEqual(len(lines), 4)
            # The lines add up to the heading's total: every number counts clips.
            self.assertEqual(sum(int(line.split("\u00a0")[0]) for line in lines), sum(counts.values()))
        self.assertEqual(m["skipped"], ["2 clips skipped: their audio is no longer on the hub.",
                                        "1 clip skipped: its audio file is damaged. Label it yourself under "
                                        "“Unlabelled”."])
        self.assertEqual(ai_review.describe({"skipped": {ai_review.CLIP_DAMAGED: 3}})["skipped"],
                         ["3 clips skipped: their audio files are damaged. Label them yourself under “Unlabelled”."])
        self.assertEqual(m["key"].split("\n")[:2], ["s", "10 clips not checked:"])
        # The key changes with the words (a higher count shows a hidden message again), and per run.
        more = dict(run, kinds=dict(run["kinds"], timeout=5))
        self.assertNotEqual(ai_review.describe(more)["key"], m["key"])
        self.assertNotEqual(ai_review.describe(dict(run, started_at="t"))["key"], m["key"])
        self.assertEqual(ai_review.describe({})["key"], None)

    def test_a_wait_in_words(self):
        for seconds, words in ((1, "about 1 minute"), (59, "about 1 minute"), (61, "about 2 minutes"),
                               (600, "about 10 minutes"), (5400, "about 90 minutes"), (5401, "about 2 hours"),
                               (None, None), (math.inf, None), (-1, None), (90000, None)):
            self.assertEqual(ai_review.wait_words(seconds), words, seconds)

    def test_a_run_from_before_kinds(self):
        """0.3.0b15's run row: an error count and raw text; the page gets a generic reason."""
        _ = dataset.to_review()  # the table exists
        raw("INSERT OR REPLACE INTO ai_review_run (id, running, heartbeat, started_at, finished_at, total, done, "
            "applied, needs_review, errors, last_error) VALUES (1, 0, 0, '2026-12-04T01:00:00+00:00', "
            "'2026-12-04T01:05:00+00:00', 9, 9, 4, 2, 3, ?)", (DETAIL + "; stopped after 3 errors in a row",))
        status = ai_review.status()
        self.assertEqual((status["kinds"], status["not_checked"], status["stop_kind"]), ({"unknown": 3}, 3, None))
        self.assertEqual(status["message"]["error"]["heading"], "3 clips not checked: the reason wasn't recorded.")
        self.assertEqual(status["summary"], "4 labelled by AI, 2 need you, 3 not checked")
        self.assertNotIn("last_error", status)
        self.assertNotIn("microsoft", json.dumps(status))

    def test_a_run_whose_process_died_is_interrupted(self):
        self.clip(CLIP)
        self.assertTrue(ai_review._claim(1))
        self.assertTrue(ai_review.status()["running"])
        raw("UPDATE ai_review_run SET heartbeat = ?", (time.time() - ai_review.STALE - 1,))
        status = ai_review.status()
        self.assertEqual((status["running"], status["interrupted"]), (False, True))
        self.assertEqual(status["message"], {"notes": [ai_review.INTERRUPTED], "error": None, "skipped": [],
                                             "key": None})
        ai_review.run([CLIP], self.cfg, "k", FakeSpeech("Hey Juniper"), pause=0)
        self.assertFalse(ai_review.status()["interrupted"])  # it finished


class SkippedClipTests(_Clips, SimpleTestCase):
    """Ruling (a): a clip with missing or damaged audio is skipped, not retried every run, and is
    neutral for the errors-in-a-row stop; it is reviewed again once its audio is back."""

    def test_skipped_clips_are_not_retried(self):
        gone, damaged, failed = ids_for(3)
        for clip_id in (gone, damaged, failed):
            self.clip(clip_id)
        dataset.wav_path(gone).unlink()
        dataset.wav_path(damaged).write_bytes(b"RIFF nope")
        speech = FakeSpeech(*[OSError("down")] * 3)
        tally = ai_review.run([gone, damaged, failed], self.cfg, "k", speech, pause=0)
        self.assertEqual((tally["errors"], len(speech.calls)), (1, 3))  # only the failed clip went to Azure
        status = ai_review.status()
        self.assertEqual((status["skipped"], status["not_checked"]),
                         ({ai_review.CLIP_GONE: 1, ai_review.CLIP_DAMAGED: 1}, 1))
        self.assertEqual(dataset.to_review(), [failed])  # next run: only the failed one
        self.assertEqual(status["pending"], 1)
        speech = FakeSpeech("Hey Juniper")
        ai_review.run(dataset.to_review(), self.cfg, "k", speech, pause=0)
        self.assertEqual(len(speech.calls), 1)
        self.assertEqual(dataset.to_review(), [])

    def test_a_clip_whose_audio_is_back_is_reviewed_again(self):
        gone, damaged = ids_for(2)
        for clip_id in (gone, damaged):
            self.clip(clip_id)
        wav = dataset.wav_path(gone).read_bytes()
        dataset.wav_path(gone).unlink()
        dataset.wav_path(damaged).write_bytes(b"RIFF nope")
        ai_review.run([gone, damaged], self.cfg, "k", FakeSpeech(), pause=0)
        self.assertEqual(dataset.to_review(), [])
        os.utime(dataset.wav_path(damaged), (1, 1))  # touched, but older than the skip: still damaged
        self.assertEqual(dataset.to_review(), [])
        dataset.wav_path(gone).write_bytes(wav)  # restored
        self.assertEqual(dataset.to_review(), [gone])
        dataset.wav_path(damaged).write_bytes(wav)  # rewritten after it was skipped
        later = datetime.fromisoformat(dataset.get(damaged)["ai_at"]).timestamp() + 5
        os.utime(dataset.wav_path(damaged), (later, later))
        self.assertEqual(dataset.to_review(), [gone, damaged])
        speech = FakeSpeech("Hey Juniper", "Hey Juniper")
        tally = ai_review.run(dataset.to_review(), self.cfg, "k", speech, pause=0)
        self.assertEqual((tally["applied"], len(speech.calls)), (2, 2))
        self.assertEqual([self.row(i)[:3] for i in (gone, damaged)], [("true", "ai", "applied")] * 2)
        self.assertEqual(dataset.get(gone)["ai_error_kind"], None)

    def test_skipped_clips_dont_count_towards_the_stop(self):
        ids = ids_for(7)
        for clip_id in ids:
            self.clip(clip_id)
        for clip_id in ids[1:5]:  # four in a row with no audio: the run goes on
            dataset.wav_path(clip_id).unlink()
        speech = FakeSpeech(*[OSError("down")] * 3, "Hey Juniper", "Hey Juniper")
        tally = ai_review.run(ids, self.cfg, "k", speech, pause=0)
        self.assertEqual((tally["done"], tally["errors"], tally["applied"]), (7, 1, 2))
        self.assertIsNone(ai_review.status()["stop_kind"])

    def test_skipped_clips_dont_break_a_streak(self):
        """error, skip, error, error: three errors in a row (the skip is neutral), so the run stops."""
        ids = ids_for(5)
        for clip_id in ids:
            self.clip(clip_id)
        dataset.wav_path(ids[1]).unlink()
        speech = FakeSpeech(*[OSError("down")] * 9, "Hey Juniper")
        tally = ai_review.run(ids, self.cfg, "k", speech, pause=0)
        self.assertEqual((tally["done"], tally["errors"], len(speech.calls)), (4, 3, 9))
        status = ai_review.status()
        self.assertEqual(status["stop_kind"], ai_review.UNREACHABLE)
        self.assertIn(ids[4], dataset.to_review())  # not reached

    def test_a_label_clears_the_skip(self):
        gone = self.clip(ids_for(1)[0])
        dataset.wav_path(gone).unlink()
        ai_review.run([gone], self.cfg, "k", FakeSpeech(), pause=0)
        self.assertEqual(dataset.get(gone)["ai_decision"], dataset.AI_NO_AUDIO)
        dataset.set_label(gone, "false")
        self.assertEqual(dataset.get(gone)["label"], "false")

    def test_a_truncated_wav_is_damaged(self):
        """A copy cut short (its header says more samples than there are) isn't sent half-heard:
        it is skipped as damaged."""
        self.clip(CLIP)
        path = dataset.wav_path(CLIP)
        good = path.read_bytes()
        path.write_bytes(good[:len(good) // 2])
        with self.assertRaisesRegex(ValueError, "truncated"):
            read_wav(path)
        got, speech = self.review("Hey Juniper")
        self.assertEqual((got, dataset.get(CLIP)["ai_error_kind"], speech.calls),
                         (dataset.AI_NO_AUDIO, ai_review.CLIP_DAMAGED, []))
        self.assertEqual(dataset.to_review(), [])
        path.write_bytes(good)
        self.assertEqual(len(read_wav(path)), len(LOUD))  # the whole file: fine

    def test_a_restored_file_with_its_old_time_is_reviewed_again(self):
        """The audio decides, not its time: a good copy restored with the damaged file's size and
        modification time (cp -p, a backup) is reviewed again."""
        self.clip(CLIP)
        path = dataset.wav_path(CLIP)
        good = path.read_bytes()
        old = path.stat().st_mtime_ns - 3_600_000_000_000  # an hour before the skip
        path.write_bytes(b"XXXX" + good[4:])  # the same size, not a WAV
        os.utime(path, ns=(old, old))
        self.assertEqual(self.review("Hey Juniper")[0], dataset.AI_NO_AUDIO)
        self.assertEqual(dataset.get(CLIP)["ai_error_kind"], ai_review.CLIP_DAMAGED)
        self.assertEqual(dataset.to_review(), [])
        path.write_bytes(good)
        os.utime(path, ns=(old, old))  # restored, time and all
        self.assertEqual(dataset.to_review(), [CLIP])
        self.assertEqual(self.review("Hey Juniper")[0], dataset.AI_APPLIED)
        self.assertIsNone(dataset.get(CLIP)["ai_audio_sig"])

    def test_an_unchanged_damaged_file_stays_skipped(self):
        """However often runs look, and even when the file is touched after the skip."""
        self.clip(CLIP)
        path = dataset.wav_path(CLIP)
        path.write_bytes(b"RIFF nope")
        self.assertEqual(self.review("Hey Juniper")[0], dataset.AI_NO_AUDIO)
        later = time.time() + 3600
        os.utime(path, (later, later))
        for _ in range(3):
            self.assertEqual(dataset.to_review(), [])
        speech = FakeSpeech("Hey Juniper")
        self.assertEqual(ai_review.start(self.cfg, "k", speech), "nothing")
        self.assertEqual(speech.calls, [])

    def test_only_a_missing_file_is_gone(self):
        """Any other read failure is a file that is there but unreadable: damaged, never "no longer
        on the hub". Only damage in the content is cached (skipped until the bytes change); a read
        error is tried again by the next run."""
        for exc, kind, sig in ((FileNotFoundError(2, "No such file"), ai_review.CLIP_GONE, dataset.MISSING),
                               (PermissionError(13, "Permission denied"), ai_review.CLIP_DAMAGED, dataset.UNREADABLE),
                               (IsADirectoryError(21, "Is a directory"), ai_review.CLIP_DAMAGED, dataset.UNREADABLE),
                               (OSError(5, "Input/output error"), ai_review.CLIP_DAMAGED, dataset.UNREADABLE),
                               (ValueError("need 16 kHz mono 16-bit"), ai_review.CLIP_DAMAGED, None)):
            with self.subTest(exc=exc):
                self.assertEqual(ai_review.clip_kind(exc), kind)
                self.clip(CLIP)
                seam = "parse_wav" if isinstance(exc, ValueError) else "_read_clip"
                with patch.object(ai_review, seam, side_effect=exc):
                    self.assertEqual(self.review("Hey Juniper")[0], dataset.AI_NO_AUDIO)
                row = dataset.get(CLIP)
                self.assertEqual(row["ai_error_kind"], kind)
                # The bytes that failed: the file's own, for a WAV that didn't parse.
                want = sig or dataset.audio_sig(dataset.wav_path(CLIP).read_bytes())
                self.assertEqual(row["ai_audio_sig"], want)
                self.assertEqual(row["ai_error"], f"kind={kind} class={type(exc).__name__}")
                if sig == dataset.UNREADABLE:
                    self.assertIsNone(row["ai_audio_stat"])  # nothing cached
                # The file is fine now: only the content damage is still skipped (same bytes).
                self.assertEqual(CLIP in dataset.to_review(), sig is not None)

    def test_a_skip_from_before_fingerprints_is_tried_once_more(self):
        """Once if the file is there (then it has a fingerprint); not at all while it is absent."""
        gone = ids_for(1, "d")[0]
        for clip_id in (CLIP, gone):
            self.clip(clip_id)
        dataset.wav_path(CLIP).write_bytes(b"RIFF nope")
        dataset.wav_path(gone).unlink()
        ai_review.run([CLIP, gone], self.cfg, "k", FakeSpeech(), pause=0)
        raw("UPDATE clips SET ai_audio_sig = NULL, ai_audio_stat = NULL")  # as an earlier b16 left them
        self.assertEqual(dataset.to_review(), [CLIP])
        self.assertEqual(self.review("Hey Juniper")[0], dataset.AI_NO_AUDIO)
        self.assertEqual(dataset.to_review(), [])

    def test_a_repair_after_the_failed_read_is_noticed(self):
        """The fingerprint is of the bytes that failed, not of the file a moment later: a good
        copy put back between the read and the skip being stored is reviewed on the next run."""
        self.clip(CLIP)
        path = dataset.wav_path(CLIP)
        good = path.read_bytes()
        damaged = good[:len(good) // 2]
        path.write_bytes(damaged)
        real = ai_review._read_clip

        def read_then_repair(p):
            out = real(p)
            p.write_bytes(good)  # the repair lands right after the read
            return out

        speech = FakeSpeech("Hey Juniper")
        with patch.object(ai_review, "_read_clip", read_then_repair):
            self.assertEqual(ai_review.review_clip(CLIP, self.cfg, "k", speech), dataset.AI_NO_AUDIO)
        self.assertEqual(speech.calls, [])
        self.assertEqual(dataset.get(CLIP)["ai_audio_sig"], dataset.audio_sig(damaged))
        self.assertEqual(dataset.to_review(), [CLIP])
        self.assertEqual(self.review("Hey Juniper")[0], dataset.AI_APPLIED)

    def test_the_bytes_checked_are_the_bytes_sent(self):
        """One read: the audio sent to Azure is the audio that was checked."""
        self.clip(CLIP)
        sent = dataset.wav_path(CLIP).read_bytes()
        reads = []
        real = ai_review._read_clip

        def read_clip(p):
            reads.append(p)
            out = real(p)
            p.write_bytes(b"RIFF changed afterwards")  # a later change can't reach the call
            return out

        got = []
        real_transcribe = ai_review.transcribe

        def transcribe(wav, *args, **kwargs):
            got.append(wav)
            return real_transcribe(wav, *args, **kwargs)

        speech = FakeSpeech("Hey Juniper")
        with patch.object(ai_review, "_read_clip", read_clip), patch.object(ai_review, "transcribe", transcribe):
            self.assertEqual(ai_review.review_clip(CLIP, self.cfg, "k", speech), dataset.AI_APPLIED)
        self.assertEqual((len(reads), got), (1, [sent]))

    def test_a_directory_at_the_clip_path_is_damaged(self):
        """There, but not a file: damaged (not "no longer on the hub"). A read error, so not
        cached: the next run tries again, and reviews it once a file is back."""
        self.clip(CLIP)
        path = dataset.wav_path(CLIP)
        good = path.read_bytes()
        path.unlink()
        path.mkdir()
        self.assertEqual(self.review("Hey Juniper")[0], dataset.AI_NO_AUDIO)
        row = dataset.get(CLIP)
        self.assertEqual((row["ai_error_kind"], row["ai_audio_sig"], row["ai_audio_stat"]),
                         (ai_review.CLIP_DAMAGED, dataset.UNREADABLE, None))
        self.assertEqual(dataset.to_review(), [CLIP])
        tally = ai_review.run(dataset.to_review(), self.cfg, "k", FakeSpeech(), pause=0)
        self.assertEqual((tally["errors"], ai_review.status()["skipped"]), (0, {ai_review.CLIP_DAMAGED: 1}))
        path.rmdir()
        path.write_bytes(good)
        self.assertEqual(dataset.to_review(), [CLIP])
        self.assertEqual(self.review("Hey Juniper")[0], dataset.AI_APPLIED)

    def test_a_transient_read_error_is_retried_on_the_next_run(self):
        """EIO once, then the disk recovers: the clip is reviewed by the next run. Meanwhile the
        progress poll doesn't read it, and it didn't count towards the errors-in-a-row stop."""
        import errno
        fail1, flaky, fail2, good = ids = ids_for(4, "a")
        for clip_id in ids:
            self.clip(clip_id)
        real = ai_review._read_clip
        reads = []

        def read_clip(path):
            reads.append(path.stem)
            if path.stem == flaky:
                raise OSError(errno.EIO, "Input/output error", str(path))
            return real(path)

        # fail1 and fail2 fail at Azure; flaky between them is neutral, so the run doesn't stop.
        speech = FakeSpeech(*[OSError("down")] * 6, "Hey Juniper")
        with patch.object(ai_review, "_read_clip", read_clip):
            tally = ai_review.run(ids, self.cfg, "k", speech, pause=0)
        self.assertEqual((tally["errors"], tally["applied"], len(speech.calls)), (2, 1, 7))
        status = ai_review.status()
        self.assertEqual((status["stop_kind"], status["skipped"]), (None, {ai_review.CLIP_DAMAGED: 1}))
        row = dataset.get(flaky)
        self.assertEqual((row["ai_decision"], row["ai_audio_sig"], row["ai_audio_stat"], row["ai_error"]),
                         (dataset.AI_NO_AUDIO, dataset.UNREADABLE, None, "kind=clip_damaged class=OSError"))
        reads.clear()
        hashed = []
        real_digest = dataset._digest
        with patch.object(ai_review, "_read_clip", read_clip), \
                patch.object(dataset, "_digest", lambda data: hashed.append(1) or real_digest(data)):
            for _ in range(4):  # the 3 s poll: a stat, no read
                self.assertEqual(ai_review.status()["pending"], 3)
        self.assertEqual((reads, hashed), ([], []))
        self.assertIn(flaky, dataset.to_review())
        speech = FakeSpeech("Hey Juniper")
        tally = ai_review.run([flaky], self.cfg, "k", speech, pause=0)  # the next run; the disk is fine
        self.assertEqual((tally["applied"], len(speech.calls)), (1, 1))
        row = dataset.get(flaky)
        self.assertEqual((row["label"], row["ai_decision"], row["ai_audio_sig"]), ("true", dataset.AI_APPLIED, None))

    def test_an_index_failure_is_not_the_clips_audio(self):
        """The index failing while a clip is looked up is the run's problem: it isn't recorded as
        damaged audio (the clip would be skipped for good)."""
        self.clip(CLIP)
        with patch.object(dataset, "get", side_effect=OSError(5, "Input/output error")):
            with self.assertRaises(OSError):
                ai_review.review_clip(CLIP, self.cfg, "k", FakeSpeech("Hey Juniper"))
        self.assertIsNone(dataset.get(CLIP)["ai_decision"])
        self.assertEqual(dataset.to_review(), [CLIP])

    def test_the_progress_poll_doesnt_hash_skipped_clips(self):
        """status() (the 3 s poll) counts the clips waiting: a skipped clip whose file hasn't
        changed costs a stat, not a read and a hash; one that changed is hashed once."""
        ids = ids_for(5, "f")
        for clip_id in ids:
            self.clip(clip_id)
            dataset.wav_path(clip_id).write_bytes(b"RIFF nope " + clip_id.encode())
        hashed = []
        real = dataset._digest

        def digest(data):
            hashed.append(len(data))
            return real(data)

        with patch.object(dataset, "STAT_SETTLE_NS", 0):  # the files were just written
            ai_review.run(ids, self.cfg, "k", FakeSpeech(), pause=0)
            self.assertEqual(ai_review.status()["skipped"], {ai_review.CLIP_DAMAGED: 5})
            with patch.object(dataset, "_digest", digest):
                for _ in range(4):
                    self.assertEqual(ai_review.status()["pending"], 0)
                self.assertEqual(hashed, [])
                later = time.time() + 60
                os.utime(dataset.wav_path(ids[0]), (later, later))  # touched: same audio
                for _ in range(4):
                    self.assertEqual(ai_review.status()["pending"], 0)
                self.assertEqual(len(hashed), 1)  # hashed once, then its new stat is known


class RunTableMigrationTests(_DataDir, SimpleTestCase):
    """Ruling (c): the new columns come in through _migrate, and an old run still shows."""

    def test_an_old_index_gains_the_columns(self):
        dataset.to_review()  # an index, then made to look like 0.3.0b15's
        raw("DROP TABLE ai_review_run")
        raw("CREATE TABLE ai_review_run (id INTEGER PRIMARY KEY CHECK (id = 1), running INTEGER, heartbeat REAL, "
            "started_at TEXT, finished_at TEXT, total INTEGER, done INTEGER, applied INTEGER, needs_review INTEGER, "
            "errors INTEGER, last_error TEXT)")
        raw("INSERT INTO ai_review_run VALUES (1, 0, 0, '2026-12-04T01:00:00+00:00', '2026-12-04T01:05:00+00:00', "
            "5, 5, 1, 1, 3, ?)", (DETAIL,))
        add_row(CLIP, "2026-11-28T15:44:07+00:00")
        raw("UPDATE clips SET ai_decision = 'error', ai_error = ? WHERE id = ?", (DETAIL, CLIP))
        raw("ALTER TABLE clips DROP COLUMN ai_error_kind")
        reopen()
        status = ai_review.status()
        db = sqlite3.connect(str(index_path()))
        try:
            run_cols = {r[1] for r in db.execute("PRAGMA table_info(ai_review_run)")}
            clip_cols = {r[1] for r in db.execute("PRAGMA table_info(clips)")}
        finally:
            db.close()
        self.assertLessEqual({n for n, _ in dataset._RUN_COLUMNS}, run_cols)
        self.assertIn("ai_error_kind", clip_cols)
        self.assertEqual(status["kinds"], {ai_review.UNKNOWN: 3})
        self.assertEqual(status["message"]["error"]["heading"], "3 clips not checked: the reason wasn't recorded.")
        self.assertEqual(dataset.to_review(), [CLIP])  # an old failure is still retried
        self.assertIsNone(dataset.get(CLIP)["ai_error_kind"])


B11_COLUMNS = [(n, t) for n, t in dataset._COLUMNS if n not in ("ai_reason", "ai_version", "ai_reset")]
LEGACY = {  # 0.3.0b11 rows: id suffix -> (label, label_source, ai_decision, ai_heard)
    "1": ("true", "ai", "applied", "Hey Juniper"),
    "2": ("false", "ai", "applied", "Hey Jennifer"),
    "3": (None, None, "needs_review", "no audio"),
    "4": ("true", "human", "skipped", "no audio"),
    "5": (None, None, "error", None),
    "6": ("false", "human", "applied", "Hey Juniper"),  # an admin relabelled an AI label
    "7": (None, None, None, None),
}


def lid(suffix):
    return f"2026120{suffix}T000000-0000000{suffix}"


class MigrationTests(_DataDir, SimpleTestCase):
    def b11_index(self):
        path = index_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(str(path))
        db.execute("CREATE TABLE clips (%s)" % ", ".join(f"{n} {t}" for n, t in B11_COLUMNS))
        for suffix, (label, source, decision, heard) in LEGACY.items():
            db.execute("INSERT INTO clips (id, at, word, fired, end_reason, user_turns, replies, auto_label, "
                       "label, label_source, ai_decision, ai_heard, ai_wake, ai_confidence, ai_at, ai_error) "
                       "VALUES (?, ?, 'hey_juniper', 1, 'idle', 1, 1, 'likely_true', ?, ?, ?, ?, ?, ?, ?, ?)",
                       (lid(suffix), f"2026-12-0{suffix}T00:00:00+00:00", label, source, decision, heard,
                        None if decision in (None, "error") else 0,
                        None if decision in (None, "error") else 0.97,
                        None if decision is None else "2026-12-01T00:00:00+00:00",
                        "boom" if decision == "error" else None))
        db.commit()
        db.close()
        reopen()

    def columns(self):
        db = sqlite3.connect(str(index_path()))
        try:
            return {r[1] for r in db.execute("PRAGMA table_info(clips)")}
        finally:
            db.close()

    def test_old_index_gets_the_new_columns(self):
        path = index_path()
        path.parent.mkdir(parents=True)
        db = sqlite3.connect(str(path))
        db.execute("CREATE TABLE clips (id TEXT PRIMARY KEY, at TEXT, auto_label TEXT, label TEXT, "
                   "labelled_at TEXT)")
        db.executemany("INSERT INTO clips (id, at, label) VALUES (?, ?, ?)",
                       [("20261101T000000-00000001", "2026-11-01", "true"),
                        ("20261101T000000-00000002", "2026-11-02", None)])
        db.commit()
        db.close()
        reopen()
        rows = {r["id"][-1]: r for r in dataset.rows()}
        self.assertEqual(rows["1"]["label_source"], "human")
        self.assertIsNone(rows["2"]["label_source"])
        self.assertIn("ai_version", rows["2"])
        self.assertEqual(dataset.to_review(), ["20261101T000000-00000002"])

    def test_a_fresh_index_has_every_column(self):
        add_row(CLIP, "2026-11-28T15:44:07+00:00")
        self.assertEqual(self.columns(), set(dataset.FIELDS))

    def test_old_ai_verdicts_are_dropped_and_human_labels_kept(self):
        self.b11_index()
        rows = {r["id"][-1]: r for r in dataset.rows(limit=100)}
        for suffix in "123":  # AI labels and verdicts: back to "not reviewed yet"
            r = rows[suffix]
            self.assertEqual((r["label"], r["label_source"], r["labelled_at"], r["ai_decision"], r["ai_heard"],
                              r["ai_wake"], r["ai_at"], r["ai_version"], r["ai_reset"]),
                             (None, None, None, None, None, None, None, None, 1), suffix)
            self.assertEqual(dataset.folder(r), "unlabelled")  # not the suggestion (likely true)
        self.assertEqual((rows["4"]["label"], rows["4"]["label_source"], rows["4"]["ai_decision"]),
                         ("true", "human", "skipped"))
        self.assertEqual((rows["6"]["label"], rows["6"]["label_source"], rows["6"]["ai_heard"]),
                         ("false", "human", "Hey Juniper"))
        self.assertEqual((rows["5"]["ai_decision"], rows["5"]["ai_error"], rows["5"]["ai_reset"]),
                         ("error", "boom", None))
        self.assertIsNone(rows["7"]["ai_reset"])
        self.assertEqual(dataset.folder(rows["7"]), "positive")  # untouched: the suggestion
        self.assertEqual(dataset.to_review(), [lid(s) for s in "12357"])
        # Opening it again (another process) changes nothing.
        reopen()
        self.assertEqual({r["id"][-1]: r for r in dataset.rows(limit=100)}, rows)

    def test_current_verdicts_survive_reopening(self):
        self.b11_index()
        dataset.set_ai_verdict(lid(1), SURE_WAKE, "gpt-realtime-2.1", "true", dataset.AI_APPLIED)
        dataset.set_ai_verdict(lid(2), dict(SURE_NOT, heard="Hey Jennifer"), "gpt-realtime-2.1", None,
                               dataset.AI_NEEDS_REVIEW, "close")
        reopen()
        self.assertEqual((dataset.get(lid(1))["label"], dataset.get(lid(1))["ai_reset"]), ("true", None))
        self.assertEqual((dataset.get(lid(2))["ai_decision"], dataset.get(lid(2))["ai_reason"]),
                         ("needs_review", "close"))

    def test_an_interrupted_migration_changes_nothing(self):
        self.b11_index()
        with patch.object(dataset, "_drop_stale_ai", side_effect=RuntimeError("power cut")):
            with self.assertRaises(RuntimeError):
                dataset.get(lid(1))
        self.assertNotIn("ai_version", self.columns())  # the ALTERs were rolled back too
        db = sqlite3.connect(str(index_path()))
        self.assertEqual(db.execute("SELECT label FROM clips WHERE id = ?", (lid(1),)).fetchone()[0], "true")
        db.close()
        self.assertNotIn(str(index_path()), dataset._migrated)
        self.assertIsNone(dataset.get(lid(1))["label"])  # the next open finishes it
        self.assertEqual(dataset.get(lid(1))["ai_reset"], 1)

    def test_two_processes_migrating_at_once(self):
        self.b11_index()
        errors = []
        barrier = threading.Barrier(2)

        def migrate():
            db = sqlite3.connect(str(index_path()), timeout=10)
            db.row_factory = sqlite3.Row
            try:
                barrier.wait()
                dataset._migrate(db)
            except Exception as exc:  # pragma: no cover - the failure being tested for
                errors.append(exc)
            finally:
                db.close()

        threads = [threading.Thread(target=migrate) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(self.columns(), set(dataset.FIELDS))
        self.assertEqual(dataset.get(lid(1))["ai_reset"], 1)

    def test_clearing_a_human_label_over_an_old_or_skipped_verdict(self):
        self.b11_index()
        # 6: an admin's label over a 0.3.0b11 AI verdict. Clearing it sends the clip back to the AI,
        # not to "Needs you" on the strength of a verdict that can't be trusted.
        dataset.set_label(lid(6), None)
        row = dataset.get(lid(6))
        self.assertEqual((row["label"], row["ai_decision"], row["ai_heard"], row["ai_reset"]), (None, None, None, 1))
        # 4: the AI was skipped because an admin labelled it meanwhile.
        dataset.set_label(lid(4), None)
        self.assertIsNone(dataset.get(lid(4))["ai_decision"])
        self.assertIn(lid(4), dataset.to_review())
        self.assertIn(lid(6), dataset.to_review())

    def test_b12_verdicts_are_redone(self):
        """0.3.0b12 (AI_VERSION 3) labelled f382dc8f false: its verdicts go, human labels stay."""
        ai, needs, human = "20261201T020032-f382dc8f", "20261201T025258-84d01a5b", "20261204T021700-18de45fd"
        for clip_id in (ai, needs, human):
            add_row(clip_id, "2026-12-01T02:00:32+00:00", fired=1, score=0.7)
        with patch.object(dataset, "AI_VERSION", 3):
            dataset.set_ai_verdict(ai, dict(SURE_NOT, heard="", intelligible=False), ai_review.MODEL, "false",
                                   dataset.AI_APPLIED)
            dataset.set_ai_verdict(needs, SURE_NOT, ai_review.MODEL, None, dataset.AI_NEEDS_REVIEW, "detector")
            dataset.set_label(human, "false")
            dataset.set_ai_verdict(human, SURE_NOT, ai_review.MODEL, None, dataset.AI_NEEDS_REVIEW, "close")
        self.assertEqual(dataset.get(ai)["label"], "false")
        reopen()
        for clip_id in (ai, needs):
            r = dataset.get(clip_id)
            self.assertEqual((r["label"], r["label_source"], r["ai_decision"], r["ai_version"], r["ai_reset"]),
                             (None, None, None, None, 1), clip_id)
        r = dataset.get(human)
        self.assertEqual((r["label"], r["label_source"]), ("false", "human"))
        self.assertEqual(sorted(dataset.to_review()), sorted([ai, needs]))

    def test_an_older_release_after_a_rollback(self):
        add_row(CLIP, "2026-11-28T15:44:07+00:00")
        add_row("20261129T052603-4de12bee", "2026-11-29T05:26:03+00:00")
        add_row("20261129T072241-e0249937", "2026-11-29T07:22:41+00:00")
        dataset.set_ai_error(CLIP, "boom", "gpt-realtime-2.1")  # a 0.3.0b12 error
        v1_verdict("20261129T052603-4de12bee", "false")
        v1_verdict("20261129T072241-e0249937", "false")
        reopen()
        self.assertEqual(dataset.get("20261129T052603-4de12bee")["ai_reset"], 1)
        # Rolled back to 0.3.0b11, which reviews the clips waiting for it.
        b11_verdict(CLIP)
        b11_verdict("20261129T052603-4de12bee")
        b11_error("20261129T072241-e0249937")
        row = dataset.get(CLIP)
        self.assertEqual((row["label"], row["ai_version"]), ("false", None))
        # Upgraded again: the next process drops what 0.3.0b11 wrote.
        reopen()
        for clip_id in (CLIP, "20261129T052603-4de12bee"):
            row = dataset.get(clip_id)
            self.assertEqual((row["label"], row["ai_decision"], row["ai_reset"]), (None, None, 1), clip_id)
        row = dataset.get("20261129T072241-e0249937")
        self.assertEqual((row["ai_decision"], row["ai_reset"]), ("error", 1))
        self.assertEqual(dataset.folder(row), "unlabelled")
        self.assertEqual(len(dataset.to_review()), 3)

    def test_nothing_waiting_for_a_review_looks_current(self):
        """No clip an older release would review carries AI_VERSION (it would look trusted after)."""
        self.b11_index()
        a, b, c = lid(1), lid(2), lid(7)

        def check(step):
            for clip_id in dataset.to_review():
                self.assertIsNone(dataset.get(clip_id)["ai_version"], (step, clip_id))

        check("migrated")
        steps = [
            ("verdict", lambda: dataset.set_ai_verdict(a, SURE_WAKE, "m", "true", dataset.AI_APPLIED)),
            ("needs", lambda: dataset.set_ai_verdict(b, SURE_NOT, "m", None, dataset.AI_NEEDS_REVIEW, "detector")),
            ("error", lambda: dataset.set_ai_error(c, "boom", "m")),
            ("human", lambda: dataset.set_label(a, "false")),
            ("clear v2", lambda: dataset.set_label(a, None)),
            ("human 2", lambda: dataset.set_label(b, "true")),
            ("skipped", lambda: dataset.set_ai_verdict(b, SURE_WAKE, "m", "true", dataset.AI_APPLIED)),
            ("clear skipped", lambda: dataset.set_label(b, None)),
            ("reopen", reopen),
        ]
        for name, step in steps:
            step()
            check(name)


class ClearRaceTests(_DataDir, SimpleTestCase):
    """Clear in one worker while an AI review in another writes the same clip."""

    class _Conn:
        """A connection that lets ``hook`` run right after set_label reads the clip's decision."""

        def __init__(self, db, hook):
            self.db, self.hook = db, hook

        def execute(self, sql, *args):
            out = self.db.execute(sql, *args)
            if sql.startswith("SELECT ai_decision, ai_version") and self.hook:
                hook, self.hook = self.hook, None
                hook()
            return out

        def __getattr__(self, name):
            return getattr(self.db, name)

        def __enter__(self):
            return self.db.__enter__()

        def __exit__(self, *exc):
            return self.db.__exit__(*exc)

    def race(self, clip_id, verdict, label, decision, reason=None):
        """set_label(clip_id, None) with the AI's write arriving between its read and its write."""
        real = dataset._connect
        writer = {}

        def ai_writes():  # as the AI worker process would: its own connection, not this process's lock
            def write():
                with patch.object(dataset, "_db_lock", contextlib.nullcontext()):
                    dataset.set_ai_verdict(clip_id, verdict, ai_review.MODEL, label, decision, reason)
            writer["t"] = threading.Thread(target=write)
            writer["t"].start()
            writer["t"].join(0.5)
            writer["blocked"] = writer["t"].is_alive()  # it waits for Clear's write lock

        hooked = [ai_writes]
        with patch.object(dataset, "_connect", lambda: self._Conn(real(), hooked.pop() if hooked else None)):
            dataset.set_label(clip_id, None)
        writer["t"].join(10)
        return writer["blocked"]

    def test_an_ai_label_landing_during_clear(self):
        """It used to end as (no label, applied): out of Needs you, out of the queue, and in negative/."""
        add_row(CLIP, "2026-11-28T15:44:07+00:00", fired=1, end_reason="idle", user_turns=0)  # likely false
        self.assertTrue(self.race(CLIP, SURE_NOT, "false", dataset.AI_APPLIED))
        r = dataset.get(CLIP)
        self.assertEqual((r["label"], r["label_source"], r["ai_decision"]), ("false", "ai", "applied"))
        self.assertEqual(dataset.folder(r), "negative")  # the AI's label, which an admin can see and clear

    def test_clearing_a_human_label_while_the_ai_writes(self):
        add_row(CLIP, "2026-11-28T15:44:07+00:00", label="true")
        self.assertTrue(self.race(CLIP, SURE_NOT, None, dataset.AI_NEEDS_REVIEW, "close"))
        r = dataset.get(CLIP)
        self.assertEqual((r["label"], r["ai_decision"], r["ai_reason"]), (None, "needs_review", "close"))
        self.assertEqual(dataset.folder(r), "unlabelled")
        for row in dataset.rows(limit=10):  # never unlabelled with an "applied" decision
            self.assertFalse(row["label"] is None and row["ai_decision"] == dataset.AI_APPLIED)


class ExportTests(_DataDir, SimpleTestCase):
    """A clip whose old AI verdict was dropped stays out of positive/ and negative/ until labelled."""

    def setUp(self):
        super().setUp()
        self.ids = [f"2026112{i}T000000-aaaaaaa{i}" for i in range(5)]
        for i, clip_id in enumerate(self.ids):
            add_row(clip_id, f"2026-11-2{i}T00:00:00+00:00", fired=1, end_reason="idle", user_turns=1, replies=1)
            v1_verdict(clip_id, "false")
        reopen()

    def files(self):
        zf = zipfile.ZipFile(io.BytesIO(b"".join(dataset.zip_stream())))
        return {m["id"]: m["file"].split("/")[0]
                for m in map(json.loads, zf.read("metadata.jsonl").decode().splitlines())}

    def test_folders_after_a_reset(self):
        a, b, c, d, e = self.ids
        self.assertEqual(dataset.get(a)["auto_label"], dataset.LIKELY_TRUE)
        dataset.set_label(a, "true")  # reset -> human
        dataset.set_label(b, "true")
        dataset.set_label(b, None)  # reset -> human -> Clear
        dataset.set_ai_error(c, "boom", "m")  # reset -> error
        dataset.set_ai_verdict(d, SURE_NOT, "m", "false", dataset.AI_APPLIED)  # reset -> AI label
        dataset.set_ai_verdict(e, SURE_NOT, "m", None, dataset.AI_NEEDS_REVIEW, "detector")  # reset -> Needs you
        self.assertEqual(self.files(), {a: "positive", b: "unlabelled", c: "unlabelled", d: "negative",
                                        e: "unlabelled"})
        self.assertEqual((dataset.get(d)["ai_reset"], dataset.get(e)["ai_reset"]), (None, None))
        self.assertEqual(dataset.get(a)["ai_reset"], 1)  # a human label doesn't touch it


class VotingVerdictTests(_DataDir, SimpleTestCase):
    def test_the_realtime_models_verdicts_are_dropped_too(self):
        """Version 2 (three realtime answers, never released) is older than speech to text."""
        add_row(CLIP, "2026-11-28T15:44:07+00:00", fired=1, end_reason="idle", user_turns=1, replies=1)
        add_row("20261129T052603-4de12bee", "2026-11-29T05:26:03+00:00")
        dataset.set_ai_verdict(CLIP, SURE_NOT, "gpt-realtime-2.1", "false", dataset.AI_APPLIED)
        dataset.set_label("20261129T052603-4de12bee", "true")
        raw("UPDATE clips SET ai_version = 2")
        reopen()
        row = dataset.get(CLIP)
        self.assertEqual((row["label"], row["ai_decision"], row["ai_reset"]), (None, None, 1))
        row = dataset.get("20261129T052603-4de12bee")
        self.assertEqual((row["label"], row["label_source"]), ("true", "human"))


class TimeTests(SimpleTestCase):
    def test_zone_notes(self):
        winter = datetime.fromisoformat("2026-12-04T19:35:00+00:00")
        summer = datetime.fromisoformat("2026-07-04T19:35:00+00:00")
        for zone, at, want in (
            ("America/Los_Angeles", winter, "Times are PST (UTC-8)."),
            ("America/Los_Angeles", summer, "Times are PDT (UTC-7)."),
            ("America/Phoenix", winter, "Times are MST (UTC-7)."),
            ("UTC", winter, "Times are UTC."),
            ("America/Sao_Paulo", winter, "Times are UTC-3."),  # its abbreviation is "-03"
            ("Asia/Kolkata", winter, "Times are IST (UTC+5:30)."),
        ):
            self.assertEqual(views.tz_note(ZoneInfo(zone), at), want, zone)

    def test_the_hubs_zone_else_the_sites(self):
        hub_zone(self, "America/Phoenix")
        self.assertEqual(str(views._tz()), "America/Phoenix")
        hub_zone(self, None)
        from django.utils import timezone as dj_timezone

        self.assertEqual(views._tz(), dj_timezone.get_default_timezone())

    def test_a_hub_set_to_utc_stays_utc(self):
        """An explicit UTC (or Etc/UTC) location isn't "not set": the site's Pacific default doesn't replace it."""
        with self.settings(TIME_ZONE="America/Los_Angeles"):
            for name in ("UTC", "Etc/UTC"):
                hub_zone(self, name)
                self.assertEqual(str(views._tz()), name)
                self.assertEqual(views.tz_note(views._tz(), datetime.fromisoformat("2026-12-04T19:35:00+00:00")),
                                 "Times are UTC.")
            hub_zone(self, "Not/AZone")  # set but unknown: the SDK says "not set"
            self.assertEqual(str(views._tz()), "America/Los_Angeles")


class AiReviewPageTests(_DataDir, TestCase):
    def setUp(self):
        super().setUp()
        hub_zone(self, "America/Los_Angeles")
        self.admin = User.objects.create_user("admin", password="pw", is_staff=True)
        add_row("20261127T224449-67a682f5", "2026-11-27T22:44:49+00:00", fired=1)
        add_row("20261129T052603-4de12bee", "2026-11-29T05:26:03+00:00", fired=1)
        add_row("20261129T072241-e0249937", "2026-11-29T07:22:41+00:00")
        dataset.set_ai_verdict("20261127T224449-67a682f5", SURE_WAKE, ai_review.MODEL, "true", "applied")
        dataset.set_ai_verdict("20261129T052603-4de12bee",
                               {"wake": False, "confidence": None, "heard": "", "intelligible": False},
                               ai_review.MODEL, None, "needs_review", "no_words")
        p = patch.object(config, "speech_key", return_value="k")
        p.start()
        self.addCleanup(p.stop)

    def test_admin_only(self):
        self.client.force_login(User.objects.create_user("dash", password="pw"))
        with patch.object(ai_review, "start") as start:
            self.assertEqual(self.client.post(reverse("voice_dataset_ai_review")).status_code, 404)
            resp = self.client.get(reverse("voice_dataset_ai_review_json"))
            self.assertEqual((resp.status_code, resp.json()), (403, {"error": "forbidden"}))
            self.client.logout()
            self.assertIn(self.client.post(reverse("voice_dataset_ai_review")).status_code, (403, 404))
            # The poll, signed out: a 403 it stops on (not a page or a redirect it can't read).
            resp = self.client.get(reverse("voice_dataset_ai_review_json"))
            self.assertEqual((resp.status_code, resp.json()), (403, {"error": "signed_out"}))
        start.assert_not_called()

    def test_admin_starts_a_review(self):
        self.client.force_login(self.admin)
        self.assertEqual(self.client.get(reverse("voice_dataset_ai_review")).status_code, 405)
        with patch.object(ai_review, "start", return_value="started") as start:
            resp = self.client.post(reverse("voice_dataset_ai_review"), {"filter": "needs_review"})
        start.assert_called_once()
        self.assertEqual(resp.status_code, 302)
        self.assertTrue(resp["Location"].endswith("?label=needs_review"))
        with patch.object(ai_review, "start", return_value="no_key"):
            resp = self.client.post(reverse("voice_dataset_ai_review"))
        self.assertContains(self.client.get(resp["Location"]),
                            '<small class="vd-no">Review with AI needs an Azure Speech key. Add it in “Azure Speech '
                            'key” in Settings → Voice.</small>', count=1)
        with patch.object(ai_review, "start", return_value="nothing"):
            resp = self.client.post(reverse("voice_dataset_ai_review"))
        self.assertContains(self.client.get(resp["Location"]),  # neutral, not red
                            "<small>Every clip is labelled or already reviewed.</small>")
        data = self.client.get(reverse("voice_dataset_ai_review_json")).json()
        self.assertEqual((data["running"], data["pending"]), (False, 1))

    def test_no_key_disables_the_button(self):
        self.client.force_login(self.admin)
        no_key = "Review with AI needs an Azure Speech key. Add it in “Azure Speech key” in Settings → Voice."
        body = self.client.get(reverse("voice_dataset")).content.decode()
        self.assertNotIn(no_key, body)
        self.assertNotRegex(body, r'id="vd-ai-btn" disabled')
        with patch.object(config, "speech_key", return_value=""):
            body = self.client.get(reverse("voice_dataset")).content.decode()
            self.assertEqual(body.count(no_key), 1)
            # Pressed anyway (another tab): still said once, in the same words.
            self.assertEqual(self.client.get(reverse("voice_dataset") + "?ai=no_key").content.decode().count(no_key), 1)
        self.assertRegex(body, r'id="vd-ai-btn" disabled')
        self.assertNotIn("in the Voice settings", body)

    def test_badges_and_filters(self):
        self.client.force_login(self.admin)
        page = self.client.get(reverse("voice_dataset"))
        self.assertContains(page, "Review with AI")
        self.assertContains(page, "1 unlabelled clip not reviewed yet")
        self.assertContains(page, "once to Azure Speech (speech to text)")
        self.assertContains(page, "says “Hey Jarvis” word for word")  # the configured wake word
        about = " ".join(page.content.decode().split())
        self.assertIn("A clip that says “Hey Jarvis” word for word is labelled a true wake. A clip with other words is "
                      "labelled a false wake, and so is a clip with no words that scored under 50% and didn't wake "
                      "the assistant. The rest are marked <b>Needs you</b>: a word close to the wake word, the wake word "
                      "in a very quiet clip, no words in a clip that woke the assistant or scored 50% or more, or no wake "
                      "word although the score was high or you spoke after it. The reason shows under the badge.", about)
        self.assertNotIn("conversation followed", about)
        self.assertContains(page, 'class="vd-badge ai"', count=1)
        self.assertContains(page, 'class="vd-badge you"', count=1)
        # One form for what the AI heard, and none when it heard nothing (the reason says so).
        self.assertContains(page, '<small class="vd-heard">AI heard: “Hey Juniper, what&#x27;s the weather?”</small>')
        self.assertContains(page, 'class="vd-heard"', count=1)
        self.assertNotContains(page, "AI (no wake)")
        self.assertNotContains(page, ">AI: ")
        self.assertNotContains(page, "71%")
        page = self.client.get(reverse("voice_dataset") + "?label=needs_review")
        self.assertContains(page, "4de12bee")
        self.assertNotContains(page, "67a682f5")
        page = self.client.get(reverse("voice_dataset") + "?label=ai")
        self.assertContains(page, "67a682f5")
        self.assertNotContains(page, "4de12bee")

    def test_a_reason_and_the_score_column_show_the_same_percent(self):
        from django.template import Context, Template
        column = Template("{% widthratio s 1 100 %}")
        for score in (0.005, 0.125, 0.285, 0.495, 0.5, 0.575, 0.704, 0.705, 0.945, 0.955, 0.9949, 0.995, 1.0):
            with self.subTest(score):
                self.assertEqual(str(views.score_percent(score)), column.render(Context({"s": score})))

    def test_reasons(self):
        rows = [  # (ai_wake, reason, extra fields) -> the line under "Needs you"
            (False, "close", {}, "Close to “Hey Jarvis” – listen to check."),
            (False, "detector", {"score": 0.95}, "AI heard no wake word, but the score was 95%."),
            (False, "detector", {"fired": 1, "user_turns": 2}, "AI heard no wake word, but then you spoke."),
            (True, "quiet", {}, "AI heard the wake word, but the clip is very quiet."),
            (False, "no_words", {"score": 0.6}, "AI heard no words, but the score was 60%."),
            (False, "no_words", {"score": 0.704, "fired": 1, "user_turns": 0},
             "AI heard no words, but the clip woke the assistant."),
            (False, "no_words", {"score": 0.3, "user_turns": 1}, "AI heard no words, but then you spoke."),
        ]
        for i, (wake, reason, fields, _) in enumerate(rows):
            clip_id = f"2026120{i}T000000-bbbbbbb{i}"
            add_row(clip_id, f"2026-12-0{i}T00:00:00+00:00", **fields)
            dataset.set_ai_verdict(clip_id, dict(SURE_WAKE, wake=wake), ai_review.MODEL, None,
                                   dataset.AI_NEEDS_REVIEW, reason)
        self.client.force_login(self.admin)
        body = self.client.get(reverse("voice_dataset")).content.decode()
        for _, reason, _, text in rows:
            self.assertIn(f'<span class="vd-reason">{escape(text)}</span>', body, reason)
        # Labelled clips show no reason, and neither do verdicts that aren't "Needs you".
        self.assertEqual(body.count('class="vd-reason"'), len(rows) + 1)  # + 4de12bee (no_words)
        dataset.set_label("20261200T000000-bbbbbbb0", "true")
        body = self.client.get(reverse("voice_dataset")).content.decode()
        self.assertEqual(body.count('class="vd-reason"'), len(rows))

    def test_a_dropped_verdict_shows_no_ai_line(self):
        v1_verdict("20261129T072241-e0249937", "false")
        reopen()
        self.client.force_login(self.admin)
        body = self.client.get(reverse("voice_dataset")).content.decode()
        row = body[body.index('id="c-20261129T072241-e0249937"'):]
        row = row[:row.index("</tr>")]
        self.assertNotIn("vd-heard", row)
        self.assertNotIn("vd-badge", row)
        self.assertNotIn("Hey Jennifer", row)

    def test_times_in_the_hubs_zone(self):
        add_row("20261201T032028-aac0ae3d", "2026-12-01T03:20:28+00:00", fired=1)
        add_row("20260701T032028-cccccccc", "2026-07-01T03:20:28+00:00", fired=1)
        self.client.force_login(self.admin)
        page = self.client.get(reverse("voice_dataset"))
        self.assertContains(page, "Times are PST (UTC-8).")
        day = '<span class="vd-day">{}</span><br><span class="vd-time">{}</span>'
        self.assertContains(page, day.format("Mon, Nov 30", "7:20:28 PM"))  # the Nov 30 clip, not 8:20:28 PM
        self.assertContains(page, day.format("Tue, Jun 30", "8:20:28 PM PDT"))  # a summer clip says so
        hub_zone(self, "America/Phoenix")
        page = self.client.get(reverse("voice_dataset"))
        self.assertContains(page, "Times are MST (UTC-7).")
        self.assertContains(page, day.format("Mon, Nov 30", "8:20:28 PM"))
        status = self.client.get(reverse("voice_status_json")).json()
        self.assertEqual(status["tz_note"], "Times are MST (UTC-7).")


class NoRawTextTests(_Clips, TestCase):
    """The page and the progress JSON hold plain words only, whatever went wrong; the detail is
    in the app log."""

    def setUp(self):
        super().setUp()
        self.admin = User.objects.create_user("admin", password="pw", is_staff=True)
        self.client.force_login(self.admin)
        p = patch.object(config, "speech_key", return_value="k")
        p.start()
        self.addCleanup(p.stop)

    def card(self):
        """The AI card and its message data, as the page sends them; and the poll's JSON."""
        body = self.client.get(reverse("voice_dataset")).content.decode()
        start = body.index('id="vd-ai"')
        card = body[start:body.index("<script>", body.index('id="vd-ai-msg-data"'))]
        resp = self.client.get(reverse("voice_dataset_ai_review_json"))
        self.assertEqual(resp.status_code, 200)
        return card, resp.content.decode()

    def assertPlain(self, *texts):
        for text in texts:
            for pattern in RAW_TEXT:
                self.assertNotRegex(text, pattern)
            self.assertNotIn("last_error", text)

    def test_every_kind(self):
        ids = ids_for(len(FAILURES) + 3)
        for clip_id in ids:
            self.clip(clip_id)
        dataset.wav_path(ids[-3]).unlink()  # clip_gone
        dataset.wav_path(ids[-2]).write_bytes(b"RIFF nope")  # clip_damaged
        scripts = [s for failure in FAILURES.values() for s in failure] + [HANG] * 3
        with patch.object(ai_review, "MAX_ERRORS_IN_A_ROW", 100), patch.object(ai_review, "CALL_TIMEOUT", 0.2), \
                self.assertLogs("voice.ai_review", "WARNING") as logs:
            ai_review.run(ids, self.cfg, "k3y", FakeSpeech(*scripts), pause=0)
        logged = "\n".join(logs.output)
        self.assertNotIn(DETAIL, logged)  # structured fields only went to the log
        self.assertIn("kind=key status=401", logged)
        self.assertIn("kind=unreachable class=OSError", logged)
        self.assertNotIn("k3y", logged)
        status = ai_review.status()
        self.assertEqual(status["kinds"], {**{k: 1 for k in FAILURES}, ai_review.TIMEOUT: 1})
        self.assertEqual(status["skipped"], {ai_review.CLIP_GONE: 1, ai_review.CLIP_DAMAGED: 1})
        card, data = self.card()
        self.assertPlain(card, data)
        self.assertIn("7 clips not checked:", card)
        self.assertIn("4\u00a0· Other reasons", card)
        self.assertIn("1 clip skipped: its audio file is damaged.", card)
        self.assertNotIn(DETAIL, card)
        self.assertRegex(dataset.get(ids[3])["ai_error"],  # the diagnostic, for support
                         r"^kind=unreachable class=OSError connection=[0-9A-F]{32} url=wss://westus3\.stt\.speech\.microsoft\.com/speech/recognition/conversation/cognitiveservices/v1$")

    def test_each_kind_alone(self):
        for kind, scripts in list(FAILURES.items()) + [(ai_review.TIMEOUT, [HANG] * 3)]:
            with self.subTest(kind):
                ids = ids_for(3, "d")
                for clip_id in ids:
                    self.clip(clip_id)
                with patch.object(ai_review, "CALL_TIMEOUT", 0.2), self.assertLogs("voice.ai_review", "WARNING"):
                    ai_review.run(ids, self.cfg, "k3y", FakeSpeech(*scripts * 3), pause=0)
                status = ai_review.status()
                self.assertEqual(status["stop_kind"], kind)
                card, data = self.card()
                self.assertPlain(card, data)
                reason, advice = ai_review.KINDS[kind]
                self.assertIn(escape(f"Stopped: {reason} (3 clips not checked)."), card)
                self.assertIn(escape(advice), card)
                self.assertIn('class="hst-btn ghost vd-ai-hide"', card)

    def test_a_crash_and_an_old_run(self):
        ids = [self.clip(i) for i in ids_for(1)]
        with patch.object(dataset, "get", side_effect=RuntimeError(DETAIL)), self.assertLogs("voice.ai_review"):
            ai_review.run(ids, self.cfg, "k", FakeSpeech(), pause=0)
        card, data = self.card()
        self.assertPlain(card, data)
        self.assertIn("Stopped: something went wrong in the Voice app.", card)
        raw("UPDATE ai_review_run SET kinds = NULL, stop_kind = NULL, errors = 2, last_error = ?", (DETAIL,))
        card, data = self.card()
        self.assertPlain(card, data)
        self.assertIn(escape("2 clips not checked: the reason wasn't recorded."), card)

    def test_paused_and_interrupted_are_neutral(self):
        ids = [self.clip(i) for i in ids_for(2)]
        with self.assertLogs("voice.ai_review", "WARNING"):
            ai_review.run(ids, self.cfg, "k", FakeSpeech(http_error(429, 600)), pause=0)
        card, data = self.card()
        self.assertPlain(card, data)
        self.assertIn('<p class="vd-ai-note">', card)
        self.assertIn("Paused: Azure Speech asked the hub to wait about 10 minutes.", card)
        self.assertNotIn('class="vd-ai-err"', card)
        self.assertTrue(ai_review._claim(1))
        raw("UPDATE ai_review_run SET heartbeat = 0")
        card, data = self.card()
        self.assertIn("The last review stopped part-way", card)
        self.assertNotIn('class="vd-ai-err"', card)
        self.assertEqual(json.loads(data)["interrupted"], True)


# Credentials as a failure might quote them: the key itself (32 hex, as Azure's are), another key
# in Azure's header, a bearer token (a JWT), Basic credentials, cookies and a token in a URL.
# None may reach the log, the index, the page, the JSON or the export.
SECRET = "5ec7e7a1b2c3d4e5f60718293a4b5c6d"
OTHER_KEY = "0therKeyInTheHeader77"
JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJodWIifQ.c2lnbmF0dXJlLXNlbnRpbmVs"
BASIC = "dXNlcjpzM2NyZXQtYmFzaWM="  # user:s3cret-basic
COOKIE = "sessionid=ck5ess10nSentinel; theme=dark; csrf=csrfSentinel9"
QUERY_TOKEN = "qT0kenSentinel42"
SENTINELS = (SECRET, OTHER_KEY, JWT, BASIC, QUERY_TOKEN, "eyJhbGci", "c2lnbmF0dXJl", "dXNlcjpz",
             "ck5ess10nSentinel", "csrfSentinel9", "theme=dark")


def leaky():
    return RuntimeError(
        # Short enough that, with the credentials out, it isn't cut at 300 characters.
        "ConnectionId: 4f1c2d9e8b7a4c3d9e8f7a6b5c4d3e2f "
        f"wss://westus3.stt.speech.microsoft.com/speech/v1?token={QUERY_TOKEN} key {SECRET} "
        f"{{'Ocp-Apim-Subscription-Key': '{OTHER_KEY}', 'Authorization': 'Bearer {JWT}', "
        f"'Cookie': '{COOKIE}'}}\nAuthorization: Basic {BASIC}\nSet-Cookie: {COOKIE}; Path=/")


class RedactTests(SimpleTestCase):
    def test_credentials_are_taken_out(self):
        """The whole value of a credential's header, field or URL parameter goes, whatever its scheme
        or format."""
        cases = [  # (text, what it must become)
            ("Ocp-Apim-Subscription-Key: abcDEF123", "Ocp-Apim-Subscription-Key: [redacted]"),
            ("{'Ocp-Apim-Subscription-Key': 'abcDEF123'}", "{'Ocp-Apim-Subscription-Key': '[redacted]'}"),
            ('"authorization": "Bearer abc.def-ghi"', '"authorization": "[redacted]"'),
            ("Authorization: Bearer abc.def-ghi", "Authorization: [redacted]"),
            ("Authorization: Basic dXNlcjpwYXNz\nHost: h", "Authorization: [redacted]\nHost: h"),
            ('Proxy-Authorization: Digest username="u", response="r"', "Proxy-Authorization: [redacted]"),
            ("('Authorization', 'Basic dXNlcjpwYXNz')", "('Authorization', '[redacted]')"),
            ("Cookie: sessionid=abc; theme=dark", "Cookie: [redacted]"),
            ("Set-Cookie: sessionid=abc; Path=/; HttpOnly", "Set-Cookie: [redacted]"),
            ("{'Cookie': 'sessionid=abc; theme=dark', 'Host': 'h'}", "{'Cookie': '[redacted]', 'Host': 'h'}"),
            ("cookie=sessionid=abc; theme=dark", "cookie=[redacted]"),
            ("X-Api-Key: abc", "X-Api-Key: [redacted]"), ("x-ms-auth-token: abc", "x-ms-auth-token: [redacted]"),
            ("api_key=abcDEF123 then", "api_key=[redacted] then"),
            ("subscription-key: abcDEF123", "subscription-key: [redacted]"),
            ('"access_token": "abc"', '"access_token": "[redacted]"'),
            ("GET /v1?language=en&key=abcDEF123&x=1", "GET /v1?language=en&key=[redacted]&x=1"),
            ("wss://h/v1?language=en-US&Ocp-Apim-Subscription-Key=abc&x=1",
             "wss://h/v1?language=en-US&Ocp-Apim-Subscription-Key=[redacted]&x=1"),
            ("wss://h/v1?token=abcDEF123", "wss://h/v1?token=[redacted]"),
            ("wss://h/v1?access_token=abcDEF123#x", "wss://h/v1?access_token=[redacted]#x"),
            ("https://h/p?sig=abc&se=2026", "https://h/p?sig=[redacted]&se=2026"),
            ("https://h/cb?code=abc", "https://h/cb?code=[redacted]"),
        ]
        for text, want in cases:
            with self.subTest(text):
                self.assertEqual(redact(text), want)
        self.assertEqual(redact("refused s3cr3tvalue here", "s3cr3tvalue"), f"refused {REDACTED} here")
        self.assertEqual(redact("x", "", None, "ab"), "x")  # no secret, or too short to be one
        self.assertEqual(redact(None), "")
        out = redact(str(leaky()), SECRET)
        for s in SENTINELS:
            self.assertNotIn(s, out)

    def test_the_support_detail_stays(self):
        """A URL's host and path, a status, a ConnectionId: support needs them, and they aren't secret."""
        self.assertEqual(redact(DETAIL), DETAIL)
        for text in ("server rejected WebSocket connection: HTTP 401", "status code: 403",
                     'File "/usr/local/lib/python3.12/site-packages/websockets/asyncio/client.py", line 9',
                     "TimeoutError: Azure Speech didn't answer within 30 s"):
            self.assertEqual(redact(text), text)
        self.assertIn("ConnectionId: 4f1c2d9e8b7a4c3d9e8f7a6b5c4d3e2f", redact(str(leaky()), SECRET))
        self.assertIn("wss://westus3.stt.speech.microsoft.com/speech/v1?token=",
                      redact(str(leaky()), SECRET))


# What the deny-list redactor missed (and more): the allow-list keeps none of it, with or without
# the redactor. A password in a URL's user part, a bare bearer token, a cookie after one already
# redacted, a query parameter of any name, and a credential in a read error's text.
USERINFO = "us3rInfoSentinel"
BEARER = "b3arerStandaloneSentinel"
AFTER_REDACTED = "afterRedactedSentinel"
ODD_QUERY = "oddQuerySentinel"
REASON = "reasonPhraseSentinel"
HEX_KEY = "c5e7f1c2a9b8d4e6f0a1b2c3d4e5f6a7"  # a synthetic 32-hex key (a letter first), as a Speech status
ALL_SENTINELS = SENTINELS + (USERINFO, BEARER, AFTER_REDACTED, ODD_QUERY, REASON, HEX_KEY)
SPEECH_HOST_PATH = "wss://westus3.stt.speech.microsoft.com/speech/v1"


def leaky_all():
    return RuntimeError(
        f"{leaky()} wss://admin:{USERINFO}@westus3.stt.speech.microsoft.com/speech/v1?x={ODD_QUERY} "
        f"Bearer {BEARER} Cookie: [redacted]; csrf={AFTER_REDACTED}")


def leaky_http(code):
    """An HTTP error whose reason phrase and headers quote credentials."""
    headers = websockets.datastructures.Headers()
    headers["Set-Cookie"] = COOKIE
    headers["WWW-Authenticate"] = f"Bearer {BEARER}"
    return websockets.exceptions.InvalidStatus(websockets.http11.Response(code, f"Nope {REASON} {SECRET}", headers))


class SecretTests(_Clips, TestCase):
    """The log and the index keep an allow-list of structured fields (kind, status, class,
    connection id, URL scheme, host and path), never an exception's text: the page, the row and
    Undo replies, the progress JSON, the index and the export never hold a credential, and the
    deny-list redactor isn't needed for that (it is switched off here)."""

    def setUp(self):
        super().setUp()
        self.admin = User.objects.create_user("admin", password="pw", is_staff=True)
        self.client.force_login(self.admin)
        p = patch.object(config, "speech_key", return_value=SECRET)
        p.start()
        self.addCleanup(p.stop)

    def assertClean(self, text, where):
        for s in ALL_SENTINELS:
            self.assertNotIn(s, text, f"{s[:8]}... in {where}")

    def test_a_url_keeps_its_scheme_host_and_path_only(self):
        self.assertEqual(ai_review.safe_url(f"wss://admin:{USERINFO}@Host.example:8443/a/b?key={SECRET}#f"),
                         "wss://host.example/a/b")
        for bad in (None, "", "not a url", "wss://[::1", "/just/a/path"):
            self.assertIsNone(ai_review.safe_url(bad), bad)

    def test_a_diagnostic_holds_only_well_formed_fields(self):
        exc = ai_review.ReviewError(f"text {SECRET}", kind=ai_review.REFUSED, status=f"Forbidden {SECRET}",
                                    cls=f"Bad {SECRET}")
        exc.connection_id, exc.url = f"not-an-id {SECRET}", f"wss://u:{USERINFO}@h/p?k={SECRET}"
        self.assertEqual(ai_review.diagnostic(ai_review.REFUSED, exc), "kind=refused status=unknown url=wss://h/p")

    def test_only_recognised_codes_are_kept(self):
        """A status or code field holds a known Speech code or an HTTP status; anything else the
        service sends there (it could be anything, even a key) is kept as ``unknown``."""
        for code in ("Forbidden", "TooManyRequests", "BadRequest", "Error", "ServiceUnavailable",
                     "AuthenticationFailure", 401, 429, 503):
            self.assertEqual(ai_review.known_code(code), code)
        for code in (HEX_KEY, SECRET, "forbidden", "Forbidden ", "Weird", "", 0, 99, 600, -1, 4290,
                     True, 4.0, ["Forbidden"]):
            with self.subTest(code=code):
                self.assertEqual(ai_review.known_code(code), "unknown")
        self.assertIsNone(ai_review.known_code(None))
        for status in (HEX_KEY, "Weird", 7, ""):
            with self.subTest(status=status), self.assertRaises(ai_review.ReviewError) as cm:
                ai_review._phrase(json.dumps({"RecognitionStatus": status}))
            self.assertEqual(cm.exception.status, "unknown")
            if isinstance(status, str) and status:
                self.assertNotIn(status, str(cm.exception))
            self.assertEqual(ai_review.diagnostic(cm.exception.kind, cm.exception),
                             f"kind={cm.exception.kind} status=unknown")

    def test_no_credential_anywhere(self):
        ids = ids_for(6, "e")
        for clip_id in ids:
            self.clip(clip_id)
        dataset.wav_path(ids[3]).write_bytes(b"RIFF nope")  # damaged content: a skip
        real = ai_review._read_clip

        def read_clip(path):
            if path.stem == ids[4]:  # a read error that quotes a credential
                raise PermissionError(13, f"denied {SECRET} Bearer {BEARER}", f"/x/{USERINFO}")
            return real(path)

        url = "wss://admin:" + USERINFO + "@{region}.stt.speech.microsoft.com/speech/v1?token=" + QUERY_TOKEN
        speech = FakeSpeech(*[leaky_all()] * 3, *[leaky_http(401)] * 3, *[{"RecognitionStatus": "Forbidden"}] * 3,
                            *[{"RecognitionStatus": HEX_KEY}] * 3)  # a key where a status goes
        # Not relying on the redactor: it passes everything through here.
        with patch.object(dataset, "redact", lambda text, *secrets: "" if text is None else str(text)), \
                patch.object(ai_review, "SPEECH_URL", url), patch.object(ai_review, "_read_clip", read_clip), \
                patch.object(ai_review, "MAX_ERRORS_IN_A_ROW", 100), \
                self.assertLogs("voice.ai_review", "INFO") as logs:
            ai_review.run(ids, self.cfg, SECRET, speech, pause=0)
            with patch.object(dataset, "get", side_effect=leaky_all()):  # a crash
                ai_review.run(ids[:1], self.cfg, SECRET, FakeSpeech(), pause=0)
        logged = "\n".join(logs.output)
        self.assertClean(logged, "the log")
        # The structured fields are there, for support.
        cid = [c["headers"]["X-ConnectionId"] for c in speech.calls]
        want = {
            ids[0]: f"kind=unexpected class=RuntimeError connection={cid[2]} url={SPEECH_HOST_PATH}",
            ids[1]: f"kind=key status=401 class=InvalidStatus connection={cid[5]} url={SPEECH_HOST_PATH}",
            ids[2]: f"kind=refused status=Forbidden connection={cid[8]} url={SPEECH_HOST_PATH}",
            ids[3]: "kind=clip_damaged class=ValueError",
            ids[4]: "kind=clip_damaged class=PermissionError",
            ids[5]: f"kind=service status=unknown connection={cid[11]} url={SPEECH_HOST_PATH}",
        }
        for clip_id, diag in want.items():
            self.assertEqual(dataset.get(clip_id)["ai_error"], diag)
            self.assertIn(f"AI review of clip {clip_id} failed: {diag}", logged)
        self.assertRegex(logged, r"AI review crashed: kind=crashed class=RuntimeError at ai_review\.py:\d+ run")
        for clip_id in ids:
            self.assertClean(dataset.get(clip_id)["ai_error"] or "", f"{clip_id}'s ai_error")
        for f in dataset.root().glob("index.sqlite3*"):  # every byte of the index, the WAL too
            self.assertClean(f.read_bytes().decode("latin-1"), f.name)
        # The page (every filter), the progress JSON.
        for flt in ("", "unlabelled", dataset.AI_NEEDS_REVIEW):
            body = self.client.get(reverse("voice_dataset") + (f"?label={flt}" if flt else "")).content.decode()
            self.assertClean(body, f"the page ({flt or 'All'})")
        self.assertClean(self.client.get(reverse("voice_dataset_ai_review_json")).content.decode(), "the progress JSON")
        # A label on a failed clip, and its Undo: the rows they send back.
        rev = dataset.get(ids[0])["label_rev"] or 0
        resp = self.client.post(reverse("voice_dataset_label_json", args=(ids[0],)),
                                {"label": "true", "filter": "unlabelled", "rev": rev})
        self.assertEqual(resp.status_code, 200)
        self.assertClean(resp.content.decode(), "the label reply")
        resp = self.client.post(reverse("voice_dataset_restore_json"),
                                {"token": resp.json()["token"], "filter": "unlabelled"})
        self.assertEqual(resp.status_code, 200)
        self.assertIn("row_html", resp.json())
        self.assertClean(resp.content.decode(), "the Undo reply")
        # The export: no diagnostics at all, only the kind.
        resp = self.client.get(reverse("voice_dataset_zip"))
        data = b"".join(resp.streaming_content)
        self.assertClean(data.decode("latin-1"), "the ZIP")
        meta = [json.loads(line) for line in
                zipfile.ZipFile(io.BytesIO(data)).read("metadata.jsonl").decode().splitlines()]
        self.assertEqual(len(meta), 6)
        for m in meta:
            self.assertFalse({"ai_error", "ai_audio_sig", "ai_audio_stat", "last_error"} & set(m), m["id"])
            self.assertIn("ai_error_kind", m)
        self.assertEqual({m["ai_error_kind"] for m in meta},
                         {ai_review.UNEXPECTED, ai_review.KEY, ai_review.REFUSED, ai_review.SERVICE,
                          ai_review.CLIP_DAMAGED})

    def test_the_no_key_line_is_with_the_other_messages(self):
        """Under "Last run", above the description; red, with no Hide."""
        self.clip(CLIP)
        self.assertTrue(ai_review._claim(1))  # as start() does: the run has a "Last run" line
        ai_review.run([CLIP], self.cfg, "k", FakeSpeech("Hey Juniper"), pause=0)
        with patch.object(config, "speech_key", return_value=""):
            body = self.client.get(reverse("voice_dataset")).content.decode()
        line = f'<small class="vd-no vd-ai-nokey" id="vd-ai-nokey">{escape(ai_review.NO_KEY)}</small>'
        self.assertEqual(body.count(line), 1)
        at = body.index(line)
        self.assertLess(body.index('id="vd-ai-last"'), at)
        self.assertLess(at, body.index('id="vd-ai-msg"'))
        self.assertLess(at, body.index("Sends each unlabelled clip"))
        self.assertNotIn(line, self.client.get(reverse("voice_dataset")).content.decode())  # a key: no line

