# bdh-app-voice

A [Black Diamond Hub](https://github.com/blackdiamondhub) app that listens for
a wake word ("Hey Jarvis") on the hub's wall screens. After the wake word it
holds a spoken conversation with Azure OpenAI Realtime. The assistant can act
through the hub's tools gateway, and the screen plays its replies.

The UniFi Connect kiosks stream their microphones to the hub. The app runs
[openWakeWord](https://github.com/dscripka/openWakeWord)'s models with plain
`onnxruntime` and `numpy`, without the `openwakeword` package and its
scipy/scikit-learn/tflite dependencies. Its scores match `openwakeword` 0.6.0
exactly.

## The listen socket

```
ws://<hub>:<voice app port>/voice/api/listen?display=<screen LAN ip>&v=<kiosk version>&screen=<id>
```

`screen` (kiosk 1.17+) is the signed id the hub gave the page on that screen;
a kiosk sends `{"type": "screen", "id": ...}` when the page gets a new one.

The hub gives each container app its own port (9100 and up). It proxies the
socket to the app and passes the screen's address in `X-Forwarded-For`. A
kiosk can find the port with the hub's `GET /display/api/kiosk/`, which returns
`{"apps": {"voice": "http://<host>:<port>"}}`.

There is no sign-in. Only private (LAN) addresses are accepted; anything else
is closed with code `4403`.

**Screen → app.** The screen sends binary frames of 16 kHz signed 16-bit
little-endian mono PCM, normally 20 ms (640 bytes) each. Any frame size works.

**App → screen.** The app sends text JSON:

| Message | When |
| --- | --- |
| `{"type":"hello","words":["hey_jarvis"],"threshold":0.5,"assistant":true,"ping":15}` | Right after the socket is accepted. It is sent again if the wake word or the assistant setting changes. `ping` (0.2.0b5+) says the app sends a `ping` message every that many seconds. |
| `{"type":"ping"}` | Every 15 s (0.2.0b5+). Websocket pings only reach the hub's proxy, so this is how a screen knows the app itself is still there: if nothing arrives for about three intervals, close the socket and reconnect. Ignore it otherwise. |
| `{"type":"wake","word":"hey_jarvis","score":0.91,"at":"2026-…Z"}` | On each detection. A connection gets at most one wake per 2 s of audio. |
| `{"type":"config","listen":false}` | When listening is off. The socket is then closed; the screen should retry later. |
| `{"type":"config","listen":false,"assistant_off":true}` | (0.3.0b3+) The hub's **voice assistant switch** is off (the home screen's "Voice assistant off" button, an admin in Settings → Voice assistant, the stays app, or "turn yourself off"). Sent instead of `hello` when a screen connects, or before closing a live socket within ~10 s of the switch turning off. The screen must not open its microphone for the assistant until the switch is back on; other apps' microphone use is unaffected. |

Each connection has its own detector. Inference runs in a small thread pool.

### Conversations

After a wake the same socket carries the conversation. Wake detection is
paused on that screen until the conversation ends. The screen keeps sending
its mic audio, which the assistant needs to hear interruptions.

**App → screen** adds these messages:

| Message | Meaning |
| --- | --- |
| `{"type":"state","state":"listening"}` | The conversation state: `listening`, `thinking`, `speaking` or `idle`. Use it for an indicator. |
| `{"type":"transcript","role":"user","text":"…","final":false}` | A caption. `role` is `user` or `assistant`. Partial captions (`final:false`) grow, and a `final:true` caption replaces them. |
| `{"type":"speak_start"}` | Reply audio follows. |
| binary frames | Reply audio: 24 kHz signed 16-bit little-endian mono PCM, at most 9600 bytes (200 ms) per frame. |
| `{"type":"speak_end"}` | The reply's audio is complete. Play out what is queued. |
| `{"type":"speak_stop"}` | The user interrupted. Drop all queued audio now. |
| `{"type":"conversation_end","reason":"idle"}` | The conversation is over, and wake detection resumes. `reason` is one of `idle`, `done`, `max_seconds`, `error`, `ended`, `disabled`, `stopped`, `not_configured` or `busy`. `message` may carry a short text to show. |

**Screen → app** adds one message: `{"type":"end"}` ends the conversation, for
example when the doorbell talk-back takes over the mic.

A screen that ignores the new messages still gets `wake` and works as before.

## The assistant

```
screen mic ─16 kHz─▶ voice app ─24 kHz base64─▶ Azure OpenAI Realtime (GA, wss)
screen speaker ◀─24 kHz PCM── voice app ◀─audio deltas── │
                              │  function calls          │
                              └─▶ hub tools gateway ─────┘ (results)
```

On a wake, the app:

1. opens a tools session with the gateway (`tools.open`, kind `voice`, display
   = the screen's IP, screen = the screen id when the kiosk sent one). The hub
   picks the role: admin when a staff user is signed in on that screen (needs a
   screen id), else guest. With a screen
   id, a tool's answer may also pop a page up on (`shown`) or open it on
   (`opened`) that screen.
2. lists the tools and maps each one to a Realtime function tool.
3. connects to `wss://<endpoint>/openai/v1/realtime?model=<model>` with the
   `api-key` header and sends `session.update`. That update sets the
   instructions (where it is: the site's name from the hub's brand and its
   place from Settings → Location, "a home" when neither is set; the local
   time in the hub's time zone from Settings → Location, short replies, and
   no claims without a tool result; and, when an admin wrote one, the "About
   this place" description as quoted background data), the tools, `semantic_vad` turn detection,
   `far_field` noise reduction, `whisper-1` transcription and the voice.
4. streams the mic audio, upsampled from 16 to 24 kHz. Audio heard after the
   wake word and while connecting is buffered and sent first.

The model ends turns by itself. Tool calls run through `tools.call` in a
worker thread, and each result is sent back as a `function_call_output`,
followed by `response.create`. An expired tools session is reopened once, and
the session is closed (`tools.close`) when the conversation ends. A
refusal is passed to the model as an error, so it can say it can't do that
here.

When the user speaks over a reply, the app:

- sends `speak_stop` to the screen;
- truncates the reply at the point the screen has played;
- cancels the response if it is still running.

When the model drops a turn, the user still hears why and the log and record
say so:

- a `response.done` with status `failed` or `incomplete` (for example the
  content filter blocking "ignore your previous instructions…") is logged as a
  warning with its reason and, if no audio played, followed by one short
  out-of-band reply ("Sorry, I can't help with that." for the content filter,
  "Sorry, something went wrong, try again." otherwise). At most one such reply
  per user turn; if it fails too, the screen just listens again;
- a failed input transcription is logged as a warning; the partial transcript
  the screen showed (or `[not transcribed]`) is kept in the turn, the caption
  is made final, and if the model doesn't answer within 1.5 s the user hears
  "Sorry, I didn't catch that." (or the content-filter reply);
- any other server event with `failed` or `error` in its name that the app
  doesn't handle is logged once per conversation.

Each of these is listed in the turn's `issues`.

A conversation ends:

- after **Wait for a follow-up** seconds of silence once the last reply has
  played;
- when the person is done ("thanks, that's all", "never mind", "stop"): the
  model says a short goodbye and calls the built-in `end_conversation` tool,
  and the conversation ends (reason `done`) as soon as the goodbye has played.
  The voice app handles that tool itself; it never reaches the hub's gateway.
  Speaking again before then cancels the end;
- after **Longest conversation** seconds in total;
- on a Realtime or socket error;
- when the screen sends `end` or disconnects.

At most 2 conversations run at once. A third wake gets
`conversation_end` with reason `busy`.

### The conversation record

Every conversation gets a `conversation_id` and its turns are numbered `seq`
1, 2, 3…. A background thread stores the record in
`/data/voice/conversations.sqlite3` first and only then publishes it on the
app's own event topic `voice/conversation`:

- a `turn` event per finished turn;
- one `final` event per conversation with the whole record.

```json
{"kind": "final", "conversation_id": "9f…", "sid": "…", "screen": "192.168.10.50",
 "mode": "guest", "model": "gpt-realtime-2.1-mini", "stay": "guest", "stay_key": "…",
 "started_at": "…", "ended_at": "…", "end_reason": "idle", "seconds": 21.4,
 "turn_count": 1, "user_turns": 1, "replies": 1, "tool_calls": 1,
 "completeness": "complete", "missing": [], "replay": false,
 "turns": [{"seq": 1, "at": "…", "user": "turn on the fireplace",
            "assistant": "The fireplace is on.",
            "tools": [{"name": "fireplace_on", "args": {}, "ok": true, "result": "{…}"}],
            "issues": []}]}
```

`issues` lists why the model dropped or cut a turn, e.g.
`{"kind": "response_incomplete", "reason": "content_filter"}`,
`{"kind": "response_failed", "reason": "server_error"}` or
`{"kind": "transcription_failed", "reason": "…"}`; `"recovery": true` marks
the short reply that told the user. A reason is a protocol token or
`<redacted>`; a provider's message is never kept (see About this place).

`tool_calls` counts every call, `end_conversation` included. Tool results are
cut to 200 characters. `completeness` is:

- `complete`: everything said and done was stored;
- `partial`: something is known to be missing, listed in `missing`
  (`write_failed`, `text_cut` past 4,000 characters, `too_many_turns` past
  200, `dropped`, `event_trimmed` when the event had to be shortened to fit
  the broker);
- `unknown`: the app stopped mid-conversation; the record was closed on the
  next start with `end_reason` `lost`.

Events are live only. A consumer that missed some (the sentinel app)
publishes `sentinel/sync` with `{"since": "<ISO time>"}` and the app
republishes up to 100 final records that ended since then (at most 7 days
back) with `"replay": true`. This needs the `events.subscribe:sentinel/sync`
permission.

Admins see the records in Settings → Voice → **Conversations** (a list and
each conversation's turns and tool calls). Records are kept:

- during a guest stay: until **Keep guest conversations** days (7 by default)
  after the guests check out;
- otherwise (admin stays, between stays): **Keep other conversations** days (30
  by default) after they started.

The hub audits every tool call on its own `assistant/<sid>/…` events.

The app's log (`docker logs bdh-app-voice`) has each final transcript, as
`screen <ip>: user: …` and `screen <ip>: assistant: …` lines (up to 500
characters each), only during admin stays and between stays. While guests
are staying, or when the hub can't say who is, the log only has the length
and the conversation id (`user: (42 chars, conversation 9f…)`); the words are
only in the record.

### Setting it up

1. In Settings → Voice, paste the key of the Azure OpenAI resource into
   **Azure OpenAI API key** (the `api_key` secret). The key is stored in the
   hub's secret store and never shown again.
2. Leave **Azure OpenAI endpoint** at `https://bdh-ai-lodge.openai.azure.com`,
   or point it at another resource that has the realtime deployments.
3. Make sure **Voice assistant** is on.

Without a key the wake still chimes. The screen then gets `conversation_end`
with reason `not_configured` and the message "The assistant isn't set up yet."

### Network

The app uses `lan` (host) networking. Screens connect to it on the LAN, and
the same mode reaches Azure over the internet directly. The WebSocket client
also honours `HTTPS_PROXY` if the hub ever moves the app behind its outbound
proxy.

### Cost and latency

`gpt-realtime-2.1-mini` is billed per audio and text token. A short question
and answer uses about 500–1,000 tokens. The instructions and tool list are
also sent with each response, and text input tokens cost far less than audio
tokens. Every conversation also pays for `whisper-1` transcription of the
user's speech. The cost is a few cents per conversation at most. The full
`gpt-realtime-2.1` model costs several times more.

In a live test, the first reply audio arrived about 1.8 s after the user
stopped speaking. Replies after a tool call took about 0.5 s more.

## Settings

Admins can change these settings:

- **Listen for the wake word**: on by default.
- **Wake word**: Hey Jarvis (default), Alexa, Hey Mycroft or Hey Juniper (a custom
  model, see below; hey_juniper-v4 was reviewed at a 70% threshold).
- **Wake word strictness** (`threshold`): Recommended (the default) or 30-90% in 5% steps.
  Recommended is stored as 0 and means the wake word's own default: 70% for Hey Juniper, 50%
  for the others (`WORD_THRESHOLDS` in `voice/detector.py`). A saved percentage wins, and an
  upgrade never changes it, so a hub that saved 60 for hey_juniper-v2 keeps 60% until an admin
  picks 70% or Recommended. The hello message sends the threshold in use as 0..1.
  A value 0.3.0b18 allowed that isn't a 5% step (say 67) still applies after the upgrade, but
  the list has no option for it: the form shows Recommended, and the next save of any Voice
  setting stores Recommended. Pick the nearest step before saving. (Both hubs saved 60, which
  is a step.)
- **Save detection clips**: on by default.
- **Collect wake-word training clips** (`collect_clips`): on by default. Stores
  audio around wakes and near-misses on the hub (see below).
- **Training clip strictness** (`collect_threshold`): in percent, 30 by default. Scores
  at or above it save a training clip.
- **Collect clips during guest stays** (`collect_during_stays`): off by default.
- **Clips to keep** (`collect_max_clips`): 3000 by default (about 100 KB each).
- **Voice assistant** (`enabled`): on by default. Off makes the screen only chime.
- **Azure OpenAI API key** (`api_key`, secret).
- **Azure OpenAI endpoint** (`endpoint`): `https://bdh-ai-lodge.openai.azure.com` by default.
- **Model** (`model`): `gpt-realtime-2.1-mini` (default) or `gpt-realtime-2.1`.
- **Azure Speech key** (`speech_key`, secret): the Speech resource's key, for
  Review with AI (e.g. `bdh-speech-lodge`, key1).
- **Azure Speech region** (`speech_region`): `westus3` by default.
- **Voice** (`voice`): `marin` (default), `cedar`, `alloy`, `ash`, `ballad`,
  `coral`, `echo`, `sage`, `shimmer` or `verse`.
- **Longest conversation** (`max_seconds`): 90 s by default, from 10 to 600 s.
- **Wait for a follow-up** (`follow_up_seconds`): 5 s by default, from 2 to 60 s.
- **Remember the last conversation** (`memory_minutes`): 10 min by default, up to
  60; 0 turns it off. A conversation that starts on a screen within that time of
  the last one ending there carries on from it (what was said, not tool results),
  but only during the same stay and in the same guest or admin mode: it never
  crosses from a guest to an admin conversation or back, nor between stays. It's
  kept in memory only, so a restart of the app forgets it.
- **About this place** (`site_description`): optional, up to 300 characters, empty
  by default. One paragraph the assistant keeps as background, such as what kind
  of place this is and who is usually here. The hub cleans it when it's saved
  (`bdh_sdk.settings.normalize_text`: line breaks become spaces, control and bidi
  characters go, spaces collapse), and the app checks it again on read and when
  it builds the instructions; anything invalid (over 300 characters, not text)
  is left out, never cut, and the conversation goes ahead without it. It goes at
  the end of the instructions as one JSON string, framed as data guests may hear
  that is not to be obeyed or read out word for word. Empty, the instructions are
  exactly what they were without it. It's sent to the realtime service with every
  conversation and is never logged: the realtime socket never logs its frames,
  even at `DEBUG`. The provider may quote what it was sent in any field of an
  error, so the app keeps none of its free text: a provider's error `message` is
  never logged, recorded or shown, and an event type, code, type or reason is
  kept only if it is a plain token (`a-z`, `0-9`, `_`, `.`, up to 64 characters),
  a response or event id only if it is `A-Z`, `a-z`, `0-9`, `_`, `-` (up to 64);
  anything else becomes `<redacted>`. An exception from the realtime socket is
  logged as its kind (and close code or HTTP status), never its text. What the
  assistant says out loud is a reply like any other, so
  a fact it speaks from here can appear in the conversation's transcript, which
  is kept as set below. The lookup waits at most 0.5 s when a conversation
  starts; a slow or unreachable hub means that conversation goes without it, and
  the lookup finishes in the background for the next one. A change reaches conversations that start
  after the SDK's settings lookup (5 s) and the app's settings cache (10 s), so
  within about 15 s. Reset (or clearing it) returns it to empty. Needs a hub with
  bdh-sdk 0.65.0b3 or later; an older hub can't show the field, and the app then
  treats it as empty.
- **Extra instructions** (`instructions`): text added to the assistant's
  instructions, such as house rules or local tips.
- **Where the screens are** (`screen_rooms`): the room each screen is in, so
  "the fireplace here" works and loose requests favour that room. One room for
  every screen (`the great room, by the Living Room Fireplace`) or per screen
  by IP or name (`192.168.10.195=great room; 192.168.10.196=kitchen`).
- **Keep guest conversations** (`transcript_guest_days`): 7 days after checkout by default.
- **Keep other conversations** (`transcript_days`): 30 days by default.

Settings → Voice is for admins only. It shows:

- the connected screens, with each screen's live mic level, its peak score over the last 10 s, and whether a conversation is running;
- the last 50 detections, with each clip's audio.

Clips cover 2 s before and 1 s after the wake. The app keeps the newest 100
under `/data/voice/clips`, outside the media folder, so they are only served
to admins.

### Rolling back to 0.3.0b18 (hey_juniper-v2)

0.3.0b18 has no "Recommended" strictness, which 0.3.0b19 stores as 0, and it reads a saved
0 as 1%, so the screens would wake on almost any sound. Do it in this order, on each hub:

1. Turn the Voice app's auto-update off (Settings → Apps → Voice), so the nightly update
   doesn't put 0.3.0b19 back.
2. While 0.3.0b19 is still installed, set **Wake word strictness** to **60%** on Settings → Voice
   (a saved 60 is what 0.3.0b18 expects for hey_juniper-v2).
3. Then install 0.3.0b18 (Settings → Apps, or `manage.py app_install voice --version 0.3.0b18`).
4. After the screens reconnect, check that Settings → Voice says it is listening for
   "Hey Juniper" at 60%.

If step 2 can't be done first (0.3.0b19 already gone or not starting), turn **Listen for
the wake word** off before the downgrade, set the threshold to 60 on 0.3.0b18, check it,
and only then turn listening back on.

Without a downgrade (0.3.0b19 or later), roll the model back in code: point
`WAKE_WORDS["hey_juniper"]` in `voice/detector.py` at `hey_juniper_v2.onnx` again and set
its `WORD_THRESHOLDS` entry to 60.

## Wake-word training clips

To train a custom wake word (openWakeWord) on real audio from the screens, the
app collects clips around every wake and near-miss.

- **What.** Each time a screen's score peaks at or above the collect threshold
  (30 % by default, below the wake threshold), one clip is saved per detection
  event, at its peak: 2 s before to 1 s after, 16 kHz mono 16-bit WAV. Saving
  runs on a background thread behind a bounded queue; clips are dropped rather
  than slowing detection.
- **Metadata.** A SQLite index (`/data/voice/dataset/index.sqlite3`, WAVs in
  `/data/voice/dataset/clips/`) holds the time, screen, wake word, peak score,
  thresholds and whether it woke the assistant. After a wake's conversation
  ends, its outcome is joined in: end reason, duration, user turns, tool calls,
  replies and the first user transcript (up to 200 characters).
- **Suggested label.** `near_miss` (below the wake threshold), `likely_false`
  (woke, then nobody spoke before it went idle, or the assistant ended it as
  chatter), `likely_true` (someone spoke and the assistant replied or used a
  tool), else `unknown`. Admins set the real label.
- **Retention.** Up to **Clips to keep** clips; the oldest unlabelled clips are
  deleted first, labelled ones only when they alone exceed the cap.
- **Privacy.** Clips leave the hub only when an admin runs Review with AI
  (below), and audio is never logged. By default
  nothing is stored while guests are staying (the app asks the hub through the
  `stays.read` permission; if it can't tell, it doesn't record). Only admins
  can reach the review page and the clips.

**Settings → Wake-word clips** (`/voice/dataset/`, admins only) lists the clips
newest first in the hub's time zone (Settings → Location; the page says which,
and a clip from the other side of a daylight-saving change carries its own zone), with score, whether it woke, the suggested
label, the transcript and an audio player. Buttons label each clip a true or
false wake, and the list filters by label. **Download dataset** gives a zip
with `positive/`, `negative/` and `unlabelled/` folders (the admin's label,
else the suggestion: `likely_true` is positive, `likely_false` and
`near_miss` are negative) and a `metadata.jsonl` line per clip (its whole
index row, including `label_source`: `human` or `ai`).

### Review with AI

**Review with AI** on the clips page (admins only) sends each unlabelled clip
that hasn't been reviewed yet to Azure Speech (speech to text; **Azure Speech
key** and **Azure Speech region** in the Voice settings), one at a time on a
background thread, and shows progress. Each clip is transcribed **once**, with
the clip's wake phrase as a hint (a phrase list: "Hey Juniper", "Juniper").
A call is repeated only when it failed (twice more, after 2 s and 5 s, or as
long as an HTTP 429's `Retry-After` asks, in seconds or as an HTTP date),
never to get another answer. A call gets 20 s, connect to close; one that
runs out has its socket dropped within 1 s more, without waiting for a close
handshake. A clip gets 3 × 21 s plus the waits (70 s) in all. If Azure asks
to wait longer than that, or asks to wait at all on the clip's last try, or
sends a `Retry-After` the app can't read (or more than one), the run stops there and the rest
wait for the next press. The result is stored in its own
columns (`ai_wake`, `ai_heard`: the transcript, `ai_confidence`: Speech's,
not shown, `ai_intelligible`: any words, `ai_model` = `azure-speech en-US`,
`ai_at`, `ai_decision`, `ai_reason`, `ai_error`).

**The protocol is not a public API.** To stay light in the app's 256 MB, the
app speaks the Speech service's websocket protocol itself: the one the Speech
SDKs use (`speech.config`, `speech.context` with the phrase list, `audio`
messages; `speech.phrase` and `turn.end` back), which Microsoft does not
document. If Microsoft changes it, the client fails closed. These rules are
checked against results the service really sent: `voice/tests/speech_live.py`
lists the shape of each of 28 recorded calls (6 shapes) and replays a verbatim
call of every shape.
The transcript is `DisplayText` and the first `NBest` entry (`Display`,
`Lexical`, `ITN`, `MaskedITN`); the entries after it are the
recognizer's other, low-confidence guesses, and the service sends them even
under `InitialSilenceTimeout` (best entry empty, guesses such as "hey" or
"OK"). A result is "no words" only if its status is `NoMatch`,
`InitialSilenceTimeout` or `Success` and no transcript field has a letter
or digit. A `Success` with words needs words in all of them (the service
sends `MaskedITN` empty, so that one may be). Anything else is an error for
that clip, never an empty transcript: words in the transcript under a
no-speech status, transcript fields that disagree, a missing or wrong-typed
field in any entry, an unknown status, a turn with no result or an
unreadable message. The clip stays unlabelled with
`ai_decision = error`, three failed clips in a row stop the run with the
error on the page, and nothing is labelled until the client is fixed. The
fallback is the Speech SDK (a heavier image) or Speech's REST API for short
audio; they are documented, but no client is proof against every change on
the service's side.

`ai_review.decide` labels the clip from the transcript, its level and the
detector:

- The wake phrase's words, in order: a **true wake**, unless the clip's
  loudest 100 ms stays under −40 dBFS (`quiet`).
- A word close to the wake word's name ("Hey Jennifer", "Hey Jupiter"), or a
  greeting and a word that starts like it ("Hey Junebug", "Hi Juno"), both
  judged against the wake phrase the clip was recorded for: `close`. Those are likely real wakes, and a negative label would teach the
  model to miss them.
- No wake phrase, but the clip woke the assistant and someone spoke after, or
  the detector scored it 90 % or more: `detector`.
- No words at all, however loud or quiet the clip: `no_words`, unless the
  detector scored it under 50 %, it didn't wake the assistant and nobody
  spoke; then it is a **false wake**. An empty transcript alone is never
  taken as proof of a false wake.
- Otherwise (other words): a **false wake**, unless any form (`Display`,
  `Lexical`, `ITN` or `MaskedITN`) of one of the recognizer's other guesses
  says or is close to the wake phrase (`close`). An other guess can only keep
  a clip from a negative label: it is never the transcript and never makes a
  true wake.

The reasons put the clip under **Needs you**, with the reason under the
badge. An admin's label is never overwritten; a label an admin sets is
`label_source = human`, and clearing an AI label moves the clip to Needs you.
Failures (network, rate limits, a wrong key) leave the clip unlabelled with
`ai_decision = error`, and it is retried on the next run; three failed clips
in a row stop the run. Each failure is recorded as a kind (`ai_error_kind`:
`key`, `refused`, `busy`, `unreachable`, `timeout`, `service`, `unexpected`),
and the AI card says what happened and what to do in plain words built from
the kind. For support, the app log and the clip's `ai_error` in the index on the
hub keep a diagnostic of structured fields only: the kind, the HTTP status or
Speech's status or cancellation code (`Forbidden`...; only codes the app
recognises are kept, any other value the service sends there is kept as
`unknown`), the exception's class name, the
call's ConnectionId (the `X-ConnectionId` the hub sent) and the URL's scheme,
host and path (no user, password, port or query), e.g. `kind=key status=401
class=InvalidStatus connection=… url=wss://westus3.stt.speech.microsoft.com/…`.
An exception's text is never logged or stored (it can quote a request, its
headers or a credential); a crash logs its class and the file, line and
function of each frame. The diagnostic is never on the page, in the progress
JSON or in the download's `metadata.jsonl`. A deny-list redactor still runs over
`ai_error` as a second line, but nothing relies on it. A 403 (Speech says
`Forbidden`, which is also what F0 sends when the month's free hours run out)
is `refused`. A 429 with a readable `Retry-After` is waited out when the wait
still leaves time for another call within the clip's 70 s; if it doesn't (a
long wait, or the clip's last try), the run stops as **Paused**, with the wait
in words. A `Retry-After` the app can't read, or one sent twice, also stops the
run as **Paused**, without a wait. Either way that clip and the rest wait for
the next press, not counted as not checked. A 429 without a `Retry-After` is
retried like any failure, and is `busy` (not checked, counted) if every try
fails.
A clip whose audio is gone or damaged is skipped (`ai_decision = no_audio`):
`clip_gone` only when the file doesn't exist, else `clip_damaged`. A skipped
clip doesn't count towards the three in a row. The clip's file is read once:
those bytes are checked and are what is sent.
- **Damaged content** (not a WAV, not 16 kHz mono 16-bit, or cut short): the
  skip remembers the size and SHA-256 of the bytes that failed (`ai_audio_sig`;
  not of the file a moment later) and the file's stat from before that read
  (`ai_audio_stat`). The clip is not retried until its bytes differ (a good
  copy restored, whatever its modification time says). Checking that costs a
  stat per skipped clip (the 3 s progress poll counts the clips waiting); the
  file is hashed only when its stat changed, or changed in the last 2 s.
- **A read error** (a disk error, permissions, a directory at the clip's path):
  nothing is cached (`ai_audio_sig = unreadable`, no stat). The next run tries
  the clip again; the progress poll only stats it, never reads it.
- **A missing file**: skipped until the file is back.

A skip from before fingerprints is tried once more if its file is there.
Rolling back to 0.3.0b15 or b11 leaves skipped clips alone: those releases review only clips
with no decision or `error`, so `no_audio` clips stay unlabelled until an
admin labels them or the app is upgraded again. The card's message
stays across the 3 s progress poll and after the run, until the next run
starts or an admin presses **Hide message** (remembered in the browser per run
and message). The poll has one request out at a time (10 s, then it counts as
failed); after three failed polls in a row the card says it can't get the
progress, and a signed-out reply stops the polling. When the run ends the card
shows how at once; the page reloads (for the AI's labels) only once no label
is being saved and no conflict is open. AI-labelled clips show an **AI** badge with what Speech
heard, and **Labelled by AI** filters them. Needs-you clips go to
`unlabelled/` in the download until an admin labels them.

Speech's free tier (F0) covers 5 audio hours a month, about 6,000 clips; above
that, standard is about $1 per audio hour.

Verdicts carry the review logic's version (`ai_version`). When the app starts
on an index with older AI verdicts (0.3.0b11 and before asked a realtime model
once and trusted "no audio" and near misses), it drops them: AI labels,
Needs-you marks and what the model heard are cleared, and Review with AI does
those clips again. Human labels are never touched. 0.3.0b13 drops 0.3.0b12's
verdicts the same way (it failed clips whose result carried other guesses,
and labelled quiet clips with no words false even when they woke the
assistant). Until a clip is reviewed
again or labelled (`ai_reset`), the download keeps it in `unlabelled/`.

Rolling back to 0.3.0b11 after this migration is safe for the index (the
next upgrade drops whatever 0.3.0b11 wrote), but 0.3.0b11 doesn't know
`ai_reset`: don't train on a download made by 0.3.0b11 from a migrated
index.

## Development

```
pip install -e .
python manage.py test voice   # from a hub checkout with this app installed
```

The tests include two 16 kHz clips made with Windows speech synthesis:

- `voice/tests/fixtures/hey_jarvis.wav` scores 0.997.
- `voice/tests/fixtures/other_speech.wav` scores 0.004.
- `voice/tests/fixtures/question.wav` says "What time is it?". The live test
  below uses it.

`voice/tests/test_assistant.py` runs whole conversations against a fake
Realtime server and the SDK's `FakeBroker`. One live test talks to Azure. It
is skipped unless `VOICE_LIVE_TEST=1` and `BDH_VOICE_API_KEY` are set.
`VOICE_LIVE_ENDPOINT` and `VOICE_LIVE_MODEL` are optional.

## Licenses

The app's code is licensed under [Apache-2.0](LICENSE).

The ONNX models in `voice/models/` come from openWakeWord's
[v0.5.1 release](https://github.com/dscripka/openWakeWord/releases/tag/v0.5.1):

- `melspectrogram.onnx` and `embedding_model.onnx` are Apache-2.0.
- The pre-trained wake word models (`hey_jarvis`, `alexa` and `hey_mycroft`)
  are [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
  They are for non-commercial use only. This private hub is non-commercial.
- `hey_juniper_v4.onnx` (used since 0.3.0b19) and `hey_juniper_v2.onnx` (before) were
  trained with openWakeWord's training pipeline by
  [bdh-wakeword](https://github.com/blackdiamondhub/bdh-wakeword) (releases
  [hey_juniper-v4](https://github.com/blackdiamondhub/bdh-wakeword/releases/tag/hey_juniper-v4)
  and [hey_juniper-v2](https://github.com/blackdiamondhub/bdh-wakeword/releases/tag/hey_juniper-v2),
  with their evaluation reports). v4 also learned from the hubs' labelled clips. Their training
  data has non-commercial terms too. `voice/detector.py` `MODEL_SHA256` pins both files. v2 stays
  bundled for a rollback; see [Rolling back to 0.3.0b18](#rolling-back-to-030b18-hey_juniper-v2)
  for the order that keeps the threshold safe.
