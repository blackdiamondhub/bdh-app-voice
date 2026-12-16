from bdh_sdk import PluginSpec, Setting, SettingsPage
from bdh_sdk.plugins import BOOL, CHOICE, INT, LIFECYCLE_ALWAYS, NETWORK_LAN, SECRET, STR, TEXT

from .config import (ABOUT_KEY, ABOUT_MAX, DEFAULT_COLLECT_THRESHOLD, DEFAULT_ENDPOINT, DEFAULT_FOLLOW_UP,
                     DEFAULT_MEMORY_MINUTES, DEFAULT_MAX_CLIPS, DEFAULT_MAX_SECONDS, DEFAULT_MODEL,
                     AUTO_THRESHOLD, DEFAULT_SPEECH_REGION, DEFAULT_THRESHOLD,
                     DEFAULT_TRANSCRIPT_DAYS, DEFAULT_TRANSCRIPT_GUEST_DAYS, DEFAULT_VOICE,
                     MODELS, VOICES)
from .detector import WAKE_WORDS, WORD_THRESHOLDS

# The placeholder is a made-up example for the admin, shown in the settings form only; the prompt
# never sees it. It suits any hub, so it names no place (the site-facts scan checks it).
ABOUT_EXAMPLE = "e.g. A family cabin where friends and guests stay. Many visitors don't know the area."

# "Wake word strictness": Recommended (0, the wake word's own default), then 30-90% in 5% steps.
THRESHOLD_CHOICES = ((AUTO_THRESHOLD, "Recommended"),) + tuple((p, f"{p}%") for p in range(30, 91, 5))


def _recommended():
    """'Recommended is 70% for Hey Juniper and 50% for the other wake words.' (from WORD_THRESHOLDS)"""
    parts = [f"{p}% for {WAKE_WORDS[w][1]}" for w, p in WORD_THRESHOLDS.items()]
    parts.append(f"{DEFAULT_THRESHOLD}% for the other wake words")
    return "Recommended is " + ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1] + "."


spec = PluginSpec(
    id="voice",
    app="voice",
    urls="voice.urls",
    # /voice/api/listen: the wall screens stream their microphones here.
    websocket_routes="voice.routing.websocket_urlpatterns",
    settings=(
        Setting("listen", "Listen for the wake word", BOOL, True,
                help="Off: screens are told to stop streaming and retry later."),
        Setting("wake_word", "Wake word", CHOICE, "hey_jarvis",
                choices=tuple((word, label) for word, (_, label) in WAKE_WORDS.items())),
        # A choice list, so the automatic default reads "Recommended", not "0 %" (stored as 0;
        # config.load turns 0 into the wake word's own default).
        Setting("threshold", "Wake word strictness", CHOICE, AUTO_THRESHOLD, choices=THRESHOLD_CHOICES,
                help="How sure the assistant must be that it heard the wake word before it answers. "
                     "Lower answers more easily but wakes by mistake more often; higher wakes by "
                     "mistake less but may need you to say it again. " + _recommended()),
        Setting("save_clips", "Save detection clips", BOOL, True,
                help="Keep 3 s of audio around each detection (newest 100) for admins. "
                     "Never saved while guests are staying, only between stays and during "
                     "admin stays."),
        Setting("collect_clips", "Collect wake-word training clips", BOOL, True,
                help="Stores 3 s of microphone audio ON THE HUB around every wake and near-miss "
                     "(scores at or above \"Training clip strictness\"), with what was said after a "
                     "wake, so a custom wake word can be trained on real audio. Only admins can "
                     "listen, label or download them (Settings → Wake-word clips); they leave the "
                     "hub only if an admin runs Review with AI there, which sends them to the "
                     "Azure Speech resource below."),
        Setting("collect_threshold", "Training clip strictness", INT, DEFAULT_COLLECT_THRESHOLD,
                minimum=1, maximum=99, unit="%",
                help='How sure the assistant must be before it keeps a 3 s clip on the hub for '
                     'training. Keep it below "Wake word strictness" so near-misses are kept too.'),
        Setting("collect_during_stays", "Collect clips during guest stays", BOOL, False,
                help="Audio around wake words and near-misses is stored on the hub. Off: none "
                     "is stored while guests are staying (for their privacy), only between "
                     "stays and during admin stays."),
        Setting("collect_max_clips", "Clips to keep", INT, DEFAULT_MAX_CLIPS,
                minimum=10, maximum=50000,
                help="Wake-word clips stored on the hub (about 100 KB each). The oldest "
                     "unlabelled clips are deleted first; labelled ones are kept longest."),
        Setting("enabled", "Voice assistant", BOOL, True,
                help="Talk with the assistant after the wake word. Off: the screen only chimes."),
        Setting("api_key", "Azure OpenAI API key", SECRET,
                help="Key of the Azure OpenAI resource that hosts the realtime models."),
        Setting("endpoint", "Azure OpenAI endpoint", STR, DEFAULT_ENDPOINT,
                help="https://<resource>.openai.azure.com"),
        Setting("model", "Model", CHOICE, DEFAULT_MODEL, choices=MODELS,
                help="Realtime deployment to talk to."),
        Setting("speech_key", "Azure Speech key", SECRET,
                help="Key of the Azure Speech resource that transcribes wake-word clips for "
                     "Review with AI (Settings → Wake-word clips)."),
        Setting("speech_region", "Azure Speech region", STR, DEFAULT_SPEECH_REGION,
                help="Region of that Speech resource, e.g. westus3."),
        Setting("voice", "Voice", CHOICE, DEFAULT_VOICE, choices=VOICES),
        Setting("max_seconds", "Longest conversation", INT, DEFAULT_MAX_SECONDS,
                minimum=10, maximum=600, unit="s"),
        Setting("follow_up_seconds", "Wait for a follow-up", INT, DEFAULT_FOLLOW_UP,
                minimum=2, maximum=60, unit="s",
                help="How long to keep listening after a reply before the conversation ends."),
        Setting("memory_minutes", "Remember the last conversation", INT, DEFAULT_MEMORY_MINUTES,
                minimum=0, maximum=60, unit="min",
                help="A new conversation on the same screen carries on from the last one if it "
                     "ended this recently, during the same stay and in the same guest or admin "
                     "mode. 0: always start fresh."),
        Setting(ABOUT_KEY, "About this place", TEXT, "", max_length=ABOUT_MAX,
                placeholder=ABOUT_EXAMPLE,
                help="One or two sentences the assistant keeps in mind when it answers, such as "
                     "what kind of place this is and who is usually here. It's sent over the "
                     "internet to the assistant's voice provider, and guests may hear it, so "
                     "write only what you'd tell a guest.",
                site_facts_note=True),
        Setting("instructions", "Extra instructions", STR, "",
                help="Added to the assistant's instructions, e.g. house rules or local tips."),
        Setting("screen_rooms", "Where the screens are", STR, "",
                help="So \"here\" means something, e.g. \"the great room on the main floor, by the "
                     "Living Room Fireplace\". Several screens: \"192.168.10.195=great room; "
                     "192.168.10.196=kitchen\"."),
        Setting("transcript_guest_days", "Keep guest conversations", INT,
                DEFAULT_TRANSCRIPT_GUEST_DAYS, minimum=0, maximum=365, unit="days",
                help="Transcripts of conversations during a guest stay are kept on the hub, for "
                     "admins only, until this many days after the guests check out."),
        Setting("transcript_days", "Keep other conversations", INT, DEFAULT_TRANSCRIPT_DAYS,
                minimum=1, maximum=365, unit="days",
                help="Transcripts of conversations during admin stays and between stays, kept "
                     "this many days for admins only."),
    ),
    # Admins only: connected screens, live levels and recent detections.
    settings_pages=(
        SettingsPage("Voice", "voice_status", subtitle="Wake word screens and detections",
                     icon="fas fa-microphone"),
        SettingsPage("Wake-word clips", "voice_dataset",
                     subtitle="Review, label and download training clips",
                     icon="fas fa-wave-square"),
        SettingsPage("Conversations", "voice_conversations",
                     subtitle="What was said to the assistant and what it did",
                     icon="fas fa-comments"),
    ),
    api_version=2,
    # tools: the assistant acts through the hub's tools gateway (as guest,
    # or as admin when staff are signed in on that screen). Events on voice/# need no permission.
    # stays.read: no training clips are collected while guests stay (by default), and
    # transcripts stay out of the log then.
    # events.subscribe:sentinel/sync: the sentinel asks for conversation records it missed.
    # assistant.control: "turn yourself off" flips the hub's voice assistant switch.
    permissions=("tools", "stays.read", "events.subscribe:sentinel/sync", "assistant.control"),
    # The kiosks reach the app through the hub; the realtime API is on the
    # internet. Host networking (lan) also reaches it directly; if an admin
    # hasn't allowed lan the app runs as outbound and goes through the proxy.
    network=NETWORK_LAN,
    # Screens keep their listen socket open all the time.
    lifecycle=LIFECYCLE_ALWAYS,
    memory_mb=256,
)
