"""The "Wake word strictness" choice through the hub's own Settings form (runs only inside the hub).

Both hubs saved 60 for hey_juniper-v2. Choosing "Recommended" there must store 0, and the app must then
use the wake word's own default (70% for Hey Juniper), not 0% and not the old 60%.
"""
import re
import unittest

from django.contrib.auth.models import User
from django.test import TestCase
from django.urls import reverse

from bdh_sdk.plugins import BOOL, MULTI, SECRET

from voice import config
from voice.plugin import spec

try:
    from hub_settings import store
    from hub_settings.models import AppSetting
except ImportError:  # the app's own runtime has no hub Settings form
    store = AppSetting = None


def selected(html, key):
    """The label of the option selected in setting ``key``'s <select>."""
    block = re.search(r'<select[^>]*name="%s".*?</select>' % key, html, re.S).group(0)
    return re.findall(r'<option value="[^"]*" selected>([^<]*)</option>', block)


@unittest.skipIf(AppSetting is None, "needs the hub (hub_settings)")
class StrictnessInHubSettingsTests(TestCase):
    def setUp(self):
        from bdh_sdk import settings as sdk_settings

        # The hub installs store.lookup at startup (hub_settings.apps). The suite's FakeBroker tests
        # leave the SDK with no store (rpc.uninstall sets None), so put the hub's back for this test.
        previous = sdk_settings._store
        sdk_settings.set_store(store.lookup)
        self.addCleanup(sdk_settings.set_store, previous)
        store.clear()
        self.addCleanup(store.clear)
        self.admin = User.objects.create_user("admin", password="x", is_staff=True, is_superuser=True)
        self.client.force_login(self.admin)
        self.url = reverse("hub_settings_app", args=[spec.id])

    def save(self, key, value):
        AppSetting.objects.update_or_create(app_id=spec.id, key=key, defaults={"value": value})

    def page(self):
        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        return response.content.decode()

    def post_form(self, **changes):
        """Submit the whole form as the page would, with ``changes`` typed in."""
        saved = store.saved(spec.id)
        data = {}
        for s in spec.settings:
            if s.type == SECRET:
                data[s.key] = ""
                continue
            value = changes.get(s.key, saved.get(s.key, store.fallback(spec.id, s)))
            if s.type == BOOL:
                if value:
                    data[s.key] = "on"
            elif s.type == MULTI:
                data[s.key] = [str(v) for v in value or ()]
                if not value and s.key not in saved:
                    data[f"{s.key}__unset"] = "1"
            else:
                data[s.key] = "" if value is None else str(value)
        response = self.client.post(self.url, data)
        self.assertEqual(response.status_code, 302, response.content.decode()[:2000])

    def test_recommended_over_a_saved_60_uses_the_words_default(self):
        self.save("wake_word", "hey_juniper")
        self.save("threshold", 60)
        self.assertEqual(config.load().threshold, 0.6)
        html = self.page()
        self.assertEqual(selected(html, "threshold"), ["60%"])
        self.assertIn('name="_use_default" value="threshold"', html)

        self.post_form(threshold="0")  # the admin picks "Recommended"

        self.assertEqual(store.saved(spec.id)["threshold"], 0)
        cfg = config.load()
        self.assertEqual((cfg.word, cfg.threshold), ("hey_juniper", 0.7))
        self.assertEqual(selected(self.page(), "threshold"), ["Recommended"])

    def test_reset_over_a_saved_60_uses_the_words_default(self):
        self.save("wake_word", "hey_juniper")
        self.save("threshold", 60)
        response = self.client.post(self.url, {"_use_default": "threshold"})
        self.assertEqual(response.status_code, 302)
        self.assertNotIn("threshold", store.saved(spec.id))
        self.assertEqual(config.load().threshold, 0.7)
        html = self.page()
        self.assertEqual(selected(html, "threshold"), ["Recommended"])
        self.assertNotIn('name="_use_default" value="threshold"', html)

    def test_nothing_saved_reads_recommended_and_saving_keeps_it_unsaved(self):
        self.save("wake_word", "hey_juniper")
        html = self.page()
        self.assertEqual(selected(html, "threshold"), ["Recommended"])
        self.assertNotIn('name="_use_default" value="threshold"', html)
        self.post_form()  # saving other settings doesn't save the default
        self.assertNotIn("threshold", store.saved(spec.id))
        self.assertEqual(config.load().threshold, 0.7)
        # Another word's Recommended is its own default.
        self.save("wake_word", "hey_jarvis")
        self.assertEqual(config.load().threshold, 0.5)
