import os
import tempfile
import unittest
from pathlib import Path


class SettingsFileTests(unittest.TestCase):
    def _write(self, text):
        handle = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False)
        handle.write(text)
        handle.close()
        self.addCleanup(os.unlink, handle.name)
        return Path(handle.name)

    def test_keys_map_to_environment_variables(self):
        from settings_file import flatten_settings

        flat = flatten_settings(
            {
                "llm": {"provider": "cloudflare", "fallback_providers": ["mistral", "openrouter"]},
                "cloudflare": {"timeout_seconds": 45, "web_search_enable": False},
                "CHANNEL_SUMMARY_TTL_MIN": 360,
            }
        )
        self.assertEqual(
            flat,
            {
                "LLM_PROVIDER": "cloudflare",
                "LLM_FALLBACK_PROVIDERS": "mistral,openrouter",
                "CLOUDFLARE_TIMEOUT_SECONDS": "45",
                "CLOUDFLARE_WEB_SEARCH_ENABLE": "false",
                "CHANNEL_SUMMARY_TTL_MIN": "360",
            },
        )

    def test_environment_and_dotenv_values_override_the_file(self):
        from settings_file import apply_settings_file

        path = self._write('[llm]\nprovider = "cloudflare"\nfallback_providers = ["mistral"]\n')
        environ = {"LLM_PROVIDER": "mistral"}

        result = apply_settings_file(path, environ)

        self.assertEqual(environ["LLM_PROVIDER"], "mistral")
        self.assertEqual(environ["LLM_FALLBACK_PROVIDERS"], "mistral")
        self.assertEqual(result.overridden, ["LLM_PROVIDER"])
        self.assertEqual(result.applied, ["LLM_FALLBACK_PROVIDERS"])

    def test_missing_file_is_ignored_and_invalid_file_fails(self):
        from settings_file import SettingsFileError, apply_settings_file

        environ = {}
        self.assertIsNone(apply_settings_file("/nonexistent/frozbot.toml", environ).path)
        self.assertEqual(environ, {})
        with self.assertRaises(SettingsFileError):
            apply_settings_file(self._write("not = [valid"), {})

    def test_config_file_env_var_selects_the_path(self):
        from settings_file import apply_settings_file

        path = self._write("[cloudflare]\nreasoning_effort = \"medium\"\n")
        environ = {"FROZBOT_CONFIG_FILE": str(path)}
        apply_settings_file(environ=environ)
        self.assertEqual(environ["CLOUDFLARE_REASONING_EFFORT"], "medium")

    def test_repository_settings_file_is_valid(self):
        from settings_file import DEFAULT_SETTINGS_FILE, apply_settings_file

        environ = {}
        result = apply_settings_file(DEFAULT_SETTINGS_FILE, environ)
        self.assertEqual(result.path, DEFAULT_SETTINGS_FILE)
        self.assertEqual(environ["LLM_PROVIDER"], "openrouter")
        self.assertEqual(environ["LLM_FALLBACK_PROVIDERS"], "cloudflare")
        self.assertEqual(environ["LLM_SUMMARY_PROVIDERS"], "openrouter,cloudflare")
        self.assertEqual(environ["OPENROUTER_PROVIDER_MAX_PRICE_PROMPT"], "0.05")
        self.assertFalse(any(k.endswith(("_KEY", "_TOKEN")) for k in environ))


if __name__ == "__main__":
    unittest.main()
