import json
import tempfile
import unittest
from pathlib import Path

from llama_ui import app


class ThinkTagParserTests(unittest.TestCase):
    def test_splits_tags_across_stream_chunks(self):
        visible = []
        thinking = []
        parser = app.ThinkTagParser()
        for chunk in ("Hello <thi", "nk>private ", "thought</think> world"):
            parser.feed(chunk, visible.append, thinking.append)
        parser.finish(visible.append, thinking.append)
        self.assertEqual("".join(visible), "Hello  world")
        self.assertEqual("".join(thinking), "private thought")

    def test_keeps_unclosed_think_section_as_thinking(self):
        visible = []
        thinking = []
        parser = app.ThinkTagParser()
        parser.feed("<think>unfinished", visible.append, thinking.append)
        parser.finish(visible.append, thinking.append)
        self.assertEqual("".join(visible), "")
        self.assertEqual("".join(thinking), "unfinished")


class ModelProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.models = root / "models"
        self.models.mkdir()
        self.model_a = self.models / "alpha.gguf"
        self.model_b = self.models / "beta.gguf"
        self.model_a.write_bytes(b"a")
        self.model_b.write_bytes(b"b")
        app.CFG_DIR = root / "config"
        app.CFG_FILE = app.CFG_DIR / "config.json"
        app.CHATS_DIR = app.CFG_DIR / "chats"
        app.LOG_FILE = app.CFG_DIR / "server.log"

    def tearDown(self):
        self.temp.cleanup()

    def test_old_settings_migrate_and_profiles_are_independent(self):
        key_a = str(self.model_a.resolve())
        old_config = {
            "model_dir": str(self.models),
            "model": str(self.model_a),
            "startup_flags": "-c 8192 -t 6",
            "host": "127.0.0.2",
            "port": 8091,
            "timeout": 321,
            "model_settings": {key_a: {"temperature": 0.35, "top_k": 19}},
            "model_system_prompts": {key_a: "Alpha system prompt"},
        }
        app.CFG_DIR.mkdir(parents=True)
        app.CFG_FILE.write_text(json.dumps(old_config), encoding="utf-8")
        app.load_config()

        alpha = app.model_profile()
        self.assertEqual(alpha["startup_flags"], "-c 8192 -t 6")
        self.assertEqual(alpha["host"], "127.0.0.2")
        self.assertEqual(alpha["port"], 8091)
        self.assertEqual(alpha["timeout"], 321)
        self.assertEqual(alpha["temperature"], 0.35)
        self.assertEqual(alpha["top_k"], 19)
        self.assertEqual(alpha["system_prompt"], "Alpha system prompt")

        app.cfg["model"] = str(self.model_b)
        app.save_model_profile({"startup_flags": "-c 2048", "temperature": 0.2})
        beta = app.model_profile()
        self.assertEqual(beta["startup_flags"], "-c 2048")
        self.assertEqual(beta["temperature"], 0.2)

        app.cfg["model"] = str(self.model_a)
        alpha_again = app.model_profile()
        self.assertEqual(alpha_again["startup_flags"], "-c 8192 -t 6")
        self.assertEqual(alpha_again["temperature"], 0.35)

    def test_migration_without_selected_model_preserves_old_profiles(self):
        key_a = str(self.model_a.resolve())
        key_b = str(self.model_b.resolve())
        old_config = {
            "model_dir": str(self.models),
            "model": "",
            "startup_flags": "-c 6144",
            "host": "127.0.0.3",
            "port": 8092,
            "model_settings": {key_a: {"temperature": 0.25}, key_b: {"top_k": 31}},
            "model_system_prompts": {key_b: "Beta prompt"},
        }
        app.CFG_DIR.mkdir(parents=True)
        app.CFG_FILE.write_text(json.dumps(old_config), encoding="utf-8")
        app.load_config()

        app.cfg["model"] = str(self.model_b)
        beta = app.model_profile()
        self.assertEqual(beta["temperature"], app.MODEL_PROFILE_DEFAULTS["temperature"])
        self.assertEqual(beta["top_k"], 31)
        self.assertEqual(beta["system_prompt"], "Beta prompt")
        self.assertEqual(beta["startup_flags"], "-c 6144")

        app.cfg["model"] = str(self.model_a)
        alpha = app.model_profile()
        self.assertEqual(alpha["temperature"], 0.25)
        self.assertEqual(alpha["startup_flags"], app.MODEL_PROFILE_DEFAULTS["startup_flags"])


if __name__ == "__main__":
    unittest.main()
