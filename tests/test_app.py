import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from llama_ui import __version__, app


class VersionConsistencyTests(unittest.TestCase):
    def test_package_and_application_versions_match(self):
        self.assertEqual(__version__, "0.8.1")
        self.assertEqual(app.VERSION, __version__)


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


    def test_deferred_migration_validates_values_and_applies_only_once(self):
        old_config = {
            "model_dir": str(self.models),
            "model": "",
            "startup_flags": "-c 4096",
            "host": "127.0.0.4",
            "port": 99999,
            "timeout": 0,
            "temperature": 0.4,
            "top_k": "invalid",
        }
        app.CFG_DIR.mkdir(parents=True)
        app.CFG_FILE.write_text(json.dumps(old_config), encoding="utf-8")
        app.load_config()

        app.cfg["model"] = str(self.model_a)
        profile = app.model_profile()
        self.assertEqual(profile["startup_flags"], "-c 4096")
        self.assertEqual(profile["host"], "127.0.0.4")
        self.assertEqual(profile["temperature"], 0.4)
        self.assertEqual(profile["port"], app.MODEL_PROFILE_DEFAULTS["port"])
        self.assertEqual(profile["timeout"], app.MODEL_PROFILE_DEFAULTS["timeout"])
        self.assertEqual(profile["top_k"], app.MODEL_PROFILE_DEFAULTS["top_k"])
        self.assertNotIn("_legacy_profile_pending", app.cfg)

        app.cfg["model"] = str(self.model_b)
        other_profile = app.model_profile()
        self.assertEqual(other_profile["startup_flags"], app.MODEL_PROFILE_DEFAULTS["startup_flags"])
        self.assertEqual(other_profile["temperature"], app.MODEL_PROFILE_DEFAULTS["temperature"])

class AttachmentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_text_attachment_is_added_to_message(self):
        source = self.root / "notes.md"
        source.write_text("# Notes\nHello", encoding="utf-8")
        attachment = app.prepare_attachment(str(source))
        history = app.build_api_history([
            {"role": "user", "content": "Summarize this." , "attachment": attachment}
        ])
        self.assertEqual(history[0]["role"], "user")
        self.assertIn("[Attached file: notes.md]", history[0]["content"])
        self.assertIn("# Notes\nHello", history[0]["content"])

    def test_jpeg_attachment_becomes_image_url_data_uri(self):
        source = self.root / "photo.jpg"
        source.write_bytes(b"fake-jpeg-data")
        attachment = app.prepare_attachment(str(source))
        history = app.build_api_history([
            {"role": "user", "content": "Describe this.", "attachment": attachment}
        ])
        parts = history[0]["content"]
        self.assertEqual(parts[0], {"type": "text", "text": "Describe this."})
        self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_unsupported_attachment_is_rejected(self):
        source = self.root / "data.pdf"
        source.write_bytes(b"pdf")
        with self.assertRaises(ValueError):
            app.prepare_attachment(str(source))


class InputHandlingTests(unittest.TestCase):
    def test_validated_input_retries_then_accepts_value(self):
        with patch.object(app.Prompt, "ask", side_effect=["bad", "7000"]):
            value = app.ask_validated("Port", 8080, int, lambda item: 1 <= item <= 65535)
        self.assertEqual(value, 7000)

    def test_validated_input_keeps_default_on_blank(self):
        with patch.object(app.Prompt, "ask", return_value=""):
            value = app.ask_validated("Port", 8080, int, lambda item: 1 <= item <= 65535)
        self.assertEqual(value, 8080)

    def test_menu_uses_keyboard_choice_and_returns_selected_value(self):
        with patch.object(app, "_run_keyboard_menu", return_value="2") as chooser:
            self.assertEqual(app.menu("Example", ["First", "Second"]), "2")
        chooser.assert_called_once_with("Example", ["First", "Second"])





class AttachmentSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        app.CFG_DIR = self.root / "config"

    def tearDown(self):
        self.temp.cleanup()

    def test_image_attachment_is_copied_into_app_storage(self):
        source = self.root / "photo.jpg"
        source.write_bytes(b"fake-jpeg-data")

        attachment = app.prepare_attachment(str(source))

        stored = Path(attachment["path"])
        self.assertTrue(stored.is_file())
        self.assertNotEqual(stored, source.resolve())
        source.unlink()
        history = app.build_api_history([
            {"role": "user", "content": "Describe this.", "attachment": attachment}
        ])
        self.assertTrue(
            history[0]["content"][1]["image_url"]["url"].startswith(
                "data:image/jpeg;base64,"
            )
        )

    def test_oversized_attachment_is_rejected(self):
        source = self.root / "large.txt"
        source.write_bytes(b"x" * (app.MAX_ATTACHMENT_BYTES + 1))
        with self.assertRaisesRegex(ValueError, "too large"):
            app.prepare_attachment(str(source))

    def test_unsupported_hugging_face_extension_is_rejected(self):
        app.cfg = {"model_dir": str(self.root / "models")}
        result = app.download_hf("owner/repo", "model.bin")
        self.assertIn(".gguf", result)

    def test_hugging_face_path_traversal_is_rejected(self):
        app.cfg = {"model_dir": str(self.root / "models")}
        result = app.download_hf("owner/repo", "../model.gguf")
        self.assertIn("exact .gguf", result)


class SourceInstallationScanTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_scan_finds_server_and_shared_library_directories(self):
        build_bin = self.root / "llama.cpp" / "build" / "bin"
        build_src = self.root / "llama.cpp" / "build" / "src"
        build_bin.mkdir(parents=True)
        build_src.mkdir(parents=True)
        (build_bin / "llama-server").write_text("binary", encoding="utf-8")
        (build_bin / "libllama.so").write_text("library", encoding="utf-8")
        (build_src / "libggml-base.so").write_text("library", encoding="utf-8")

        result = app.scan_source_installation([self.root])

        self.assertEqual(result["server_binary"], str((build_bin / "llama-server").resolve()))
        self.assertEqual(result["binary_dir"], str(build_bin.resolve()))
        self.assertEqual(
            set(result["library_dirs"]),
            {str(build_bin.resolve()), str(build_src.resolve())},
        )

    def test_scan_respects_depth_limit_and_skips_storage(self):
        deep = self.root / "a" / "b" / "c" / "d" / "e" / "f" / "g"
        deep.mkdir(parents=True)
        (deep / "llama-server").write_text("binary", encoding="utf-8")
        storage = self.root / "storage"
        storage.mkdir()
        (storage / "llama-server").write_text("binary", encoding="utf-8")

        result = app.scan_source_installation([self.root], max_depth=4)

        self.assertEqual(result["server_binary"], "")

    def test_apply_scan_keeps_existing_values_when_nothing_is_found(self):
        app.cfg = {
            "server_binary": "/custom/llama-server",
            "binary_dir": "/custom",
            "library_dirs": ["/custom/lib"],
        }
        with patch.object(app, "scan_source_installation", return_value={
            "server_binary": "", "binary_dir": "", "library_dirs": [],
        }):
            app.apply_source_scan()

        self.assertEqual(app.cfg["server_binary"], "/custom/llama-server")
        self.assertEqual(app.cfg["binary_dir"], "/custom")
        self.assertEqual(app.cfg["library_dirs"], ["/custom/lib"])

    def test_forced_setup_does_not_run_automatic_scan(self):
        app.cfg = {"setup_complete": True}
        with patch.object(app, "heading"), patch.object(app, "menu", return_value="0"), \
             patch.object(app, "scan_source_installation") as scan:
            app.setup_wizard(force=True)
        scan.assert_not_called()


class SetupWizardTests(unittest.TestCase):
    def test_escape_cancels_setup_without_selecting_source_build(self):
        app.cfg = {"setup_complete": False}
        with patch.object(app, "heading"), patch.object(app, "menu", return_value="0"):
            app.setup_wizard()
        self.assertNotIn("install_type", app.cfg)
        self.assertFalse(app.cfg["setup_complete"])



class ConfigValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        app.CFG_DIR = root / "config"
        app.CFG_FILE = app.CFG_DIR / "config.json"
        app.CHATS_DIR = app.CFG_DIR / "chats"
        app.LOG_FILE = app.CFG_DIR / "server.log"

    def tearDown(self):
        self.temp.cleanup()

    def test_malformed_top_level_values_fall_back_to_defaults(self):
        app.CFG_DIR.mkdir(parents=True)
        app.CFG_FILE.write_text(json.dumps({
            "setup_complete": "yes",
            "install_type": "unknown",
            "model_dir": 42,
            "library_dirs": "not-a-list",
            "port": "not-a-number",
            "model_profiles": ["bad"],
        }), encoding="utf-8")

        app.load_config()

        self.assertIs(app.cfg["setup_complete"], app.DEFAULTS["setup_complete"])
        self.assertEqual(app.cfg["install_type"], app.DEFAULTS["install_type"])
        self.assertEqual(app.cfg["model_dir"], app.DEFAULTS["model_dir"])
        self.assertEqual(app.cfg["library_dirs"], [])
        self.assertEqual(app.cfg["model_profiles"], {})

    def test_invalid_profile_values_are_replaced_individually(self):
        app.CFG_DIR.mkdir(parents=True)
        app.CFG_FILE.write_text(json.dumps({
            "model_profiles": {
                "/models/test.gguf": {
                    "port": 99999,
                    "temperature": "hot",
                    "host": "127.0.0.1",
                    "system_prompt": 123,
                }
            }
        }), encoding="utf-8")

        app.load_config()
        profile = app.cfg["model_profiles"]["/models/test.gguf"]

        self.assertEqual(profile["port"], app.MODEL_PROFILE_DEFAULTS["port"])
        self.assertEqual(profile["temperature"], app.MODEL_PROFILE_DEFAULTS["temperature"])
        self.assertEqual(profile["host"], "127.0.0.1")
        self.assertEqual(profile["system_prompt"], app.MODEL_PROFILE_DEFAULTS["system_prompt"])



class DownloadIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        app.cfg = {"model_dir": str(self.root / "models")}

    def tearDown(self):
        self.temp.cleanup()

    def test_truncated_download_is_not_saved_as_a_model(self):
        class Response:
            headers = {"Content-Length": "12"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, size):
                if not hasattr(self, "sent"):
                    self.sent = True
                    return b"short"
                return b""

        with patch.object(app.urllib.request, "urlopen", return_value=Response()):
            result = app.download_hf("owner/repo", "model.gguf")

        self.assertIn("Incomplete download", result)
        self.assertEqual(list((self.root / "models").glob("*.gguf")), [])
        self.assertEqual(list((self.root / "models").glob("*.part")), [])


class StreamCompletionTests(unittest.TestCase):
    class Response:
        def __init__(self, lines):
            self.lines = lines

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __iter__(self):
            return iter(self.lines)

    def _run(self, lines, on_content=None):
        content = [] if on_content is None else on_content
        response = self.Response(lines)
        with patch.object(app, "generation_settings", return_value={
            "temperature": 0.7, "top_p": 0.9, "top_k": 40, "repeat_penalty": 1.1,
        }), patch.object(app, "model_runtime_settings", return_value={"timeout": 30}), \
             patch.object(app, "endpoint", return_value="http://127.0.0.1:8080/v1/chat/completions"), \
             patch.object(app.urllib.request, "urlopen", return_value=response):
            app.stream_completion([], content.append)
        return "".join(content)

    def test_stream_completion_emits_content_and_requires_done_marker(self):
        result = self._run([
            b'data: {"choices":[{"delta":{"content":"hello"}}]}\n',
            b"data: [DONE]\n",
        ])
        self.assertEqual(result, "hello")

    def test_stream_completion_reports_missing_done_marker(self):
        content = []
        with self.assertRaisesRegex(RuntimeError, r"before the \[DONE\] marker"):
            self._run([b'data: {"choices":[{"delta":{"content":"partial"}}]}\n'], content)
        self.assertEqual("".join(content), "partial")

    def test_stream_completion_reports_malformed_event(self):
        with self.assertRaisesRegex(RuntimeError, "malformed streaming data"):
            self._run([b"data: not-json\n", b"data: [DONE]\n"])


class ServerStartupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        app.CFG_DIR = root / "config"
        app.LOG_FILE = app.CFG_DIR / "server.log"
        self.model = root / "sample.gguf"
        self.model.write_bytes(b"model")
        self.old_proc = app.server_proc
        self.old_key = app.server_model_key
        app.server_proc = None
        app.server_model_key = None

    def tearDown(self):
        app.server_proc = self.old_proc
        app.server_model_key = self.old_key
        self.temp.cleanup()

    def _prepare_start(self, process):
        patches = [
            patch.object(app, "selected_model", return_value=self.model),
            patch.object(app, "model_settings_key", return_value=str(self.model)),
            patch.object(app, "server_online", side_effect=[False, True]),
            patch.object(app, "binary_path", return_value="llama-server"),
            patch.object(app.shutil, "which", return_value="/usr/bin/llama-server"),
            patch.object(app, "model_runtime_settings", return_value={
                "startup_flags": "-c 128", "host": "127.0.0.1",
                "port": 8080, "timeout": 30,
            }),
            patch.object(app, "server_environment", return_value={}),
            patch.object(app.subprocess, "Popen", return_value=process),
            patch.object(app.time, "sleep"),
        ]
        return patches

    def test_start_server_waits_until_health_check_succeeds(self):
        class Process:
            pid = 1234
            returncode = None

            def poll(self):
                return None

        process = Process()
        patches = self._prepare_start(process)
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6], patches[7], patches[8]:
            result = app.start_server()

        self.assertIn("Started llama-server", result)
        self.assertIs(app.server_proc, process)

    def test_stop_server_reaps_process_after_force_kill(self):
        class Process:
            pid = 4321

            def __init__(self):
                self.wait_calls = []

            def poll(self):
                return None

            def wait(self, timeout=None):
                self.wait_calls.append(timeout)
                if timeout == 6:
                    raise app.subprocess.TimeoutExpired("llama-server", timeout)
                return -9

        process = Process()
        app.server_proc = process
        app.server_model_key = "model-key"
        with patch.object(app.os, "killpg") as killpg:
            result = app.stop_server()

        self.assertEqual(result, "Server force-stopped.")
        self.assertEqual(process.wait_calls, [6, None])
        self.assertEqual(
            [call.args[1] for call in killpg.call_args_list],
            [app.signal.SIGTERM, app.signal.SIGKILL],
        )
        self.assertIsNone(app.server_proc)
        self.assertIsNone(app.server_model_key)

    def test_stop_server_reaps_process_that_already_exited(self):
        class Process:
            pid = 4322

            def poll(self):
                return 0

            def wait(self):
                return 0

        process = Process()
        app.server_proc = process
        with patch.object(app.os, "killpg") as killpg, patch.object(process, "wait", wraps=process.wait) as wait:
            result = app.stop_server()

        self.assertEqual(result, "Server was already stopped.")
        wait.assert_called_once_with()
        killpg.assert_not_called()
        self.assertIsNone(app.server_proc)

    def test_start_server_reports_early_process_exit(self):
        class Process:
            pid = 1234
            returncode = 2

            def poll(self):
                return 2

        process = Process()
        patches = self._prepare_start(process)
        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6], patches[7], patches[8]:
            result = app.start_server()

        self.assertIn("exited with code 2", result)
        self.assertIsNone(app.server_proc)
        self.assertIsNone(app.server_model_key)

    def test_toggle_stops_a_running_managed_server(self):
        class Process:
            def poll(self):
                return None

        process = Process()
        app.server_proc = process
        with patch.object(app, "stop_server", return_value="Server stopped.") as stop, \
             patch.object(app, "start_server") as start:
            result = app.toggle_server()

        self.assertEqual(result, "Server stopped.")
        stop.assert_called_once_with()
        start.assert_not_called()

    def test_toggle_starts_when_managed_server_is_not_running(self):
        app.server_proc = None
        with patch.object(app, "server_online", return_value=False), \
             patch.object(app, "start_server", return_value="Started.") as start:
            result = app.toggle_server()

        self.assertEqual(result, "Started.")
        start.assert_called_once_with()

    def test_toggle_does_not_stop_an_external_server(self):
        app.server_proc = None
        with patch.object(app, "server_online", return_value=True), \
             patch.object(app, "start_server") as start:
            result = app.toggle_server()

        self.assertIn("not started by this Llama-UI session", result)
        start.assert_not_called()

    def test_main_stops_managed_server_when_exiting(self):
        class Process:
            pid = 4321

            def poll(self):
                return None

        process = Process()
        app.server_proc = process
        with patch.object(app, "load_config"), patch.object(app, "setup_wizard"), \
             patch.object(app, "heading"), patch.object(app, "selected_model", return_value=None), \
             patch.object(app, "server_online", return_value=False), \
             patch.object(app, "menu", return_value="0"), \
             patch.object(app, "stop_server", return_value="Server stopped.") as stop, \
             patch.object(app.signal, "signal"):
            app.main()

        stop.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
