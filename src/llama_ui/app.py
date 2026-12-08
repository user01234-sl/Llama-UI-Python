#!/usr/bin/env python3
"""Llama-UI — friendly Rich terminal interface for llama.cpp."""
from __future__ import annotations

import base64
import json
import html
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path
from . import __version__

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.markdown import Markdown
    from rich.prompt import Prompt, Confirm
    from rich.table import Table
    from rich.text import Text
    from rich.live import Live
    from rich import box
    from prompt_toolkit import PromptSession
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.formatted_text import HTML
    from prompt_toolkit.application import Application
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import Layout, HSplit
    from prompt_toolkit.styles import Style
    from prompt_toolkit.widgets import RadioList, Label
except ImportError as exc:
    missing = "prompt-toolkit" if "prompt_toolkit" in str(exc) else "rich"
    print(f"Missing dependency: {missing}\nInstall it with: python -m pip install -e .")
    raise SystemExit(1)

APP = "Llama-UI"
VERSION = __version__
console = Console()
CFG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "llama-ui"
CFG_FILE = CFG_DIR / "config.json"
CHATS_DIR = CFG_DIR / "chats"
LOG_FILE = CFG_DIR / "server.log"
INPUT_HISTORY_FILE = CFG_DIR / "input_history.txt"

# Device-wide settings describe the llama.cpp installation and model storage.
# Runtime and generation settings live in MODEL_PROFILE_DEFAULTS and are saved
# independently for each selected GGUF model.
DEFAULTS = {
    "setup_complete": False,
    "install_type": "termux-package",
    "server_binary": "llama-server",
    "binary_dir": "",
    "library_dirs": [],
    "model_dir": str(Path.home() / "models"),
    "model": "",
    "startup_flags": "-c 4096 -t 4 -ngl 0",
    "host": "127.0.0.1",
    "port": 8080,
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 40,
    "repeat_penalty": 1.1,
    "timeout": 900,
    # Legacy keys retained only so older config.json files can be migrated.
    "system_prompt": "",
}

MODEL_PROFILE_DEFAULTS: dict[str, object] = {
    "startup_flags": "-c 4096 -t 4 -ngl 0",
    "host": "127.0.0.1",
    "port": 8080,
    "timeout": 900,
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 40,
    "repeat_penalty": 1.1,
    "system_prompt": "",
}
PROFILE_KEYS = tuple(MODEL_PROFILE_DEFAULTS)
cfg: dict = {}
server_proc: subprocess.Popen | None = None
server_model_key: str | None = None
chat: list[dict[str, str]] = []
chat_title = "New chat"



def _valid_profile_value(key: str, value: object) -> bool:
    """Return whether a persisted profile value has a safe, expected type/range."""
    if key in ("startup_flags", "host", "system_prompt"):
        return isinstance(value, str)
    if key == "port":
        return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 65535
    if key == "timeout":
        return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 86400
    if key == "top_k":
        return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 100000
    if key in ("temperature", "top_p", "repeat_penalty"):
        return (
            isinstance(value, (int, float)) and not isinstance(value, bool)
            and 0 <= float(value) <= (2 if key == "repeat_penalty" else 100)
        )
    return False


def _sanitize_config_values() -> None:
    """Replace malformed persisted settings with defaults without losing valid values."""
    for key in ("setup_complete",):
        if not isinstance(cfg.get(key), bool):
            cfg[key] = DEFAULTS[key]
    for key in ("install_type", "server_binary", "binary_dir", "model_dir", "model"):
        if not isinstance(cfg.get(key), str) or not cfg[key].strip():
            cfg[key] = DEFAULTS[key]
    if cfg.get("install_type") not in ("termux-package", "source"):
        cfg["install_type"] = DEFAULTS["install_type"]
    if not isinstance(cfg.get("library_dirs"), list):
        cfg["library_dirs"] = []
    else:
        cfg["library_dirs"] = [item for item in cfg["library_dirs"] if isinstance(item, str)]
    for key, default in DEFAULTS.items():
        if key in PROFILE_KEYS:
            continue
        if key in ("setup_complete", "install_type", "server_binary", "binary_dir",
                   "model_dir", "model", "library_dirs"):
            continue
        if key in cfg and type(cfg[key]) is not type(default):
            cfg[key] = default

    profiles = cfg.get("model_profiles")
    if not isinstance(profiles, dict):
        profiles = {}
    clean_profiles = {}
    for model_key, raw_profile in profiles.items():
        if not isinstance(model_key, str) or not isinstance(raw_profile, dict):
            continue
        profile = dict(MODEL_PROFILE_DEFAULTS)
        for key, value in raw_profile.items():
            if key in PROFILE_KEYS and _valid_profile_value(key, value):
                profile[key] = value
        clean_profiles[model_key] = profile
    cfg["model_profiles"] = clean_profiles

def load_config() -> None:
    """Load device settings and migrate legacy settings into model profiles."""
    global cfg
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    saved: dict = {}
    try:
        raw = json.loads(CFG_FILE.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            saved = raw
    except (OSError, ValueError):
        pass

    cfg = DEFAULTS.copy()
    cfg.update(saved)
    _sanitize_config_values()
    profiles = cfg.get("model_profiles")
    if not isinstance(profiles, dict):
        profiles = {}
    cfg["model_profiles"] = profiles

    # Migrate every existing per-model entry, not only the currently selected
    # model. This preserves older model-specific values when the user switches
    # models after upgrading.
    legacy_generation = saved.get("model_settings", {})
    legacy_prompts = saved.get("model_system_prompts", {})
    if not isinstance(legacy_generation, dict):
        legacy_generation = {}
    if not isinstance(legacy_prompts, dict):
        legacy_prompts = {}
    for legacy_key in set(legacy_generation) | set(legacy_prompts):
        if legacy_key in profiles:
            continue
        profile = dict(MODEL_PROFILE_DEFAULTS)
        old_values = legacy_generation.get(legacy_key, {})
        if isinstance(old_values, dict):
            profile.update({k: v for k, v in old_values.items() if k in PROFILE_KEYS})
        if legacy_key in legacy_prompts:
            profile["system_prompt"] = legacy_prompts[legacy_key]
        profiles[legacy_key] = profile

    # Move the old global runtime settings to the model that was selected at
    # upgrade time. If no model was selected, defer them until the first model
    # is selected. Global generation/prompt values are migrated only when no
    # older per-model equivalent exists.
    if "model_profiles" not in saved:
        selected = model_settings_key()
        if selected:
            profile = dict(profiles.get(selected, MODEL_PROFILE_DEFAULTS))
            for key in ("startup_flags", "host", "port", "timeout"):
                if key in saved:
                    profile[key] = saved[key]
            if selected not in legacy_generation:
                for key in ("temperature", "top_p", "top_k", "repeat_penalty"):
                    if key in saved:
                        profile[key] = saved[key]
            if selected not in legacy_prompts and saved.get("system_prompt"):
                profile["system_prompt"] = saved["system_prompt"]
            profiles[selected] = profile
            save_config()
        else:
            pending = {}
            for key in ("startup_flags", "host", "port", "timeout"):
                if key in saved:
                    pending[key] = saved[key]
            if not legacy_generation:
                for key in ("temperature", "top_p", "top_k", "repeat_penalty"):
                    if key in saved:
                        pending[key] = saved[key]
            if saved.get("system_prompt"):
                pending["system_prompt"] = saved["system_prompt"]
            if pending:
                cfg["_legacy_profile_pending"] = pending

    # Revalidate profiles created during legacy migration as well.
    _sanitize_config_values()
    Path(cfg["model_dir"]).expanduser().mkdir(parents=True, exist_ok=True)


def save_config() -> None:
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    temp = CFG_FILE.with_suffix(".tmp")
    temp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(CFG_FILE)


def model_profile(create: bool = True) -> dict:
    """Return the selected model's complete settings profile."""
    key = model_settings_key()
    if key is None:
        return {}
    profiles = cfg.setdefault("model_profiles", {})
    if not isinstance(profiles, dict):
        profiles = {}
        cfg["model_profiles"] = profiles
    profile = profiles.get(key)
    if not isinstance(profile, dict):
        if not create:
            return {}
        profile = dict(MODEL_PROFILE_DEFAULTS)
        profiles[key] = profile

    # Apply deferred global values once, to the first model selected after
    # upgrading an older installation that had no model selected at migration.
    pending = cfg.pop("_legacy_profile_pending", None)
    if isinstance(pending, dict):
        for name, value in pending.items():
            if name not in PROFILE_KEYS or not _valid_profile_value(name, value):
                continue
            if name == "system_prompt" and profile.get("system_prompt"):
                continue
            profile[name] = value
        save_config()

    for name, default in MODEL_PROFILE_DEFAULTS.items():
        profile.setdefault(name, default)
    return profile


def save_model_profile(values: dict) -> None:
    key = model_settings_key()
    if key is None:
        raise ValueError("Select a GGUF model before editing model settings.")
    profile = model_profile()
    profile.update({k: v for k, v in values.items() if k in PROFILE_KEYS})
    cfg.setdefault("model_profiles", {})[key] = profile
    save_config()

def pause(message: str = "Press Enter to continue") -> None:
    Prompt.ask(f"[dim]{message}[/dim]", default="")


def heading(subtitle: str = "") -> None:
    console.clear()
    console.print(Panel.fit(
        f"[bold bright_cyan]L L A M A - U I[/bold bright_cyan] [dim]v{VERSION}[/dim]"
        + (f"\n[dim]{subtitle}[/dim]" if subtitle else ""),
        border_style="bright_cyan",
    ))


def _run_keyboard_menu(title: str, choices: list[str]) -> str:
    """Run a number-free arrow-key menu and return the selected item index."""
    values = [(str(index), label) for index, label in enumerate(choices, 1)]
    radio = RadioList(values, default=values[0][0], show_numbers=False,
                      select_on_focus=True, open_character="", close_character="",
                      select_character="›", show_cursor=False, show_scrollbar=False)
    bindings = KeyBindings()

    @bindings.add("enter", eager=True)
    def accept(event):
        event.app.exit(result=radio.current_value)

    @bindings.add("escape", eager=True)
    @bindings.add("c-c", eager=True)
    def cancel(event):
        event.app.exit(result="0")

    layout = Layout(HSplit([
        Label(f"{title}  ·  Use ↑/↓ and press Enter"),
        radio,
        Label("↑/↓ Navigate    Enter Select    Esc Back"),
    ]), focused_element=radio)
    application = Application(
        layout=layout,
        key_bindings=bindings,
        style=Style.from_dict({
            "radio-list": "",
            "radio": "",
            "radio-selected": "bold fg:ansicyan",
            "radio-checked": "bold fg:ansigreen",
        }),
        mouse_support=True,
        full_screen=False,
    )
    return str(application.run() or "0")


def menu(title: str, choices: list[str]) -> str:
    """Select a menu item with arrows and Enter; no numeric menu prompts."""
    if not choices:
        return "0"
    console.print(Panel.fit(f"[bold]{title}[/bold]", border_style="cyan"))
    try:
        return _run_keyboard_menu(title, choices)
    except KeyboardInterrupt:
        return "0"


def ask_validated(prompt: str, default: object, converter, validator=None, hint: str = ""):
    """Prompt until a value is valid; blank input keeps the displayed default."""
    while True:
        suffix = f" ({hint})" if hint else ""
        raw = Prompt.ask(f"{prompt}{suffix}", default=str(default)).strip()
        if not raw:
            raw = str(default)
        try:
            value = converter(raw)
            if validator is not None and not validator(value):
                raise ValueError(hint or "Value is outside the allowed range")
            return value
        except (TypeError, ValueError) as exc:
            console.print(f"[red]Invalid value:[/red] {exc}. Try again, or press Enter to keep the default.")


def find_source_binary(directory: Path) -> Path | None:
    candidates = [
        directory / "llama-server",
        directory / "build" / "bin" / "llama-server",
        directory / "bin" / "llama-server",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def scan_source_installation(
    search_roots: list[Path] | None = None, max_depth: int = 6
) -> dict[str, object]:
    """Find a llama-server binary and directories containing its shared libraries.

    The default scan is deliberately limited to the user's home and Termux
    prefix. It does not follow symlinks or enter shared storage, model folders,
    caches, or other large/unrelated directories.
    """
    home = Path.home()
    prefix = Path(os.environ.get("PREFIX", "/data/data/com.termux/files/usr"))
    roots = search_roots if search_roots is not None else [home, prefix]
    excluded = {
        ".git", ".cache", ".local", ".npm", ".gradle", ".termux",
        "__pycache__", "cache", "caches", "downloads", "models",
        "node_modules", "proc", "sys", "dev", "storage", "tmp",
        "venv", ".venv", "site-packages",
    }
    binaries: list[Path] = []
    library_dirs: set[Path] = set()
    visited_roots: set[Path] = set()

    for raw_root in roots:
        root = Path(raw_root).expanduser()
        try:
            root = root.resolve()
        except OSError:
            continue
        if root in visited_roots or not root.is_dir():
            continue
        visited_roots.add(root)

        def walk_error(_error: OSError) -> None:
            return

        for current, dirnames, filenames in os.walk(
            root, topdown=True, followlinks=False, onerror=walk_error
        ):
            current_path = Path(current)
            try:
                depth = len(current_path.relative_to(root).parts)
            except ValueError:
                dirnames[:] = []
                continue
            dirnames[:] = [
                name for name in dirnames
                if name not in excluded and not name.startswith(".")
                and depth < max_depth
            ]

            if "llama-server" in filenames:
                candidate = current_path / "llama-server"
                if candidate.is_file():
                    binaries.append(candidate)

            if any(
                name.startswith(("libllama", "libggml", "libmtmd"))
                and ".so" in name
                for name in filenames
            ):
                library_dirs.add(current_path)

    def binary_rank(path: Path) -> tuple[int, int, str]:
        parts = path.parts
        if "llama.cpp" in parts and "build" in parts and path.parent.name == "bin":
            priority = 0
        elif path.parent.name == "bin" and "usr" in parts:
            priority = 1
        else:
            priority = 2
        return priority, len(parts), str(path)

    binary = min(binaries, key=binary_rank).resolve() if binaries else None
    libraries = sorted(str(path.resolve()) for path in library_dirs)
    return {
        "server_binary": str(binary) if binary else "",
        "binary_dir": str(binary.parent) if binary else "",
        "library_dirs": libraries,
    }


def apply_source_scan() -> dict[str, object]:
    """Apply discovered source-build paths without erasing existing paths on misses."""
    result = scan_source_installation()
    if result["server_binary"]:
        cfg["server_binary"] = result["server_binary"]
        cfg["binary_dir"] = result["binary_dir"]
    if result["library_dirs"]:
        cfg["library_dirs"] = result["library_dirs"]
    return result


def setup_wizard(force: bool = False) -> None:
    if cfg.get("setup_complete") and not force:
        return
    heading("First-run setup")
    console.print("Let's connect Llama-UI to your existing [bold]llama.cpp[/bold] build.")
    console.print("This does not compile or install llama.cpp for you.\n")
    kind = menu("Which llama.cpp build do you use?", [
        "Pre-compiled package from the Termux repository",
        "Compiled from source",
    ])
    if kind == "0":
        console.print("[yellow]Setup cancelled.[/yellow]")
        return
    if kind == "1":
        cfg["install_type"] = "termux-package"
        cfg["server_binary"] = Prompt.ask(
            "Server command", default="llama-server"
        ).strip() or "llama-server"
        cfg["binary_dir"] = ""
        cfg["library_dirs"] = []
        console.print("[green]Using the command from your Termux PATH.[/green]")
    else:
        cfg["install_type"] = "source"
        if not force:
            console.print("[cyan]Scanning your home and Termux directories for llama.cpp...[/cyan]")
            scan = apply_source_scan()
        else:
            # Re-running the setup wizard is not an implicit rescan. The
            # dedicated Settings action is the only way to repeat discovery.
            scan = {"server_binary": "", "binary_dir": "", "library_dirs": []}

        if scan["server_binary"]:
            console.print(f"[green]Found server:[/green] {scan['server_binary']}")
        else:
            console.print("[yellow]No llama-server binary found automatically.[/yellow]" if not force else "[dim]Automatic scanning skipped.[/dim]")
            default_dir = str(Path.home() / "llama.cpp" / "build" / "bin")
            binary_dir = Prompt.ask(
                "Directory containing the compiled llama-server binary",
                default=cfg.get("binary_dir") or default_dir,
            ).strip()
            binary_dir = str(Path(binary_dir).expanduser())
            cfg["binary_dir"] = binary_dir
            found = find_source_binary(Path(binary_dir))
            if found:
                cfg["server_binary"] = str(found)
                console.print(f"[green]Found:[/green] {found}")
            else:
                candidate = Path(binary_dir)
                cfg["server_binary"] = str(
                    candidate if candidate.name == "llama-server"
                    else candidate / "llama-server"
                )
                console.print("[yellow]Could not verify the binary yet; saved the expected path.[/yellow]")

        if scan["library_dirs"]:
            console.print("[green]Shared libraries found in:[/green]")
            for directory in scan["library_dirs"]:
                console.print(f"  {directory}")
        else:
            default_libs = cfg.get("library_dirs") or cfg.get("binary_dir", "")
            libs = Prompt.ask(
                "Library directories (comma-separated)",
                default=",".join(default_libs) if isinstance(default_libs, list) else str(default_libs),
            )
            cfg["library_dirs"] = [
                str(Path(item.strip()).expanduser())
                for item in libs.split(",") if item.strip()
            ]


    cfg["model_dir"] = str(Path(Prompt.ask(
        "Folder for GGUF models", default=cfg["model_dir"]
    )).expanduser())
    Path(cfg["model_dir"]).mkdir(parents=True, exist_ok=True)

    console.print("\n[bold]Model settings[/bold]")
    if selected_model():
        runtime = model_runtime_settings()
        console.print("Startup flags and server address are saved separately for each model.")
        flags = Prompt.ask("Startup flags", default=str(runtime["startup_flags"]))
        save_model_runtime_settings({"startup_flags": flags})
    else:
        console.print("[dim]Select a model first; startup flags and server address can then be configured per model in Settings.[/dim]")
    console.print("\n[bold]System prompt[/bold]")
    current_prompt = get_system_prompt()
    if selected_model():
        if Confirm.ask("Set a system prompt for the selected model now?", default=bool(current_prompt)):
            save_system_prompt(Prompt.ask("System prompt", default=current_prompt))
        else:
            save_system_prompt("")
    else:
        console.print("[dim]Select a GGUF model first to configure its system prompt. You can do this later in Settings.[/dim]")

    cfg["setup_complete"] = True
    save_config()
    console.print("\n[green]Setup saved.[/green] These settings load automatically next time.")
    pause()


def model_files() -> list[Path]:
    folder = Path(cfg["model_dir"]).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    return sorted(folder.glob("*.gguf"), key=lambda p: p.name.lower())


def selected_model() -> Path | None:
    raw = str(cfg.get("model", "")).strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if path.is_file() and path.suffix.lower() == ".gguf":
        return path
    path = Path(cfg["model_dir"]).expanduser() / raw
    return path if path.is_file() else None


def model_settings_key() -> str | None:
    """Return a stable key for the selected model's saved settings."""
    model = selected_model()
    if model is None:
        return None
    try:
        return str(model.resolve())
    except OSError:
        return str(model.expanduser())


def get_system_prompt() -> str:
    profile = model_profile()
    return str(profile.get("system_prompt", "")) if profile else ""


def save_system_prompt(value: str) -> None:
    save_model_profile({"system_prompt": value})


def generation_settings() -> dict[str, float | int]:
    """Get generation parameters for the selected model."""
    profile = model_profile()
    return {
        name: profile.get(name, MODEL_PROFILE_DEFAULTS[name])
        for name in ("temperature", "top_p", "top_k", "repeat_penalty")
    }


def save_generation_settings(values: dict) -> None:
    """Save generation parameters against the selected model only."""
    save_model_profile(values)


def model_runtime_settings() -> dict:
    """Return this model's server flags and API connection settings."""
    profile = model_profile()
    return {
        key: profile.get(key, MODEL_PROFILE_DEFAULTS[key])
        for key in ("startup_flags", "host", "port", "timeout")
    }


def save_model_runtime_settings(values: dict) -> None:
    save_model_profile(values)

def server_environment() -> dict[str, str]:
    env = os.environ.copy()
    if cfg.get("install_type") == "source":
        dirs = [str(Path(p).expanduser()) for p in cfg.get("library_dirs", [])]
        existing = [p for p in dirs if Path(p).is_dir()]
        old = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(existing + ([old] if old else []))
    return env


def binary_path() -> str:
    return str(cfg.get("server_binary") or "llama-server")


def endpoint(path: str) -> str:
    runtime = model_runtime_settings() or MODEL_PROFILE_DEFAULTS
    return f"http://{runtime['host']}:{int(runtime['port'])}{path}"


def server_online() -> bool:
    # Do not mistake a managed server for another selected model as this
    # model's server, even when both profiles use the same host and port.
    if (server_proc and server_proc.poll() is None and server_model_key
            and server_model_key != model_settings_key()):
        return False
    try:
        req = urllib.request.Request(endpoint("/health"))
        with urllib.request.urlopen(req, timeout=1.5) as response:
            return response.status < 500
    except Exception:
        return False


def start_server() -> str:
    global server_proc, server_model_key
    model = selected_model()
    if not model:
        return "Select or import a GGUF model first."
    key = model_settings_key()

    # A server launched for another model may occupy this profile's endpoint.
    # Stop our previous child before launching the newly selected model.
    if server_proc and server_proc.poll() is None:
        if server_model_key == key and server_online():
            return "This model's llama-server is already running."
        stop_server()
    if server_online():
        return "A server is already responding at this model's configured address (it was not started by this session)."

    binary = binary_path()
    if cfg.get("install_type") == "termux-package" and shutil.which(binary) is None:
        return f"Cannot find '{binary}' on PATH. Check your llama.cpp package installation."
    if cfg.get("install_type") == "source" and not Path(binary).is_file():
        return f"Server binary not found: {binary}"
    try:
        runtime = model_runtime_settings()
        flags = shlex.split(str(runtime["startup_flags"]))
        cmd = [binary, *flags, "-m", str(model), "--host", str(runtime["host"]),
               "--port", str(int(runtime["port"]))]
        CFG_DIR.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("ab") as log:
            server_proc = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                env=server_environment(), start_new_session=True,
            )
        server_model_key = key
        deadline = time.monotonic() + SERVER_STARTUP_TIMEOUT
        while time.monotonic() < deadline:
            if server_proc.poll() is not None:
                code = server_proc.returncode
                server_proc = None
                server_model_key = None
                return f"llama-server exited with code {code}. Check {LOG_FILE}"
            if server_online():
                return f"Started llama-server for {model.name} (PID {server_proc.pid})."
            time.sleep(0.25)
        stop_server()
        return (
            f"llama-server did not become ready within "
            f"{SERVER_STARTUP_TIMEOUT:.0f} seconds. Check {LOG_FILE}"
        )
    except (OSError, ValueError) as exc:
        server_proc = None
        server_model_key = None
        return f"Could not start server: {exc}"

def toggle_server() -> str:
    """Start the managed server when stopped, or stop it when running.

    A server that was started outside this Llama-UI process is never killed.
    """
    if server_proc is not None:
        if server_proc.poll() is None:
            return stop_server()
        # Clear a stale process handle before deciding whether to start again.
        stop_server()

    if server_online():
        return (
            "A server is already responding at this address, but it was not "
            "started by this Llama-UI session. It was left running."
        )
    return start_server()


def stop_server() -> str:
    global server_proc, server_model_key
    process = server_proc
    if process is None:
        server_model_key = None
        return "No server started by this Llama-UI session."

    def clear_process() -> None:
        global server_proc, server_model_key
        server_proc = None
        server_model_key = None

    if process.poll() is not None:
        process.wait()
        clear_process()
        return "Server was already stopped."

    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        # The process may exit between poll() and killpg().
        process.wait()
        clear_process()
        return "Server stopped."
    except OSError as exc:
        return f"Could not stop server: {exc}"

    try:
        process.wait(timeout=6)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            # It exited just as the force-stop signal was being sent.
            pass
        except OSError as exc:
            return f"Could not force-stop server: {exc}"
        # Always reap the child after SIGKILL before dropping our reference.
        process.wait()
        clear_process()
        return "Server force-stopped."
    except OSError as exc:
        return f"Could not stop server: {exc}"

    clear_process()
    return "Server stopped."


class ThinkTagParser:
    """Split visible <think>...</think> sections from ordinary response text."""
    OPEN = "<think>"
    CLOSE = "</think>"

    def __init__(self) -> None:
        self.buffer = ""
        self.in_thinking = False

    def feed(self, chunk: str, on_content, on_thinking) -> None:
        self.buffer += chunk
        while self.buffer:
            marker = self.CLOSE if self.in_thinking else self.OPEN
            index = self.buffer.find(marker)
            if index >= 0:
                piece = self.buffer[:index]
                if piece:
                    (on_thinking if self.in_thinking else on_content)(piece)
                self.buffer = self.buffer[index + len(marker):]
                self.in_thinking = not self.in_thinking
                continue
            # Keep a possible partial tag at the end of a network chunk.
            keep = 0
            for size in range(1, min(len(marker), len(self.buffer) + 1)):
                if self.buffer.endswith(marker[:size]):
                    keep = size
            ready = self.buffer[:-keep] if keep else self.buffer
            self.buffer = self.buffer[-keep:] if keep else ""
            if ready:
                (on_thinking if self.in_thinking else on_content)(ready)
            break

    def finish(self, on_content, on_thinking) -> None:
        if self.buffer:
            (on_thinking if self.in_thinking else on_content)(self.buffer)
            self.buffer = ""


TEXT_ATTACHMENT_EXTENSIONS = {".txt", ".md"}
IMAGE_ATTACHMENT_MIME = {".jpg": "image/jpeg", ".png": "image/png"}
MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024
SERVER_STARTUP_TIMEOUT = 15.0


def prepare_attachment(raw_path: str) -> dict:
    """Validate and prepare one supported file for the next chat message."""
    cleaned = raw_path.strip().strip('"').strip("'")
    path = Path(cleaned).expanduser()
    if not path.is_file():
        raise ValueError("File not found or is not a regular file.")
    path = path.resolve()
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ValueError(f"Could not inspect attachment: {exc}") from exc
    if size > MAX_ATTACHMENT_BYTES:
        raise ValueError(
            f"Attachment is too large ({size / 1024 / 1024:.1f} MiB). "
            f"Maximum size is {MAX_ATTACHMENT_BYTES // 1024 // 1024} MiB."
        )
    suffix = path.suffix.lower()
    if suffix in TEXT_ATTACHMENT_EXTENSIONS:
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Text attachments must be UTF-8 encoded.") from exc
        return {"name": path.name, "path": str(path), "kind": "text", "text": content}
    if suffix in IMAGE_ATTACHMENT_MIME:
        # Keep a private copy so saved conversations survive source-file moves/deletions.
        attachment_dir = CFG_DIR / "attachments"
        attachment_dir.mkdir(parents=True, exist_ok=True)
        stored_path = attachment_dir / f"{uuid.uuid4().hex}{suffix}"
        shutil.copy2(path, stored_path)
        return {"name": path.name, "path": str(stored_path), "kind": "image"}
    raise ValueError("Supported formats: .txt, .md, .jpg, .png")


def attachment_image_data_url(attachment: dict) -> str:
    """Read an image attachment and return an OpenAI-compatible data URL."""
    path = Path(attachment["path"]).expanduser()
    mime = IMAGE_ATTACHMENT_MIME.get(path.suffix.lower())
    if not mime or not path.is_file():
        raise ValueError(f"Attached image is unavailable: {path}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def build_api_history(messages: list[dict]) -> list[dict]:
    """Convert stored chat messages to llama-server chat-completion messages."""
    result = []
    for item in messages:
        role = item["role"]
        content = item["content"]
        attachment = item.get("attachment") if role == "user" else None
        if attachment and attachment.get("kind") == "text":
            content = (
                f"{content}\n\n[Attached file: {attachment.get('name', 'file')}]\n"
                f"{attachment.get('text', '')}"
            )
        elif attachment and attachment.get("kind") == "image":
            content = [
                {"type": "text", "text": content},
                {
                    "type": "image_url",
                    "image_url": {"url": attachment_image_data_url(attachment)},
                },
            ]
        result.append({"role": role, "content": content})
    return result


def stream_completion(history: list[dict], on_content, on_thinking=None) -> None:
    """Stream an OpenAI-compatible completion, separating reasoning when exposed."""
    if on_thinking is None:
        on_thinking = lambda _piece: None
    params = generation_settings()
    body = {
        "model": "local-model",
        "messages": history,
        "stream": True,
        "temperature": float(params["temperature"]),
        "top_p": float(params["top_p"]),
        "top_k": int(params["top_k"]),
        "repeat_penalty": float(params["repeat_penalty"]),
    }
    req = urllib.request.Request(
        endpoint("/v1/chat/completions"),
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    parser = ThinkTagParser()
    completed = False
    with urllib.request.urlopen(req, timeout=int(model_runtime_settings()["timeout"])) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                completed = True
                break
            try:
                obj = json.loads(data)
            except ValueError as exc:
                raise RuntimeError("Received malformed streaming data from llama-server.") from exc
            if not isinstance(obj, dict) or not isinstance(obj.get("choices"), list):
                raise RuntimeError("Received an invalid streaming event from llama-server.")
            # Usage-only events may legitimately contain an empty choices list.
            if not obj["choices"]:
                continue
            choice = obj["choices"][0]
            if not isinstance(choice, dict):
                raise RuntimeError("Received an invalid streaming choice from llama-server.")
            delta = choice.get("delta", {})
            if not isinstance(delta, dict):
                raise RuntimeError("Received an invalid streaming delta from llama-server.")

            # llama.cpp and compatible servers use different names for
            # separately streamed reasoning fields.
            reasoning = (
                delta.get("reasoning_content")
                or delta.get("reasoning")
                or delta.get("thinking")
                or ""
            )
            if reasoning:
                on_thinking(str(reasoning))
            content = delta.get("content", "")
            if content is not None and not isinstance(content, str):
                raise RuntimeError("Received non-text content in a streaming event.")
            if content:
                parser.feed(content, on_content, on_thinking)

    # Flush any buffered text even when the server closes an incomplete stream.
    parser.finish(on_content, on_thinking)
    if not completed:
        raise RuntimeError("The response stream ended before the [DONE] marker.")

def render_markdown(content: str) -> None:
    try:
        console.print(Markdown(content or "*(empty response)*"))
    except Exception:
        console.print(content)


def save_chat() -> Path:
    CHATS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in chat_title)[:48]
    path = CHATS_DIR / f"{stamp}-{safe or 'chat'}.json"
    path.write_text(json.dumps({
        "title": chat_title, "messages": chat,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_chat(path: Path) -> None:
    global chat, chat_title
    data = json.loads(path.read_text(encoding="utf-8"))
    loaded = data.get("messages", [])
    if not isinstance(loaded, list):
        raise ValueError("Invalid chat format")
    chat = [
        {
            "role": str(m["role"]),
            "content": str(m["content"]),
            **({"thinking": str(m.get("thinking", ""))} if m.get("thinking") else {}),
            **({"attachment": m["attachment"]} if isinstance(m.get("attachment"), dict) else {}),
        }
        for m in loaded
        if isinstance(m, dict) and m.get("role") in ("user", "assistant")
        and "content" in m
    ]
    chat_title = str(data.get("title") or path.stem)


def download_hf(repo: str, filename: str) -> str:
    repo = repo.strip().strip("/")
    filename = filename.strip().lstrip("/")
    repo_parts = repo.split("/")
    if (
        len(repo_parts) != 2
        or not all(repo_parts)
        or not filename
        or ".." in Path(filename).parts
        or Path(filename).suffix.lower() != ".gguf"
    ):
        return "Enter a repository as owner/name and an exact .gguf file path."
    name = Path(filename).name
    model_dir = Path(cfg["model_dir"]).expanduser()
    try:
        model_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return f"Could not create model folder: {exc}"
    dest = model_dir / name
    if dest.exists():
        return f"Already exists: {dest}"
    url = (
        "https://huggingface.co/" + urllib.parse.quote(repo, safe="/")
        + "/resolve/main/" + urllib.parse.quote(filename, safe="/") + "?download=true"
    )
    temp = dest.with_suffix(dest.suffix + ".part")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": f"Llama-UI/{VERSION}"})
        with urllib.request.urlopen(request, timeout=90) as response, temp.open("wb") as out:
            try:
                total = int(response.headers.get("Content-Length", "0") or 0)
            except (TypeError, ValueError):
                total = 0
            if total < 0:
                raise ValueError("The server returned an invalid content length.")
            if total:
                free_bytes = shutil.disk_usage(model_dir).free
                if total > free_bytes:
                    raise OSError(
                        f"Not enough free space: need about {total / 1024**3:.2f} GB, "
                        f"have {free_bytes / 1024**3:.2f} GB."
                    )
            done = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total:
                    console.print(
                        f"\rDownloaded {done / 1024**3:.2f} / {total / 1024**3:.2f} GB",
                        end="",
                    )
            if total and done != total:
                raise OSError(
                    f"Incomplete download: received {done} of {total} bytes."
                )
            if done == 0:
                raise OSError("The server returned an empty file.")
        temp.replace(dest)
        console.print()
        return f"Downloaded {dest.name} ({done / 1024**3:.2f} GB)."
    except Exception as exc:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        console.print()
        return f"Download failed: {exc}"


def choose_model() -> None:
    files = model_files()
    if not files:
        console.print("[yellow]No GGUF files found in the model folder.[/yellow]")
        return
    options = []
    for path in files:
        marker = "  ✓ current" if selected_model() == path else ""
        size = path.stat().st_size / 1024**3
        options.append(f"{path.name}{marker}  ·  {size:.2f} GB")
    selected = menu("Choose a GGUF model", options)
    if selected == "0":
        return
    path = files[int(selected) - 1]
    cfg["model"] = str(path)
    save_config()
    console.print(f"[green]Selected {path.name}[/green]")


def models_menu() -> None:
    while True:
        heading("Models")
        console.print(f"Model folder: [cyan]{cfg['model_dir']}[/cyan]")
        current = selected_model()
        console.print(f"Selected: [bold]{current.name if current else 'None'}[/bold]\n")
        choice = menu("Model manager", [
            "Choose a local GGUF model",
            "Import/copy a GGUF file from another folder",
            "Download a public Hugging Face GGUF",
            "Change model folder",
            "Back",
        ])
        if choice == "1":
            choose_model()
            pause()
        elif choice == "2":
            source = Path(Prompt.ask("Full path to the .gguf file").strip()).expanduser()
            if not source.is_file() or source.suffix.lower() != ".gguf":
                console.print("[red]That is not an existing .gguf file.[/red]")
            else:
                dest = Path(cfg["model_dir"]).expanduser() / source.name
                if dest.exists() and not Confirm.ask("File exists. Replace it?", default=False):
                    console.print("Import cancelled.")
                else:
                    try:
                        shutil.copy2(source, dest)
                        cfg["model"] = str(dest)
                        save_config()
                        console.print(f"[green]Imported and selected {dest.name}[/green]")
                    except OSError as exc:
                        console.print(f"[red]Import failed: {exc}[/red]")
            pause()
        elif choice == "3":
            console.print("[yellow]Check the model's file size before downloading; GGUF files can be several GB.[/yellow]")
            repo = Prompt.ask("Hugging Face repository (owner/name)")
            filename = Prompt.ask("Exact GGUF filename/path in that repository")
            if Confirm.ask("Start download?", default=False):
                console.print(download_hf(repo, filename))
            else:
                console.print("Download cancelled.")
            pause()
        elif choice == "4":
            folder = Path(Prompt.ask("Model folder", default=cfg["model_dir"])).expanduser()
            folder.mkdir(parents=True, exist_ok=True)
            cfg["model_dir"] = str(folder)
            save_config()
        else:
            return


def _chat_input(session: PromptSession, pending_attachment: dict | None) -> str:
    """Read one message with editable input and persistent arrow-key history."""
    attachment_hint = (
        f"  · attached: {pending_attachment['name']}  (/detach to remove)"
        if pending_attachment else ""
    )
    # HTML uses XML parsing: boolean attributes must have explicit values.
    # Escape filenames because they are user-controlled and may contain &, < or >.
    safe_attachment_hint = html.escape(attachment_hint)
    toolbar = HTML(
        "<style fg='#888888'>↑/↓ history  ←/→ edit  Ctrl+C interrupt</style>"
        + (f"<style fg='#00d7d7'>{safe_attachment_hint}</style>" if safe_attachment_hint else "")
    )
    return session.prompt(
        HTML("\n<style fg='#00d7d7' bold='true'>Message</style> "
             "<style fg='#888888'>(or /command)</style> "),
        bottom_toolbar=toolbar,
    )


def _render_chat_message(item: dict) -> None:
    """Render one stored message as a readable Rich conversation panel."""
    if item["role"] == "user":
        display = item["content"]
        attachment = item.get("attachment")
        if attachment:
            display += f"\n\n[dim]Attachment: {attachment.get('name', 'file')}[/dim]"
        console.print(Panel(display, title="You", border_style="bright_cyan"))
        return
    thinking = item.get("thinking", "")
    if thinking:
        console.print(Panel(Markdown(thinking), title="Thinking", border_style="magenta"))
    console.print(Panel(
        Markdown(item["content"] or "*(empty response)*"),
        title="Assistant", border_style="bright_green",
    ))


def chat_menu() -> None:
    global chat, chat_title
    pending_attachment: dict | None = None
    heading("Local AI workspace")
    model = selected_model()
    runtime = model_runtime_settings() if model else {}
    online = server_online() if model else False
    status = "[bold green]● ONLINE[/bold green]" if online else "[bold red]● OFFLINE[/bold red]"

    dashboard = Table.grid(expand=True)
    dashboard.add_column(ratio=1)
    dashboard.add_column(justify="right")
    dashboard.add_row(
        f"[bold]Model[/bold]  {model.name if model else '[yellow]not selected[/yellow]'}",
        f"[bold]Server[/bold]  {status}",
    )
    if model:
        dashboard.add_row(
            f"[dim]{runtime['host']}:{runtime['port']}[/dim]",
            f"[dim]llama.cpp · OpenAI-compatible API[/dim]",
        )
    console.print(Panel(dashboard, title="[bold bright_cyan]WORKSPACE[/bold bright_cyan]",
                        border_style="bright_cyan", padding=(0, 1)))

    if chat:
        for item in chat:
            _render_chat_message(item)
    else:
        console.print(Panel(
            "Welcome to Llama-UI. Your local conversation starts here.\n\n"
            "[bold]Quick commands[/bold]  /help  /attach  /new  /save  /exit\n"
            "[dim]Tip: use ↑/↓ to recall prompts and ←/→ to edit the current line.[/dim]",
            title="[bold]NEW CONVERSATION[/bold]", border_style="dim",
        ))

    CFG_DIR.mkdir(parents=True, exist_ok=True)
    session = PromptSession(history=FileHistory(str(INPUT_HISTORY_FILE)))

    while True:
        try:
            prompt = _chat_input(session, pending_attachment)
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Leaving chat workspace.[/dim]")
            return
        command = prompt.strip().lower()
        if command in ("/exit", "/quit", "/q"):
            return
        if command in ("/help", "/commands"):
            console.print(Panel(
                "/edit  Edit and resend the last user message\n"
                "/regen  Regenerate the last answer\n"
                "/new  Start a new conversation\n"
                "/save  Save this conversation\n"
                "/attach  Attach one .txt, .md, .jpg, or .png file\n"
                "/detach  Remove the pending attachment\n"
                "/exit  Return to the main menu\n\n"
                "[dim]↑/↓ prompt history · ←/→ cursor · Home/End line navigation[/dim]",
                title="Keyboard & commands", border_style="bright_cyan",
            ))
            continue
        if command == "/attach":
            raw_path = Prompt.ask("File path")
            try:
                pending_attachment = prepare_attachment(raw_path)
                console.print(f"[green]Attached:[/green] {pending_attachment['name']}")
            except (OSError, ValueError) as exc:
                console.print(f"[red]Attachment failed: {exc}[/red]")
            continue
        if command in ("/detach", "/cancelattach"):
            if pending_attachment:
                console.print(f"[yellow]Removed attachment: {pending_attachment['name']}[/yellow]")
                pending_attachment = None
            else:
                console.print("[dim]No pending attachment.[/dim]")
            continue
        if command in ("/new", "/clear"):
            if chat and Confirm.ask("Save this conversation first?", default=True):
                console.print(f"Saved: {save_chat()}")
            chat = []
            pending_attachment = None
            chat_title = Prompt.ask("New chat title", default="New chat")
            console.print(Panel("New conversation ready.", border_style="dim"))
            continue
        if command == "/save":
            try:
                console.print(f"[green]Saved:[/green] {save_chat()}")
            except OSError as exc:
                console.print(f"[red]Save failed: {exc}[/red]")
            continue
        if command == "/edit":
            index = next((i for i in range(len(chat)-1, -1, -1)
                          if chat[i]["role"] == "user"), None)
            if index is None:
                console.print("[yellow]There is no user message to edit.[/yellow]")
                continue
            old = chat[index]["content"]
            old_attachment = chat[index].get("attachment")
            edited = Prompt.ask("Edit your last message", default=old)
            if not edited.strip():
                continue
            if pending_attachment is None and old_attachment:
                pending_attachment = old_attachment
            del chat[index:]
            prompt = edited
        elif command == "/regen":
            while chat and chat[-1]["role"] == "assistant":
                chat.pop()
            if not chat or chat[-1]["role"] != "user":
                console.print("[yellow]No previous prompt to regenerate.[/yellow]")
                continue
            prompt = ""
        elif prompt.startswith("/"):
            console.print("[yellow]Unknown command. Type /help to see available commands.[/yellow]")
            continue

        if prompt.strip():
            user_message = {"role": "user", "content": prompt}
            if pending_attachment:
                user_message["attachment"] = pending_attachment
                pending_attachment = None
            chat.append(user_message)
            _render_chat_message(user_message)
        elif command == "/regen":
            console.print("[dim]Regenerating the previous response…[/dim]")
        if not chat or chat[-1]["role"] != "user":
            continue
        if not model:
            console.print("[yellow]Select a GGUF model first from Models.[/yellow]")
            continue
        if not server_online():
            console.print("[red]Server is offline. Start it from the Server menu.[/red]")
            continue

        try:
            history = build_api_history(chat)
        except (OSError, ValueError, KeyError) as exc:
            console.print(f"[red]Could not prepare attachment: {exc}[/red]")
            continue
        system_prompt = get_system_prompt().strip()
        if system_prompt:
            first_user = next((item for item in history if item["role"] == "user"), None)
            if first_user is not None:
                prefix = (
                    "System instructions (follow these throughout the conversation):\n"
                    + system_prompt + "\n\nUser message:\n"
                )
                if isinstance(first_user["content"], list):
                    text_part = next(
                        (part for part in first_user["content"] if part.get("type") == "text"),
                        None,
                    )
                    if text_part is not None:
                        text_part["text"] = prefix + text_part["text"]
                else:
                    first_user["content"] = prefix + first_user["content"]

        answer = ""
        thinking = ""
        started = time.perf_counter()
        console.print("[bold bright_green]ASSISTANT[/bold bright_green]")
        try:
            # Re-render the accumulated Markdown at a modest refresh rate.
            # This keeps formatting live without redrawing for every tiny token.
            live = Live(Markdown("_Waiting for response…_"), console=console,
                        refresh_per_second=8, transient=False,
                        redirect_stdout=False, redirect_stderr=False)
            live.start()
            last_render = time.monotonic()

            def receive_content(piece: str) -> None:
                nonlocal answer, last_render
                answer += piece
                now = time.monotonic()
                if now - last_render >= 0.12 or len(piece) >= 24:
                    live.update(Markdown(answer or "_Generating…_"), refresh=True)
                    last_render = now

            def receive_thinking(piece: str) -> None:
                nonlocal thinking
                thinking += piece

            try:
                stream_completion(history, receive_content, receive_thinking)
            finally:
                live.update(Markdown(answer or "*(empty response)*"), refresh=True)
                live.stop()
            elapsed = max(0.001, time.perf_counter() - started)
            chat.append({"role": "assistant", "content": answer,
                         **({"thinking": thinking} if thinking else {})})
            if thinking:
                console.print(Panel(Markdown(thinking), title="Thinking", border_style="magenta"))
            if not answer:
                console.print(Panel("*(The model returned an empty response.)*",
                                    title="Assistant", border_style="bright_green"))
            stats = Table.grid(padding=(0, 1))
            stats.add_row("[dim]Time[/dim]", f"[cyan]{elapsed:.1f}s[/cyan]",
                          "[dim]Characters[/dim]", f"[cyan]{len(answer):,}[/cyan]",
                          "[dim]Speed[/dim]", f"[cyan]{len(answer.split()) / elapsed:.1f} words/s[/cyan]")
            console.print(Panel(stats, border_style="dim", padding=(0, 1)))
        except urllib.error.HTTPError as exc:
            if "live" in locals() and live.is_started:
                live.update(Markdown(answer or "*(empty response)*"), refresh=True)
                live.stop()
            detail = exc.read(1000).decode("utf-8", "replace")
            error_text = f"HTTP {exc.code}: {detail}"
            chat.append({"role": "assistant", "content": error_text,
                         **({"thinking": thinking} if thinking else {})})
            console.print(Panel(error_text, title="Server error", border_style="red"))
        except KeyboardInterrupt:
            if "live" in locals() and live.is_started:
                live.update(Markdown(answer or "*(empty response)*"), refresh=True)
                live.stop()
            if answer or thinking:
                chat.append({"role": "assistant", "content": answer,
                             **({"thinking": thinking} if thinking else {})})
            console.print("[yellow]Generation interrupted. Partial output was kept.[/yellow]")
            if thinking:
                console.print(Panel(Markdown(thinking), title="Thinking (partial)", border_style="magenta"))
            if answer:
                console.print(Panel(Markdown(answer), title="Assistant (partial)", border_style="yellow"))
        except Exception as exc:
            if "live" in locals() and live.is_started:
                live.update(Markdown(answer or "*(empty response)*"), refresh=True)
                live.stop()
            error_text = f"Request error: {exc}"
            chat.append({"role": "assistant", "content": error_text,
                         **({"thinking": thinking} if thinking else {})})
            console.print(Panel(error_text, title="Request error", border_style="red"))


def history_menu() -> None:
    CHATS_DIR.mkdir(parents=True, exist_ok=True)
    while True:
        heading("History")
        files = sorted(CHATS_DIR.glob("*.json"), reverse=True)
        if not files:
            console.print("[dim]No saved chats yet.[/dim]")
            pause()
            return
        action = menu("History", ["View a chat", "Load a chat into Chat", "Delete a chat", "Back"])
        if action in ("0", "4"):
            return
        selected_chat = menu("Select a saved chat", [path.name for path in files])
        if selected_chat == "0":
            continue
        try:
            path = files[int(selected_chat) - 1]
            data = json.loads(path.read_text(encoding="utf-8"))
            if action == "1":
                heading(path.name)
                for item in data.get("messages", []):
                    if item.get("thinking"):
                        console.print(Panel(
                            Markdown(str(item.get("thinking", ""))),
                            title="Thinking", border_style="magenta",
                        ))
                    console.print(Panel(
                        Markdown(str(item.get("content", ""))) if item.get("role") == "assistant"
                        else str(item.get("content", "")),
                        title="Assistant" if item.get("role") == "assistant" else "You",
                        border_style="green" if item.get("role") == "assistant" else "cyan",
                    ))
                pause()
            elif action == "2":
                load_chat(path)
                console.print("[green]Chat loaded. Open Chat to continue.[/green]")
                pause()
            elif action == "3":
                if Confirm.ask(f"Delete {path.name}?", default=False):
                    path.unlink()
                    console.print("[green]Deleted.[/green]")
        except (ValueError, IndexError, OSError, json.JSONDecodeError, TypeError) as exc:
            console.print(f"[red]Could not process that chat: {exc}[/red]")
            pause()


def system_prompt_menu() -> None:
    while True:
        heading("System prompt")
        model = selected_model()
        if model is None:
            console.print("[yellow]Select a GGUF model first. System prompts are saved separately for each model.[/yellow]")
            pause()
            return
        current = get_system_prompt()
        console.print(f"[dim]Model: {model.name}[/dim]")
        if current:
            console.print(Panel(current, title="Current system prompt", border_style="cyan"))
        else:
            console.print("[dim]No system prompt is set for this model. The model will use its own default behavior.[/dim]")
        choice = menu("System prompt", ["Edit / set", "Delete", "Back"])
        if choice == "1":
            save_system_prompt(Prompt.ask("System prompt", default=current))
            console.print(f"[green]System prompt saved for {model.name}.[/green]")
            pause()
        elif choice == "2":
            if current and Confirm.ask("Delete this model's saved system prompt?", default=False):
                save_system_prompt("")
                console.print(f"[green]System prompt deleted for {model.name}.[/green]")
                pause()
        else:
            return


def settings_menu() -> None:
    while True:
        heading("Settings")
        model = selected_model()
        profile = model_profile() if model else {}
        table = Table(box=box.SIMPLE, title="Device-wide installation settings")
        table.add_column("Setting", style="cyan")
        table.add_column("Value")
        for key in ("install_type", "server_binary", "binary_dir", "library_dirs", "model_dir"):
            table.add_row(key, str(cfg.get(key)))
        console.print(table)
        if model:
            console.print(f"\n[bold]Active model profile:[/bold] [cyan]{model.name}[/cyan]")
            profile_table = Table(title="Settings saved for this model", box=box.SIMPLE)
            profile_table.add_column("Setting", style="cyan")
            profile_table.add_column("Value")
            for key in PROFILE_KEYS:
                value = profile.get(key, MODEL_PROFILE_DEFAULTS[key])
                shown = str(value).replace("\n", " ")
                if key == "system_prompt":
                    shown = "(not set)" if not value else f"{len(str(value))} characters"
                profile_table.add_row(key, shown)
            console.print(profile_table)
        else:
            console.print("[yellow]Select a GGUF model to view or edit its individual settings.[/yellow]")

        choices = [
            "Run installation setup again",
            "Scan for llama-server and shared libraries",
            "Edit model startup flags",
            "Edit model server address (host / port)",
            "Edit generation parameters for selected model",
            "Edit request timeout for selected model",
            "System prompt for selected model",
            "Back",
        ]
        choice = menu("Settings", choices)
        if choice == "1":
            setup_wizard(force=True)
        elif choice == "2":
            if cfg.get("install_type") != "source":
                console.print("[yellow]Directory scanning is for source builds. Select 'Compiled from source' in installation setup first.[/yellow]")
            else:
                result = apply_source_scan()
                if result["server_binary"]:
                    console.print(f"[green]Server:[/green] {result['server_binary']}")
                else:
                    console.print("[yellow]No llama-server binary was found; existing binary settings were kept.[/yellow]")
                if result["library_dirs"]:
                    console.print("[green]Shared-library directories:[/green]")
                    for directory in result["library_dirs"]:
                        console.print(f"  {directory}")
                else:
                    console.print("[yellow]No shared-library directories were found; existing settings were kept.[/yellow]")
                save_config()
            pause()
        elif choice in ("3", "4", "5", "6", "7"):
            if not model:
                console.print("[yellow]Choose a model first in Models.[/yellow]")
                pause()
                continue
            runtime = model_runtime_settings()
            if choice == "3":
                console.print("Enter llama-server flags only. Llama-UI adds the model, host and port.")
                flags = Prompt.ask("Startup flags", default=str(runtime["startup_flags"]))
                save_model_runtime_settings({"startup_flags": flags})
                console.print(f"[green]Startup flags saved for {model.name}.[/green]")
                pause()
            elif choice == "4":
                host = Prompt.ask("Host", default=str(runtime["host"]))
                try:
                    port = ask_validated("Port", runtime["port"], int,
                                         lambda value: 1 <= value <= 65535,
                                         "Port must be between 1 and 65535")
                    save_model_runtime_settings({"host": host, "port": port})
                    console.print(f"[green]Server address saved for {model.name}.[/green]")
                except ValueError as exc:
                    console.print(f"[red]Invalid port: {exc}[/red]")
                pause()
            elif choice == "5":
                params = generation_settings()
                updated = {}
                for key, typ in (("temperature", float), ("top_p", float),
                                 ("top_k", int), ("repeat_penalty", float)):
                    if key == "temperature":
                        valid = lambda value: value >= 0
                        hint = "Must be 0 or greater"
                    elif key == "top_p":
                        valid = lambda value: 0 < value <= 1
                        hint = "Must be greater than 0 and at most 1"
                    elif key == "top_k":
                        valid = lambda value: value >= 0
                        hint = "Must be 0 or greater"
                    else:
                        valid = lambda value: value > 0
                        hint = "Must be greater than 0"
                    updated[key] = ask_validated(key, params[key], typ, valid, hint)
                save_generation_settings(updated)
                console.print(f"[green]Generation parameters saved for {model.name}.[/green]")
                pause()
            elif choice == "6":
                try:
                    timeout = ask_validated("Request timeout in seconds", runtime["timeout"], int,
                                             lambda value: value >= 10,
                                             "Timeout must be at least 10 seconds")
                    save_model_runtime_settings({"timeout": timeout})
                    console.print(f"[green]Request timeout saved for {model.name}.[/green]")
                except ValueError as exc:
                    console.print(f"[red]Invalid timeout: {exc}[/red]")
                pause()
            else:
                system_prompt_menu()
        else:
            return

def server_menu() -> None:
    while True:
        heading("Server")
        console.print(f"Binary: [cyan]{binary_path()}[/cyan]")
        if selected_model():
            runtime = model_runtime_settings()
            console.print(f"Model: [bold]{selected_model().name}[/bold]")
            console.print(f"Startup flags: {runtime['startup_flags']}")
            console.print(f"Endpoint: {endpoint('/v1/chat/completions')}")
        else:
            console.print("[yellow]Select a model to see its server endpoint and runtime settings.[/yellow]")
        console.print(f"Status: {'[green]ONLINE[/green]' if server_online() else '[red]OFFLINE[/red]'}")
        choice = menu("Server controls", ["Toggle server (start / stop)", "Show recent log", "Back"])
        if choice == "1":
            console.print(toggle_server())
            pause()
        elif choice == "2":
            heading("Server log")
            try:
                lines = LOG_FILE.read_text(errors="replace").splitlines()[-35:]
                console.print("\n".join(lines) if lines else "[dim]Log is empty.[/dim]")
            except OSError:
                console.print("[dim]No log file yet.[/dim]")
            pause()
        else:
            return


def help_screen() -> None:
    heading("Help")
    console.print(Panel(
        "[bold]First launch[/bold]\n"
        "The setup wizard asks whether you use the Termux package or a source build. "
        "For source builds, provide the binary directory and library directories.\n\n"
        "[bold]Chat commands[/bold]\n"
        "/edit  Edit the last user message and send it again\n"
        "/regen  Generate a new answer for the last prompt\n"
        "/new  Start a fresh conversation\n"
        "/save  Save the current conversation\n"
        "/exit  Leave Chat\n"
        "Ctrl+C interrupts a running generation.\n\n"
        "[bold]Model manager[/bold]\n"
        "Choose a local GGUF, import/copy one, or download a public Hugging Face file.\n\n"
        "[bold]Configuration[/bold]\n"
        f"{CFG_FILE}\n"
        f"Chat history: {CHATS_DIR}\n"
        f"Server log: {LOG_FILE}\n\n"
        "[yellow]Note:[/yellow] GGUF downloads can be several GB. Check storage and mobile data first.",
        title="Quick reference",
    ))
    pause()


def main() -> None:
    # Termux may send SIGHUP when its terminal session closes; SIGTERM is
    # also handled. Raising SystemExit lets the finally block stop our child.
    shutdown_signals = [signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):
        shutdown_signals.append(signal.SIGHUP)
    previous_handlers = {
        signum: signal.getsignal(signum) for signum in shutdown_signals
    }

    def handle_termination(signum, _frame) -> None:
        raise SystemExit(128 + signum)

    for signum in shutdown_signals:
        signal.signal(signum, handle_termination)
    try:
        load_config()
        setup_wizard()
        while True:
            heading("Terminal workspace for llama.cpp")
            model = selected_model()
            console.print(f"Model: [bold]{model.name if model else 'not selected'}[/bold]")
            console.print(f"Server: {'[green]ONLINE[/green]' if server_online() else '[red]OFFLINE[/red]'}")
            choice = menu("Main menu", [
                "Chat",
                "Models — choose, import or download GGUF",
                "Server — toggle start / stop and view logs",
                "History — view, load or delete chats",
                "Settings",
                "System prompt — view, edit or delete",
                "Help",
                "Exit",
            ])
            if choice == "1":
                chat_menu()
            elif choice == "2":
                models_menu()
            elif choice == "3":
                server_menu()
            elif choice == "4":
                history_menu()
            elif choice == "5":
                settings_menu()
            elif choice == "6":
                system_prompt_menu()
            elif choice == "7":
                help_screen()
            else:
                break
    finally:
        try:
            if server_proc is not None:
                console.print(f"[yellow]Shutting down Llama-UI server: {stop_server()}[/yellow]")
        finally:
            for signum, previous_handler in previous_handlers.items():
                signal.signal(signum, previous_handler)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        console.print("\n[yellow]Exiting Llama-UI.[/yellow]")
