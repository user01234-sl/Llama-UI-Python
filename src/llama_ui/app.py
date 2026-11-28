#!/usr/bin/env python3
"""Llama-UI 0.3 — Rich terminal interface for llama.cpp."""
from __future__ import annotations

import json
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
from datetime import datetime
from pathlib import Path

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.markdown import Markdown
    from rich.prompt import Prompt, Confirm
    from rich.table import Table
    from rich.text import Text
    from rich import box
except ImportError:
    print("Missing dependency: rich\nInstall it with: python -m pip install rich")
    raise SystemExit(1)

APP = "Llama-UI"
VERSION = "0.4.3"
console = Console()
CFG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "llama-ui"
CFG_FILE = CFG_DIR / "config.json"
CHATS_DIR = CFG_DIR / "chats"
LOG_FILE = CFG_DIR / "server.log"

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
    "system_prompt": "",
}
cfg: dict = {}
server_proc: subprocess.Popen | None = None
chat: list[dict[str, str]] = []
chat_title = "New chat"


def load_config() -> None:
    global cfg
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    cfg = DEFAULTS.copy()
    try:
        saved = json.loads(CFG_FILE.read_text(encoding="utf-8"))
        if isinstance(saved, dict):
            cfg.update(saved)
    except (OSError, ValueError):
        pass

    # Migrate old global generation parameters to the currently selected
    # model. Other models start with DEFAULTS and can be configured separately.
    model_settings = cfg.get("model_settings")
    if not isinstance(model_settings, dict):
        model_settings = {}
    cfg["model_settings"] = model_settings
    selected = model_settings_key()
    if selected and selected not in model_settings:
        legacy_keys = ("temperature", "top_p", "top_k", "repeat_penalty")
        model_settings[selected] = {
            key: cfg.get(key, DEFAULTS[key]) for key in legacy_keys
        }
        save_config()

    # A legacy global system prompt belongs only to the model selected during
    # migration. If no model is selected yet, migrate it lazily on first use.
    migrate_legacy_system_prompt()

    Path(cfg["model_dir"]).expanduser().mkdir(parents=True, exist_ok=True)


def save_config() -> None:
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    temp = CFG_FILE.with_suffix(".tmp")
    temp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(CFG_FILE)


def pause(message: str = "Press Enter to continue") -> None:
    Prompt.ask(f"[dim]{message}[/dim]", default="")


def heading(subtitle: str = "") -> None:
    console.clear()
    console.print(Panel.fit(
        f"[bold bright_cyan]L L A M A - U I[/bold bright_cyan] [dim]v{VERSION}[/dim]"
        + (f"\n[dim]{subtitle}[/dim]" if subtitle else ""),
        border_style="bright_cyan",
    ))


def menu(title: str, choices: list[str]) -> str:
    table = Table(box=box.SIMPLE, show_header=False, pad_edge=False)
    table.add_column("Key", style="bold cyan", width=5)
    table.add_column("Action")
    for i, choice in enumerate(choices, 1):
        table.add_row(str(i), choice)
    console.print(Panel(table, title=title, border_style="cyan"))
    valid = [str(i) for i in range(1, len(choices) + 1)]
    return Prompt.ask("Choose", choices=valid)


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
        default_dir = str(Path.home() / "llama.cpp" / "build" / "bin")
        binary_dir = Prompt.ask(
            "Directory containing the compiled llama-server binary",
            default=default_dir,
        ).strip()
        binary_dir = str(Path(binary_dir).expanduser())
        cfg["binary_dir"] = binary_dir
        found = find_source_binary(Path(binary_dir).expanduser())
        if found:
            cfg["server_binary"] = str(found)
            console.print(f"[green]Found:[/green] {found}")
        else:
            candidate = Path(binary_dir).expanduser()
            if candidate.name == "llama-server":
                cfg["server_binary"] = str(candidate)
            else:
                cfg["server_binary"] = str(candidate / "llama-server")
            console.print("[yellow]Could not verify the binary yet; saved the expected path.[/yellow]")
        libs = Prompt.ask(
            "Library directories (comma-separated; include build/bin, build/src or ggml paths as needed)",
            default=binary_dir,
        )
        cfg["library_dirs"] = [
            str(Path(item.strip()).expanduser())
            for item in libs.split(",") if item.strip()
        ]

    cfg["model_dir"] = str(Path(Prompt.ask(
        "Folder for GGUF models", default=cfg["model_dir"]
    )).expanduser())
    Path(cfg["model_dir"]).mkdir(parents=True, exist_ok=True)

    console.print("\n[bold]Startup flags[/bold]")
    console.print("Enter llama-server flags only. Llama-UI adds the model, host and port.")
    cfg["startup_flags"] = Prompt.ask(
        "Flags", default=str(cfg.get("startup_flags", DEFAULTS["startup_flags"]))
    )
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


def migrate_legacy_system_prompt() -> None:
    legacy = str(cfg.get("system_prompt", "")).strip()
    key = model_settings_key()
    if not legacy or not key:
        return
    prompts = cfg.get("model_system_prompts")
    if not isinstance(prompts, dict):
        prompts = {}
        cfg["model_system_prompts"] = prompts
    if key not in prompts:
        prompts[key] = legacy
    cfg["system_prompt"] = ""
    save_config()


def get_system_prompt() -> str:
    migrate_legacy_system_prompt()
    key = model_settings_key()
    prompts = cfg.get("model_system_prompts", {})
    if not key or not isinstance(prompts, dict):
        return ""
    return str(prompts.get(key, ""))


def save_system_prompt(value: str) -> None:
    key = model_settings_key()
    if key is None:
        raise ValueError("Select a GGUF model before editing its system prompt.")
    prompts = cfg.setdefault("model_system_prompts", {})
    if not isinstance(prompts, dict):
        prompts = {}
        cfg["model_system_prompts"] = prompts
    prompts[key] = value
    save_config()


def generation_settings() -> dict[str, float | int]:
    """Get generation parameters for the selected model."""
    key = model_settings_key()
    saved = cfg.get("model_settings", {})
    per_model = saved.get(key, {}) if key and isinstance(saved, dict) else {}
    if not isinstance(per_model, dict):
        per_model = {}
    return {
        name: per_model.get(name, DEFAULTS[name])
        for name in ("temperature", "top_p", "top_k", "repeat_penalty")
    }


def save_generation_settings(values: dict) -> None:
    """Save generation parameters against the selected model only."""
    key = model_settings_key()
    if key is None:
        raise ValueError("Select a GGUF model before editing generation parameters.")
    all_settings = cfg.setdefault("model_settings", {})
    if not isinstance(all_settings, dict):
        all_settings = {}
        cfg["model_settings"] = all_settings
    current = generation_settings()
    current.update(values)
    all_settings[key] = current
    save_config()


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
    return f"http://{cfg['host']}:{int(cfg['port'])}{path}"


def server_online() -> bool:
    try:
        req = urllib.request.Request(endpoint("/health"))
        with urllib.request.urlopen(req, timeout=1.5) as response:
            return response.status < 500
    except Exception:
        return False


def start_server() -> str:
    global server_proc
    if server_online():
        return "A server is already responding at the configured address."
    model = selected_model()
    if not model:
        return "Select or import a GGUF model first."
    binary = binary_path()
    if cfg.get("install_type") == "termux-package" and shutil.which(binary) is None:
        return f"Cannot find '{binary}' on PATH. Check your llama.cpp package installation."
    if cfg.get("install_type") == "source" and not Path(binary).is_file():
        return f"Server binary not found: {binary}"
    try:
        flags = shlex.split(str(cfg.get("startup_flags", "")))
        cmd = [binary, *flags, "-m", str(model), "--host", str(cfg["host"]),
               "--port", str(int(cfg["port"]))]
        CFG_DIR.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("ab") as log:
            server_proc = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                env=server_environment(), start_new_session=True,
            )
        time.sleep(1.0)
        if server_proc.poll() is not None:
            code = server_proc.returncode
            server_proc = None
            return f"llama-server exited with code {code}. Check {LOG_FILE}"
        return f"Started llama-server (PID {server_proc.pid})."
    except (OSError, ValueError) as exc:
        return f"Could not start server: {exc}"


def stop_server() -> str:
    global server_proc
    if not server_proc or server_proc.poll() is not None:
        server_proc = None
        return "No server started by this Llama-UI session."
    try:
        os.killpg(server_proc.pid, signal.SIGTERM)
        server_proc.wait(timeout=6)
        server_proc = None
        return "Server stopped."
    except subprocess.TimeoutExpired:
        os.killpg(server_proc.pid, signal.SIGKILL)
        server_proc = None
        return "Server force-stopped."
    except OSError as exc:
        return f"Could not stop server: {exc}"


def stream_completion(history: list[dict], on_chunk) -> None:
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
    with urllib.request.urlopen(req, timeout=int(cfg["timeout"])) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
                chunk = obj["choices"][0].get("delta", {}).get("content", "")
                if chunk:
                    on_chunk(chunk)
            except (ValueError, KeyError, IndexError, TypeError):
                continue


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
        {"role": str(m["role"]), "content": str(m["content"])}
        for m in loaded
        if isinstance(m, dict) and m.get("role") in ("user", "assistant")
        and "content" in m
    ]
    chat_title = str(data.get("title") or path.stem)


def download_hf(repo: str, filename: str) -> str:
    repo = repo.strip().strip("/")
    filename = filename.strip().lstrip("/")
    if not repo or "/" not in repo or not filename or ".." in Path(filename).parts:
        return "Enter a repository as owner/name and an exact file path."
    name = Path(filename).name
    dest = Path(cfg["model_dir"]).expanduser() / name
    if dest.exists():
        return f"Already exists: {dest}"
    url = (
        "https://huggingface.co/" + urllib.parse.quote(repo, safe="/")
        + "/resolve/main/" + urllib.parse.quote(filename, safe="/") + "?download=true"
    )
    temp = dest.with_suffix(dest.suffix + ".part")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "Llama-UI/0.3"})
        with urllib.request.urlopen(request, timeout=90) as response, temp.open("wb") as out:
            total = int(response.headers.get("Content-Length", "0") or 0)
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
    table = Table(title="Available GGUF models")
    table.add_column("#", style="cyan", justify="right")
    table.add_column("Model")
    table.add_column("Size", justify="right")
    for i, path in enumerate(files, 1):
        mark = " [green]✓[/green]" if selected_model() == path else ""
        table.add_row(str(i), path.name + mark, f"{path.stat().st_size / 1024**3:.2f} GB")
    console.print(table)
    choice = Prompt.ask("Model number", default="1")
    try:
        cfg["model"] = str(files[int(choice) - 1])
        save_config()
        console.print(f"[green]Selected {files[int(choice)-1].name}[/green]")
    except (ValueError, IndexError):
        console.print("[red]Invalid model number.[/red]")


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


def chat_menu() -> None:
    global chat, chat_title
    while True:
        heading("Chat")
        model = selected_model()
        status = "[green]ONLINE[/green]" if server_online() else "[red]OFFLINE[/red]"
        console.print(f"Model: [bold]{model.name if model else 'not selected'}[/bold]  ·  Server: {status}\n")
        if chat:
            for item in chat:
                if item["role"] == "user":
                    console.print(Panel(item["content"], title="You", border_style="cyan"))
                else:
                    console.print(Panel(Markdown(item["content"] or "*(generating)*"),
                                       title="Llama", border_style="green"))
        else:
            console.print(Panel("Start by typing a message below.\n\n"
                "Commands: /edit, /regen, /new, /save, /exit",
                title="Conversation", border_style="dim"))

        prompt = Prompt.ask("\n[bold cyan]You[/bold cyan] (or /command)")
        command = prompt.strip().lower()
        if command in ("/exit", "/quit", "/q"):
            return
        if command in ("/new", "/clear"):
            if chat and Confirm.ask("Save this conversation first?", default=True):
                console.print(f"Saved: {save_chat()}")
            chat = []
            chat_title = Prompt.ask("New chat title", default="New chat")
            continue
        if command == "/save":
            try:
                console.print(f"[green]Saved:[/green] {save_chat()}")
            except OSError as exc:
                console.print(f"[red]Save failed: {exc}[/red]")
            pause()
            continue
        if command == "/edit":
            index = next((i for i in range(len(chat)-1, -1, -1)
                          if chat[i]["role"] == "user"), None)
            if index is None:
                console.print("[yellow]There is no user message to edit.[/yellow]")
                pause()
                continue
            old = chat[index]["content"]
            edited = Prompt.ask("Edit your last message", default=old)
            if not edited.strip():
                continue
            del chat[index:]
            prompt = edited
        elif command == "/regen":
            while chat and chat[-1]["role"] == "assistant":
                chat.pop()
            if not chat or chat[-1]["role"] != "user":
                console.print("[yellow]No previous prompt to regenerate.[/yellow]")
                pause()
                continue
            prompt = ""
        elif prompt.startswith("/"):
            console.print("[yellow]Unknown command. Use /edit /regen /new /save /exit[/yellow]")
            pause()
            continue

        if prompt.strip():
            chat.append({"role": "user", "content": prompt})
        if not chat or chat[-1]["role"] != "user":
            continue
        if not server_online():
            console.print("[red]Server is offline. Start it from the Server menu.[/red]")
            pause()
            continue
        # Some llama.cpp chat templates only accept alternating user/assistant
        # roles and reject a separate "system" message. Fold the saved system
        # prompt into the first user message to preserve that role sequence.
        history = [
            {"role": item["role"], "content": item["content"]}
            for item in chat
        ]
        system_prompt = get_system_prompt().strip()
        if system_prompt:
            first_user = next(
                (item for item in history if item["role"] == "user"), None
            )
            if first_user is not None:
                first_user["content"] = (
                    "System instructions (follow these throughout the conversation):\n"
                    + system_prompt
                    + "\n\nUser message:\n"
                    + first_user["content"]
                )
        answer = ""
        started = time.perf_counter()
        console.print("\n[bold green]Llama[/bold green]")
        try:
            def receive(piece: str) -> None:
                nonlocal answer
                answer += piece
                console.print(piece, end="", markup=False, highlight=False)
            stream_completion(history, receive)
            elapsed = max(0.001, time.perf_counter() - started)
            chat.append({"role": "assistant", "content": answer})
            console.print(f"\n[dim]Completed in {elapsed:.1f}s · approximate {len(answer.split())/elapsed:.1f} words/sec[/dim]")
        except urllib.error.HTTPError as exc:
            detail = exc.read(1000).decode("utf-8", "replace")
            chat.append({"role": "assistant", "content": f"HTTP {exc.code}: {detail}"})
            console.print(f"\n[red]HTTP {exc.code}: {detail}[/red]")
        except KeyboardInterrupt:
            chat.append({"role": "assistant", "content": answer})
            console.print("\n[yellow]Generation interrupted by Ctrl+C.[/yellow]")
        except Exception as exc:
            chat.append({"role": "assistant", "content": f"Request error: {exc}"})
            console.print(f"\n[red]Request error: {exc}[/red]")
        pause()


def history_menu() -> None:
    CHATS_DIR.mkdir(parents=True, exist_ok=True)
    while True:
        heading("History")
        files = sorted(CHATS_DIR.glob("*.json"), reverse=True)
        if not files:
            console.print("[dim]No saved chats yet.[/dim]")
            pause()
            return
        table = Table(box=box.SIMPLE)
        table.add_column("#", style="cyan")
        table.add_column("Saved chat")
        for i, path in enumerate(files, 1):
            table.add_row(str(i), path.name)
        console.print(table)
        choice = menu("History", ["View a chat", "Load a chat into Chat", "Delete a chat", "Back"])
        if choice == "4":
            return
        number = Prompt.ask("Chat number")
        try:
            path = files[int(number) - 1]
            data = json.loads(path.read_text(encoding="utf-8"))
            if choice == "1":
                heading(path.name)
                for item in data.get("messages", []):
                    console.print(Panel(
                        Markdown(str(item.get("content", ""))) if item.get("role") == "assistant"
                        else str(item.get("content", "")),
                        title=str(item.get("role", "message")).title(),
                    ))
                pause()
            elif choice == "2":
                load_chat(path)
                console.print("[green]Chat loaded. Open Chat to continue.[/green]")
                pause()
            elif choice == "3":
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
        params = generation_settings()
        model = selected_model()
        table = Table(box=box.SIMPLE)
        table.add_column("Setting", style="cyan")
        table.add_column("Value")
        for key in ("install_type", "server_binary", "binary_dir", "library_dirs",
                    "startup_flags", "model_dir", "host", "port"):
            table.add_row(key, str(cfg.get(key)))
        console.print(table)
        if model:
            console.print(f"System prompt: {'[green]set[/green]' if get_system_prompt() else '[dim]not set[/dim]'} for {model.name}")
            gen_table = Table(title=f"Generation parameters — {model.name}", box=box.SIMPLE)
            gen_table.add_column("Parameter", style="cyan")
            gen_table.add_column("Value")
            for key, value in params.items():
                gen_table.add_row(key, str(value))
            console.print(gen_table)
        else:
            console.print("[yellow]Select a GGUF model to view or edit its generation parameters.[/yellow]")
        choice = menu("Settings", [
            "Run installation setup again",
            "Edit startup flags",
            "Edit server address (host / port)",
            "Edit generation parameters for selected model",
            "System prompt for selected model",
            "Back",
        ])
        if choice == "1":
            setup_wizard(force=True)
        elif choice == "2":
            console.print("Enter llama-server flags only; model, host and port are added separately.")
            cfg["startup_flags"] = Prompt.ask("Startup flags", default=str(cfg["startup_flags"]))
            save_config()
        elif choice == "3":
            cfg["host"] = Prompt.ask("Host", default=str(cfg["host"]))
            try:
                cfg["port"] = int(Prompt.ask("Port", default=str(cfg["port"])))
                if not 1 <= cfg["port"] <= 65535:
                    raise ValueError("Port must be 1–65535")
                save_config()
            except ValueError as exc:
                console.print(f"[red]Invalid port: {exc}[/red]")
                pause()
        elif choice == "4":
            if not model:
                console.print("[yellow]Choose a model first in Models.[/yellow]")
                pause()
                continue
            updated = {}
            for key, typ in (("temperature", float), ("top_p", float),
                             ("top_k", int), ("repeat_penalty", float)):
                raw = Prompt.ask(key, default=str(params[key]))
                try:
                    updated[key] = typ(raw)
                except ValueError:
                    console.print(f"[yellow]Kept previous {key} value.[/yellow]")
            save_generation_settings(updated)
            console.print(f"[green]Generation parameters saved for {model.name}.[/green]")
            pause()
        elif choice == "5":
            system_prompt_menu()
        else:
            return


def server_menu() -> None:
    while True:
        heading("Server")
        console.print(f"Binary: [cyan]{binary_path()}[/cyan]")
        console.print(f"Endpoint: {endpoint('/v1/chat/completions')}")
        console.print(f"Status: {'[green]ONLINE[/green]' if server_online() else '[red]OFFLINE[/red]'}")
        choice = menu("Server controls", ["Start", "Stop", "Show recent log", "Back"])
        if choice == "1":
            console.print(start_server())
            pause()
        elif choice == "2":
            console.print(stop_server())
            pause()
        elif choice == "3":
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
            "Server — start, stop and logs",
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
            if server_proc and server_proc.poll() is None:
                console.print(f"[yellow]Server remains running (PID {server_proc.pid}).[/yellow]")
            break


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        console.print("\n[yellow]Exiting Llama-UI.[/yellow]")
