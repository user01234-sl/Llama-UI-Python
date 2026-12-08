# Llama-UI 0.8.1

A Python package providing a friendly Rich-powered terminal frontend for `llama.cpp`, designed with Termux on Android in mind.


## What's new in 0.8.1

- Server controls now use one toggle action: it starts Llama-UI's server when stopped and stops it when running.
- Exiting Llama-UI, including Ctrl+C and SIGTERM shutdown, stops a server process started by this session.
- Servers started outside this Llama-UI session are detected but are never terminated by the toggle or application exit.

## What's new in 0.8.0

- Source-build setup scans the user's home and Termux directories once during first-run setup for `llama-server` and llama.cpp shared libraries.
- Settings now includes a manual source-installation scan. Automatic scanning does not repeat on later launches.
- Scanning skips shared storage, model folders, caches, hidden directories, and other unrelated locations; it does not follow symlinks.

- Navigate every application menu with Up/Down and Enter; Escape/Ctrl+C cancels the current menu. Mouse selection is also supported where the terminal allows it.
- Model and saved-chat selection now use the same keyboard menu instead of asking for item numbers.
- Numeric settings validate input and retry invalid values; pressing Enter keeps the displayed default. Generation parameters are checked against sensible ranges.
- Assistant responses progressively re-render as Rich Markdown while tokens arrive, including headings, lists, emphasis, and code fences.

## Install in Termux

### PyPI

```bash
python -m pip install --upgrade llama-ui-termux
```

### Build from source

Make sure Python and pip are available:

```bash
pkg install python
```

Extract this project ZIP, enter the project directory, and install it:

```bash
python -m pip install .
```

Run the application:

```bash
llama-ui
```

You can also launch it as a Python module:

```bash
python -m llama_ui
```

Llama-UI does not include or compile llama.cpp. You need a working `llama-server` installation.

## Requirements

- Python 3.9 or newer
- `rich` (installed automatically by pip)
- `prompt-toolkit` (installed automatically by pip; provides keyboard-driven menus, editable input, and arrow-key history)
- A working `llama.cpp` build that provides `llama-server`

## First launch

The setup wizard asks which llama.cpp build you use:

1. **Termux repository package** — uses `llama-server` from your `PATH`.
2. **Compiled from source** — scans common user and Termux directories for `llama-server` and its shared libraries. If the scan cannot find them, you can enter the paths manually. Run another scan any time from **Settings → Scan for llama-server and shared libraries**.

It also asks for your GGUF model folder. Select a model in **Models** before configuring its individual server and generation settings.

## Features

- Rich dashboard with a compact model/server status header and readable conversation panels.
- Reliable incremental response streaming without Rich Live/Status overwriting output on some Termux terminals.
- Editable prompt input powered by `prompt-toolkit`: left/right cursor movement, Home/End, and up/down prompt history.
- Persistent prompt history stored in `~/.config/llama-ui/input_history.txt`.
- Generation time, character count, and approximate words/second shown after each response.
- Separate **Thinking** and **Assistant** panels when the backend streams reasoning fields (`reasoning_content`, `reasoning`, or `thinking`) or explicit `<think>...</think>` sections.
- Import/copy a local `.gguf` file.
- Download a public Hugging Face GGUF using its repository ID and exact filename.
- Per-model system prompts and generation settings: temperature, `top_p`, `top_k`, and repeat penalty.
- Per-model llama-server startup flags, host, port, and request timeout.
- Model-aware server switching: when Llama-UI itself launched the previous model's server, starting a different model stops that child process before launching the new one.
- Single-file chat attachments: `.txt` and `.md` contents, plus `.jpg` and `.png` images for compatible vision models. Images require a multimodal model with vision support enabled in `llama-server`. Use `/attach` before sending a message and `/detach` to remove a pending attachment.
- Chat commands:
  - `/help` — show chat commands.
  - `/edit` — edit the last user message and submit it again.
  - `/regen` — regenerate the answer to the last user message.
  - `/new` — start a fresh conversation.
  - `/save` — save the current conversation.
  - `/attach` — attach one `.txt`, `.md`, `.jpg`, or `.png` file to the next message.
  - `/detach` — remove the pending attachment.
  - `/exit` — return to the main menu.
- Ctrl+C interrupts a response; partial output is retained in the conversation.
- Conversation history: view, load, and delete saved chats. Thinking sections are retained when present.
- Server controls: toggle the managed server between started and stopped, and inspect logs. Exiting the app shuts down its managed server.

## Model profiles and device settings

Settings that affect how a particular model runs are saved in an individual profile keyed by that model's resolved GGUF file path:

- Startup flags
- Server host and port
- Request timeout
- Temperature, top-p, top-k, and repeat penalty
- System prompt

Switching to another GGUF loads that model's own values. A model without a saved profile starts with the defaults shown in Settings.

The following remain device-wide because they describe the local installation or shared storage:

- llama.cpp installation type
- `llama-server` binary path
- Source-build shared-library directories
- GGUF model folder

Existing configuration is migrated when possible. The previous model-specific generation settings and system prompts are carried forward, and the old global server flags/address/timeout are assigned to the model that was selected during upgrade. If no model was selected during migration, the old values are applied to the first model selected afterward.

## Startup flags

Enter `llama-server` flags only, for example:

```text
-c 4096 -t 4 -ngl 0
```

Llama-UI adds the selected model (`-m`), host, and port. Do not include those options in the startup flags field.

## Thinking display notes

The Thinking panel only appears when the selected model/server actually sends reasoning data in its streaming response or emits explicit `<think>` tags. Many models do not expose separate reasoning content; in that case Llama-UI displays the regular streamed answer without a separate thinking panel.

## Source-build library paths

For source builds, Llama-UI scans your home and Termux directories during first-run setup and can repeat the scan when requested from Settings. The scan is bounded, skips shared storage and common large/unrelated directories, and does not follow symlinks. It detects directories containing llama.cpp shared libraries and sets `LD_LIBRARY_PATH` for the server process. If automatic detection misses a custom build location, enter its paths during setup.

## Configuration files

- Device configuration and model profiles: `~/.config/llama-ui/config.json`
- Chat history: `~/.config/llama-ui/chats/`
- Server log: `~/.config/llama-ui/server.log`
- Default model folder: `~/models`

The configuration directory respects `XDG_CONFIG_HOME`.

## Important notes

- GGUF downloads can be several GB. Check storage and mobile data before downloading.
- Public Hugging Face files are supported; private/gated repositories are not supported by the built-in downloader.
- Generation speed is approximate words/second, not tokenizer-accurate tokens/second.
- GPU offload depends on your llama.cpp build and Android device.
- Llama-UI only starts/stops server processes it launches itself. An external server that was already running is never terminated by Llama-UI.
