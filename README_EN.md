# Hand Chat Controller — English overview

Hand Chat Controller is a local desktop tool that turns webcam hand gestures into text shortcuts in the currently focused app. Hand landmarks are detected with MediaPipe; text is pasted through the system clipboard.

See the full Russian guide in [README.md](README.md).

## What's new in 3.3

- **Gesture search.** The Binds tab now has a search box that filters gestures and phrases by name, description, or message text and shows the match count.
- **Send log.** Every inserted phrase is recorded to `hand_chat_history.jsonl` (time, profile, gesture, text); the new Journal tab lists recent entries and can refresh or clear them.
- **Full settings export.** The General tab can export themes, HUD, recognition options, hotkeys, and all phrase profiles into one JSON file.
- **Two new themes.** Midnight Blue and Matcha bring the lineup to 14 themes.

## Highlights

- 14 appearance presets, including Liquid Glass light/dark, AMOLED, Graphite, Ocean, Lavender, Rose, Sand, Forest, Nord, Midnight Blue, Matcha, Sunset, and High Contrast.
- Eight accent presets plus a custom HEX accent color.
- Adjustable Liquid Glass tint strength, window opacity, UI scale, and compact spacing.
- Customizable HUD opacity and scale; independently show or hide status, gesture card, FPS, legend, and hand skeleton.
- Camera preview mirroring, resolution, and one- or two-hand tracking controls.
- Separate detection/tracking thresholds and configurable gesture smoothing.
- Remappable pause, Enter, legend, and quit hotkeys.
- 3.0/3.1 config files remain supported; missing preferences receive safe defaults.

- 12 built-in gestures with editable phrases.
- Named phrase profiles for different chats and situations.
- Create, duplicate, switch, import, export, and delete profiles from the settings window.
- Shareable JSON profiles, with two samples in [`examples/profiles`](examples/profiles/).
- Gesture smoothing, hold-to-trigger, and cooldown protection.
- Live HUD with gesture state, phrase preview, progress, FPS, and a customizable gesture legend.
- Dry-run mode for testing without sending keystrokes.
- Legacy 3.0 settings are migrated to the default profile automatically.

## Installation

Python 3.10+ is required.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python hand_hello.py
```

On Windows, `install.bat` installs dependencies and `start.bat` starts the app. The MediaPipe hand model is downloaded on first run if it is not already present.

## Usage

1. Select a profile or create a new one.
2. Enable gestures and edit the phrases they should paste.
3. Start the camera preview.
4. Focus the target chat input and hold a gesture until its progress completes.

Start with dry-run mode to verify recognition without injecting keyboard input:

```bash
python hand_hello.py --dry-run --no-menu
```

Choose a profile from the command line:

```bash
python hand_hello.py --profile "Работа" --no-menu
```

## Built-in gestures

Pinch, middle finger, thumbs up, thumbs down, victory, rock, shaka, open palm, fist, pointing finger, three fingers, and four fingers.

## Tests

```bash
python -m compileall -q hand_hello.py tests
python -m unittest discover -s tests -p "test_*.py" -v
```

The gesture, configuration, and HUD tests do not require a camera or downloaded model. The menu smoke test requires a graphical display.

## Contributing and security

- [Contributing guide](CONTRIBUTING.md)
- [Security policy](SECURITY.md)
- [Changelog](CHANGELOG.md)
- [MIT License](LICENSE)

The app pastes text into the currently focused window. Always check the target field before enabling live sending.
