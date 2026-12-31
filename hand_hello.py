"""Hand Chat Controller 3.2 — отправка сообщений в активный чат жестами руки.

Возможности:
  * расширенная панель настроек: 12 тем, Liquid Glass, акценты, HUD, камера,
    распознавание и настраиваемые горячие клавиши;
  * меню на русском: профили фраз, включение/выключение жестов, задержки и безопасный режим;
  * двенадцать жестов, включая открытую ладонь, кулак и комбинации из 1–4 пальцев;
  * распознавание пальцев по углам суставов (работает при наклоне/повороте руки);
  * масштабонезависимый щипок (сравнивается с размером ладони, а не с пикселями);
  * сглаживание распознавания по нескольким кадрам — меньше случайных срабатываний;
  * жест срабатывает только после удержания, у каждого жеста свой кулдаун;
  * русский HUD (кириллица через Pillow): текущий жест, текст, прогресс удержания,
    кулдаун, FPS, легенда, пауза;
  * горячие клавиши в окне предпросмотра можно переназначить в меню;
  * сохранение и восстановление буфера обмена после вставки, звуковой сигнал;
  * устойчивый запуск камеры (DirectShow на Windows, понятные ошибки);
  * настройки хранятся в hand_chat_config.json рядом со скриптом;
  * CLI-аргументы (--camera, --cooldown, --hold, --dry-run, --exit-after и т.п.).

Запуск:  python hand_hello.py            (открывает меню на русском)
         python hand_hello.py --no-menu  (сразу к камере)
Справка: python hand_hello.py --help
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import pyperclip
from mediapipe.tasks import python as mp_tasks_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont


# Windows-консоль по умолчанию может быть в cp1252 — русский вывод не должен ронять программу.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# --------------------------------------------------------------------------- #
#                               Настройки                                      #
# --------------------------------------------------------------------------- #

APP_NAME = "Hand Chat Controller"
VERSION = "3.3.0"
DEFAULT_PROFILE_NAME = "По умолчанию"

GESTURE_ORDER: tuple[str, ...] = (
    "pinch", "middle", "thumbs_up", "thumbs_down", "victory", "rock", "shaka",
    "open_palm", "fist", "point", "three_fingers", "four_fingers",
)

GESTURE_INFO: dict[str, dict[str, str]] = {
    "pinch": {
        "name": "Щипок",
        "how": "Большой + указательный сведены",
    },
    "middle": {
        "name": "Средний палец",
        "how": "Поднят только средний палец",
    },
    "thumbs_up": {
        "name": "Большой палец вверх",
        "how": "Кулак, большой палец вверх",
    },
    "thumbs_down": {
        "name": "Большой палец вниз",
        "how": "Кулак, большой палец вниз",
    },
    "victory": {
        "name": "V / победа",
        "how": "Указательный + средний (V)",
    },
    "rock": {
        "name": "Коза",
        "how": "Указательный + мизинец",
    },
    "shaka": {
        "name": "Шака",
        "how": "Большой палец + мизинец",
    },
    "open_palm": {
        "name": "Открытая ладонь",
        "how": "Все пять пальцев подняты",
    },
    "fist": {
        "name": "Кулак",
        "how": "Все пальцы согнуты",
    },
    "point": {
        "name": "Указание",
        "how": "Поднят только указательный палец",
    },
    "three_fingers": {
        "name": "Три пальца",
        "how": "Указательный + средний + безымянный",
    },
    "four_fingers": {
        "name": "Четыре пальца",
        "how": "Все, кроме большого пальца",
    },
}

# Какие пальцы подсвечивать на скелете для каждого жеста.
GESTURE_FINGERS: dict[str, tuple[str, ...]] = {
    "pinch": ("thumb", "index"),
    "middle": ("middle",),
    "thumbs_up": ("thumb",),
    "thumbs_down": ("thumb",),
    "victory": ("index", "middle"),
    "rock": ("index", "pinky"),
    "shaka": ("thumb", "pinky"),
    "open_palm": ("thumb", "index", "middle", "ring", "pinky"),
    "fist": (),
    "point": ("index",),
    "three_fingers": ("index", "middle", "ring"),
    "four_fingers": ("index", "middle", "ring", "pinky"),
}

# Названия жестов для консоли и обратной совместимости.
GESTURE_NAMES_RU: dict[str, str] = {g: GESTURE_INFO[g]["name"] for g in GESTURE_ORDER}

DEFAULT_PHRASES: dict[str, str] = {
    "pinch": "Привет! Как дела?",
    "middle": "Сейчас не могу ответить",
    "thumbs_up": "Ок, договорились",
    "thumbs_down": "Не, не пойдёт",
    "victory": "Победа!",
    "rock": "Рок!",
    "shaka": "Всё нормально!",
    "open_palm": "Я на связи",
    "fist": "Пауза на минуту",
    "point": "Посмотри сюда",
    "three_fingers": "Сейчас вернусь",
    "four_fingers": "Отлично!",
}

# Соединения скелета руки.
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)

FINGER_JOINTS: dict[str, tuple[int, int, int, int]] = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

MODEL_FILENAME = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
CONFIG_FILENAME = "hand_chat_config.json"

# Цвета скелета (BGR)
COLOR_SKELETON = (212, 245, 0)      # бирюзовый
COLOR_JOINTS = (165, 70, 255)       # розовый
COLOR_ACCENT = (95, 190, 0)         # зелёный

# Шрифты с кириллицей для HUD.
FONT_CANDIDATES: tuple[str, ...] = (
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/tahoma.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial.ttf",
)

TRANSLIT: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "c", "ч": "ch", "ш": "sh", "щ": "sch", "ъ": "",
    "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}


def _latin(text: str) -> str:
    """Транслитерация — запасной вариант, если в системе нет шрифта с кириллицей."""
    out: list[str] = []
    for ch in text:
        low = ch.lower()
        if low in TRANSLIT:
            repl = TRANSLIT[low]
            out.append(repl.capitalize() if ch != low else repl)
        else:
            out.append(ch)
    return "".join(out)


@dataclass
class Config:
    camera_index: int = 0
    model_path: str | None = None
    cooldown: float = 3.0            # пауза между сообщениями, сек
    hold: float = 0.35               # сколько держать жест до срабатывания, сек
    auto_enter: bool = True          # после вставки нажимать Enter
    restore_clipboard: bool = True
    dry_run: bool = False            # не нажимать клавиши, только печатать в консоль
    preview: bool = True             # окно предпросмотра
    sound: bool = False              # звуковой сигнал при отправке
    confidence: float = 0.6          # порог детекции/трекинга MediaPipe
    frame_width: int = 960
    frame_height: int = 540
    exit_after: float | None = None  # автовыход через N секунд (для тестов)
    # Внешний вид: Liquid Glass — визуальный стиль с тонированными поверхностями.
    theme: str = "liquid_light"
    accent: str = "emerald"
    custom_accent: str = "#267457"
    glass_intensity: int = 72
    ui_scale: float = 1.0
    compact_ui: bool = False
    window_opacity: int = 100
    # HUD и предпросмотр.
    hud_opacity: int = 92
    hud_scale: float = 1.0
    show_fps: bool = True
    show_skeleton: bool = True
    show_legend_default: bool = True
    show_status_bar: bool = True
    show_gesture_card: bool = True
    preview_mirror: bool = True
    # Точность и отзывчивость распознавания.
    detection_confidence: float = 0.6
    tracking_confidence: float = 0.6
    smoothing_window: int = 5
    smoothing_votes: int = 3
    max_hands: int = 2
    # Настраиваемые клавиши окна предпросмотра.
    hotkey_pause: str = "p"
    hotkey_enter: str = "e"
    hotkey_legend: str = "h"
    hotkey_quit: str = "q"
    phrases: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_PHRASES))
    active_profile: str = DEFAULT_PROFILE_NAME
    profiles: dict[str, dict[str, str]] = field(
        default_factory=lambda: {DEFAULT_PROFILE_NAME: dict(DEFAULT_PHRASES)}
    )


THEME_PRESETS: dict[str, dict[str, str]] = {
    "liquid_light": {"name": "Liquid Glass · Светлая", "bg": "#e9f1ef", "card": "#f8fbfa", "surface": "#edf5f2", "text": "#172b29", "muted": "#687d78", "border": "#d3e2dd", "input": "#ffffff", "highlight": "#ffffff"},
    "liquid_dark": {"name": "Liquid Glass · Тёмная", "bg": "#172322", "card": "#22312f", "surface": "#293a37", "text": "#edf7f3", "muted": "#a2b6ae", "border": "#405650", "input": "#1b2927", "highlight": "#91b6a8"},
    "amoled": {"name": "AMOLED Black", "bg": "#050707", "card": "#101414", "surface": "#171d1c", "text": "#f3f7f5", "muted": "#9baaa5", "border": "#2a3733", "input": "#0b0f0e", "highlight": "#6f8d80"},
    "graphite": {"name": "Graphite", "bg": "#202329", "card": "#2b3038", "surface": "#353b44", "text": "#f1f3f6", "muted": "#a8b0ba", "border": "#444c57", "input": "#242930", "highlight": "#a6b3c2"},
    "ocean": {"name": "Ocean Blue", "bg": "#eaf2f8", "card": "#f9fcff", "surface": "#e7f0f8", "text": "#192b3a", "muted": "#667e91", "border": "#d1e0ec", "input": "#ffffff", "highlight": "#ffffff"},
    "lavender": {"name": "Lavender Dream", "bg": "#f0edf7", "card": "#fcfaff", "surface": "#f1eef9", "text": "#2c263c", "muted": "#7c718f", "border": "#ded6ed", "input": "#ffffff", "highlight": "#ffffff"},
    "rose": {"name": "Soft Rose", "bg": "#f7edef", "card": "#fffafb", "surface": "#f8eff1", "text": "#38272d", "muted": "#8b7179", "border": "#ead9de", "input": "#ffffff", "highlight": "#ffffff"},
    "sand": {"name": "Warm Sand", "bg": "#f2eee5", "card": "#fffdf8", "surface": "#f6f1e7", "text": "#332f27", "muted": "#817967", "border": "#e5ddcc", "input": "#ffffff", "highlight": "#ffffff"},
    "forest": {"name": "Deep Forest", "bg": "#17231d", "card": "#223229", "surface": "#2b3d32", "text": "#eef5ec", "muted": "#a5b5a6", "border": "#405847", "input": "#1b2921", "highlight": "#a2c4a9"},
    "nord": {"name": "Nord Frost", "bg": "#e9eef3", "card": "#f8fafc", "surface": "#edf2f7", "text": "#263344", "muted": "#718096", "border": "#d4dde7", "input": "#ffffff", "highlight": "#ffffff"},
    "sunset": {"name": "Sunset", "bg": "#29202a", "card": "#382a35", "surface": "#463440", "text": "#fff3ed", "muted": "#c8aaa0", "border": "#59414c", "input": "#30242e", "highlight": "#d4a9a0"},
    "midnight": {"name": "Midnight Blue", "bg": "#0d1424", "card": "#162038", "surface": "#1d2a48", "text": "#eaf1ff", "muted": "#93a5c8", "border": "#2c3d63", "input": "#111a2e", "highlight": "#7aa2ff"},
    "matcha": {"name": "Matcha", "bg": "#eef3e8", "card": "#fbfdf7", "surface": "#eaf0e1", "text": "#243026", "muted": "#6f8172", "border": "#d5e0cb", "input": "#ffffff", "highlight": "#ffffff"},
    "high_contrast": {"name": "High Contrast", "bg": "#f5f5f5", "card": "#ffffff", "surface": "#ededed", "text": "#111111", "muted": "#555555", "border": "#aaaaaa", "input": "#ffffff", "highlight": "#ffffff"},
}

ACCENT_PRESETS: dict[str, tuple[str, str]] = {
    "emerald": ("Emerald", "#267c61"),
    "blue": ("Electric Blue", "#3979d6"),
    "violet": ("Soft Violet", "#8064d8"),
    "rose": ("Rose Pink", "#c45d83"),
    "amber": ("Amber Gold", "#b57c2d"),
    "cyan": ("Clear Cyan", "#238d9b"),
    "coral": ("Coral", "#d16d5c"),
    "mono": ("Monochrome", "#66717b"),
    "custom": ("Свой цвет…", "#267c61"),
}


def _hex_rgb(value: str) -> tuple[int, int, int]:
    value = str(value).lstrip("#")
    if len(value) != 6:
        return (38, 124, 97)
    try:
        return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
    except ValueError:
        return (38, 124, 97)


def _mix_hex(first: str, second: str, amount: float) -> str:
    a, b = _hex_rgb(first), _hex_rgb(second)
    amount = min(1.0, max(0.0, amount))
    rgb = tuple(round(x * (1.0 - amount) + y * amount) for x, y in zip(a, b))
    return "#%02x%02x%02x" % rgb


def resolve_ui_palette(cfg: Config) -> dict[str, str]:
    """Создаёт палитру темы и силу стеклянного тонирования без внешних UI-зависимостей."""
    palette = dict(THEME_PRESETS.get(cfg.theme, THEME_PRESETS["liquid_light"]))
    accent = (cfg.custom_accent if cfg.accent == "custom" else
              ACCENT_PRESETS.get(cfg.accent, ACCENT_PRESETS["emerald"])[1])
    # Tk не предоставляет размытие фона отдельных виджетов; сила Glass регулирует
    # полупрозрачный визуальный оттенок поверхностей, мягкость границ и подсветку.
    glass = min(100, max(0, int(cfg.glass_intensity))) / 100.0
    palette["card"] = _mix_hex(palette["card"], palette["bg"], glass * 0.18)
    palette["surface"] = _mix_hex(palette["surface"], palette["card"], glass * 0.16)
    palette["border"] = _mix_hex(palette["border"], palette["highlight"], glass * 0.34)
    palette["accent"] = accent
    palette["accent_hover"] = _mix_hex(accent, "#000000", 0.16)
    palette["danger"] = "#df7777" if sum(_hex_rgb(palette["bg"])) < 360 else "#b94b4b"
    return palette


def enabled_phrases(cfg: Config) -> dict[str, str]:
    """Только включённые привязки: жест -> непустой текст сообщения."""
    return {g: p.strip() for g, p in cfg.phrases.items() if p.strip()}


def _clean_phrase_map(phrases: object) -> dict[str, str]:
    """Возвращает полный набор фраз, сохраняя пустые строки как отключённые жесты."""
    cleaned = dict(DEFAULT_PHRASES)
    if isinstance(phrases, dict):
        for gesture in GESTURE_ORDER:
            if gesture in phrases:
                value = phrases[gesture]
                cleaned[gesture] = str(value) if value is not None else ""
    return cleaned


def profile_names(cfg: Config) -> list[str]:
    """Имена сохранённых профилей в стабильном порядке."""
    names = list(cfg.profiles)
    if cfg.active_profile not in names:
        names.append(cfg.active_profile)
    return names


def apply_profile(cfg: Config, name: str) -> None:
    """Переключает конфигурацию на сохранённый профиль фраз."""
    if name not in cfg.profiles:
        raise KeyError(f"Профиль «{name}» не найден.")
    cfg.phrases = _clean_phrase_map(cfg.profiles[name])
    cfg.active_profile = name


def store_profile(cfg: Config, name: str, phrases: dict[str, str] | None = None,
                  *, overwrite: bool = False) -> None:
    """Создаёт или обновляет именованный профиль фраз."""
    clean_name = " ".join(str(name).strip().split())
    if not clean_name:
        raise ValueError("Укажите название профиля.")
    if len(clean_name) > 40:
        raise ValueError("Название профиля должно быть не длиннее 40 символов.")
    if clean_name in cfg.profiles and not overwrite:
        raise ValueError(f"Профиль «{clean_name}» уже существует.")
    cfg.profiles[clean_name] = _clean_phrase_map(phrases if phrases is not None else cfg.phrases)
    cfg.active_profile = clean_name
    cfg.phrases = dict(cfg.profiles[clean_name])


def delete_profile(cfg: Config, name: str) -> None:
    """Удаляет профиль; последний профиль удалить нельзя."""
    if name not in cfg.profiles:
        raise KeyError(f"Профиль «{name}» не найден.")
    if len(cfg.profiles) <= 1:
        raise ValueError("Нельзя удалить последний профиль.")
    del cfg.profiles[name]
    if cfg.active_profile == name:
        next_name = next(iter(cfg.profiles))
        apply_profile(cfg, next_name)


def profile_export_data(name: str, phrases: dict[str, str]) -> dict:
    """Подготавливает переносимый JSON-объект одного профиля."""
    return {
        "format": "hand-chat-profile",
        "version": 1,
        "name": " ".join(str(name).strip().split())[:40] or "Мой профиль",
        "phrases": _clean_phrase_map(phrases),
    }


def profile_import_data(payload: object, fallback_name: str = "Импорт") -> tuple[str, dict[str, str]]:
    """Проверяет импортированный JSON и возвращает (имя, фразы)."""
    if not isinstance(payload, dict):
        raise ValueError("В JSON должен быть объект профиля.")
    raw_phrases = payload.get("phrases", payload)
    if not isinstance(raw_phrases, dict) or not any(g in raw_phrases for g in GESTURE_ORDER):
        raise ValueError("В файле не найдены фразы известных жестов.")
    name = payload.get("name") or fallback_name
    name = " ".join(str(name).strip().split())[:40] or "Импорт"
    return name, _clean_phrase_map(raw_phrases)


# --------------------------------------------------------------------------- #
#                          Файл конфигурации                                   #
# --------------------------------------------------------------------------- #

def _script_dir() -> Path:
    try:
        return Path(__file__).resolve().parent
    except NameError:  # pragma: no cover
        return Path.cwd()


def config_path() -> Path:
    return _script_dir() / CONFIG_FILENAME


def _number_or(data: dict, key: str, default: int | float,
               lo: float, hi: float, integer: bool = False) -> int | float:
    value = data.get(key, default)
    if isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    num = min(hi, max(lo, num))
    return int(round(num)) if integer else num


def load_config(path: Path | None = None) -> Config:
    """Читает настройки из hand_chat_config.json (нет файла — значения по умолчанию)."""
    cfg = Config()
    file = path or config_path()
    if not file.is_file():
        return cfg
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"Не удалось прочитать {file}: {exc}")
        return cfg
    if not isinstance(data, dict):
        return cfg

    # Config() уже содержит профиль по умолчанию; при чтении заменяем его данными файла.
    cfg.profiles = {}

    cfg.camera_index = int(_number_or(data, "camera_index", cfg.camera_index, 0, 99, integer=True))
    cfg.cooldown = float(_number_or(data, "cooldown", cfg.cooldown, 0.0, 60.0))
    cfg.hold = float(_number_or(data, "hold", cfg.hold, 0.0, 5.0))
    cfg.confidence = float(_number_or(data, "confidence", cfg.confidence, 0.05, 0.95))
    cfg.detection_confidence = float(_number_or(
        data, "detection_confidence", cfg.confidence, 0.05, 0.99))
    cfg.tracking_confidence = float(_number_or(
        data, "tracking_confidence", cfg.confidence, 0.05, 0.99))
    cfg.smoothing_window = int(_number_or(data, "smoothing_window", cfg.smoothing_window, 1, 15, integer=True))
    cfg.smoothing_votes = int(_number_or(data, "smoothing_votes", cfg.smoothing_votes, 1, 15, integer=True))
    cfg.smoothing_votes = min(cfg.smoothing_votes, cfg.smoothing_window)
    cfg.max_hands = int(_number_or(data, "max_hands", cfg.max_hands, 1, 2, integer=True))
    cfg.frame_width = int(_number_or(data, "frame_width", cfg.frame_width, 320, 1920, integer=True))
    cfg.frame_height = int(_number_or(data, "frame_height", cfg.frame_height, 240, 1080, integer=True))
    cfg.glass_intensity = int(_number_or(data, "glass_intensity", cfg.glass_intensity, 0, 100, integer=True))
    cfg.ui_scale = float(_number_or(data, "ui_scale", cfg.ui_scale, 0.75, 1.5))
    cfg.window_opacity = int(_number_or(data, "window_opacity", cfg.window_opacity, 70, 100, integer=True))
    cfg.hud_opacity = int(_number_or(data, "hud_opacity", cfg.hud_opacity, 20, 100, integer=True))
    cfg.hud_scale = float(_number_or(data, "hud_scale", cfg.hud_scale, 0.6, 1.8))
    theme_value = data.get("theme")
    if isinstance(theme_value, str) and theme_value in THEME_PRESETS:
        cfg.theme = theme_value
    accent_value = data.get("accent")
    if isinstance(accent_value, str) and accent_value in ACCENT_PRESETS:
        cfg.accent = accent_value
    custom_accent = data.get("custom_accent")
    if isinstance(custom_accent, str) and len(custom_accent) == 7 and custom_accent.startswith("#"):
        try:
            int(custom_accent[1:], 16)
            cfg.custom_accent = custom_accent.lower()
        except ValueError:
            pass
    for key in (
        "auto_enter", "restore_clipboard", "dry_run", "preview", "sound",
        "compact_ui", "show_fps", "show_skeleton", "show_legend_default",
        "show_status_bar", "show_gesture_card", "preview_mirror",
    ):
        value = data.get(key)
        if isinstance(value, bool):
            setattr(cfg, key, value)
    for key in ("hotkey_pause", "hotkey_enter", "hotkey_legend", "hotkey_quit"):
        value = data.get(key)
        if isinstance(value, str) and len(value.strip()) == 1 and value.strip().isascii() and value.strip().isalnum():
            setattr(cfg, key, value.strip().lower())
    hotkey_values = (cfg.hotkey_pause, cfg.hotkey_enter, cfg.hotkey_legend, cfg.hotkey_quit)
    if len(set(hotkey_values)) != len(hotkey_values):
        cfg.hotkey_pause, cfg.hotkey_enter, cfg.hotkey_legend, cfg.hotkey_quit = "p", "e", "h", "q"
    raw_profiles = data.get("profiles")
    if isinstance(raw_profiles, dict):
        for raw_name, raw_phrases in raw_profiles.items():
            name = " ".join(str(raw_name).strip().split())
            if name and len(name) <= 40 and isinstance(raw_phrases, dict):
                cfg.profiles[name] = _clean_phrase_map(raw_phrases)

    raw_active = data.get("active_profile")
    if isinstance(raw_active, str) and raw_active.strip():
        cfg.active_profile = " ".join(raw_active.strip().split())[:40]

    # Поддержка файлов 3.0: старое поле phrases становится первым профилем.
    legacy_phrases = data.get("phrases")
    if not cfg.profiles:
        cfg.profiles[DEFAULT_PROFILE_NAME] = _clean_phrase_map(legacy_phrases)
        cfg.active_profile = DEFAULT_PROFILE_NAME
    elif cfg.active_profile not in cfg.profiles:
        cfg.active_profile = next(iter(cfg.profiles))

    cfg.phrases = _clean_phrase_map(cfg.profiles[cfg.active_profile])
    return cfg


def save_config(cfg: Config, path: Path | None = None) -> Path:
    file = path or config_path()
    profiles = {
        name: _clean_phrase_map(phrases)
        for name, phrases in cfg.profiles.items()
        if str(name).strip()
    }
    active_name = cfg.active_profile if cfg.active_profile in profiles else DEFAULT_PROFILE_NAME
    profiles[active_name] = _clean_phrase_map(cfg.phrases)
    data = {
        "camera_index": cfg.camera_index,
        "cooldown": cfg.cooldown,
        "hold": cfg.hold,
        "auto_enter": cfg.auto_enter,
        "restore_clipboard": cfg.restore_clipboard,
        "dry_run": cfg.dry_run,
        "preview": cfg.preview,
        "sound": cfg.sound,
        "confidence": cfg.confidence,
        "detection_confidence": cfg.detection_confidence,
        "tracking_confidence": cfg.tracking_confidence,
        "smoothing_window": cfg.smoothing_window,
        "smoothing_votes": min(cfg.smoothing_votes, cfg.smoothing_window),
        "max_hands": cfg.max_hands,
        "frame_width": cfg.frame_width,
        "frame_height": cfg.frame_height,
        "theme": cfg.theme,
        "accent": cfg.accent,
        "custom_accent": cfg.custom_accent,
        "glass_intensity": cfg.glass_intensity,
        "ui_scale": cfg.ui_scale,
        "compact_ui": cfg.compact_ui,
        "window_opacity": cfg.window_opacity,
        "hud_opacity": cfg.hud_opacity,
        "hud_scale": cfg.hud_scale,
        "show_fps": cfg.show_fps,
        "show_skeleton": cfg.show_skeleton,
        "show_legend_default": cfg.show_legend_default,
        "show_status_bar": cfg.show_status_bar,
        "show_gesture_card": cfg.show_gesture_card,
        "preview_mirror": cfg.preview_mirror,
        "hotkey_pause": cfg.hotkey_pause,
        "hotkey_enter": cfg.hotkey_enter,
        "hotkey_legend": cfg.hotkey_legend,
        "hotkey_quit": cfg.hotkey_quit,
        "active_profile": active_name,
        "profiles": profiles,
        # Дублируем активный набор для совместимости со сторонними инструментами 3.0.
        "phrases": {g: cfg.phrases.get(g, "") for g in GESTURE_ORDER},
    }
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(file.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(file)
    return file


# --------------------------------------------------------------------------- #
#                           Журнал отправленных фраз                            #
# --------------------------------------------------------------------------- #

HISTORY_LIMIT = 200


def history_path() -> Path:
    return config_path().with_name("hand_chat_history.jsonl")


def record_history(cfg: Config, gesture: str, phrase: str, when: float | None = None) -> Path:
    """Дописывает отправленную фразу в журнал и обрезает его до HISTORY_LIMIT записей."""
    entry = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(when if when is not None else time.time())),
        "profile": cfg.active_profile,
        "gesture": gesture,
        "phrase": phrase,
    }
    path = history_path()
    lines: list[str] = []
    if path.exists():
        try:
            lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        except OSError:
            lines = []
    lines.append(json.dumps(entry, ensure_ascii=False))
    lines = lines[-HISTORY_LIMIT:]
    try:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError:
        pass
    return path


def read_history(limit: int = 50) -> list[dict]:
    path = history_path()
    if not path.exists():
        return []
    try:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except OSError:
        return []
    result: list[dict] = []
    for line in reversed(lines[-limit:]):
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            result.append(item)
    return result


def clear_history() -> None:
    try:
        history_path().unlink(missing_ok=True)
    except OSError:
        pass


# --------------------------------------------------------------------------- #
#                           Модель и камера                                    #
# --------------------------------------------------------------------------- #

def ensure_model(explicit_path: str | None) -> Path:
    """Находит модель рядом со скриптом / в D:\\ или скачивает её."""
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    candidates += [
        _script_dir() / MODEL_FILENAME,
        Path("D:/") / MODEL_FILENAME,
    ]
    for path in candidates:
        if path.is_file() and path.stat().st_size > 10_000:
            return path

    target = Path(explicit_path) if explicit_path else _script_dir() / MODEL_FILENAME
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Скачиваю модель руки {target} ...")
    tmp = target.with_suffix(target.suffix + ".part")
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Не удалось скачать модель распознавания руки: {exc}\n"
            "Скачайте hand_landmarker.task вручную и положите рядом со скриптом "
            f"или укажите путь через --model:\n{MODEL_URL}"
        ) from exc
    tmp.replace(target)
    return target


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    """Открывает камеру: на Windows сначала DirectShow (быстрее и стабильнее)."""
    backends: list[int] = []
    if sys.platform == "win32":
        backends.append(cv2.CAP_DSHOW)
    backends.append(cv2.CAP_ANY)

    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
        cap.release()
    raise RuntimeError(
        f"Не удалось открыть камеру #{index}. Проверьте, что она подключена и не занята "
        "другим приложением (Zoom, Discord, браузер), или укажите другую: --camera 1."
    )


# --------------------------------------------------------------------------- #
#                        Геометрия и распознавание                             #
# --------------------------------------------------------------------------- #

Point = tuple[float, float, float]


def landmarks_to_points(landmarks: Iterable, width: int, height: int) -> list[Point]:
    """Нормализованные координаты MediaPipe -> пиксели (x, y) + глубина (z)."""
    return [(lm.x * width, lm.y * height, lm.z * width) for lm in landmarks]


def _dist(a: Point, b: Point) -> float:
    return math.dist(a, b)


def _angle(a: Point, b: Point, c: Point) -> float:
    """Угол ABC в градусах."""
    ba = tuple(i - j for i, j in zip(a, b))
    bc = tuple(i - j for i, j in zip(c, b))
    dot = sum(i * j for i, j in zip(ba, bc))
    na = math.sqrt(sum(i * i for i in ba))
    nb = math.sqrt(sum(i * i for i in bc))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / (na * nb)))))


def finger_extended(pts: Sequence[Point], joints: tuple[int, int, int, int]) -> bool:
    """Палец выпрямлен, если он почти прямой в обоих межфаланговых суставах."""
    mcp, pip, dip, tip = (pts[i] for i in joints)
    return _angle(mcp, pip, dip) > 155.0 and _angle(pip, dip, tip) > 145.0


def classify_gesture(pts: Sequence[Point]) -> str | None:
    """Определяет жест по 21 точке руки. Возвращает имя жеста или None."""
    if len(pts) < 21:
        return None
    palm = _dist(pts[0], pts[9]) or 1e-6  # запястье -> основание среднего пальца

    # Для большого пальца одной прямизны суставов недостаточно: у согнутого
    # пальца точки могут выглядеть почти прямыми на проекции ладони. Учитываем
    # также длину выноса кончика относительно основания большого пальца.
    thumb = (finger_extended(pts, FINGER_JOINTS["thumb"])
             and _dist(pts[4], pts[2]) > 0.45 * palm)
    index = finger_extended(pts, FINGER_JOINTS["index"])
    middle = finger_extended(pts, FINGER_JOINTS["middle"])
    ring = finger_extended(pts, FINGER_JOINTS["ring"])
    pinky = finger_extended(pts, FINGER_JOINTS["pinky"])

    # 1. Щипок: большой и указательный сведены (расстояние в долях ладони),
    #    а указательный при этом вытянут от ладони, а не сжат в кулак.
    if (_dist(pts[4], pts[8]) < 0.35 * palm
            and _dist(pts[0], pts[8]) > 1.15 * palm):
        return "pinch"

    # 2. Дополнительные простые комбинации пальцев.
    if thumb and index and middle and ring and pinky:
        return "open_palm"
    if not (thumb or index or middle or ring or pinky):
        return "fist"
    if index and not (thumb or middle or ring or pinky):
        return "point"
    if index and middle and ring and not (thumb or pinky):
        return "three_fingers"
    if index and middle and ring and pinky and not thumb:
        return "four_fingers"

    # 3. Только средний палец поднят
    if middle and not index and not ring and not pinky:
        return "middle"

    # 4. Большой палец вверх / вниз, остальные сжаты
    if thumb and not (index or middle or ring or pinky):
        return "thumbs_up" if pts[4][1] < pts[2][1] else "thumbs_down"

    # 5. V / победа
    if index and middle and not ring and not pinky:
        return "victory"

    # 6. Рок (коза)
    if index and pinky and not middle and not ring:
        return "rock"

    # 7. Шака (большой + мизинец)
    if thumb and pinky and not (index or middle or ring):
        return "shaka"

    return None


class GestureSmoother:
    """Сглаживает распознавание по последним кадрам (мажоритарное голосование)."""

    def __init__(self, window: int = 5, min_votes: int = 3) -> None:
        self.window = max(1, window)
        self.min_votes = max(1, min(self.window, min_votes))
        self._recent: deque[str | None] = deque(maxlen=self.window)

    def reset(self) -> None:
        self._recent.clear()

    def update(self, gesture: str | None) -> str | None:
        self._recent.append(gesture)
        if gesture is None:
            return None
        votes = sum(1 for g in self._recent if g == gesture)
        return gesture if votes >= self.min_votes else None


class GestureTracker:
    """Удерживаемая детекция жеста + кулдауны."""

    def __init__(self, hold: float, cooldown: float) -> None:
        self.hold = max(0.0, hold)
        self.cooldown = max(0.0, cooldown)
        self.candidate: str | None = None
        self.candidate_since = 0.0
        self.last_fired: dict[str, float] = {}
        self.last_fired_at = 0.0
        self.last_gesture: str | None = None

    def _cooldown_left(self, gesture: str | None, now: float) -> float:
        if not gesture or gesture not in self.last_fired:
            return 0.0
        return max(0.0, self.cooldown - (now - self.last_fired[gesture]))

    def update(self, gesture: str | None, now: float) -> tuple[str | None, float, float]:
        """Возвращает (сработавший жест, прогресс удержания 0..1, остаток кулдауна)."""
        if gesture is None:
            self.candidate = None
            self.candidate_since = 0.0
            return None, 0.0, self._cooldown_left(self.last_gesture, now)

        if gesture != self.candidate:
            self.candidate = gesture
            self.candidate_since = now

        held = max(0.0, now - self.candidate_since)
        progress = 1.0 if self.hold <= 0 else min(1.0, held / self.hold)
        cooldown_left = self._cooldown_left(gesture, now)

        if progress >= 1.0 and cooldown_left <= 0:
            self.last_fired[gesture] = now
            self.last_fired_at = now
            self.last_gesture = gesture
            self.candidate = None
            self.candidate_since = 0.0
            return gesture, 1.0, self.cooldown

        return None, progress, cooldown_left


def play_notify() -> None:
    """Короткий звуковой сигнал при отправке (только Windows)."""
    try:
        import winsound
        winsound.MessageBeep(winsound.MB_OK)
    except Exception:
        pass


class ChatSender:
    """Вставка текста в активное окно и (опционально) Enter."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    def send(self, text: str) -> None:
        if self.cfg.dry_run:
            print(f"[dry-run] отправил бы: {text}")
            return
        previous = None
        if self.cfg.restore_clipboard:
            try:
                previous = pyperclip.paste()
            except Exception:
                previous = None

        pyperclip.copy(text)
        time.sleep(0.05)
        pyautogui.hotkey("ctrl", "v")
        if self.cfg.auto_enter:
            time.sleep(0.08)
            pyautogui.press("enter")
        if self.cfg.restore_clipboard and previous is not None:
            time.sleep(0.25)
            try:
                pyperclip.copy(previous)
            except Exception:
                pass


# --------------------------------------------------------------------------- #
#                                 Отрисовка                                    #
# --------------------------------------------------------------------------- #

def draw_hand(frame, pts: Sequence[Point], gesture: str | None, cfg: Config | None = None) -> None:
    palette = resolve_ui_palette(cfg or Config())
    accent_rgb = _hex_rgb(palette["accent"])
    text_rgb = _hex_rgb(palette["text"])
    skeleton = tuple(reversed(accent_rgb))
    joint = tuple(reversed(text_rgb))
    highlight = tuple(reversed(accent_rgb))
    for a, b in HAND_CONNECTIONS:
        if a < len(pts) and b < len(pts):
            cv2.line(frame, (int(pts[a][0]), int(pts[a][1])),
                     (int(pts[b][0]), int(pts[b][1])), skeleton, 2, cv2.LINE_AA)
    highlighted: set[int] = set()
    for finger in GESTURE_FINGERS.get(gesture or "", ()):
        highlighted.update(FINGER_JOINTS[finger])
    for idx, (x, y, _z) in enumerate(pts):
        color = highlight if idx in highlighted else joint
        cv2.circle(frame, (int(x), int(y)), 4, color, cv2.FILLED, cv2.LINE_AA)


def _find_font_path() -> str | None:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    for name in ("DejaVuSans.ttf", "Arial.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, 14).path
        except Exception:
            continue
    return None


@dataclass
class HudState:
    fps: float = 0.0
    paused: bool = False
    gesture: str | None = None
    progress: float = 0.0
    cooldown_left: float = 0.0
    show_legend: bool = True


class HudRenderer:
    """Рисует русский HUD поверх кадра через Pillow (кириллица поддерживается)."""

    def __init__(self) -> None:
        self._font_path = _find_font_path()
        self._fonts: dict[int, ImageFont.ImageFont] = {}

    def _show(self, text: str) -> str:
        return text if self._font_path else _latin(text)

    def font(self, size: int) -> ImageFont.ImageFont:
        if size not in self._fonts:
            if self._font_path:
                self._fonts[size] = ImageFont.truetype(self._font_path, size)
            else:
                try:
                    self._fonts[size] = ImageFont.load_default(size=size)
                except TypeError:  # Pillow < 10.1
                    self._fonts[size] = ImageFont.load_default()
        return self._fonts[size]

    def width(self, draw: ImageDraw.ImageDraw, text: str, size: int) -> float:
        return draw.textlength(self._show(text), font=self.font(size))

    def text(self, draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str,
             size: int, fill: tuple[int, int, int], bold: bool = False,
             anchor: str = "la") -> None:
        shown = self._show(text)
        font = self.font(size)
        stroke = 1 if bold else 0
        try:
            draw.text(xy, shown, font=font, fill=fill, anchor=anchor,
                      stroke_width=stroke, stroke_fill=fill)
        except ValueError:  # шрифт без поддержки anchor
            x, y = xy
            if anchor[0] == "m":
                x -= self.width(draw, text, size) / 2
            elif anchor[0] == "r":
                x -= self.width(draw, text, size)
            draw.text((x, y), shown, font=font, fill=fill,
                      stroke_width=stroke, stroke_fill=fill)

    def draw(self, frame, cfg: Config, state: HudState) -> None:
        h, w = frame.shape[:2]
        base = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        palette = resolve_ui_palette(cfg)
        opacity = int(255 * min(100, max(0, cfg.hud_opacity)) / 100)
        scale = min(1.8, max(0.6, cfg.hud_scale))

        def rgba(key: str, alpha: int | None = None) -> tuple[int, int, int, int]:
            rgb = _hex_rgb(palette[key])
            return (*rgb, opacity if alpha is None else alpha)

        def px(size: int) -> int:
            return max(9, int(size * scale))

        # Верхняя glass-панель: прозрачная подложка, тонкая граница и акцент.
        if cfg.show_status_bar:
            header_h = px(48)
            draw.rounded_rectangle((8, 7, w - 8, header_h), radius=px(13),
                                   fill=rgba("card"), outline=rgba("border"), width=max(1, px(1)))
            draw.rounded_rectangle((16, 14, 20, header_h - 7), radius=2,
                                   fill=rgba("accent"))
            self.text(draw, (px(32), header_h // 2), "Hand Chat", px(18), rgba("text"),
                      bold=True, anchor="lm")
            title_w = self.width(draw, "Hand Chat", px(18))
            status = "ПАУЗА" if state.paused else "АКТИВНО"
            status_color = (255, 177, 70, opacity) if state.paused else rgba("accent")
            self.text(draw, (px(40) + title_w, header_h // 2), status, px(12), status_color,
                      bold=True, anchor="lm")
            details: list[str] = []
            if cfg.show_fps:
                details.append(f"FPS {state.fps:4.1f}")
            details.append(f"Enter: {'вкл' if cfg.auto_enter else 'выкл'} ({cfg.hotkey_enter.upper()})")
            details.append(f"{cfg.hotkey_legend.upper()} — легенда")
            details.append(f"{cfg.hotkey_quit.upper()} — выход")
            self.text(draw, (w - px(20), header_h // 2), "   ·   ".join(details), px(10),
                      rgba("muted"), anchor="rm")

        # Карточка распознанного жеста и шкала удержания.
        gesture = state.gesture
        if cfg.show_gesture_card and gesture:
            name = GESTURE_INFO.get(gesture, {}).get("name", gesture)
            phrase = cfg.phrases.get(gesture, "").strip()
            subtitle = phrase if phrase else "жест выключен"
            font_title, font_sub = px(20), px(13)
            card_w = int(max(270 * scale, self.width(draw, name, font_title),
                             self.width(draw, subtitle, font_sub)) + px(42))
            x0, y0, x1, y1 = px(16), px(62), px(16) + card_w, px(142)
            draw.rounded_rectangle((x0, y0, x1, y1), radius=px(15), fill=rgba("card"),
                                   outline=rgba("accent" if phrase else "border"), width=max(1, px(2)))
            self.text(draw, (x0 + px(16), y0 + px(24)), name, font_title, rgba("text"),
                      bold=True, anchor="lm")
            self.text(draw, (x0 + px(16), y0 + px(49)), subtitle, font_sub, rgba("muted"),
                      anchor="lm")
            if state.progress < 1.0:
                bx0, by0, bx1, by1 = x0 + px(16), y0 + px(63), x1 - px(16), y0 + px(69)
                draw.rounded_rectangle((bx0, by0, bx1, by1), radius=px(4), fill=rgba("border"))
                fill_x1 = bx0 + int((bx1 - bx0) * max(0.0, min(1.0, state.progress)))
                if fill_x1 > bx0:
                    draw.rounded_rectangle((bx0, by0, fill_x1, by1), radius=px(4),
                                           fill=rgba("accent"))

        if state.cooldown_left > 0.05:
            self.text(draw, (px(20), px(158)), f"Пауза: {state.cooldown_left:0.1f} с",
                      px(12), (255, 177, 70, opacity), anchor="lm")

        # Легенда включённых жестов.
        if state.show_legend:
            entries = [(GESTURE_INFO.get(g, {}).get("name", g), p.strip())
                       for g, p in cfg.phrases.items() if p.strip()]
            if entries:
                line_h = px(20)
                legend_size = px(12)
                box_w = int(max(self.width(draw, f"{n} — {p}", legend_size)
                                for n, p in entries)) + px(28)
                box_h = px(48) + line_h * len(entries)
                x0, y0 = px(14), h - box_h - px(12)
                x1 = min(w - px(12), x0 + box_w)
                draw.rounded_rectangle((x0, y0, x1, y0 + box_h), radius=px(13),
                                       fill=rgba("card"), outline=rgba("border"), width=max(1, px(1)))
                self.text(draw, (x0 + px(14), y0 + px(10)), "ЖЕСТЫ И ФРАЗЫ", px(10),
                          rgba("accent"), bold=True, anchor="la")
                for i, (name, phrase) in enumerate(entries):
                    self.text(draw, (x0 + px(14), y0 + px(32) + i * line_h),
                              f"{name} — {phrase}", legend_size, rgba("text"), anchor="la")

        composed = Image.alpha_composite(base, overlay).convert("RGB")
        frame[:] = cv2.cvtColor(np.asarray(composed), cv2.COLOR_RGB2BGR)


def draw_hud(frame, cfg: Config, state: HudState, renderer: HudRenderer | None = None) -> None:
    (renderer or HudRenderer()).draw(frame, cfg, state)


# --------------------------------------------------------------------------- #
#                             Меню (русский)                                   #
# --------------------------------------------------------------------------- #

BG = "#e9f1ef"
CARD = "#f8fbfa"
TEXT = "#172b29"
MUTED = "#687d78"
ACCENT = "#267c61"
ACCENT_HOVER = "#206750"
DANGER = "#b94b4b"
SURFACE = "#edf5f2"
BORDER = "#d3e2dd"


def set_menu_palette(palette: dict[str, str]) -> None:
    """Обновляет палитру Tk-меню из выбранного пресета."""
    global BG, CARD, TEXT, MUTED, ACCENT, ACCENT_HOVER, DANGER, SURFACE, BORDER
    BG = palette["bg"]
    CARD = palette["card"]
    TEXT = palette["text"]
    MUTED = palette["muted"]
    ACCENT = palette["accent"]
    ACCENT_HOVER = palette["accent_hover"]
    DANGER = palette["danger"]
    SURFACE = palette["surface"]
    BORDER = palette["border"]


def validate_settings(camera_raw, cooldown_raw, hold_raw, confidence_raw
                      ) -> tuple[dict | None, str | None]:
    """Проверяет числовые поля меню. Возвращает (значения, текст ошибки)."""
    def parse(raw, label: str, lo: float, hi: float, integer: bool = False):
        text = str(raw).strip().replace(",", ".")
        if not text:
            return None, f"Поле «{label}» не заполнено."
        try:
            if integer:
                if "." in text or "e" in text.lower():
                    raise ValueError
                value: int | float = int(text)
            else:
                value = float(text)
        except ValueError:
            return None, f"Поле «{label}»: введите число."
        if not math.isfinite(value) or not (lo <= value <= hi):
            return None, f"Поле «{label}»: допустимо от {lo} до {hi}."
        return value, None

    values: dict[str, int | float] = {}
    checks = (
        ("camera_index", camera_raw, "Камера №", 0, 9, True),
        ("cooldown", cooldown_raw, "Пауза между сообщениями", 0.0, 60.0, False),
        ("hold", hold_raw, "Удержание жеста", 0.0, 5.0, False),
        ("confidence", confidence_raw, "Порог распознавания", 0.05, 0.95, False),
    )
    for key, raw, label, lo, hi, integer in checks:
        value, error = parse(raw, label, lo, hi, integer)
        if error:
            return None, error
        values[key] = value
    return values, None


def run_menu(cfg: Config) -> Config | None:
    """Окно настроек на русском. Возвращает конфиг для запуска или None."""
    import tkinter as tk
    from tkinter import colorchooser, filedialog, messagebox, simpledialog, ttk

    global BG, CARD, TEXT, MUTED, ACCENT, ACCENT_HOVER, DANGER, SURFACE, BORDER
    current_palette = resolve_ui_palette(cfg)
    set_menu_palette(current_palette)
    root = tk.Tk()
    root.title(f"{APP_NAME} — студия жестов")
    root.geometry("1120x800")
    root.minsize(940, 680)
    root.configure(bg=BG)
    try:
        root.attributes("-alpha", cfg.window_opacity / 100.0)
    except Exception:
        pass

    scale = min(1.5, max(0.75, cfg.ui_scale))
    base_font_size = max(9, round((9 if cfg.compact_ui else 10) * scale))
    body_font = ("Segoe UI", base_font_size)
    small_font = ("Segoe UI", max(8, round(9 * scale)))
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")

    style.configure(".", font=body_font, background=CARD, foreground=TEXT)
    style.configure("Card.TFrame", background=CARD)
    style.configure("Outer.TFrame", background=BG)
    style.configure("Card.TLabel", background=CARD, foreground=TEXT, font=body_font)
    style.configure("Muted.TLabel", background=CARD, foreground=MUTED, font=small_font)
    style.configure("Outer.TLabel", background=BG, foreground=TEXT, font=body_font)
    style.configure("Title.TLabel", background=BG, foreground=TEXT, font=("Segoe UI", 20, "bold"))
    style.configure("Subtitle.TLabel", background=BG, foreground=MUTED, font=body_font)
    style.configure("Card.TCheckbutton", background=CARD, foreground=TEXT, font=body_font)
    style.map("Card.TCheckbutton", background=[("active", CARD)])
    style.configure("Card.TEntry", fieldbackground=current_palette["input"], foreground=TEXT)
    style.configure("TSeparator", background=BORDER)
    style.configure("Card.TLabelframe", background=CARD, bordercolor=BORDER, relief="groove")
    style.configure("Card.TLabelframe.Label", background=CARD, foreground=ACCENT,
                    font=("Segoe UI", base_font_size, "bold"))
    style.configure("Accent.TButton", background=ACCENT, foreground="#ffffff",
                    font=("Segoe UI", 10, "bold"), padding=(18, 10), borderwidth=0)
    style.map("Accent.TButton", background=[("active", ACCENT_HOVER), ("pressed", ACCENT_HOVER)],
              foreground=[("active", "#ffffff")])
    style.configure("TButton", background=CARD, foreground=TEXT,
                    bordercolor=BORDER, lightcolor=CARD, darkcolor=BORDER,
                    padding=(10, 5) if cfg.compact_ui else (12, 7), relief="flat")
    style.map("TButton", background=[("active", SURFACE), ("pressed", SURFACE)],
              foreground=[("disabled", MUTED)])
    style.configure("TCombobox", fieldbackground=current_palette["input"],
                    background=CARD, foreground=TEXT, arrowcolor=ACCENT,
                    bordercolor=BORDER, lightcolor=CARD, darkcolor=BORDER)
    style.map("TCombobox", fieldbackground=[("readonly", current_palette["input"])],
              foreground=[("readonly", TEXT)], selectbackground=[("readonly", SURFACE)],
              selectforeground=[("readonly", TEXT)])
    style.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(0, 0, 0, 0))
    style.configure("TNotebook.Tab", padding=(16, 8), font=body_font)
    style.map("TNotebook.Tab", background=[("selected", CARD)], foreground=[("selected", ACCENT)])

    outer = ttk.Frame(root, style="Outer.TFrame", padding=(22, 18, 22, 12))
    outer.pack(fill="both", expand=True)

    header = tk.Frame(outer, bg=BG)
    header.pack(fill="x", pady=(0, 14))
    title_row = tk.Frame(header, bg=BG)
    title_row.pack(fill="x")
    tk.Label(title_row, text="Hand Chat Controller", bg=BG, fg=TEXT,
             font=("Segoe UI", 21, "bold")).pack(side="left")
    tk.Label(title_row, text=f"  v{VERSION}  ·  GESTURE STUDIO", bg=BG, fg=ACCENT,
             font=("Segoe UI", 9, "bold")).pack(side="left", padx=(8, 0), pady=(8, 0))
    tk.Label(header, text="Управляйте сообщениями жестами: соберите свой набор фраз и переключайтесь между профилями.",
             bg=BG, fg=MUTED, font=body_font).pack(anchor="w", pady=(4, 0))

    # ---------------------------- Профили фраз ----------------------------- #
    profiles_data = {
        name: _clean_phrase_map(phrases)
        for name, phrases in cfg.profiles.items()
    }
    if not profiles_data:
        profiles_data[DEFAULT_PROFILE_NAME] = _clean_phrase_map(cfg.phrases)
    if cfg.active_profile not in profiles_data:
        cfg.active_profile = next(iter(profiles_data))
    profiles_data[cfg.active_profile] = _clean_phrase_map(cfg.phrases)
    selected_profile = {"name": cfg.active_profile}

    profile_bar = tk.Frame(outer, bg=CARD, highlightthickness=1,
                           highlightbackground=BORDER, padx=14, pady=10)
    profile_bar.pack(fill="x", pady=(0, 12))
    tk.Label(profile_bar, text="ПРОФИЛЬ ФРАЗ", bg=CARD, fg=MUTED,
             font=("Segoe UI", 8, "bold")).pack(side="left", padx=(0, 12))
    profile_var = tk.StringVar(value=selected_profile["name"])
    profile_combo = ttk.Combobox(profile_bar, textvariable=profile_var, state="readonly",
                                 width=22)
    profile_combo.pack(side="left", padx=(0, 8))
    profile_combo["values"] = list(profiles_data)
    new_profile_button = ttk.Button(profile_bar, text="＋ Новый")
    new_profile_button.pack(side="left", padx=(0, 6))
    duplicate_profile_button = ttk.Button(profile_bar, text="Дублировать")
    duplicate_profile_button.pack(side="left", padx=(0, 6))
    import_profile_button = ttk.Button(profile_bar, text="Импорт")
    import_profile_button.pack(side="left", padx=(0, 6))
    export_profile_button = ttk.Button(profile_bar, text="Экспорт")
    export_profile_button.pack(side="left", padx=(0, 6))
    delete_profile_button = ttk.Button(profile_bar, text="Удалить")
    delete_profile_button.pack(side="left")

    notebook = ttk.Notebook(outer)
    notebook.pack(fill="both", expand=True)

    # ---------------------------- Вкладка «Жесты» --------------------------- #
    tab_binds = ttk.Frame(notebook, style="Card.TFrame", padding=(16, 12))
    notebook.add(tab_binds, text="Жесты и сообщения")

    search_bar = tk.Frame(tab_binds, bg=CARD)
    search_bar.pack(fill="x", pady=(0, 8))
    tk.Label(search_bar, text="Поиск", bg=CARD, fg=MUTED, font=small_font).pack(side="left", padx=(0, 8))
    search_var = tk.StringVar(value="")
    search_entry = ttk.Entry(search_bar, textvariable=search_var, style="Card.TEntry", font=body_font)
    search_entry.pack(side="left", fill="x", expand=True)
    search_count = tk.Label(search_bar, text="", bg=CARD, fg=MUTED, font=small_font)
    search_count.pack(side="left", padx=(10, 0))

    bind_canvas = tk.Canvas(tab_binds, bg=CARD, highlightthickness=0, bd=0)
    bind_scrollbar = ttk.Scrollbar(tab_binds, orient="vertical", command=bind_canvas.yview)
    bind_canvas.configure(yscrollcommand=bind_scrollbar.set)
    bind_scrollbar.pack(side="right", fill="y")
    bind_canvas.pack(side="left", fill="both", expand=True)
    bind_content = tk.Frame(bind_canvas, bg=CARD)
    bind_window = bind_canvas.create_window((0, 0), window=bind_content, anchor="nw")

    def update_bind_scrollregion(_event=None) -> None:
        bind_canvas.configure(scrollregion=bind_canvas.bbox("all"))

    def resize_bind_content(event) -> None:
        bind_canvas.itemconfigure(bind_window, width=event.width)

    def bind_mousewheel(event) -> None:
        if getattr(event, "delta", 0):
            amount = int(-event.delta / 120)
            if amount == 0:
                amount = -1 if event.delta > 0 else 1
            bind_canvas.yview_scroll(amount, "units")
        elif getattr(event, "num", None) == 4:
            bind_canvas.yview_scroll(-1, "units")
        elif getattr(event, "num", None) == 5:
            bind_canvas.yview_scroll(1, "units")

    def activate_bind_mousewheel(_event=None) -> None:
        bind_canvas.bind_all("<MouseWheel>", bind_mousewheel)
        bind_canvas.bind_all("<Button-4>", bind_mousewheel)
        bind_canvas.bind_all("<Button-5>", bind_mousewheel)

    def deactivate_bind_mousewheel(_event=None) -> None:
        bind_canvas.unbind_all("<MouseWheel>")
        bind_canvas.unbind_all("<Button-4>")
        bind_canvas.unbind_all("<Button-5>")

    bind_content.bind("<Configure>", update_bind_scrollregion)
    bind_canvas.bind("<Configure>", resize_bind_content)
    bind_canvas.bind("<Enter>", activate_bind_mousewheel)
    bind_canvas.bind("<Leave>", deactivate_bind_mousewheel)

    rows: list[tuple[str, tk.BooleanVar, tk.StringVar, ttk.Entry]] = []
    row_widgets: list[tuple[tk.Frame, ttk.Separator | None]] = []
    for i, gesture in enumerate(GESTURE_ORDER):
        info = GESTURE_INFO[gesture]
        enabled = tk.BooleanVar(value=bool(cfg.phrases.get(gesture, "").strip()))
        phrase = tk.StringVar(value=cfg.phrases.get(gesture, ""))

        row = tk.Frame(bind_content, bg=CARD)
        row.pack(fill="x", pady=4)

        check = ttk.Checkbutton(row, variable=enabled, style="Card.TCheckbutton")
        check.pack(side="left", anchor="n", pady=(2, 0))

        text_col = tk.Frame(row, bg=CARD, width=270, height=42)
        text_col.pack(side="left", fill="y", padx=(2, 12))
        text_col.pack_propagate(False)
        tk.Label(text_col, text=f"{i + 1:02d}  {info['name']}", bg=CARD, fg=TEXT,
                 font=("Segoe UI", 10, "bold"), anchor="w").pack(fill="x")
        tk.Label(text_col, text=info["how"], bg=CARD, fg=MUTED, font=small_font,
                 anchor="w").pack(fill="x")

        entry = ttk.Entry(row, textvariable=phrase, style="Card.TEntry", font=body_font)
        entry.pack(side="left", fill="x", expand=True)

        def on_toggle(enabled=enabled, entry=entry) -> None:
            entry.configure(state="normal" if enabled.get() else "disabled")
            if enabled.get() and not entry.get().strip():
                entry.focus_set()

        check.configure(command=on_toggle)
        on_toggle()
        rows.append((gesture, enabled, phrase, entry))

        sep: ttk.Separator | None = None
        if i < len(GESTURE_ORDER) - 1:
            sep = ttk.Separator(bind_content)
            sep.pack(fill="x", pady=(2, 2))
        row_widgets.append((row, sep))

    def apply_gesture_filter(*_event) -> None:
        query = search_var.get().strip().lower()
        visible = 0
        for frame, sep in row_widgets:
            frame.pack_forget()
            if sep is not None:
                sep.pack_forget()
        for (gesture, enabled, phrase, _entry), (frame, sep) in zip(rows, row_widgets):
            info = GESTURE_INFO[gesture]
            haystack = f"{info['name']} {info['how']} {phrase.get()} {gesture}".lower()
            if not query or query in haystack:
                frame.pack(fill="x", pady=4)
                if sep is not None:
                    sep.pack(fill="x", pady=(2, 2))
                visible += 1
        search_count.configure(text=f"Показано: {visible} из {len(rows)}")

    search_var.trace_add("write", apply_gesture_filter)
    apply_gesture_filter()

    # --------------------------- Вкладка «Настройки» ------------------------ #
    tab_settings = ttk.Frame(notebook, style="Card.TFrame", padding=(18, 14))
    notebook.add(tab_settings, text="Основные")

    camera_var = tk.StringVar(value=str(cfg.camera_index))
    cooldown_var = tk.StringVar(value=f"{cfg.cooldown:g}")
    hold_var = tk.StringVar(value=f"{cfg.hold:g}")
    confidence_var = tk.StringVar(value=f"{cfg.confidence:g}")
    enter_var = tk.BooleanVar(value=cfg.auto_enter)
    clip_var = tk.BooleanVar(value=cfg.restore_clipboard)
    preview_var = tk.BooleanVar(value=cfg.preview)
    sound_var = tk.BooleanVar(value=cfg.sound)
    dry_var = tk.BooleanVar(value=cfg.dry_run)

    field_rows = (
        ("Камера №", camera_var, "0–9; обычно 0 — встроенная, 1 — внешняя"),
        ("Пауза между сообщениями, с", cooldown_var, "сколько ждать перед следующим срабатыванием жеста"),
        ("Удержание жеста, с", hold_var, "сколько держать жест, чтобы он сработал (0.35 — оптимально)"),
        ("Общий порог распознавания", confidence_var, "совместимый общий уровень; точные пороги задаются на вкладке «HUD и камера»"),
    )
    for r, (label, var, hint) in enumerate(field_rows):
        ttk.Label(tab_settings, text=label, style="Card.TLabel").grid(
            row=r, column=0, sticky="w", pady=6)
        ttk.Entry(tab_settings, textvariable=var, width=10, style="Card.TEntry").grid(
            row=r, column=1, sticky="w", padx=(14, 14), pady=6)
        ttk.Label(tab_settings, text=hint, style="Muted.TLabel").grid(
            row=r, column=2, sticky="w", pady=6)

    ttk.Separator(tab_settings).grid(row=4, column=0, columnspan=3, sticky="we", pady=(10, 8))

    checks_frame = tk.Frame(tab_settings, bg=CARD)
    checks_frame.grid(row=5, column=0, columnspan=3, sticky="w")
    for text, var in (
        ("Нажимать Enter после вставки", enter_var),
        ("Восстанавливать буфер обмена", clip_var),
        ("Показывать окно предпросмотра с HUD", preview_var),
        ("Звуковой сигнал при отправке", sound_var),
        ("Безопасный режим — не нажимать клавиши, только печатать в консоль", dry_var),
    ):
        ttk.Checkbutton(checks_frame, text=text, variable=var, style="Card.TCheckbutton").pack(
            anchor="w", pady=3)

    settings_tools = tk.Frame(tab_settings, bg=CARD)
    settings_tools.grid(row=6, column=0, columnspan=3, sticky="w", pady=(14, 0))

    def on_export_settings() -> None:
        result, error = collect()
        if error:
            set_status(error, error=True)
            return
        assert result is not None
        target = filedialog.asksaveasfilename(
            parent=root, title="Экспорт настроек", defaultextension=".json",
            initialfile="hand-chat-settings.json", filetypes=[("JSON", "*.json")])
        if not target:
            return
        save_config(result, Path(target))
        set_status(f"Настройки экспортированы: {target}")

    ttk.Button(settings_tools, text="Экспорт настроек в JSON", command=on_export_settings).pack(side="left")
    tk.Label(settings_tools, text="  включает темы, HUD, распознавание и все профили", bg=CARD,
             fg=MUTED, font=small_font).pack(side="left", padx=(10, 0))

    # ------------------------ Вкладка «Внешний вид» ------------------------- #
    tab_appearance = ttk.Frame(notebook, style="Card.TFrame", padding=(18, 14))
    notebook.add(tab_appearance, text="Внешний вид")
    appearance_grid = tk.Frame(tab_appearance, bg=CARD)
    appearance_grid.pack(fill="both", expand=True)
    appearance_grid.columnconfigure(0, weight=1)
    appearance_grid.columnconfigure(1, weight=1)

    def make_section(parent, title: str, row: int, column: int = 0):
        frame = tk.Frame(parent, bg=CARD, highlightthickness=1,
                         highlightbackground=BORDER, padx=14, pady=12)
        frame.grid(row=row, column=column, sticky="nsew", padx=6, pady=6)
        tk.Label(frame, text=title.upper(), bg=CARD, fg=ACCENT,
                 font=("Segoe UI", max(8, base_font_size - 1), "bold")).pack(anchor="w", pady=(0, 10))
        return frame

    theme_labels = {THEME_PRESETS[key]["name"]: key for key in THEME_PRESETS}
    theme_var = tk.StringVar(value=THEME_PRESETS.get(cfg.theme, THEME_PRESETS["liquid_light"])["name"])
    accent_labels = {ACCENT_PRESETS[key][0]: key for key in ACCENT_PRESETS}
    accent_var = tk.StringVar(value=ACCENT_PRESETS.get(cfg.accent, ACCENT_PRESETS["emerald"])[0])
    custom_accent_var = tk.StringVar(value=cfg.custom_accent)
    glass_var = tk.IntVar(value=cfg.glass_intensity)
    ui_scale_var = tk.StringVar(value=f"{cfg.ui_scale:g}")
    compact_var = tk.BooleanVar(value=cfg.compact_ui)
    window_opacity_var = tk.IntVar(value=cfg.window_opacity)

    theme_section = make_section(appearance_grid, "Темы и акценты", 0, 0)
    tk.Label(theme_section, text="Цветовая система", bg=CARD, fg=TEXT, font=body_font).pack(anchor="w")
    theme_combo = ttk.Combobox(theme_section, textvariable=theme_var, state="readonly",
                               values=list(theme_labels), width=30)
    theme_combo.pack(fill="x", pady=(4, 10))
    tk.Label(theme_section, text="Акцентный цвет", bg=CARD, fg=TEXT, font=body_font).pack(anchor="w")
    accent_row = tk.Frame(theme_section, bg=CARD)
    accent_row.pack(fill="x", pady=(4, 0))
    accent_combo = ttk.Combobox(accent_row, textvariable=accent_var, state="readonly",
                                values=list(accent_labels), width=20)
    accent_combo.pack(side="left", fill="x", expand=True)
    custom_color_button = ttk.Button(accent_row, text="Выбрать цвет…")
    custom_color_button.pack(side="left", padx=(8, 0))
    custom_color_label = tk.Label(theme_section, textvariable=custom_accent_var, bg=CARD,
                                  fg=MUTED, font=small_font)
    custom_color_label.pack(anchor="w", pady=(6, 0))

    glass_section = make_section(appearance_grid, "Liquid Glass", 0, 1)
    tk.Label(glass_section, text="Интенсивность стеклянных поверхностей", bg=CARD,
             fg=TEXT, font=body_font).pack(anchor="w")
    glass_value_label = tk.Label(glass_section, text=f"{glass_var.get()}%", bg=CARD,
                                 fg=ACCENT, font=("Segoe UI", base_font_size + 2, "bold"))
    glass_value_label.pack(anchor="e")
    glass_scale = tk.Scale(glass_section, from_=0, to=100, orient="horizontal", variable=glass_var,
                           showvalue=False, bg=CARD, fg=TEXT, troughcolor=SURFACE,
                           activebackground=ACCENT, highlightthickness=0, command=lambda _v: refresh_appearance())
    glass_scale.pack(fill="x")
    tk.Label(glass_section, text=(
        "0 — матовые панели · 100 — выраженный стеклянный оттенок. "
        "Tkinter не поддерживает настоящее размытие фона, поэтому эффект создаётся тонировкой, "
        "слоями и светлыми границами."
    ), bg=CARD, fg=MUTED, font=small_font, wraplength=420, justify="left").pack(anchor="w")

    scale_section = make_section(appearance_grid, "Масштаб и плотность", 1, 0)
    scale_row = tk.Frame(scale_section, bg=CARD)
    scale_row.pack(fill="x")
    tk.Label(scale_row, text="Масштаб интерфейса (0.75–1.50)", bg=CARD, fg=TEXT,
             font=body_font).pack(side="left")
    ttk.Entry(scale_row, textvariable=ui_scale_var, width=8, style="Card.TEntry").pack(side="right")
    ttk.Checkbutton(scale_section, text="Компактные отступы и плотный список жестов",
                    variable=compact_var, style="Card.TCheckbutton").pack(anchor="w", pady=(12, 0))
    tk.Label(scale_section, text="Масштаб и плотность применяются после повторного открытия меню.",
             bg=CARD, fg=MUTED, font=small_font, wraplength=420, justify="left").pack(anchor="w", pady=(8, 0))

    opacity_section = make_section(appearance_grid, "Прозрачность окна", 1, 1)
    tk.Label(opacity_section, text="Общая прозрачность окна приложения", bg=CARD, fg=TEXT,
             font=body_font).pack(anchor="w")
    opacity_value_label = tk.Label(opacity_section, text=f"{window_opacity_var.get()}%", bg=CARD,
                                   fg=ACCENT, font=("Segoe UI", base_font_size + 2, "bold"))
    opacity_value_label.pack(anchor="e")
    opacity_scale = tk.Scale(opacity_section, from_=70, to=100, orient="horizontal",
                             variable=window_opacity_var, showvalue=False, bg=CARD, fg=TEXT,
                             troughcolor=SURFACE, activebackground=ACCENT, highlightthickness=0,
                             command=lambda value: apply_window_opacity(value))
    opacity_scale.pack(fill="x")
    tk.Label(opacity_section, text="Работает там, где оконная система поддерживает прозрачность.",
             bg=CARD, fg=MUTED, font=small_font, wraplength=420, justify="left").pack(anchor="w")

    # ----------------------- Вкладка «HUD и камера» ------------------------ #
    tab_hud = ttk.Frame(notebook, style="Card.TFrame", padding=(18, 14))
    notebook.add(tab_hud, text="HUD и камера")
    hud_grid = tk.Frame(tab_hud, bg=CARD)
    hud_grid.pack(fill="both", expand=True)
    hud_grid.columnconfigure(0, weight=1)
    hud_grid.columnconfigure(1, weight=1)
    hud_section = make_section(hud_grid, "Элементы HUD", 0, 0)
    show_status_var = tk.BooleanVar(value=cfg.show_status_bar)
    show_card_var = tk.BooleanVar(value=cfg.show_gesture_card)
    show_fps_var = tk.BooleanVar(value=cfg.show_fps)
    show_legend_var = tk.BooleanVar(value=cfg.show_legend_default)
    show_skeleton_var = tk.BooleanVar(value=cfg.show_skeleton)
    mirror_var = tk.BooleanVar(value=cfg.preview_mirror)
    for label, var in (
        ("Верхняя статус-панель", show_status_var),
        ("Карточка текущего жеста и прогресс", show_card_var),
        ("Счётчик FPS", show_fps_var),
        ("Легенда активных фраз", show_legend_var),
        ("Скелет и точки руки", show_skeleton_var),
        ("Зеркалить изображение камеры", mirror_var),
    ):
        ttk.Checkbutton(hud_section, text=label, variable=var, style="Card.TCheckbutton").pack(
            anchor="w", pady=4)

    hud_style_section = make_section(hud_grid, "Стиль HUD", 0, 1)
    hud_opacity_var = tk.IntVar(value=cfg.hud_opacity)
    hud_scale_var = tk.StringVar(value=f"{cfg.hud_scale:g}")
    tk.Label(hud_style_section, text="Прозрачность оверлея", bg=CARD, fg=TEXT,
             font=body_font).pack(anchor="w")
    hud_opacity_label = tk.Label(hud_style_section, text=f"{hud_opacity_var.get()}%", bg=CARD,
                                 fg=ACCENT, font=("Segoe UI", base_font_size + 2, "bold"))
    hud_opacity_label.pack(anchor="e")
    def update_hud_opacity(value):
        hud_opacity_label.configure(text=f"{int(float(value))}%")
    ttk.Scale(hud_style_section, from_=20, to=100, orient="horizontal", variable=hud_opacity_var,
              command=update_hud_opacity).pack(fill="x")
    hud_scale_row = tk.Frame(hud_style_section, bg=CARD)
    hud_scale_row.pack(fill="x", pady=(12, 0))
    tk.Label(hud_scale_row, text="Масштаб HUD (0.6–1.8)", bg=CARD, fg=TEXT,
             font=body_font).pack(side="left")
    ttk.Entry(hud_scale_row, textvariable=hud_scale_var, width=8, style="Card.TEntry").pack(side="right")

    camera_section = make_section(hud_grid, "Камера", 1, 0)
    resolution_var = tk.StringVar(value=f"{cfg.frame_width}×{cfg.frame_height}")
    hands_var = tk.StringVar(value=str(cfg.max_hands))
    tk.Label(camera_section, text="Разрешение предпросмотра", bg=CARD, fg=TEXT,
             font=body_font).pack(anchor="w")
    ttk.Combobox(camera_section, textvariable=resolution_var, state="readonly",
                 values=("640×480", "960×540", "1280×720", "1600×900", "1920×1080"), width=16).pack(anchor="w", pady=(4, 10))
    tk.Label(camera_section, text="Максимум рук: 1 или 2", bg=CARD, fg=TEXT,
             font=body_font).pack(anchor="w")
    ttk.Combobox(camera_section, textvariable=hands_var, state="readonly",
                 values=("1", "2"), width=8).pack(anchor="w", pady=(4, 0))

    detect_section = make_section(hud_grid, "Распознавание и сглаживание", 1, 1)
    detection_var = tk.StringVar(value=f"{cfg.detection_confidence:g}")
    tracking_var = tk.StringVar(value=f"{cfg.tracking_confidence:g}")
    smooth_window_var = tk.StringVar(value=str(cfg.smoothing_window))
    smooth_votes_var = tk.StringVar(value=str(cfg.smoothing_votes))
    detect_rows = (
        ("Порог обнаружения (0.05–0.99)", detection_var),
        ("Порог трекинга (0.05–0.99)", tracking_var),
        ("Окно сглаживания (1–15 кадров)", smooth_window_var),
        ("Минимум совпадений (1–окно)", smooth_votes_var),
    )
    for label, variable in detect_rows:
        line = tk.Frame(detect_section, bg=CARD)
        line.pack(fill="x", pady=4)
        tk.Label(line, text=label, bg=CARD, fg=TEXT, font=small_font).pack(side="left")
        ttk.Entry(line, textvariable=variable, width=8, style="Card.TEntry").pack(side="right")

    # -------------------------- Вкладка «Клавиши» --------------------------- #
    tab_keys = ttk.Frame(notebook, style="Card.TFrame", padding=(18, 14))
    notebook.add(tab_keys, text="Горячие клавиши")
    key_vars = {
        "hotkey_pause": tk.StringVar(value=cfg.hotkey_pause),
        "hotkey_enter": tk.StringVar(value=cfg.hotkey_enter),
        "hotkey_legend": tk.StringVar(value=cfg.hotkey_legend),
        "hotkey_quit": tk.StringVar(value=cfg.hotkey_quit),
    }
    key_labels = (
        ("Пауза / продолжить", "hotkey_pause"),
        ("Enter вкл / выкл", "hotkey_enter"),
        ("Показать / скрыть легенду", "hotkey_legend"),
        ("Закрыть предпросмотр", "hotkey_quit"),
    )
    key_card = make_section(tab_keys, "Назначение клавиш", 0, 0)
    tk.Label(key_card, text="Укажите по одной латинской букве или цифре на действие. Клавиши должны отличаться.",
             bg=CARD, fg=MUTED, font=body_font, wraplength=750, justify="left").pack(anchor="w", pady=(0, 14))
    for label, key in key_labels:
        line = tk.Frame(key_card, bg=CARD)
        line.pack(fill="x", pady=5)
        tk.Label(line, text=label, bg=CARD, fg=TEXT, font=body_font).pack(side="left")
        ttk.Entry(line, textvariable=key_vars[key], width=8, style="Card.TEntry").pack(side="right")

    # ---------------------------- Вкладка «Журнал» -------------------------- #
    tab_history = ttk.Frame(notebook, style="Card.TFrame", padding=(18, 14))
    notebook.add(tab_history, text="Журнал")
    history_head = tk.Frame(tab_history, bg=CARD)
    history_head.pack(fill="x", pady=(0, 8))
    tk.Label(history_head, text="Последние отправленные фразы", bg=CARD, fg=TEXT,
             font=("Segoe UI", 10, "bold")).pack(side="left")
    history_clear = ttk.Button(history_head, text="Очистить журнал")
    history_clear.pack(side="right")
    history_refresh = ttk.Button(history_head, text="Обновить")
    history_refresh.pack(side="right", padx=(0, 6))
    history_text = tk.Text(tab_history, wrap="word", relief="flat", bg=SURFACE, fg=TEXT,
                           font=small_font, padx=10, pady=8, height=12, cursor="arrow")
    history_text.pack(fill="both", expand=True)

    def refresh_history_view() -> None:
        items = read_history(100)
        history_text.configure(state="normal")
        history_text.delete("1.0", "end")
        if not items:
            history_text.insert("1.0", "Журнал пуст — отправленные фразы появятся здесь.")
        else:
            for item in items:
                gesture = str(item.get("gesture", ""))
                gesture_name = GESTURE_INFO.get(gesture, {}).get("name", gesture)
                history_text.insert("end",
                    f"{item.get('ts', '—')}  ·  {item.get('profile', '—')}  ·  "
                    f"{gesture_name} → {item.get('phrase', '')}\n")
        history_text.configure(state="disabled")

    def on_clear_history() -> None:
        if messagebox.askyesno(APP_NAME, "Очистить журнал отправленных фраз?", parent=root):
            clear_history()
            refresh_history_view()

    history_refresh.configure(command=refresh_history_view)
    history_clear.configure(command=on_clear_history)
    refresh_history_view()
    notebook.bind("<<NotebookTabChanged>>", lambda _event: refresh_history_view())

    # ---------------------------- Вкладка «Справка» ------------------------- #
    tab_help = ttk.Frame(notebook, style="Card.TFrame", padding=(18, 14))
    notebook.add(tab_help, text="Справка")
    help_text = tk.Text(tab_help, wrap="word", relief="flat", bg=CARD, fg=TEXT,
                        font=body_font, padx=2, pady=2, height=10, cursor="arrow")
    help_text.pack(fill="both", expand=True)
    help_text.insert("1.0", (
        f"{APP_NAME} {VERSION}\n\n"
        "Как пользоваться:\n"
        "1. Выберите профиль или создайте новый на панели «Профиль фраз».\n"
        "2. На вкладке «Жесты и сообщения» включите жесты и впишите свои фразы.\n"
        "3. Нажмите «Запустить», откройте чат и кликните в поле ввода.\n"
        "4. Покажите жест и подержите его ~0.35 с — текст вставится в активное окно.\n"
        "5. Профили можно дублировать, импортировать и экспортировать в JSON.\n\n"
        "Горячие клавиши в окне предпросмотра:\n"
        f"  {cfg.hotkey_pause.upper()} — пауза/продолжить отправку\n"
        f"  {cfg.hotkey_enter.upper()} — включить/выключить нажатие Enter\n"
        f"  {cfg.hotkey_legend.upper()} — показать/скрыть легенду жестов\n"
        f"  {cfg.hotkey_quit.upper()} или Esc — выход\n\n"
        "Горячие клавиши меню:\n"
        "  Ctrl+S — сохранить настройки\n"
        "  F5 — сохранить и запустить\n"
        "  Ctrl+0 — сбросить к значениям по умолчанию\n"
        "  Esc — выйти без запуска\n\n"
        "Подсказки:\n"
        "  • Пустой текст означает, что жест выключен.\n"
        "  • «Безопасный режим» удобен для проверки: жесты распознаются, но клавиши не нажимаются.\n"
        "  • Настройки сохраняются в файл рядом со скриптом и применяются при следующем запуске.\n"
        f"  • Файл настроек: {config_path()}\n"
    ))
    help_text.configure(state="disabled")

    # ------------------------------ Статус и кнопки ------------------------- #
    status_var = tk.StringVar(value="")

    def set_status(message: str, error: bool = False) -> None:
        status_var.set(message)
        status_label.configure(fg=DANGER if error else ACCENT)
        if error:
            root.bell()

    def refresh_appearance(*_args) -> None:
        """Живое применение палитры, Liquid Glass-тонирования и акцентного цвета."""
        old_palette = dict(current_palette)
        preview_cfg = replace(cfg)
        preview_cfg.theme = theme_labels.get(theme_var.get(), "liquid_light")
        preview_cfg.accent = accent_labels.get(accent_var.get(), "emerald")
        preview_cfg.custom_accent = custom_accent_var.get()
        preview_cfg.glass_intensity = int(glass_var.get())
        current_palette.clear()
        current_palette.update(resolve_ui_palette(preview_cfg))
        set_menu_palette(current_palette)
        root.configure(bg=BG)
        style.configure(".", font=body_font, background=CARD, foreground=TEXT)
        style.configure("Card.TFrame", background=CARD)
        style.configure("Outer.TFrame", background=BG)
        style.configure("Card.TLabel", background=CARD, foreground=TEXT)
        style.configure("Muted.TLabel", background=CARD, foreground=MUTED)
        style.configure("Outer.TLabel", background=BG, foreground=TEXT)
        style.configure("Title.TLabel", background=BG, foreground=TEXT)
        style.configure("Subtitle.TLabel", background=BG, foreground=MUTED)
        style.configure("Card.TCheckbutton", background=CARD, foreground=TEXT)
        style.map("Card.TCheckbutton", background=[("active", CARD)])
        style.configure("Card.TEntry", fieldbackground=current_palette["input"], foreground=TEXT)
        style.configure("TSeparator", background=BORDER)
        style.configure("Card.TLabelframe", background=CARD, bordercolor=BORDER)
        style.configure("Card.TLabelframe.Label", background=CARD, foreground=ACCENT)
        style.configure("Accent.TButton", background=ACCENT, foreground="#ffffff")
        style.map("Accent.TButton", background=[("active", ACCENT_HOVER), ("pressed", ACCENT_HOVER)])
        style.configure("TButton", background=CARD, foreground=TEXT,
                        bordercolor=BORDER, lightcolor=CARD, darkcolor=BORDER)
        style.map("TButton", background=[("active", SURFACE), ("pressed", SURFACE)],
                  foreground=[("disabled", MUTED)])
        style.configure("TCombobox", fieldbackground=current_palette["input"],
                        background=CARD, foreground=TEXT, arrowcolor=ACCENT,
                        bordercolor=BORDER, lightcolor=CARD, darkcolor=BORDER)
        style.map("TCombobox", fieldbackground=[("readonly", current_palette["input"])],
                  foreground=[("readonly", TEXT)], selectbackground=[("readonly", SURFACE)],
                  selectforeground=[("readonly", TEXT)])
        style.configure("TNotebook", background=BG)
        style.map("TNotebook.Tab", background=[("selected", CARD)], foreground=[("selected", ACCENT)])
        color_map = {
            old_palette.get("bg"): BG,
            old_palette.get("card"): CARD,
            old_palette.get("surface"): SURFACE,
            old_palette.get("text"): TEXT,
            old_palette.get("muted"): MUTED,
            old_palette.get("border"): BORDER,
            old_palette.get("accent"): ACCENT,
            old_palette.get("accent_hover"): ACCENT_HOVER,
        }
        color_map.pop(None, None)

        def recolor(widget):
            updates = {}
            for option in ("bg", "background", "fg", "foreground", "highlightbackground",
                           "insertbackground", "troughcolor"):
                try:
                    value = widget.cget(option)
                except Exception:
                    continue
                if value in color_map:
                    updates[option] = color_map[value]
            if updates:
                try:
                    widget.configure(**updates)
                except Exception:
                    pass
            try:
                children = widget.winfo_children()
            except Exception:
                children = []
            for child in children:
                recolor(child)

        recolor(root)
        glass_value_label.configure(text=f"{glass_var.get()}%", bg=CARD, fg=ACCENT)
        opacity_value_label.configure(text=f"{window_opacity_var.get()}%", bg=CARD, fg=ACCENT)
        custom_color_label.configure(text=custom_accent_var.get(), bg=CARD, fg=custom_accent_var.get())
        set_status(f"Предпросмотр: {THEME_PRESETS[preview_cfg.theme]['name']} · {ACCENT_PRESETS[preview_cfg.accent][0]}")

    def apply_window_opacity(value) -> None:
        amount = int(float(value))
        opacity_value_label.configure(text=f"{amount}%")
        try:
            root.attributes("-alpha", amount / 100.0)
        except Exception:
            set_status("Прозрачность окна не поддерживается этой системой.", error=True)

    def on_choose_accent() -> None:
        selected = colorchooser.askcolor(color=custom_accent_var.get(), parent=root,
                                         title="Выберите акцентный цвет")
        if selected and selected[1]:
            custom_accent_var.set(selected[1].lower())
            accent_var.set(ACCENT_PRESETS["custom"][0])
            refresh_appearance()

    theme_combo.bind("<<ComboboxSelected>>", refresh_appearance)
    accent_combo.bind("<<ComboboxSelected>>", refresh_appearance)
    custom_color_button.configure(command=on_choose_accent)

    def row_phrases() -> dict[str, str]:
        return {
            gesture: (phrase.get().strip() if enabled.get() else "")
            for gesture, enabled, phrase, _entry in rows
        }

    def load_phrases(phrases: dict[str, str]) -> None:
        clean = _clean_phrase_map(phrases)
        for gesture, enabled, phrase, entry in rows:
            phrase.set(clean.get(gesture, ""))
            enabled.set(bool(clean.get(gesture, "").strip()))
            entry.configure(state="normal" if enabled.get() else "disabled")

    def refresh_profile_list() -> None:
        profile_combo["values"] = list(profiles_data)
        profile_var.set(selected_profile["name"])

    def on_profile_selected(_event=None) -> None:
        target = profile_var.get()
        if not target or target == selected_profile["name"] or target not in profiles_data:
            return
        profiles_data[selected_profile["name"]] = _clean_phrase_map(row_phrases())
        selected_profile["name"] = target
        load_phrases(profiles_data[target])
        set_status(f"Профиль «{target}» загружен. Не забудьте сохранить изменения.")

    def ask_profile_name(prompt: str) -> str | None:
        value = simpledialog.askstring("Профиль фраз", prompt, parent=root)
        if value is None:
            return None
        name = " ".join(value.strip().split())
        if not name:
            set_status("Название профиля не может быть пустым.", error=True)
            return None
        if len(name) > 40:
            set_status("Название профиля должно быть не длиннее 40 символов.", error=True)
            return None
        if name in profiles_data:
            set_status(f"Профиль «{name}» уже существует.", error=True)
            return None
        return name

    def on_new_profile() -> None:
        name = ask_profile_name("Название нового профиля:")
        if not name:
            return
        profiles_data[selected_profile["name"]] = _clean_phrase_map(row_phrases())
        profiles_data[name] = dict(DEFAULT_PHRASES)
        selected_profile["name"] = name
        load_phrases(profiles_data[name])
        refresh_profile_list()
        set_status(f"Создан профиль «{name}». Измените фразы и нажмите «Сохранить».")

    def on_duplicate_profile() -> None:
        name = ask_profile_name("Название копии текущего профиля:")
        if not name:
            return
        profiles_data[selected_profile["name"]] = _clean_phrase_map(row_phrases())
        profiles_data[name] = dict(profiles_data[selected_profile["name"]])
        selected_profile["name"] = name
        load_phrases(profiles_data[name])
        refresh_profile_list()
        set_status(f"Профиль скопирован в «{name}».")

    def on_delete_profile() -> None:
        name = selected_profile["name"]
        if len(profiles_data) <= 1:
            set_status("Нельзя удалить последний профиль.", error=True)
            return
        if not messagebox.askyesno("Удалить профиль", f"Удалить профиль «{name}»?", parent=root):
            return
        del profiles_data[name]
        selected_profile["name"] = next(iter(profiles_data))
        load_phrases(profiles_data[selected_profile["name"]])
        refresh_profile_list()
        set_status(f"Профиль «{name}» удалён. Сохраните изменения.")

    def on_export_profile() -> None:
        name = selected_profile["name"]
        path = filedialog.asksaveasfilename(
            parent=root, title="Экспорт профиля", defaultextension=".json",
            initialfile=f"{name}.json", filetypes=(("JSON", "*.json"), ("Все файлы", "*.*")),
        )
        if not path:
            return
        payload = profile_export_data(name, row_phrases())
        try:
            Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as exc:
            set_status(f"Не удалось экспортировать профиль: {exc}", error=True)
            return
        set_status(f"Профиль экспортирован: {path}")

    def on_import_profile() -> None:
        path = filedialog.askopenfilename(
            parent=root, title="Импорт профиля", filetypes=(("JSON", "*.json"), ("Все файлы", "*.*")),
        )
        if not path:
            return
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            imported_name, imported_phrases = profile_import_data(payload, Path(path).stem)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            set_status(f"Не удалось импортировать профиль: {exc}", error=True)
            return

        base_name = imported_name
        suffix = 2
        while imported_name in profiles_data:
            tail = f" ({suffix})"
            imported_name = base_name[:max(1, 40 - len(tail))] + tail
            suffix += 1
        profiles_data[selected_profile["name"]] = _clean_phrase_map(row_phrases())
        profiles_data[imported_name] = imported_phrases
        selected_profile["name"] = imported_name
        load_phrases(profiles_data[imported_name])
        refresh_profile_list()
        set_status(f"Импортирован профиль «{imported_name}». Нажмите «Сохранить».")

    profile_combo.bind("<<ComboboxSelected>>", on_profile_selected)
    new_profile_button.configure(command=on_new_profile)
    duplicate_profile_button.configure(command=on_duplicate_profile)
    import_profile_button.configure(command=on_import_profile)
    export_profile_button.configure(command=on_export_profile)
    delete_profile_button.configure(command=on_delete_profile)

    def collect() -> tuple[Config | None, str | None]:
        values, error = validate_settings(camera_var.get(), cooldown_var.get(),
                                          hold_var.get(), confidence_var.get())
        if error:
            return None, error

        def parse_extra(raw, label: str, low: float, high: float, integer: bool = False):
            text_value = str(raw).strip().replace(",", ".")
            try:
                parsed = int(text_value) if integer else float(text_value)
            except (TypeError, ValueError):
                raise ValueError(f"Поле «{label}»: введите {'целое число' if integer else 'число'}.")
            if not math.isfinite(float(parsed)) or not low <= parsed <= high:
                raise ValueError(f"Поле «{label}»: допустимо от {low} до {high}.")
            return parsed

        try:
            ui_scale = parse_extra(ui_scale_var.get(), "Масштаб интерфейса", 0.75, 1.5)
            hud_scale = parse_extra(hud_scale_var.get(), "Масштаб HUD", 0.6, 1.8)
            detection_confidence = parse_extra(detection_var.get(), "Порог обнаружения", 0.05, 0.99)
            tracking_confidence = parse_extra(tracking_var.get(), "Порог трекинга", 0.05, 0.99)
            common_confidence = float(values["confidence"])
            if (common_confidence != cfg.confidence
                    and float(detection_confidence) == cfg.detection_confidence
                    and float(tracking_confidence) == cfg.tracking_confidence):
                detection_confidence = tracking_confidence = common_confidence
            smoothing_window = parse_extra(smooth_window_var.get(), "Окно сглаживания", 1, 15, True)
            smoothing_votes = parse_extra(smooth_votes_var.get(), "Минимум совпадений", 1, smoothing_window, True)
        except ValueError as exc:
            return None, str(exc)

        hotkeys = {key: var.get().strip().lower() for key, var in key_vars.items()}
        if any(len(value) != 1 or not value.isascii() or not value.isalnum()
               for value in hotkeys.values()):
            return None, "Горячие клавиши должны состоять из одной латинской буквы или цифры."
        if len(set(hotkeys.values())) != len(hotkeys):
            return None, "Для каждого действия назначьте отдельную горячую клавишу."
        custom_color = custom_accent_var.get().strip()
        if len(custom_color) != 7 or not custom_color.startswith("#"):
            return None, "Свой акцентный цвет должен быть в формате #RRGGBB."
        try:
            int(custom_color[1:], 16)
        except ValueError:
            return None, "Свой акцентный цвет должен быть в формате #RRGGBB."
        try:
            resolution = resolution_var.get().lower().replace("х", "x").replace("×", "x")
            frame_width, frame_height = (int(part) for part in resolution.split("x", 1))
        except (ValueError, AttributeError):
            return None, "Выберите корректное разрешение камеры."

        for gesture, enabled, phrase, _entry in rows:
            if enabled.get() and not phrase.get().strip():
                name = GESTURE_INFO[gesture]["name"]
                return None, f"У жеста «{name}» стоит галочка, но сообщение пустое."
        result = replace(cfg)
        result.phrases = row_phrases()
        profiles_data[selected_profile["name"]] = _clean_phrase_map(result.phrases)
        result.profiles = {
            name: _clean_phrase_map(phrases)
            for name, phrases in profiles_data.items()
        }
        result.active_profile = selected_profile["name"]
        assert values is not None
        result.camera_index = int(values["camera_index"])
        result.cooldown = float(values["cooldown"])
        result.hold = float(values["hold"])
        result.confidence = float(values["confidence"])
        result.detection_confidence = float(detection_confidence)
        result.tracking_confidence = float(tracking_confidence)
        result.smoothing_window = int(smoothing_window)
        result.smoothing_votes = int(smoothing_votes)
        result.max_hands = int(hands_var.get())
        result.frame_width = frame_width
        result.frame_height = frame_height
        result.theme = theme_labels.get(theme_var.get(), "liquid_light")
        result.accent = accent_labels.get(accent_var.get(), "emerald")
        result.custom_accent = custom_color.lower()
        result.glass_intensity = int(glass_var.get())
        result.ui_scale = float(ui_scale)
        result.compact_ui = compact_var.get()
        result.window_opacity = int(window_opacity_var.get())
        result.hud_opacity = int(hud_opacity_var.get())
        result.hud_scale = float(hud_scale)
        result.show_fps = show_fps_var.get()
        result.show_skeleton = show_skeleton_var.get()
        result.show_legend_default = show_legend_var.get()
        result.show_status_bar = show_status_var.get()
        result.show_gesture_card = show_card_var.get()
        result.preview_mirror = mirror_var.get()
        result.hotkey_pause = hotkeys["hotkey_pause"]
        result.hotkey_enter = hotkeys["hotkey_enter"]
        result.hotkey_legend = hotkeys["hotkey_legend"]
        result.hotkey_quit = hotkeys["hotkey_quit"]
        result.auto_enter = enter_var.get()
        result.restore_clipboard = clip_var.get()
        result.preview = preview_var.get()
        result.sound = sound_var.get()
        result.dry_run = dry_var.get()
        return result, None

    def on_save() -> None:
        result, error = collect()
        if error:
            set_status(error, error=True)
            return
        save_config(result)
        count = len(enabled_phrases(result))
        set_status(f"Сохранено: {config_path()}  ·  включено жестов: {count}")

    def on_reset() -> None:
        for gesture, enabled, phrase, entry in rows:
            phrase.set(DEFAULT_PHRASES.get(gesture, ""))
            enabled.set(bool(DEFAULT_PHRASES.get(gesture, "").strip()))
            entry.configure(state="normal" if enabled.get() else "disabled")
        camera_var.set("0")
        cooldown_var.set("3")
        hold_var.set("0.35")
        confidence_var.set("0.6")
        enter_var.set(True)
        clip_var.set(True)
        preview_var.set(True)
        sound_var.set(False)
        dry_var.set(False)
        theme_var.set(THEME_PRESETS["liquid_light"]["name"])
        accent_var.set(ACCENT_PRESETS["emerald"][0])
        custom_accent_var.set("#267457")
        glass_var.set(72)
        ui_scale_var.set("1.0")
        compact_var.set(False)
        window_opacity_var.set(100)
        hud_opacity_var.set(92)
        hud_scale_var.set("1.0")
        show_status_var.set(True)
        show_card_var.set(True)
        show_fps_var.set(True)
        show_legend_var.set(True)
        show_skeleton_var.set(True)
        mirror_var.set(True)
        resolution_var.set("960×540")
        hands_var.set("2")
        detection_var.set("0.6")
        tracking_var.set("0.6")
        smooth_window_var.set("5")
        smooth_votes_var.set("3")
        for key, default in (("hotkey_pause", "p"), ("hotkey_enter", "e"),
                             ("hotkey_legend", "h"), ("hotkey_quit", "q")):
            key_vars[key].set(default)
        refresh_appearance()
        apply_window_opacity(100)
        set_status("Все настройки и внешний вид сброшены к значениям по умолчанию.")

    chosen: dict[str, Config | None] = {"cfg": None}

    def on_start() -> None:
        result, error = collect()
        if error:
            set_status(error, error=True)
            return
        assert result is not None
        if not enabled_phrases(result):
            if not messagebox.askyesno(
                APP_NAME,
                "Ни один жест не включён — отправлять будет нечего.\nВсё равно запустить?",
                parent=root,
            ):
                return
        save_config(result)
        chosen["cfg"] = result
        root.destroy()

    def on_close() -> None:
        chosen["cfg"] = None
        root.destroy()

    buttons = tk.Frame(outer, bg=BG)
    buttons.pack(fill="x", pady=(12, 4))
    ttk.Button(buttons, text="По умолчанию", command=on_reset).pack(side="left")
    ttk.Button(buttons, text="Выход", command=on_close).pack(side="right")
    ttk.Button(buttons, text="Сохранить", command=on_save).pack(side="right", padx=(0, 8))
    ttk.Button(buttons, text="▶ Запустить", style="Accent.TButton",
               command=on_start).pack(side="right", padx=(0, 8))

    footer = tk.Frame(outer, bg=BG)
    footer.pack(fill="x")
    tk.Label(footer, text="Ctrl+S — сохранить · F5 — запустить · Ctrl+0 — по умолчанию",
             bg=BG, fg=MUTED, font=small_font).pack(side="right")
    status_label = tk.Label(footer, textvariable=status_var, bg=BG, fg=ACCENT,
                            font=small_font, anchor="w")
    status_label.pack(side="left", fill="x", expand=True)

    set_status(f"Настройки: {config_path().name}")

    root.bind("<Control-s>", lambda _e: on_save())
    root.bind("<Control-S>", lambda _e: on_save())
    root.bind("<F5>", lambda _e: on_start())
    root.bind("<Control-0>", lambda _e: on_reset())
    root.bind("<Escape>", lambda _e: on_close())

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()
    return chosen["cfg"]


# --------------------------------------------------------------------------- #
#                                  Запуск                                      #
# --------------------------------------------------------------------------- #

def parse_args(argv: Sequence[str] | None = None, base: Config | None = None) -> Config:
    base = base or Config()
    parser = argparse.ArgumentParser(
        description=f"{APP_NAME} — управление чатом жестами руки через веб-камеру.")
    parser.add_argument("--version", action="version", version=f"{APP_NAME} {VERSION}")
    parser.add_argument("--camera", type=int, default=None, help="номер камеры (по умолчанию 0)")
    parser.add_argument("--model", default=None, help="путь к hand_landmarker.task")
    parser.add_argument("--cooldown", type=float, default=None, help="пауза между сообщениями, сек")
    parser.add_argument("--hold", type=float, default=None, help="сколько держать жест, чтобы сработал")
    parser.add_argument("--confidence", type=float, default=None, help="порог детекции MediaPipe 0..1")
    parser.add_argument("--profile", default=None, help="имя профиля фраз из hand_chat_config.json")
    parser.add_argument("--no-enter", action="store_true", help="не нажимать Enter после вставки")
    parser.add_argument("--no-restore-clipboard", action="store_true", help="не восстанавливать буфер обмена")
    parser.add_argument("--dry-run", action="store_true", help="не отправлять, только печатать в консоль")
    parser.add_argument("--no-preview", action="store_true", help="без окна предпросмотра (только консоль)")
    parser.add_argument("--sound", action="store_true", help="звуковой сигнал при отправке")
    parser.add_argument("--exit-after", type=float, default=None, help="выйти через N секунд")
    parser.add_argument("--no-menu", action="store_true", help="не показывать меню настроек")
    ns = parser.parse_args(argv)

    cfg = replace(base)
    cfg.phrases = dict(base.phrases)
    cfg.profiles = {name: dict(phrases) for name, phrases in base.profiles.items()}
    if ns.profile is not None:
        if ns.profile not in cfg.profiles:
            parser.error(f"профиль «{ns.profile}» не найден; доступные: {', '.join(profile_names(cfg))}")
        apply_profile(cfg, ns.profile)
    if ns.camera is not None:
        cfg.camera_index = max(0, ns.camera)
    if ns.model is not None:
        cfg.model_path = ns.model
    if ns.cooldown is not None:
        cfg.cooldown = max(0.0, ns.cooldown)
    if ns.hold is not None:
        cfg.hold = max(0.0, ns.hold)
    if ns.confidence is not None:
        cfg.confidence = min(0.95, max(0.05, ns.confidence))
        cfg.detection_confidence = cfg.confidence
        cfg.tracking_confidence = cfg.confidence
    if ns.no_enter:
        cfg.auto_enter = False
    if ns.no_restore_clipboard:
        cfg.restore_clipboard = False
    if ns.dry_run:
        cfg.dry_run = True
    if ns.no_preview:
        cfg.preview = False
    if ns.sound:
        cfg.sound = True
    if ns.exit_after is not None:
        cfg.exit_after = ns.exit_after
    return cfg


def build_detector(cfg: Config, model_path: Path):
    options = vision.HandLandmarkerOptions(
        base_options=mp_tasks_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=cfg.max_hands,
        min_hand_detection_confidence=cfg.detection_confidence,
        min_hand_presence_confidence=cfg.detection_confidence,
        min_tracking_confidence=cfg.tracking_confidence,
    )
    return vision.HandLandmarker.create_from_options(options)


def run_camera_loop(cfg: Config) -> int:
    try:
        model_path = ensure_model(cfg.model_path)
    except RuntimeError as exc:
        print(exc)
        return 1
    detector = build_detector(cfg, model_path)

    try:
        cap = open_camera(cfg.camera_index, cfg.frame_width, cfg.frame_height)
    except RuntimeError as exc:
        detector.close()
        print(exc)
        return 1

    tracker = GestureTracker(cfg.hold, cfg.cooldown)
    smoother = GestureSmoother(cfg.smoothing_window, cfg.smoothing_votes)
    sender = ChatSender(cfg)
    renderer = HudRenderer()

    active = enabled_phrases(cfg)
    print(f"Профиль фраз: {cfg.active_profile}")
    print(f"Запущено! Открой чат, кликни в строку ввода и покажи жест (держи ~{cfg.hold:0.2f} с):")
    for gesture, phrase in active.items():
        print(f"  {GESTURE_INFO[gesture]['name']:<24} -> {phrase}")
    if not active:
        print("  (ни один жест не включён — включите их в меню)")
    print(f"Клавиши: {cfg.hotkey_pause.upper()} — пауза, {cfg.hotkey_enter.upper()} — Enter, "
          f"{cfg.hotkey_legend.upper()} — легенда, {cfg.hotkey_quit.upper()}/Esc — выход")

    started = time.monotonic()
    prev_frame_time = started
    fps = 0.0
    paused = False
    show_legend = cfg.show_legend_default
    held_gesture: str | None = None
    progress = 0.0
    cooldown_left = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Кадр с камеры не получен — камера отключилась?")
                break

            if cfg.preview_mirror:
                frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.monotonic() - started) * 1000)
            result = detector.detect_for_video(mp_image, timestamp_ms)

            frame_gesture: str | None = None
            if result.hand_landmarks:
                for landmarks in result.hand_landmarks:
                    pts = landmarks_to_points(landmarks, w, h)
                    gesture = classify_gesture(pts)
                    if cfg.show_skeleton:
                        draw_hand(frame, pts, gesture, cfg)
                    if gesture and frame_gesture is None:
                        frame_gesture = gesture

            frame_gesture = smoother.update(frame_gesture)
            now = time.monotonic()
            if not paused:
                fired, progress, cooldown_left = tracker.update(frame_gesture, now)
                held_gesture = frame_gesture
                if fired and fired in active:
                    phrase = active[fired]
                    sender.send(phrase)
                    if not cfg.dry_run:
                        record_history(cfg, fired, phrase)
                    if cfg.sound:
                        play_notify()
                    print(f"Отправлено [{GESTURE_INFO[fired]['name']}]: {phrase}")
            else:
                held_gesture, progress, cooldown_left = None, 0.0, 0.0

            frame_time = time.monotonic()
            dt = frame_time - prev_frame_time
            prev_frame_time = frame_time
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

            if cfg.preview:
                draw_hud(frame, cfg, HudState(
                    fps=fps, paused=paused, gesture=held_gesture,
                    progress=progress, cooldown_left=cooldown_left,
                    show_legend=show_legend,
                ), renderer)
                cv2.imshow("Hand Chat Controller — Q: выход", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord(cfg.hotkey_quit), ord(cfg.hotkey_quit.upper()), 27):
                    break
                if key in (ord(cfg.hotkey_pause), ord(cfg.hotkey_pause.upper())):
                    paused = not paused
                    smoother.reset()
                    tracker.candidate = None
                    print("Пауза" if paused else "Продолжаем")
                elif key in (ord(cfg.hotkey_enter), ord(cfg.hotkey_enter.upper())):
                    cfg.auto_enter = not cfg.auto_enter
                    print("Enter:", "вкл" if cfg.auto_enter else "выкл")
                elif key in (ord(cfg.hotkey_legend), ord(cfg.hotkey_legend.upper())):
                    show_legend = not show_legend
            else:
                try:
                    time.sleep(0.01)
                except KeyboardInterrupt:
                    break

            if cfg.exit_after is not None and (now - started) >= cfg.exit_after:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if cfg.preview:
            cv2.destroyAllWindows()
        detector.close()

    return 0


def enable_high_dpi() -> None:
    """Чтобы окно меню не было размытым на мониторах с масштабированием Windows."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # type: ignore[attr-defined]
    except Exception:
        try:
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()  # type: ignore[attr-defined]
        except Exception:
            pass


def main(argv: Sequence[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass
    enable_high_dpi()
    # Если курсор ушёл в угол экрана — аварийно выходим (страховка при вставке)
    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.02

    args = list(sys.argv[1:] if argv is None else argv)
    show_menu = not args  # без аргументов — открываем меню
    if "--menu" in args:
        show_menu = True
        args.remove("--menu")
    if "--no-menu" in args:
        show_menu = False
        args.remove("--no-menu")

    cfg = parse_args(args, base=load_config())
    if show_menu:
        chosen = run_menu(cfg)
        if chosen is None:
            return 0
        cfg = chosen
    return run_camera_loop(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
