"""Hand Chat Controller 3.0 — отправка сообщений в активный чат жестами руки.

Возможности:
  * меню на русском: привязка любого жеста к своему сообщению, включение и
    выключение жестов, настройки камеры, задержек и безопасного режима;
  * распознавание пальцев по углам суставов (работает при наклоне/повороте руки);
  * масштабонезависимый щипок (сравнивается с размером ладони, а не с пикселями);
  * сглаживание распознавания по нескольким кадрам — меньше случайных срабатываний;
  * жест срабатывает только после удержания, у каждого жеста свой кулдаун;
  * русский HUD (кириллица через Pillow): текущий жест, текст, прогресс удержания,
    кулдаун, FPS, легенда, пауза;
  * горячие клавиши в окне предпросмотра: P — пауза, E — вкл/выкл Enter,
    H — легенда, Q/Esc — выход;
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

# --------------------------------------------------------------------------- #
#                               Настройки                                      #
# --------------------------------------------------------------------------- #

APP_NAME = "Hand Chat Controller"
VERSION = "3.0.0"

GESTURE_ORDER: tuple[str, ...] = (
    "pinch", "middle", "thumbs_up", "thumbs_down", "victory", "rock", "shaka",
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
}

# Названия жестов для консоли и обратной совместимости.
GESTURE_NAMES_RU: dict[str, str] = {g: GESTURE_INFO[g]["name"] for g in GESTURE_ORDER}

DEFAULT_PHRASES: dict[str, str] = {
    "pinch": "Привет! Как дела?",
    "middle": "Нахуй сходи",
    "thumbs_up": "Ок, договорились",
    "thumbs_down": "Не, не пойдёт",
    "victory": "Победа!",
    "rock": "Рок!",
    "shaka": "Всё нормально!",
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
    phrases: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_PHRASES))


def enabled_phrases(cfg: Config) -> dict[str, str]:
    """Только включённые привязки: жест -> непустой текст сообщения."""
    return {g: p.strip() for g, p in cfg.phrases.items() if p.strip()}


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

    cfg.camera_index = int(_number_or(data, "camera_index", cfg.camera_index, 0, 99, integer=True))
    cfg.cooldown = float(_number_or(data, "cooldown", cfg.cooldown, 0.0, 60.0))
    cfg.hold = float(_number_or(data, "hold", cfg.hold, 0.0, 5.0))
    cfg.confidence = float(_number_or(data, "confidence", cfg.confidence, 0.05, 0.95))
    for key in ("auto_enter", "restore_clipboard", "dry_run", "preview", "sound"):
        value = data.get(key)
        if isinstance(value, bool):
            setattr(cfg, key, value)
    phrases = data.get("phrases")
    if isinstance(phrases, dict):
        for gesture in GESTURE_ORDER:
            if gesture in phrases:
                cfg.phrases[gesture] = str(phrases[gesture])
    return cfg


def save_config(cfg: Config, path: Path | None = None) -> Path:
    file = path or config_path()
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
        "phrases": {g: cfg.phrases.get(g, "") for g in GESTURE_ORDER},
    }
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(file.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(file)
    return file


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

    thumb = finger_extended(pts, FINGER_JOINTS["thumb"])
    index = finger_extended(pts, FINGER_JOINTS["index"])
    middle = finger_extended(pts, FINGER_JOINTS["middle"])
    ring = finger_extended(pts, FINGER_JOINTS["ring"])
    pinky = finger_extended(pts, FINGER_JOINTS["pinky"])

    # 1. Щипок: большой и указательный сведены (расстояние в долях ладони),
    #    а указательный при этом вытянут от ладони, а не сжат в кулак.
    if (_dist(pts[4], pts[8]) < 0.35 * palm
            and _dist(pts[0], pts[8]) > 1.15 * palm):
        return "pinch"

    # 2. Только средний палец поднят
    if middle and not index and not ring and not pinky:
        return "middle"

    # 3. Большой палец вверх / вниз, остальные сжаты
    if thumb and not (index or middle or ring or pinky):
        return "thumbs_up" if pts[4][1] < pts[2][1] else "thumbs_down"

    # 4. V / победа
    if index and middle and not ring and not pinky:
        return "victory"

    # 5. Рок (коза)
    if index and pinky and not middle and not ring:
        return "rock"

    # 6. Шака (большой + мизинец)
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

def draw_hand(frame, pts: Sequence[Point], gesture: str | None) -> None:
    for a, b in HAND_CONNECTIONS:
        if a < len(pts) and b < len(pts):
            cv2.line(frame, (int(pts[a][0]), int(pts[a][1])),
                     (int(pts[b][0]), int(pts[b][1])), COLOR_SKELETON, 2, cv2.LINE_AA)
    highlight: set[int] = set()
    for finger in GESTURE_FINGERS.get(gesture or "", ()):
        highlight.update(FINGER_JOINTS[finger])
    for idx, (x, y, _z) in enumerate(pts):
        color = COLOR_ACCENT if idx in highlight else COLOR_JOINTS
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
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)

        # Верхняя строка состояния
        draw.rectangle((0, 0, w, 46), fill=(17, 20, 26))
        self.text(draw, (16, 23), "Hand Chat", 20, (255, 255, 255), bold=True, anchor="lm")
        title_w = self.width(draw, "Hand Chat", 20)
        status = "ПАУЗА (P)" if state.paused else "АКТИВНО"
        status_color = (255, 176, 32) if state.paused else (86, 214, 110)
        self.text(draw, (16 + title_w + 14, 23), status, 16, status_color, bold=True, anchor="lm")
        right = (f"FPS {state.fps:4.1f}   Enter: {'вкл' if cfg.auto_enter else 'выкл'} (E)"
                 "   H — легенда   Q — выход")
        self.text(draw, (w - 16, 23), right, 14, (176, 182, 194), anchor="rm")

        # Плашка с текущим жестом и прогрессом удержания
        gesture = state.gesture
        if gesture:
            name = GESTURE_INFO.get(gesture, {}).get("name", gesture)
            phrase = cfg.phrases.get(gesture, "").strip()
            subtitle = phrase if phrase else "жест выключен"
            card_w = int(max(300, self.width(draw, name, 22), self.width(draw, subtitle, 15)) + 36)
            x0, y0, x1, y1 = 16, 60, 16 + card_w, 138
            draw.rounded_rectangle((x0, y0, x1, y1), radius=12, fill=(26, 30, 38),
                                   outline=(86, 214, 110) if phrase else (255, 176, 32), width=2)
            self.text(draw, (x0 + 16, y0 + 23), name, 22, (255, 255, 255), bold=True, anchor="lm")
            self.text(draw, (x0 + 16, y0 + 48), subtitle, 15, (190, 197, 210), anchor="lm")
            if state.progress < 1.0:
                bx0, by0, bx1, by1 = x0 + 16, y0 + 62, x1 - 16, y0 + 68
                draw.rounded_rectangle((bx0, by0, bx1, by1), radius=3, fill=(52, 58, 70))
                fill_x1 = bx0 + int((bx1 - bx0) * max(0.0, min(1.0, state.progress)))
                if fill_x1 > bx0:
                    draw.rounded_rectangle((bx0, by0, fill_x1, by1), radius=3, fill=(86, 214, 110))

        if state.cooldown_left > 0.05:
            self.text(draw, (20, 154), f"Пауза: {state.cooldown_left:0.1f} с", 15,
                      (255, 176, 32), anchor="lm")

        # Легенда включённых жестов
        if state.show_legend:
            entries = [(GESTURE_INFO.get(g, {}).get("name", g), p.strip())
                       for g, p in cfg.phrases.items() if p.strip()]
            if entries:
                line_h = 22
                box_w = int(max(self.width(draw, f"{n} — {p}", 14) for n, p in entries)) + 28
                box_h = 52 + line_h * len(entries)
                y0 = h - box_h - 12
                draw.rounded_rectangle((14, y0, 14 + box_w, y0 + box_h), radius=10,
                                       fill=(17, 20, 26))
                self.text(draw, (28, y0 + 10), "ЛЕГЕНДА ЖЕСТОВ", 12, (140, 147, 160),
                          bold=True, anchor="la")
                for i, (name, phrase) in enumerate(entries):
                    self.text(draw, (28, y0 + 34 + i * line_h), f"{name} — {phrase}", 14,
                              (235, 238, 245), anchor="la")

        frame[:] = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def draw_hud(frame, cfg: Config, state: HudState, renderer: HudRenderer | None = None) -> None:
    (renderer or HudRenderer()).draw(frame, cfg, state)


# --------------------------------------------------------------------------- #
#                             Меню (русский)                                   #
# --------------------------------------------------------------------------- #

BG = "#eef1f7"
CARD = "#ffffff"
TEXT = "#18212f"
MUTED = "#5d6b82"
ACCENT = "#1f7a3f"
ACCENT_HOVER = "#176132"
DANGER = "#c0392b"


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
    from tkinter import font as tkfont, messagebox, ttk

    root = tk.Tk()
    root.title(f"{APP_NAME} — привязка жестов к сообщениям")
    root.geometry("920x700")
    root.minsize(840, 640)
    root.configure(bg=BG)

    body_font = ("Segoe UI", 10)
    small_font = ("Segoe UI", 9)
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")

    style.configure(".", font=body_font, background=CARD, foreground=TEXT)
    style.configure("Card.TFrame", background=CARD)
    style.configure("Outer.TFrame", background=BG)
    style.configure("Card.TLabel", background=CARD, foreground=TEXT, font=body_font)
    style.configure("Muted.TLabel", background=CARD, foreground=MUTED, font=small_font)
    style.configure("Outer.TLabel", background=BG, foreground=TEXT, font=body_font)
    style.configure("Title.TLabel", background=BG, foreground=TEXT, font=("Segoe UI", 17, "bold"))
    style.configure("Subtitle.TLabel", background=BG, foreground=MUTED, font=body_font)
    style.configure("Card.TCheckbutton", background=CARD, foreground=TEXT, font=body_font)
    style.map("Card.TCheckbutton", background=[("active", CARD)])
    style.configure("Card.TEntry", fieldbackground="#f7f9fc", foreground=TEXT)
    style.configure("TSeparator", background="#e3e8f0")
    style.configure("Accent.TButton", background=ACCENT, foreground="#ffffff",
                    font=("Segoe UI", 10, "bold"), padding=(16, 8), borderwidth=0)
    style.map("Accent.TButton", background=[("active", ACCENT_HOVER), ("pressed", ACCENT_HOVER)],
              foreground=[("active", "#ffffff")])
    style.configure("TButton", padding=(12, 7))
    style.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(0, 0, 0, 0))
    style.configure("TNotebook.Tab", padding=(16, 8), font=body_font)
    style.map("TNotebook.Tab", background=[("selected", CARD)], foreground=[("selected", ACCENT)])

    outer = ttk.Frame(root, style="Outer.TFrame", padding=(18, 14, 18, 10))
    outer.pack(fill="both", expand=True)

    header = tk.Frame(outer, bg=BG)
    header.pack(fill="x", pady=(0, 10))
    tk.Label(header, text="Привязка жестов к сообщениям", bg=BG, fg=TEXT,
             font=("Segoe UI", 17, "bold")).pack(anchor="w")
    tk.Label(header, text="Включите нужные жесты и впишите текст, который они отправят в активный чат.",
             bg=BG, fg=MUTED, font=body_font).pack(anchor="w", pady=(2, 0))

    notebook = ttk.Notebook(outer)
    notebook.pack(fill="both", expand=True)

    # ---------------------------- Вкладка «Жесты» --------------------------- #
    tab_binds = ttk.Frame(notebook, style="Card.TFrame", padding=(16, 12))
    notebook.add(tab_binds, text="Жесты и сообщения")

    rows: list[tuple[str, tk.BooleanVar, tk.StringVar, ttk.Entry]] = []
    for i, gesture in enumerate(GESTURE_ORDER):
        info = GESTURE_INFO[gesture]
        enabled = tk.BooleanVar(value=bool(cfg.phrases.get(gesture, "").strip()))
        phrase = tk.StringVar(value=cfg.phrases.get(gesture, ""))

        row = tk.Frame(tab_binds, bg=CARD)
        row.pack(fill="x", pady=5)

        check = ttk.Checkbutton(row, variable=enabled, style="Card.TCheckbutton")
        check.pack(side="left", anchor="n", pady=(2, 0))

        text_col = tk.Frame(row, bg=CARD, width=270, height=42)
        text_col.pack(side="left", fill="y", padx=(2, 12))
        text_col.pack_propagate(False)
        tk.Label(text_col, text=info["name"], bg=CARD, fg=TEXT,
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

        if i < len(GESTURE_ORDER) - 1:
            ttk.Separator(tab_binds).pack(fill="x", pady=(2, 2))

    # --------------------------- Вкладка «Настройки» ------------------------ #
    tab_settings = ttk.Frame(notebook, style="Card.TFrame", padding=(18, 14))
    notebook.add(tab_settings, text="Настройки")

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
        ("Порог распознавания", confidence_var, "0.05–0.95; выше — строже, ниже — чувствительнее"),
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

    # ---------------------------- Вкладка «Справка» ------------------------- #
    tab_help = ttk.Frame(notebook, style="Card.TFrame", padding=(18, 14))
    notebook.add(tab_help, text="Справка")
    help_text = tk.Text(tab_help, wrap="word", relief="flat", bg=CARD, fg=TEXT,
                        font=body_font, padx=2, pady=2, height=10, cursor="arrow")
    help_text.pack(fill="both", expand=True)
    help_text.insert("1.0", (
        f"{APP_NAME} {VERSION}\n\n"
        "Как пользоваться:\n"
        "1. На вкладке «Жесты и сообщения» поставьте галочки у нужных жестов и впишите текст.\n"
        "2. Нажмите «Запустить», откройте чат (Telegram, Discord, мессенджер) и кликните в поле ввода.\n"
        "3. Покажите жест и подержите его ~0.35 с — текст вставится в окно чата.\n\n"
        "Горячие клавиши в окне предпросмотра:\n"
        "  P — пауза/продолжить отправку\n"
        "  E — включить/выключить нажатие Enter\n"
        "  H — показать/скрыть легенду жестов\n"
        "  Q или Esc — выход\n\n"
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

    def collect() -> tuple[Config | None, str | None]:
        values, error = validate_settings(camera_var.get(), cooldown_var.get(),
                                          hold_var.get(), confidence_var.get())
        if error:
            return None, error
        for gesture, enabled, phrase, _entry in rows:
            if enabled.get() and not phrase.get().strip():
                name = GESTURE_INFO[gesture]["name"]
                return None, f"У жеста «{name}» стоит галочка, но сообщение пустое."
        result = replace(cfg)
        result.phrases = {
            gesture: (phrase.get().strip() if enabled.get() else "")
            for gesture, enabled, phrase, _entry in rows
        }
        assert values is not None
        result.camera_index = int(values["camera_index"])
        result.cooldown = float(values["cooldown"])
        result.hold = float(values["hold"])
        result.confidence = float(values["confidence"])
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
        set_status("Значения сброшены к настройкам по умолчанию.")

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
        num_hands=2,
        min_hand_detection_confidence=cfg.confidence,
        min_hand_presence_confidence=cfg.confidence,
        min_tracking_confidence=cfg.confidence,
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
    smoother = GestureSmoother()
    sender = ChatSender(cfg)
    renderer = HudRenderer()

    active = enabled_phrases(cfg)
    print(f"Запущено! Открой чат, кликни в строку ввода и покажи жест (держи ~{cfg.hold:0.2f} с):")
    for gesture, phrase in active.items():
        print(f"  {GESTURE_INFO[gesture]['name']:<24} -> {phrase}")
    if not active:
        print("  (ни один жест не включён — включите их в меню)")
    print("Клавиши: P — пауза, E — Enter вкл/выкл, H — легенда, Q/Esc — выход")

    started = time.monotonic()
    prev_frame_time = started
    fps = 0.0
    paused = False
    show_legend = True
    held_gesture: str | None = None
    progress = 0.0
    cooldown_left = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Кадр с камеры не получен — камера отключилась?")
                break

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
                    draw_hand(frame, pts, gesture)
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
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("p"), ord("P")):
                    paused = not paused
                    smoother.reset()
                    tracker.candidate = None
                    print("Пауза" if paused else "Продолжаем")
                elif key in (ord("e"), ord("E")):
                    cfg.auto_enter = not cfg.auto_enter
                    print("Enter:", "вкл" if cfg.auto_enter else "выкл")
                elif key in (ord("h"), ord("H")):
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
