"""Portrait Studio — Unified Self-Contained Portrait Culling & Darkroom V2.1 Engine.

Assembled for ChatGPT Custom GPT Code Interpreter (`/mnt/data/`) so users only
need to upload TWO Knowledge files:
  1. `portrait_studio.py` (this module: Darkroom V2.1 + Portrait Burst Culling)
  2. `yunet_weights.py`   (self-extracting YuNet ONNX face detector weights)

Zero repository dependencies, zero network access, zero extra pip installs
(uses only Python stdlib, OpenCV `cv2`, NumPy `numpy`, and Pillow `PIL`).

Flow A — Portrait Burst Culling:
  - `load_portrait_rgb(path)`
  - `detect_portrait_face(rgb, yunet_model_path=None, confidence=0.55)`
  - `analyze_burst_candidate(...)`
  - `cull_portraits(image_paths, out_dir="/tmp/cull", max_full_width=2200, face_crop_size=360)`
  - `export_winner(image_path, out_path=None, as_png=False)`

Flow B — Portrait Darkroom V2.1 Grading:
  - `analyze_photo(source, raw_bytes=None)`
  - `render_variants(image_path, variants=None, out_path=None, ...)`
  - `develop_photo(image_path, recipe=None, overrides=None, out_path=None, ...)`
  - `brighten_face(image_path, amount=0.45, warmth=0.0, ...)`
  - `list_presets()`, `merge_recipe(base, overrides=None)`
  - `export_recipe_code(recipe)` / `import_recipe_code(code)`
  - `PRESET_RECIPES`, `DEFAULT_VARIANT_PRESETS`
"""
from __future__ import annotations

import base64
from datetime import datetime
import gc
import hashlib
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageDraw, ImageFont, ImageOps

__version__ = "2.2.1"

# ---------------------------------------------------------------------------
# HEIC / HEIF Support (pillow-heif primary, macOS `sips` zero-install fallback)
# ---------------------------------------------------------------------------

_HEIC_EXTENSIONS: frozenset[str] = frozenset({".heic", ".heif"})
_HEIF_CHECKED: bool = False
_HEIF_NATIVE_AVAILABLE: bool = False


def _ensure_heif_opener() -> bool:
    """Register pillow-heif opener once if installed."""
    global _HEIF_CHECKED, _HEIF_NATIVE_AVAILABLE
    if _HEIF_CHECKED:
        return _HEIF_NATIVE_AVAILABLE
    _HEIF_CHECKED = True
    try:
        import pillow_heif  # type: ignore[import-not-found]
        pillow_heif.register_heif_opener()
        _HEIF_NATIVE_AVAILABLE = True
    except Exception:
        _HEIF_NATIVE_AVAILABLE = False
    return _HEIF_NATIVE_AVAILABLE


def _sips_extract_creation_timestamp(src_path: str) -> str | None:
    """Best-effort EXIF creation timestamp lookup via macOS `sips`."""
    if not os.path.isfile("/usr/bin/sips"):
        return None
    try:
        proc = subprocess.run(
            ["/usr/bin/sips", "-g", "creation", src_path],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return None
        for line in proc.stdout.splitlines():
            m = re.search(r"creation:\s*(\d{4}:\d{2}:\d{2}\s+\d{2}:\d{2}:\d{2})", line)
            if m:
                return m.group(1)
    except Exception:
        pass
    return None


def _resolve_readable_image_path(path: str | os.PathLike[str]) -> tuple[str, bool]:
    """Return a Pillow-readable file path and whether macOS `sips` HEIC fallback was used.

    Tier 1: Non-HEIC files pass through untouched.
    Tier 2: Native `pillow-heif` decoding when installed (macOS/Linux/Windows).
    Tier 3: Built-in macOS `/usr/bin/sips` cached lossless PNG conversion (zero extra pip deps).
    """
    abs_path = os.path.abspath(os.fspath(path))
    ext = os.path.splitext(abs_path)[1].lower()
    if ext not in _HEIC_EXTENSIONS:
        return abs_path, False

    if _ensure_heif_opener():
        return abs_path, False

    if os.path.isfile("/usr/bin/sips"):
        st = os.stat(abs_path)
        cache_key = hashlib.sha1(
            f"{abs_path}|{st.st_mtime_ns}|{st.st_size}".encode("utf-8")
        ).hexdigest()[:20]
        cache_dir = os.path.join(tempfile.gettempdir(), "portrait_heic_cache")
        os.makedirs(cache_dir, exist_ok=True)
        cache_png = os.path.join(cache_dir, f"{cache_key}.png")
        if not os.path.isfile(cache_png) or os.path.getsize(cache_png) <= 0:
            tmp_png = f"{cache_png}.{os.getpid()}.tmp.png"
            try:
                proc = subprocess.run(
                    ["/usr/bin/sips", "-s", "format", "png", abs_path, "--out", tmp_png],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                if proc.returncode != 0 or not os.path.isfile(tmp_png):
                    err = (proc.stderr or proc.stdout or "").strip()
                    raise ValueError(f"macOS sips failed to decode HEIC '{os.path.basename(abs_path)}': {err}")
                os.replace(tmp_png, cache_png)
            finally:
                if os.path.exists(tmp_png):
                    try:
                        os.remove(tmp_png)
                    except OSError:
                        pass
        return cache_png, True

    raise ValueError(
        f"HEIC/HEIF file '{os.path.basename(abs_path)}' requires 'pillow-heif'. "
        "Run with `uv run scripts/cli.py ...` or install via `pip install pillow-heif`."
    )


# ===========================================================================
# PART 1: DARKROOM V2.1 ENGINE (sourced from src/darkroom_core.py)
# ===========================================================================

# ---------------------------------------------------------------------------
# Constants & Recipe Schema
# ---------------------------------------------------------------------------

HSL_BANDS: tuple[tuple[str, float], ...] = (
    ("red", 0.0),
    ("orange", 28.0),
    ("yellow", 58.0),
    ("green", 120.0),
    ("aqua", 180.0),
    ("blue", 225.0),
    ("purple", 275.0),
    ("magenta", 320.0),
)
HSL_BAND_NAMES: tuple[str, ...] = tuple(name for name, _ in HSL_BANDS)
_HSL_BAND_ALIASES: dict[str, str] = {"cyan": "aqua"}
_HSL_CHANNEL_ALIASES: dict[str, str] = {"sat": "saturation", "lum": "luminance"}
_HSL_CHANNELS: tuple[str, ...] = ("hue", "saturation", "luminance")

_SCALAR_LIMITS: dict[str, tuple[float, float]] = {
    "exposure": (-2.0, 2.0),
    "contrast": (-100.0, 100.0),
    "highlights": (-100.0, 100.0),
    "shadows": (-100.0, 100.0),
    "whites": (-100.0, 100.0),
    "blacks": (-100.0, 100.0),
    "fade": (0.0, 100.0),
    "temperature": (-100.0, 100.0),
    "tint": (-100.0, 100.0),
    "vibrance": (-100.0, 100.0),
    "saturation": (-100.0, 100.0),
    "clarity": (-100.0, 100.0),
    "texture": (-100.0, 100.0),
    "sharpen": (-100.0, 100.0),
    "vignette": (-100.0, 100.0),
    "face_brighten": (0.0, 1.0),
    "face_warmth": (-1.0, 1.0),
    "face_feather": (0.05, 1.0),
    "face_confidence": (0.1, 0.99),
    "background_exposure": (-1.5, 1.5),
    "grain": (0.0, 100.0),
}

_SPLIT_TONE_LIMITS: dict[str, tuple[float, float]] = {
    "highlights_hue": (0.0, 360.0),
    "highlights_sat": (0.0, 100.0),
    "shadows_hue": (0.0, 360.0),
    "shadows_sat": (0.0, 100.0),
    "balance": (-100.0, 100.0),
}

_BOOL_FIELDS: frozenset[str] = frozenset({"protect_skin_in_hsl", "face_protect_features"})

_GRAIN_SEED = 20260410
_GRAIN_REF_SIDE = 1024
_FACE_LOOK_SIDE = 960
_FACE_GUIDE_SIDE = 640
_FACE_SHADOW_GAMMA = 0.55
_LARGE_IMAGE_PIXELS = 8_000_000
_RECIPE_CODE_PREFIX = "PS1:"

# Precomputed exact IEC 61966-2-1 sRGB -> linear float32 LUT for 8-bit inputs.
_U8_NORM = np.arange(256, dtype=np.float32) / 255.0
_SRGB_U8_TO_LINEAR = np.where(
    _U8_NORM <= 0.04045,
    _U8_NORM / 12.92,
    np.power((_U8_NORM + 0.055) / 1.055, 2.4),
).astype(np.float32)

# Precomputed 4096-step linear -> sRGB LUT for fast, <1e-6 accurate float32 conversion.
_LIN_LUT_SIZE = 4096
_LIN_GRID = np.linspace(0.0, 1.0, _LIN_LUT_SIZE, dtype=np.float32)
_LINEAR_TO_SRGB_LUT = np.where(
    _LIN_GRID <= 0.0031308,
    _LIN_GRID * 12.92,
    1.055 * np.power(_LIN_GRID, 1.0 / 2.4) - 0.055,
).astype(np.float32)

# Precomputed neighbor angular spans for exact piecewise raised-cosine partition of unity.
_HSL_SPANS: list[tuple[str, float, float, float]] = []
for _idx, (_name, _center) in enumerate(HSL_BANDS):
    _prev_center = HSL_BANDS[(_idx - 1) % len(HSL_BANDS)][1]
    _next_center = HSL_BANDS[(_idx + 1) % len(HSL_BANDS)][1]
    _d_left = (_center - _prev_center) % 360.0
    _d_right = (_next_center - _center) % 360.0
    _HSL_SPANS.append((_name, _center, _d_left, _d_right))


# ---------------------------------------------------------------------------
# Curated Portrait Presets (V2.1 Dark-Hair & Natural-Skin Tuned)
# ---------------------------------------------------------------------------

PRESET_RECIPES: dict[str, dict[str, Any]] = {
    "natural_clean": {
        "name": "清透自然人像",
        "label": "Clean Natural",
        "description": "平衡曝光与高光，自然提亮面部，保留真实肤质与通透色彩",
        "recipe": {
            "exposure": 0.14,
            "highlights": -22,
            "shadows": 20,
            "contrast": 8,
            "whites": 6,
            "vibrance": 10,
            "clarity": 4,
            "sharpen": 12,
            "face_brighten": 0.42,
            "face_warmth": 0.02,
        },
    },
    "warm_film": {
        "name": "暖调胶片 / 圣诞氛围",
        "label": "Warm Film",
        "description": "温暖琥珀高光、柔和胶片褪色、酒红质感控制与细腻银盐颗粒",
        "recipe": {
            "exposure": 0.10,
            "highlights": -28,
            "shadows": 24,
            "contrast": 10,
            "blacks": 6,
            "fade": 12,
            "temperature": 10,
            "tint": 3,
            "vibrance": 10,
            "hsl": {
                "red": {"hue": -4, "saturation": -8, "luminance": -10},
                "orange": {"luminance": 7, "saturation": -6},
                "yellow": {"hue": -8, "saturation": -14},
            },
            "split_tone": {
                "highlights_hue": 42,
                "highlights_sat": 10,
                "shadows_hue": 208,
                "shadows_sat": 8,
            },
            "face_brighten": 0.40,
            "face_warmth": 0.04,
            "vignette": -14,
            "grain": 15,
        },
    },
    "cool_japanese": {
        "name": "日系清冷奶油",
        "label": "Cool Japanese",
        "description": "通透轻盈曝光、柔和低反差、奶油感白皙肤色与干净清冷环境光",
        "recipe": {
            "exposure": 0.24,
            "contrast": -10,
            "highlights": -20,
            "shadows": 30,
            "fade": 14,
            "temperature": -10,
            "tint": 2,
            "vibrance": -4,
            "saturation": -6,
            "hsl": {
                "orange": {"luminance": 15, "saturation": -12},
                "yellow": {"saturation": -22},
                "green": {"hue": 10, "saturation": -18},
                "blue": {"saturation": -8, "luminance": 8},
            },
            "split_tone": {
                "highlights_hue": 205,
                "highlights_sat": 6,
                "shadows_hue": 212,
                "shadows_sat": 10,
            },
            "clarity": -6,
            "face_brighten": 0.36,
            "face_warmth": 0.0,
            "grain": 8,
        },
    },
    "soft_korean": {
        "name": "韩系通透水光肌",
        "label": "Soft Korean Skin",
        "description": "明亮清透水光肤感、柔化局部生硬反差、干净微粉白皙气质",
        "recipe": {
            "exposure": 0.14,
            "contrast": -5,
            "highlights": -26,
            "shadows": 22,
            "whites": 4,
            "temperature": -5,
            "tint": 2,
            "vibrance": 4,
            "saturation": -4,
            "hsl": {
                "red": {"saturation": -6, "luminance": 3},
                "orange": {"hue": -2, "saturation": -10, "luminance": 8},
                "yellow": {"saturation": -20, "luminance": 4},
            },
            "clarity": 0,
            "texture": 0,
            "sharpen": 8,
            "face_brighten": 0.36,
            "face_warmth": 0.0,
        },
    },
    "kodak_portra": {
        "name": "柯达 Portra 400",
        "label": "Kodak Portra 400",
        "description": "经典柔和蜜桃肤色、自然高光过渡、温暖通透空气感与细密颗粒",
        "recipe": {
            "exposure": 0.16,
            "contrast": 6,
            "highlights": -30,
            "shadows": 26,
            "fade": 10,
            "temperature": 10,
            "tint": 4,
            "vibrance": 10,
            "saturation": -4,
            "hsl": {
                "orange": {"hue": -3, "saturation": -6, "luminance": 10},
                "yellow": {"hue": -12, "saturation": -16, "luminance": 6},
                "green": {"hue": -8, "saturation": -20, "luminance": -6},
                "blue": {"hue": -6, "saturation": -10},
            },
            "split_tone": {
                "highlights_hue": 40,
                "highlights_sat": 10,
                "shadows_hue": 200,
                "shadows_sat": 6,
            },
            "face_brighten": 0.42,
            "face_warmth": 0.06,
            "grain": 14,
        },
    },
    "fuji_classic_chrome": {
        "name": "富士 Classic Chrome",
        "label": "Fuji Classic Chrome",
        "description": "杂志纪实高级灰质感、克制蓝绿饱和度、扎实暗部层次与清朗人像",
        "recipe": {
            "exposure": 0.06,
            "contrast": 16,
            "highlights": -32,
            "shadows": 16,
            "blacks": -8,
            "fade": 8,
            "temperature": -6,
            "tint": 2,
            "vibrance": 8,
            "saturation": -12,
            "hsl": {
                "red": {"hue": -6, "saturation": -10, "luminance": -12},
                "orange": {"luminance": 8, "saturation": -8},
                "yellow": {"saturation": -20},
                "green": {"hue": 14, "saturation": -28, "luminance": -10},
                "aqua": {"hue": -8, "saturation": -16},
                "blue": {"hue": -12, "saturation": -18, "luminance": -8},
            },
            "split_tone": {
                "highlights_hue": 44,
                "highlights_sat": 8,
                "shadows_hue": 206,
                "shadows_sat": 10,
            },
            "clarity": 10,
            "sharpen": 16,
            "face_brighten": 0.44,
            "face_warmth": 0.03,
            "vignette": -14,
            "grain": 14,
        },
    },
    "fuji_classic_neg": {
        "name": "富士 Classic Negative",
        "label": "Fuji Classic Neg",
        "description": "复古负片立体反差、红调偏酒红、暖高光配青冷暗部与胶片质感",
        "recipe": {
            "exposure": 0.05,
            "contrast": 18,
            "highlights": -26,
            "shadows": 14,
            "temperature": -6,
            "tint": 4,
            "saturation": -8,
            "hsl": {
                "red": {"hue": -12, "saturation": -12, "luminance": -20},
                "yellow": {"hue": -8, "saturation": -18},
                "green": {"hue": 16, "saturation": -24, "luminance": -12},
                "blue": {"hue": -12, "saturation": -10},
            },
            "split_tone": {
                "highlights_hue": 42,
                "highlights_sat": 14,
                "shadows_hue": 196,
                "shadows_sat": 14,
            },
            "clarity": 8,
            "face_brighten": 0.42,
            "face_warmth": 0.04,
            "vignette": -18,
            "grain": 18,
        },
    },
    "golden_cinema": {
        "name": "黄金时刻电影感",
        "label": "Golden Cinema",
        "description": "日落暖金氛围、轻压背景突出主体、暖高光冷暗部电影层次感",
        "recipe": {
            "exposure": 0.06,
            "contrast": 18,
            "highlights": -24,
            "shadows": 20,
            "blacks": -10,
            "temperature": 16,
            "tint": 3,
            "vibrance": 14,
            "hsl": {
                "orange": {"hue": -4, "saturation": 4, "luminance": 8},
                "yellow": {"hue": -10, "saturation": -8},
                "blue": {"saturation": 12, "luminance": -8},
            },
            "split_tone": {
                "highlights_hue": 38,
                "highlights_sat": 18,
                "shadows_hue": 208,
                "shadows_sat": 14,
            },
            "clarity": 12,
            "face_brighten": 0.45,
            "face_warmth": 0.08,
            "background_exposure": -0.14,
            "vignette": -22,
            "grain": 14,
        },
    },
}

DEFAULT_VARIANT_PRESETS: tuple[str, ...] = (
    "natural_clean",
    "warm_film",
    "cool_japanese",
    "fuji_classic_chrome",
)


def list_presets() -> list[dict[str, Any]]:
    """Return metadata and recipes for all built-in portrait presets."""
    return [
        {
            "key": key,
            "name": entry["name"],
            "label": entry["label"],
            "description": entry["description"],
            "recipe": merge_recipe(None, entry["recipe"]),
        }
        for key, entry in PRESET_RECIPES.items()
    ]


# ---------------------------------------------------------------------------
# YuNet Resolution & Graceful Haar Fallback Face Detection
# ---------------------------------------------------------------------------

_YUNET_RESOLVED_CACHE: str | None = None
_HAAR_FACE_CASCADE: Any = None
_HAAR_EYE_CASCADE: Any = None


def resolve_yunet_model(model_path: str | None = None) -> str | None:
    """Resolve YuNet ONNX weights path with zero repo assumptions.

    Resolution order:
      (a) explicit `model_path` argument or env (`PORTRAIT_YUNET_MODEL` / `CW_YUNET_MODEL`)
      (b) `/mnt/data/yunet.onnx`, `/tmp/yunet.onnx`, or `yunet.onnx` next to this module
      (c) `yunet_weights.ensure_yunet_model()` (self-extracting Knowledge module)
    Returns `None` if unavailable (caller falls back to OpenCV Haar cascades).
    """
    global _YUNET_RESOLVED_CACHE

    if model_path:
        expanded = os.path.abspath(os.path.expanduser(str(model_path)))
        if os.path.isfile(expanded):
            return expanded

    if _YUNET_RESOLVED_CACHE and os.path.isfile(_YUNET_RESOLVED_CACHE):
        return _YUNET_RESOLVED_CACHE

    module_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    direct_candidates = [
        os.environ.get("PORTRAIT_YUNET_MODEL", ""),
        os.environ.get("CW_YUNET_MODEL", ""),
        "/mnt/data/yunet.onnx",
        "/tmp/yunet.onnx",
        os.path.join(module_dir, "yunet.onnx"),
        os.path.join(os.path.dirname(module_dir), "ref", "yunet.onnx"),
    ]
    for path in direct_candidates:
        if path and os.path.isfile(path):
            _YUNET_RESOLVED_CACHE = path
            return path

    # Attempt lazy import of yunet_weights (also search /mnt/data, module_dir, and sibling bundle/).
    search_dirs = [
        "/mnt/data",
        module_dir,
        os.path.join(os.path.dirname(module_dir), "bundle"),
    ]
    added_paths: list[str] = []
    try:
        for d in search_dirs:
            if d and os.path.isdir(d) and d not in sys.path:
                sys.path.insert(0, d)
                added_paths.append(d)
        import yunet_weights  # type: ignore[import-not-found]

        extracted = yunet_weights.ensure_yunet_model()
        if extracted and os.path.isfile(extracted):
            _YUNET_RESOLVED_CACHE = extracted
            return extracted
    except Exception:
        pass
    finally:
        for d in added_paths:
            try:
                sys.path.remove(d)
            except ValueError:
                pass

    return None


def _get_haar_cascades() -> tuple[Any, Any]:
    global _HAAR_FACE_CASCADE, _HAAR_EYE_CASCADE
    if _HAAR_FACE_CASCADE is None:
        haar_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
        face_xml = os.path.join(haar_dir, "haarcascade_frontalface_default.xml") if haar_dir else ""
        eye_xml = os.path.join(haar_dir, "haarcascade_eye.xml") if haar_dir else ""
        if face_xml and os.path.isfile(face_xml):
            c = cv2.CascadeClassifier(face_xml)
            _HAAR_FACE_CASCADE = c if not c.empty() else False
        else:
            _HAAR_FACE_CASCADE = False
        if eye_xml and os.path.isfile(eye_xml):
            ec = cv2.CascadeClassifier(eye_xml)
            _HAAR_EYE_CASCADE = ec if not ec.empty() else False
        else:
            _HAAR_EYE_CASCADE = False
    return (_HAAR_FACE_CASCADE or None), (_HAAR_EYE_CASCADE or None)


def _detect_faces_haar(bgr: np.ndarray) -> list[dict[str, Any]]:
    """Graceful fallback face + eye-landmark estimation using OpenCV Haar cascades."""
    face_cascade, eye_cascade = _get_haar_cascades()
    if face_cascade is None:
        return []

    height, width = bgr.shape[:2]
    scale = min(1.0, _FACE_LOOK_SIDE / float(max(width, height)))
    small_w = max(1, round(width * scale))
    small_h = max(1, round(height * scale))
    resized = bgr if scale == 1.0 else cv2.resize(bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.equalizeHist(gray)

    min_face = max(24, int(round(min(small_w, small_h) * 0.05)))
    boxes = face_cascade.detectMultiScale(
        gray_eq,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(min_face, min_face),
    )
    if boxes is None or len(boxes) == 0:
        return []

    sx, sy = width / float(small_w), height / float(small_h)
    faces: list[dict[str, Any]] = []
    for bx, by, bw, bh in boxes:
        x, y, w, h = float(bx) * sx, float(by) * sy, float(bw) * sx, float(bh) * sy
        if w < 4.0 or h < 4.0:
            continue
        # Default anatomical landmarks (subject right eye is on image left).
        re = (x + 0.32 * w, y + 0.38 * h)
        le = (x + 0.68 * w, y + 0.38 * h)
        if eye_cascade is not None:
            upper_h = max(8, int(round(bh * 0.60)))
            roi = gray_eq[int(by):int(by) + upper_h, int(bx):int(bx + bw)]
            if roi.size > 0:
                eyes = eye_cascade.detectMultiScale(
                    roi,
                    scaleFactor=1.1,
                    minNeighbors=3,
                    minSize=(max(8, int(bw * 0.12)), max(8, int(bh * 0.08))),
                )
                if eyes is not None and len(eyes) >= 2:
                    centers = sorted(
                        [(float(ex + 0.5 * ew), float(ey + 0.5 * eh), float(ew * eh)) for ex, ey, ew, eh in eyes],
                        key=lambda item: -item[2],
                    )[:4]
                    left_side = [c for c in centers if c[0] < bw * 0.52]
                    right_side = [c for c in centers if c[0] >= bw * 0.48]
                    if left_side and right_side:
                        re = ((bx + left_side[0][0]) * sx, (by + left_side[0][1]) * sy)
                        le = ((bx + right_side[0][0]) * sx, (by + right_side[0][1]) * sy)

        faces.append({
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "right_eye": re,
            "left_eye": le,
            "nose": (x + 0.50 * w, y + 0.56 * h),
            "right_mouth": (x + 0.35 * w, y + 0.76 * h),
            "left_mouth": (x + 0.65 * w, y + 0.76 * h),
            "score": 0.75,
            "detector": "haar",
        })

    faces.sort(key=lambda f: (round(f["x"] + f["w"] * 0.5, 1), round(f["y"] + f["h"] * 0.5, 1), -(f["w"] * f["h"])))
    return faces


def _detect_faces_yunet(
    bgr: np.ndarray,
    confidence: float,
    model_path: str,
) -> list[dict[str, Any]]:
    """Detect faces & 5 landmarks via OpenCV FaceDetectorYN (with backlit shadow-lift retry)."""
    height, width = bgr.shape[:2]
    scale = min(1.0, _FACE_LOOK_SIDE / float(max(width, height)))
    small = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = bgr if scale == 1.0 else cv2.resize(bgr, small, interpolation=cv2.INTER_AREA)

    detector = cv2.FaceDetectorYN.create(model_path, "", small, float(confidence), 0.3, 200)
    found = detector.detect(resized)[1]
    if (found is None or len(found) == 0) and float(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).mean()) < 150.0:
        lifted = np.rint(
            np.clip(np.power(resized.astype(np.float32) * (1.0 / 255.0), _FACE_SHADOW_GAMMA), 0.0, 1.0) * 255.0
        ).astype(np.uint8)
        found = detector.detect(lifted)[1]
    if found is None or len(found) == 0:
        return []

    sx, sy = width / float(small[0]), height / float(small[1])
    faces: list[dict[str, Any]] = []
    for row in found:
        x, y, w, h = float(row[0]) * sx, float(row[1]) * sy, float(row[2]) * sx, float(row[3]) * sy
        if w < 4.0 or h < 4.0:
            continue
        faces.append({
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "right_eye": (float(row[4]) * sx, float(row[5]) * sy),
            "left_eye": (float(row[6]) * sx, float(row[7]) * sy),
            "nose": (float(row[8]) * sx, float(row[9]) * sy),
            "right_mouth": (float(row[10]) * sx, float(row[11]) * sy),
            "left_mouth": (float(row[12]) * sx, float(row[13]) * sy),
            "score": float(row[14]),
            "detector": "yunet",
        })
    faces.sort(key=lambda f: (round(f["x"] + f["w"] * 0.5, 1), round(f["y"] + f["h"] * 0.5, 1), -(f["w"] * f["h"])))
    return faces


def detect_faces(
    bgr: np.ndarray,
    confidence: float = 0.65,
    model_path: str | None = None,
) -> list[dict[str, Any]]:
    """Detect faces & 5 landmarks via YuNet, gracefully falling back to OpenCV Haar cascades."""
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("bgr must be a 3-channel (H, W, 3) uint8 image")

    if hasattr(cv2, "FaceDetectorYN"):
        resolved = resolve_yunet_model(model_path)
        if resolved:
            try:
                return _detect_faces_yunet(bgr, confidence, resolved)
            except Exception:
                pass
    return _detect_faces_haar(bgr)


# ---------------------------------------------------------------------------
# Embedded Portrait Masking & CIELAB Fill Light (Ported from portrait.py)
# ---------------------------------------------------------------------------

def _select_faces(faces: list[dict[str, Any]], selector: Any) -> list[dict[str, Any]]:
    choice = str(selector if selector is not None else "all").strip().lower()
    if choice in ("", "all"):
        return faces
    if choice == "largest":
        return [max(faces, key=lambda f: f["w"] * f["h"])] if faces else []
    if choice.isdigit():
        index = int(choice)
        if index < 1:
            raise ValueError("face index starts at 1; use all, largest, or a positive integer like 1 or 2")
        if index > len(faces):
            raise ValueError(f"requested face {index}, but only {len(faces)} face(s) were found")
        return [faces[index - 1]]
    raise ValueError(f"unknown face selector {selector!r}; use all, largest, or a 1-based number like 1")


def _guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Edge-preserving guided filter (He et al.) keeping mask edges aligned to hair/skin."""
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(guide, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, ksize)
    mean_ip = cv2.boxFilter(guide * src, cv2.CV_32F, ksize)
    cov_ip = mean_ip - mean_i * mean_p
    mean_ii = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
    var_i = mean_ii - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
    return np.clip(mean_a * guide + mean_b, 0.0, 1.0)


def _draw_ellipse(
    canvas: np.ndarray,
    center: tuple[float, float],
    axes: tuple[float, float],
    angle: float,
    value: float,
) -> None:
    ax = (max(1, int(round(axes[0]))), max(1, int(round(axes[1]))))
    pt = (int(round(center[0])), int(round(center[1])))
    cv2.ellipse(canvas, pt, ax, float(angle), 0.0, 360.0, float(value), -1, lineType=cv2.LINE_AA)


def _single_face_mask(
    gray_norm: np.ndarray,
    face: dict[str, Any],
    feather: float,
    protect_features: bool,
) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """Soft, edge-respecting face mask in [0, 1], computed locally inside a padded face crop."""
    height, width = gray_norm.shape
    x, y, w, h = face["x"], face["y"], face["w"], face["h"]
    pad = max(12, int(math.ceil(max(w, h) * (0.45 + feather * 0.75))))
    x0, y0 = max(0, int(math.floor(x)) - pad), max(0, int(math.floor(y)) - pad)
    x1, y1 = min(width, int(math.ceil(x + w)) + pad), min(height, int(math.ceil(y + h)) + pad)
    crop_w, crop_h = x1 - x0, y1 - y0
    if crop_w < 2 or crop_h < 2:
        return (y0, y1, x0, x1), np.zeros((max(0, crop_h), max(0, crop_w)), np.float32)

    re, le = face["right_eye"], face["left_eye"]
    rm, lm = face["right_mouth"], face["left_mouth"]
    dx, dy = le[0] - re[0], le[1] - re[1]
    eye_dist = math.hypot(dx, dy)
    angle = math.degrees(math.atan2(dy, dx)) if eye_dist >= 0.15 * w else 0.0
    angle = max(-45.0, min(45.0, angle))
    eye_dist = max(eye_dist, 0.28 * w)
    mouth_dx, mouth_dy = lm[0] - rm[0], lm[1] - rm[1]
    mouth_w = max(math.hypot(mouth_dx, mouth_dy), 0.28 * w)

    raw = np.zeros((crop_h, crop_w), np.float32)
    cx, cy = (x + 0.50 * w) - x0, (y + 0.48 * h) - y0
    _draw_ellipse(raw, (cx, cy), (0.48 * w, 0.54 * h), angle, 1.0)

    sigma = max(1.0, feather * 0.28 * max(w, h))
    soft = cv2.GaussianBlur(raw, (0, 0), sigmaX=sigma, sigmaY=sigma)

    guide_crop = gray_norm[y0:y1, x0:x1]
    gscale = min(1.0, _FACE_GUIDE_SIDE / float(max(crop_w, crop_h)))
    if gscale < 1.0:
        gsize = (max(2, round(crop_w * gscale)), max(2, round(crop_h * gscale)))
        g_small = cv2.resize(guide_crop, gsize, interpolation=cv2.INTER_AREA)
        s_small = cv2.resize(soft, gsize, interpolation=cv2.INTER_AREA)
        radius = max(3, int(round(0.08 * min(w, h) * gscale)))
        guided = cv2.resize(
            _guided_filter(g_small, s_small, radius, 0.015),
            (crop_w, crop_h),
            interpolation=cv2.INTER_LINEAR,
        )
    else:
        radius = max(3, int(round(0.08 * min(w, h))))
        guided = _guided_filter(guide_crop, soft, radius, 0.015)

    mask = np.clip(0.65 * guided + 0.35 * soft, 0.0, 1.0)
    window = np.clip(
        cv2.GaussianBlur((raw > 0).astype(np.float32), (0, 0), sigmaX=sigma * 1.6, sigmaY=sigma * 1.6) * 2.5,
        0.0,
        1.0,
    )
    mask *= window

    if protect_features:
        dip = np.zeros((crop_h, crop_w), np.float32)
        rad = math.radians(angle)
        up_x, up_y = math.sin(rad), -math.cos(rad)
        for ex, ey in (re, le):
            _draw_ellipse(dip, (ex - x0, ey - y0), (0.26 * eye_dist, 0.14 * eye_dist), angle, 0.70)
            bx, by = ex + up_x * 0.24 * eye_dist - x0, ey + up_y * 0.24 * eye_dist - y0
            _draw_ellipse(dip, (bx, by), (0.30 * eye_dist, 0.08 * eye_dist), angle, 0.50)
        mx, my = (rm[0] + lm[0]) * 0.5 - x0, (rm[1] + lm[1]) * 0.5 - y0
        mouth_angle = math.degrees(math.atan2(mouth_dy, mouth_dx)) if math.hypot(mouth_dx, mouth_dy) >= 2.0 else angle
        mouth_angle = max(-45.0, min(45.0, mouth_angle))
        _draw_ellipse(dip, (mx, my), (0.56 * mouth_w, 0.24 * mouth_w), mouth_angle, 0.65)
        dip = cv2.GaussianBlur(dip, (0, 0), sigmaX=max(1.0, 0.06 * eye_dist), sigmaY=max(1.0, 0.06 * eye_dist))
        mask *= np.clip(1.0 - dip, 0.25, 1.0)

    mask[mask < 0.002] = 0.0
    return (y0, y1, x0, x1), mask


def _apply_fill_light(bgr: np.ndarray, mask: np.ndarray, amount: float, warmth: float) -> np.ndarray:
    """Lift face luminance in CIELAB with highlight protection so speculars & background stay clean."""
    if amount <= 0.0 and warmth == 0.0:
        return bgr.copy()
    active = mask > 0.0
    if not np.any(active):
        return bgr.copy()
    ys, xs = np.where(active)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    roi = bgr[y0:y1, x0:x1]
    m = mask[y0:y1, x0:x1]
    lab = cv2.cvtColor(roi.astype(np.float32) * (1.0 / 255.0), cv2.COLOR_BGR2LAB)
    l_norm = np.clip(lab[..., 0] * 0.01, 0.0, 1.0)

    curve = np.power(l_norm, 0.75) * np.power(1.0 - l_norm, 1.15)
    delta_l = amount * 0.90 * curve * m
    lab[..., 0] = np.clip((l_norm + delta_l) * 100.0, 0.0, 100.0)

    chroma_scale = 1.0 + 0.18 * delta_l
    lab[..., 1] = np.clip(lab[..., 1] * chroma_scale, -127.0, 127.0)
    lab[..., 2] = np.clip(lab[..., 2] * chroma_scale, -127.0, 127.0)

    if warmth != 0.0:
        mid_w = m * np.clip(4.0 * l_norm * (1.0 - l_norm), 0.0, 1.0)
        lab[..., 2] = np.clip(lab[..., 2] + warmth * 6.0 * mid_w, -127.0, 127.0)
        lab[..., 1] = np.clip(lab[..., 1] + warmth * 1.5 * mid_w, -127.0, 127.0)

    edited_roi = np.rint(np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0.0, 1.0) * 255.0).astype(np.uint8)
    result = bgr.copy()
    result_roi = result[y0:y1, x0:x1]
    np.copyto(result_roi, edited_roi, where=(m > 0.0)[..., None])
    return result


# ---------------------------------------------------------------------------
# EXIF-Aware Image I/O (Bytes / File <-> BGR uint8 + Alpha + ICC)
# ---------------------------------------------------------------------------

def _safe_stem(name: str | os.PathLike[str] | None) -> str:
    base = os.path.splitext(os.path.basename(os.fspath(name) if name else "photo"))[0]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._-")
    return (cleaned or "photo")[:64]


def read_image_bytes(raw: bytes) -> tuple[np.ndarray, np.ndarray | None, bytes | None]:
    """Decode JPEG/PNG/WebP/TIFF bytes to (bgr uint8, optional alpha uint8, optional ICC bytes).

    Always applies `PIL.ImageOps.exif_transpose` so vertical iPhone/Fuji portraits never rotate sideways.
    """
    if not raw or not isinstance(raw, (bytes, bytearray, memoryview)):
        raise ValueError("Image bytes are empty or invalid")
    raw_bytes = bytes(raw)
    bgr: np.ndarray | None = None
    alpha: np.ndarray | None = None
    icc: bytes | None = None

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            info_icc = img.info.get("icc_profile")
            icc = bytes(info_icc) if info_icc else None
            transposed = ImageOps.exif_transpose(img)
            has_alpha = "A" in transposed.getbands() or (
                transposed.mode == "P" and "transparency" in transposed.info
            )
            if has_alpha:
                rgba = np.asarray(transposed.convert("RGBA"), dtype=np.uint8)
                bgr = np.ascontiguousarray(rgba[..., 2::-1])
                alpha = np.ascontiguousarray(rgba[..., 3])
            else:
                rgb = np.asarray(transposed.convert("RGB"), dtype=np.uint8)
                bgr = np.ascontiguousarray(rgb[..., ::-1])
    except Exception:
        # Fallback to OpenCV decode for formats Pillow could not open directly.
        buf = np.frombuffer(raw_bytes, np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is not None:
            unchanged = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
            if unchanged is not None and unchanged.ndim == 3 and unchanged.shape[2] == 4 and unchanged.shape[:2] == bgr.shape[:2]:
                if unchanged.dtype == np.uint16:
                    alpha = np.ascontiguousarray((unchanged[..., 3] >> 8).astype(np.uint8))
                else:
                    alpha = np.ascontiguousarray(unchanged[..., 3].astype(np.uint8))

    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.size == 0:
        raise ValueError("Decoded image is not a valid 3-channel color image")

    return np.ascontiguousarray(bgr, dtype=np.uint8), alpha, icc


def read_image_file(
    path: str | os.PathLike[str],
) -> tuple[np.ndarray, np.ndarray | None, bytes | None, bytes]:
    """Load an image file (JPG/PNG/WebP/TIFF/HEIC) with EXIF orientation fix, returning (bgr, alpha, icc, raw_bytes)."""
    file_path = os.fspath(path)
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Image file not found: {file_path}")
    readable_path, _used_sips = _resolve_readable_image_path(file_path)
    with open(readable_path, "rb") as f:
        raw_bytes = f.read()
    bgr, alpha, icc = read_image_bytes(raw_bytes)
    return bgr, alpha, icc, raw_bytes


def write_image_bytes(
    bgr: np.ndarray,
    alpha: np.ndarray | None,
    icc: bytes | None,
    fmt: str = "png",
    quality: int = 94,
) -> bytes:
    """Encode BGR uint8 image (plus optional alpha & ICC) to PNG, JPEG, or WebP bytes."""
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("bgr must be a 3-channel (H, W, 3) image")
    bgr_u8 = np.ascontiguousarray(np.clip(bgr, 0, 255), dtype=np.uint8)

    norm_fmt = (fmt or "png").strip().lower()
    if norm_fmt == "jpg":
        norm_fmt = "jpeg"
    q = max(1, min(100, int(quality)))

    alpha_u8: np.ndarray | None = None
    if alpha is not None:
        if alpha.shape[:2] != bgr_u8.shape[:2]:
            raise ValueError("alpha dimensions must match bgr dimensions")
        alpha_u8 = np.ascontiguousarray(np.clip(alpha, 0, 255), dtype=np.uint8)

    if norm_fmt == "png":
        img = np.dstack([bgr_u8, alpha_u8]) if alpha_u8 is not None else bgr_u8
        ok, encoded = cv2.imencode(".png", img)
        if not ok:
            raise OSError("Failed to encode image as PNG")
        data = encoded.tobytes()
        if icc and len(icc) >= 20 and icc[16:20] == b"RGB ":
            body = b"icc\0\0" + zlib.compress(icc)
            crc = zlib.crc32(b"iCCP" + body) & 0xFFFFFFFF
            chunk = struct.pack(">I", len(body)) + b"iCCP" + body + struct.pack(">I", crc)
            data = data[:33] + chunk + data[33:]
        return data

    if norm_fmt == "jpeg":
        rgb = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb, mode="RGB")
        buf = io.BytesIO()
        save_kwargs: dict[str, Any] = {"format": "JPEG", "quality": q, "optimize": True}
        if q >= 90:
            save_kwargs["subsampling"] = 0
        if icc:
            save_kwargs["icc_profile"] = icc
        pil_img.save(buf, **save_kwargs)
        return buf.getvalue()

    if norm_fmt == "webp":
        if alpha_u8 is not None:
            rgba = np.dstack([cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB), alpha_u8])
            pil_img = Image.fromarray(rgba, mode="RGBA")
        else:
            pil_img = Image.fromarray(cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB), mode="RGB")
        buf = io.BytesIO()
        save_kwargs = {"format": "WEBP", "quality": q}
        if icc:
            save_kwargs["icc_profile"] = icc
        pil_img.save(buf, **save_kwargs)
        return buf.getvalue()

    raise ValueError(f"Unsupported output format {fmt!r}; expected 'png', 'jpeg', or 'webp'")


# ---------------------------------------------------------------------------
# Recipe Validation, Deep Merge, and Compact Shareable Recipe Codes
# ---------------------------------------------------------------------------

def _as_finite_float(value: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Recipe field {name!r} must be a number, got {type(value).__name__}: {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"Recipe field {name!r} must be finite, got {value!r}")
    return max(lo, min(hi, num))


def _as_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"Recipe field {name!r} must be a boolean, got {type(value).__name__}: {value!r}")


def _normalize_face_selector(value: Any) -> str:
    if isinstance(value, bool):
        raise ValueError(f"Recipe field 'face_selector' cannot be boolean: {value!r}")
    if isinstance(value, int):
        if value < 1:
            raise ValueError("Recipe field 'face_selector' index must be >= 1")
        return str(value)
    if isinstance(value, str):
        choice = value.strip().lower()
        if choice in ("all", "largest"):
            return choice
        if choice.isdigit() and int(choice) >= 1:
            return str(int(choice))
        raise ValueError(
            f"Recipe field 'face_selector' must be 'all', 'largest', or a positive integer, got {value!r}"
        )
    raise ValueError(f"Recipe field 'face_selector' must be a string or positive int, got {value!r}")


def _resolve_recipe_input(raw: dict[str, Any] | str | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        if text in PRESET_RECIPES:
            return PRESET_RECIPES[text]["recipe"]
        if text.startswith(_RECIPE_CODE_PREFIX) or text.startswith("{"):
            return import_recipe_code(text)
        raise ValueError(
            f"Unknown preset or recipe code {raw!r}; available presets: {', '.join(PRESET_RECIPES)}"
        )
    if isinstance(raw, dict):
        return raw
    raise ValueError(f"Recipe must be a dict, preset name, recipe code, or None, got {type(raw).__name__}")


def _normalize_single_recipe(raw: dict[str, Any] | str | None) -> dict[str, Any]:
    resolved = _resolve_recipe_input(raw)
    if resolved is None:
        return {}

    out: dict[str, Any] = {}

    has_temp = resolved.get("temperature") is not None
    has_shift = resolved.get("temperature_shift") is not None
    if has_shift and not has_temp:
        shift = _as_finite_float(resolved["temperature_shift"], "temperature_shift", -2000.0, 2000.0)
        out["temperature"] = max(-100.0, min(100.0, shift / 20.0))
    elif has_shift and has_temp:
        _as_finite_float(resolved["temperature_shift"], "temperature_shift", -2000.0, 2000.0)

    for key, value in resolved.items():
        if value is None or key == "temperature_shift":
            continue
        if key in _SCALAR_LIMITS:
            lo, hi = _SCALAR_LIMITS[key]
            out[key] = _as_finite_float(value, key, lo, hi)
        elif key in _BOOL_FIELDS:
            out[key] = _as_bool(value, key)
        elif key == "face_selector":
            out[key] = _normalize_face_selector(value)
        elif key == "hsl":
            if not isinstance(value, dict):
                raise ValueError(f"Recipe field 'hsl' must be a dict, got {type(value).__name__}")
            hsl_clean: dict[str, dict[str, float]] = {}
            for raw_band, band_vals in value.items():
                if band_vals is None:
                    continue
                if not isinstance(raw_band, str):
                    raise ValueError(f"HSL band name must be a string, got {raw_band!r}")
                band_key = _HSL_BAND_ALIASES.get(raw_band.strip().lower(), raw_band.strip().lower())
                if band_key not in HSL_BAND_NAMES:
                    raise ValueError(
                        f"Unknown HSL band {raw_band!r}; expected one of {', '.join(HSL_BAND_NAMES)}"
                    )
                if not isinstance(band_vals, dict):
                    raise ValueError(f"HSL band {band_key!r} must be a dict, got {type(band_vals).__name__}")
                band_clean = hsl_clean.setdefault(band_key, {})
                for raw_ch, ch_val in band_vals.items():
                    if ch_val is None:
                        continue
                    if not isinstance(raw_ch, str):
                        raise ValueError(f"HSL channel name must be a string, got {raw_ch!r}")
                    ch_key = _HSL_CHANNEL_ALIASES.get(raw_ch.strip().lower(), raw_ch.strip().lower())
                    if ch_key not in _HSL_CHANNELS:
                        raise ValueError(
                            f"Unknown HSL channel {raw_ch!r} in band {band_key!r}; "
                            f"expected hue, saturation, or luminance"
                        )
                    band_clean[ch_key] = _as_finite_float(ch_val, f"hsl.{band_key}.{ch_key}", -100.0, 100.0)
            hsl_clean = {k: v for k, v in hsl_clean.items() if v}
            if hsl_clean:
                out["hsl"] = hsl_clean
        elif key == "split_tone":
            if not isinstance(value, dict):
                raise ValueError(f"Recipe field 'split_tone' must be a dict, got {type(value).__name__}")
            st_clean: dict[str, float] = {}
            for st_key, st_val in value.items():
                if st_val is None:
                    continue
                if st_key not in _SPLIT_TONE_LIMITS:
                    raise ValueError(
                        f"Unknown split_tone key {st_key!r}; expected one of {', '.join(_SPLIT_TONE_LIMITS)}"
                    )
                lo, hi = _SPLIT_TONE_LIMITS[st_key]
                st_clean[st_key] = _as_finite_float(st_val, f"split_tone.{st_key}", lo, hi)
            if st_clean:
                out["split_tone"] = st_clean
        else:
            raise ValueError(f"Unknown recipe field {key!r}")

    return out


def merge_recipe(
    base: dict[str, Any] | str | None,
    overrides: dict[str, Any] | str | None = None,
) -> dict[str, Any]:
    """Deep-merge `overrides` onto `base` (accepting dicts, preset keys, or `PS1:` recipe codes)."""
    norm_base = _normalize_single_recipe(base)
    norm_over = _normalize_single_recipe(overrides)

    merged: dict[str, Any] = {}
    for k, v in norm_base.items():
        if k == "hsl":
            merged["hsl"] = {band: dict(vals) for band, vals in v.items()}
        elif k == "split_tone":
            merged["split_tone"] = dict(v)
        else:
            merged[k] = v

    for k, v in norm_over.items():
        if k == "hsl":
            dst_hsl = merged.setdefault("hsl", {})
            for band, vals in v.items():
                dst_band = dst_hsl.setdefault(band, {})
                dst_band.update(vals)
        elif k == "split_tone":
            dst_st = merged.setdefault("split_tone", {})
            dst_st.update(v)
        else:
            merged[k] = v

    return merged


def _compact_recipe_for_export(recipe: dict[str, Any]) -> dict[str, Any]:
    """Strip zero/no-op entries and round floats cleanly for compact recipe codes."""
    clean = merge_recipe(None, recipe)
    out: dict[str, Any] = {}
    for k, v in clean.items():
        if k == "hsl":
            hsl_compact: dict[str, dict[str, float]] = {}
            for band, bvals in v.items():
                bc = {ch: round(float(val), 4) for ch, val in bvals.items() if abs(float(val)) > 1e-6}
                if bc:
                    hsl_compact[band] = bc
            if hsl_compact:
                out["hsl"] = hsl_compact
        elif k == "split_tone":
            if abs(v.get("highlights_sat", 0.0)) > 1e-6 or abs(v.get("shadows_sat", 0.0)) > 1e-6:
                out["split_tone"] = {sk: round(float(sv), 4) for sk, sv in v.items()}
        elif isinstance(v, bool) or isinstance(v, str):
            out[k] = v
        elif abs(float(v)) > 1e-6:
            out[k] = round(float(v), 4)
    return out


def export_recipe_code(recipe: dict[str, Any] | str) -> str:
    """Encode a darkroom recipe into a compact, copy-pasteable `PS1:...` code for cross-session reuse."""
    compact = _compact_recipe_for_export(_normalize_single_recipe(recipe))
    raw_json = json.dumps(compact, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    compressed = zlib.compress(raw_json, level=9)
    token = base64.urlsafe_b64encode(compressed).decode("ascii").rstrip("=")
    return f"{_RECIPE_CODE_PREFIX}{token}"


def import_recipe_code(code: str) -> dict[str, Any]:
    """Decode a `PS1:...` recipe code (or raw JSON / preset name) back into a validated recipe dict."""
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Recipe code must be a non-empty string")
    text = code.strip()
    if text in PRESET_RECIPES:
        return merge_recipe(None, PRESET_RECIPES[text]["recipe"])
    if text.startswith("{"):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON recipe: {exc}") from exc
        return merge_recipe(None, payload)
    if not text.startswith(_RECIPE_CODE_PREFIX):
        raise ValueError(f"Unsupported recipe code format; expected prefix {_RECIPE_CODE_PREFIX!r}")

    body = "".join(text[len(_RECIPE_CODE_PREFIX):].split())
    pad = "=" * ((4 - len(body) % 4) % 4)
    try:
        compressed = base64.urlsafe_b64decode((body + pad).encode("ascii"))
        raw_json = zlib.decompress(compressed).decode("utf-8")
        payload = json.loads(raw_json)
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted recipe code: {exc}") from exc
    return merge_recipe(None, payload)


# ---------------------------------------------------------------------------
# Color-Space & Mathematical Primitives (Pure Float32)
# ---------------------------------------------------------------------------

def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rec709_luma_rgb(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)


def _linear_to_srgb_fast(lin: np.ndarray) -> np.ndarray:
    clipped = np.clip(lin, 0.0, 1.0)
    scaled = clipped * (_LIN_LUT_SIZE - 1)
    idx0 = scaled.astype(np.int32)
    idx1 = np.minimum(idx0 + 1, _LIN_LUT_SIZE - 1)
    frac = scaled - idx0
    return (_LINEAR_TO_SRGB_LUT[idx0] * (1.0 - frac) + _LINEAR_TO_SRGB_LUT[idx1] * frac).astype(np.float32)


def _rgb_to_hsl(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Float32 RGB [0, 1] -> (H [0, 360), S [0, 1], L [0, 1], C [0, 1])."""
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    chroma = cmax - cmin
    lum = 0.5 * (cmax + cmin)

    denom = 1.0 - np.abs(2.0 * lum - 1.0)
    sat = np.where(denom > 1e-6, chroma / np.maximum(denom, 1e-6), 0.0)
    sat = np.clip(sat, 0.0, 1.0).astype(np.float32)

    safe_c = np.where(chroma > 1e-6, chroma, 1.0)
    h = np.zeros(lum.shape, dtype=np.float32)
    has_c = chroma > 1e-6
    mask_r = has_c & (cmax == r)
    mask_g = has_c & (cmax == g) & (~mask_r)
    mask_b = has_c & (~mask_r) & (~mask_g)
    h[mask_r] = 60.0 * (((g[mask_r] - b[mask_r]) / safe_c[mask_r]) % 6.0)
    h[mask_g] = 60.0 * (((b[mask_g] - r[mask_g]) / safe_c[mask_g]) + 2.0)
    h[mask_b] = 60.0 * (((r[mask_b] - g[mask_b]) / safe_c[mask_b]) + 4.0)
    h = np.mod(h, 360.0).astype(np.float32)
    return h, sat, lum.astype(np.float32), chroma.astype(np.float32)


def _hsl_to_rgb(h: np.ndarray, s: np.ndarray, lum: np.ndarray) -> np.ndarray:
    """Branchless float32 HSL (H [0, 360), S [0, 1], L [0, 1]) -> RGB [0, 1]."""
    a = s * np.minimum(lum, 1.0 - lum)
    h30 = np.mod(h, 360.0) * (1.0 / 30.0)

    def _chan(n: float) -> np.ndarray:
        k = np.mod(n + h30, 12.0)
        return lum - a * np.clip(np.minimum(k - 3.0, 9.0 - k), -1.0, 1.0)

    return np.clip(np.stack([_chan(0.0), _chan(8.0), _chan(4.0)], axis=-1), 0.0, 1.0).astype(np.float32)


def _hue_band_weight(hue_deg: np.ndarray, band_idx: int) -> np.ndarray:
    """Piecewise raised-cosine weight for one of the 8 Lightroom hue bands (exact partition of unity)."""
    _, center, d_left, d_right = _HSL_SPANS[band_idx]
    delta = np.mod(hue_deg - center + 180.0, 360.0) - 180.0
    t = np.where(delta <= 0.0, (-delta) / d_left, delta / d_right)
    in_band = t < 1.0
    w = np.zeros_like(hue_deg, dtype=np.float32)
    w[in_band] = 0.5 * (1.0 + np.cos(np.pi * t[in_band]))
    return w


def _hue_to_lab_unit_vector(hue_deg: float) -> tuple[float, float]:
    """Map an HSV hue angle (0..360) to a unit CIELAB (a*, b*) direction vector."""
    hsv_px = np.array([[[float(hue_deg) % 360.0, 1.0, 1.0]]], dtype=np.float32)
    bgr_px = cv2.cvtColor(hsv_px, cv2.COLOR_HSV2BGR)
    lab_px = cv2.cvtColor(bgr_px, cv2.COLOR_BGR2LAB)
    a_val = float(lab_px[0, 0, 1])
    b_val = float(lab_px[0, 0, 2])
    norm = math.hypot(a_val, b_val)
    if norm < 1e-6:
        return 0.0, 0.0
    return a_val / norm, b_val / norm


def _reinhard_shoulder(val: np.ndarray, knee: float) -> np.ndarray:
    """C1-smooth highlight roll-off above `knee` so lifted exposure never hard-clips ugly."""
    above = val > knee
    if not np.any(above):
        return val
    out = val.copy()
    span = max(1.0 - knee, 1e-4)
    u = (val[above] - knee) / span
    out[above] = knee + span * (u / (1.0 + u))
    return out


# ---------------------------------------------------------------------------
# Preview Resizing
# ---------------------------------------------------------------------------

def resize_preview(bgr: np.ndarray, max_side: int = 1024) -> np.ndarray:
    """Clean INTER_AREA downscale when max(h, w) > max_side."""
    if max_side < 1:
        raise ValueError("max_side must be >= 1")
    h, w = bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return bgr.copy()
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Structured Photo Analysis
# ---------------------------------------------------------------------------

def _safe_exif(raw_bytes: bytes | None) -> dict[str, Any]:
    """Extract safe camera metadata only (NO GPS/location/owner/serial)."""
    if not raw_bytes:
        return {}
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            exif = img.getexif()
            if not exif:
                return {}
            exif_ifd = exif.get_ifd(0x8769) or {}
    except Exception:
        return {}

    def _clean_str(val: Any) -> str | None:
        if val is None:
            return None
        s = str(val).replace("\x00", "").strip()
        return s or None

    def _clean_float(val: Any) -> float | None:
        if val is None:
            return None
        try:
            f = float(val)
            return round(f, 4) if math.isfinite(f) else None
        except Exception:
            return None

    def _format_exposure_time(val: Any) -> str | float | None:
        f = _clean_float(val)
        if f is None or f <= 0.0:
            return None
        if f < 0.5:
            denom = max(1, int(round(1.0 / f)))
            return f"1/{denom}"
        return round(f, 3)

    result: dict[str, Any] = {}
    make = _clean_str(exif.get(0x010F))
    model = _clean_str(exif.get(0x0110))
    lens = _clean_str(exif_ifd.get(0xA434))
    focal = _clean_float(exif_ifd.get(0x920A))
    f_num = _clean_float(exif_ifd.get(0x829D))
    exp_time = _format_exposure_time(exif_ifd.get(0x829A))
    raw_iso = exif_ifd.get(0x8827)
    iso: int | None = None
    if isinstance(raw_iso, (tuple, list)) and raw_iso:
        raw_iso = raw_iso[0]
    if raw_iso is not None:
        try:
            iso = int(raw_iso)
        except Exception:
            iso = None
    date_time = _clean_str(exif_ifd.get(0x9003)) or _clean_str(exif.get(0x0132))

    if make is not None:
        result["make"] = make
    if model is not None:
        result["model"] = model
    if lens is not None:
        result["lens"] = lens
    if focal is not None:
        result["focal_length"] = round(focal, 2)
    if f_num is not None:
        result["f_number"] = round(f_num, 2)
    if exp_time is not None:
        result["exposure_time"] = exp_time
    if iso is not None:
        result["iso"] = iso
    if date_time is not None:
        result["date_time"] = date_time
    return result


def _dominant_colors_kmeans(bgr_small: np.ndarray, k: int = 5) -> list[dict[str, Any]]:
    """Deterministic perceptual Lab k-means returning top dominant hex colors + percentages."""
    h, w = bgr_small.shape[:2]
    scale = min(1.0, 96.0 / float(max(h, w)))
    tiny = bgr_small if scale == 1.0 else cv2.resize(
        bgr_small, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA
    )
    rgb = cv2.cvtColor(tiny, cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(np.float32)
    lab = cv2.cvtColor(tiny.astype(np.float32) * (1.0 / 255.0), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    n_pts = lab.shape[0]
    if n_pts == 0:
        return []

    k_eff = min(k, n_pts)
    order = np.argsort(lab[:, 0], kind="stable")
    init_idx = [int(order[int(round((i + 0.5) * (n_pts - 1) / k_eff))]) for i in range(k_eff)]
    centers = lab[init_idx].copy()

    labels = np.zeros(n_pts, dtype=np.int32)
    for _ in range(10):
        diff = lab[:, None, :] - centers[None, :, :]
        dists = np.sum(diff * diff, axis=2)
        new_labels = np.argmin(dists, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k_eff):
            members = lab[labels == ci]
            if len(members) > 0:
                centers[ci] = members.mean(axis=0)

    counts = np.bincount(labels, minlength=k_eff)
    clusters: list[tuple[int, str]] = []
    for ci in range(k_eff):
        cnt = int(counts[ci])
        if cnt == 0:
            continue
        mean_rgb = np.rint(np.clip(rgb[labels == ci].mean(axis=0), 0.0, 255.0)).astype(np.int32)
        hex_code = f"#{int(mean_rgb[0]):02x}{int(mean_rgb[1]):02x}{int(mean_rgb[2]):02x}"
        clusters.append((cnt, hex_code))

    clusters.sort(key=lambda item: (-item[0], item[1]))
    total = float(n_pts)
    return [
        {"hex": hex_code, "percent": round(100.0 * cnt / total, 1)}
        for cnt, hex_code in clusters
    ]


def _suggest_presets(
    mean_luma: float,
    warmth: float,
    hue_band_presence: dict[str, float],
) -> list[str]:
    picks: list[str] = ["natural_clean"]
    if hue_band_presence.get("red", 0.0) >= 0.08 or warmth >= 6.0:
        picks.append("warm_film")
    else:
        picks.append("kodak_portra")
    if mean_luma >= 0.45:
        picks.append("cool_japanese")
    else:
        picks.append("soft_korean")
    if hue_band_presence.get("blue", 0.0) >= 0.08 or hue_band_presence.get("green", 0.0) >= 0.08:
        picks.append("fuji_classic_chrome")
    else:
        picks.append("fuji_classic_neg")
    return picks[:4]


def analyze_photo(
    source: str | os.PathLike[str] | bytes | np.ndarray,
    raw_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Fast, deterministic structured photography analysis.

    Accepts a file path, raw image bytes, or a BGR uint8 `np.ndarray`.
    """
    loaded_externally = False
    if isinstance(source, (str, os.PathLike)):
        bgr, _alpha, _icc, file_raw = read_image_file(source)
        raw_bytes = raw_bytes if raw_bytes is not None else file_raw
        loaded_externally = True
    elif isinstance(source, (bytes, bytearray, memoryview)):
        file_raw = bytes(source)
        bgr, _alpha, _icc = read_image_bytes(file_raw)
        raw_bytes = raw_bytes if raw_bytes is not None else file_raw
        loaded_externally = True
    elif isinstance(source, np.ndarray):
        bgr = source
    else:
        raise ValueError(f"Unsupported image source type: {type(source).__name__}")

    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("bgr must be a 3-channel (H, W, 3) uint8 image")

    h, w = bgr.shape[:2]
    dimensions = {
        "width": int(w),
        "height": int(h),
        "aspect_ratio": round(w / float(h), 4),
        "megapixels": round((w * h) / 1_000_000.0, 2),
    }

    work = resize_preview(bgr, max_side=1024)
    small = resize_preview(work, max_side=320)
    if loaded_externally:
        del bgr

    # --- Exposure & Tonal Zones (Rec.709 luminance in [0, 1]) ---
    work_rgb_f = work[..., ::-1].astype(np.float32) * (1.0 / 255.0)
    y_work = _rec709_luma_rgb(work_rgb_f)
    y_u8 = np.rint(np.clip(y_work * 255.0, 0.0, 255.0)).astype(np.uint8)
    hist256 = np.bincount(y_u8.ravel(), minlength=256).astype(np.float64)
    total_px = float(y_u8.size)
    pdf = hist256 / max(total_px, 1.0)
    cdf = np.cumsum(pdf)

    def _percentile(q: float) -> float:
        idx = int(np.searchsorted(cdf, q, side="left"))
        return round(min(idx, 255) / 255.0, 4)

    mean_luma = round(float(y_work.mean()), 4)
    median_luma = _percentile(0.50)
    p05 = _percentile(0.05)
    p95 = _percentile(0.95)
    highlight_clip = round(float(pdf[250:].sum()), 4)
    shadow_clip = round(float(pdf[:6].sum()), 4)

    tone_zones = {
        "blacks": round(float(pdf[:31].sum()), 4),
        "shadows": round(float(pdf[31:90].sum()), 4),
        "midtones": round(float(pdf[90:174].sum()), 4),
        "highlights": round(float(pdf[174:230].sum()), 4),
        "whites": round(float(pdf[230:].sum()), 4),
    }
    hist16 = [round(float(pdf[i * 16:(i + 1) * 16].sum()), 4) for i in range(16)]

    exposure = {
        "mean_luminance": mean_luma,
        "median_luminance": median_luma,
        "p05": p05,
        "p95": p95,
        "highlight_clipping": highlight_clip,
        "shadow_clipping": shadow_clip,
        "tone_zones": tone_zones,
        "luma_histogram_16": hist16,
    }

    # --- Color Analysis ---
    small_bgr_f = small.astype(np.float32) * (1.0 / 255.0)
    small_lab = cv2.cvtColor(small_bgr_f, cv2.COLOR_BGR2LAB)
    small_hsv = cv2.cvtColor(small_bgr_f, cv2.COLOR_BGR2HSV)
    small_rgb_f = small_bgr_f[..., ::-1]
    h_deg, _, _, chroma = _rgb_to_hsl(small_rgb_f)

    band_gate = _smoothstep(0.06, 0.20, chroma) * _smoothstep(0.05, 0.14, small_hsv[..., 2])
    hue_band_presence: dict[str, float] = {}
    for b_idx, (b_name, _) in enumerate(HSL_BANDS):
        w_band = _hue_band_weight(h_deg, b_idx) * band_gate
        hue_band_presence[b_name] = round(float(w_band.mean()), 4)

    warmth = round(float(small_lab[..., 2].mean()), 2)
    tint = round(float(small_lab[..., 1].mean()), 2)
    mean_sat = round(float(small_hsv[..., 1].mean()), 4)
    dominant_colors = _dominant_colors_kmeans(small, k=5)

    color = {
        "dominant_colors": dominant_colors,
        "warmth": warmth,
        "tint": tint,
        "mean_saturation": mean_sat,
        "hue_band_presence": hue_band_presence,
    }

    # --- Portrait Analysis (YuNet + Guided Filter with Haar Fallback) ---
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        detected_faces = detect_faces(work, confidence=0.65)
    finally:
        cv2.setNumThreads(threads)

    wh, ww = work.shape[:2]
    gray_work_norm = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
    full_face_mask = np.zeros((wh, ww), dtype=np.float32)
    face_crops: list[tuple[tuple[int, int, int, int], np.ndarray, dict[str, Any]]] = []

    for face in detected_faces:
        box, fmask = _single_face_mask(gray_work_norm, face, feather=0.25, protect_features=True)
        y0, y1, x0, x1 = box
        full_face_mask[y0:y1, x0:x1] = np.maximum(full_face_mask[y0:y1, x0:x1], fmask)
        face_crops.append((box, fmask, face))

    ambient_bg = full_face_mask < 0.05
    if detected_faces:
        torso_excl = np.zeros((wh, ww), dtype=bool)
        for face in detected_faces:
            fx, fy, fw, fh = face["x"], face["y"], face["w"], face["h"]
            tx0 = max(0, int(math.floor(fx - 0.75 * fw)))
            tx1 = min(ww, int(math.ceil(fx + 1.75 * fw)))
            ty0 = max(0, int(math.floor(fy + 0.85 * fh)))
            torso_excl[ty0:wh, tx0:tx1] = True
        refined_bg = ambient_bg & (~torso_excl)
        if int(refined_bg.sum()) >= int(0.15 * wh * ww):
            ambient_bg = refined_bg
    bg_luma = float(y_work[ambient_bg].mean()) if np.any(ambient_bg) else float(y_work.mean())

    subjects: list[dict[str, Any]] = []
    for idx, ((y0, y1, x0, x1), fmask, face) in enumerate(face_crops, start=1):
        crop_bgr_f = work[y0:y1, x0:x1].astype(np.float32) * (1.0 / 255.0)
        crop_y = y_work[y0:y1, x0:x1]
        crop_lab = cv2.cvtColor(crop_bgr_f, cv2.COLOR_BGR2LAB)
        crop_hsv = cv2.cvtColor(crop_bgr_f, cv2.COLOR_BGR2HSV)

        core_w = np.clip((fmask - 0.30) / 0.70, 0.0, 1.0)
        w_sum = float(core_w.sum())
        if w_sum < 10.0:
            core_w = fmask
            w_sum = float(core_w.sum())
        if w_sum < 1e-3:
            core_w = np.ones_like(crop_y, dtype=np.float32)
            w_sum = float(core_w.size)

        skin_luma = float((crop_y * core_w).sum() / w_sum)
        skin_a = float((crop_lab[..., 1] * core_w).sum() / w_sum)
        skin_b = float((crop_lab[..., 2] * core_w).sum() / w_sum)
        skin_sat = float((crop_hsv[..., 1] * core_w).sum() / w_sum)

        subjects.append({
            "index": idx,
            "bbox_norm": [
                round(face["x"] / float(ww), 4),
                round(face["y"] / float(wh), 4),
                round(face["w"] / float(ww), 4),
                round(face["h"] / float(wh), 4),
            ],
            "skin_luminance": round(skin_luma, 4),
            "skin_a": round(skin_a, 2),
            "skin_b": round(skin_b, 2),
            "skin_saturation": round(skin_sat, 4),
            "face_vs_bg_luma_diff": round(skin_luma - bg_luma, 4),
            "detector": face.get("detector", "yunet"),
        })

    portrait_info = {
        "faces": len(subjects),
        "subjects": subjects,
    }

    # --- Sharpness ---
    gray_u8 = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray_u8, cv2.CV_32F).var())
    if lap_var < 60.0:
        sharp_rating = "soft"
    elif lap_var < 220.0:
        sharp_rating = "moderate"
    else:
        sharp_rating = "sharp"
    sharpness = {
        "laplacian_var": round(lap_var, 2),
        "rating": sharp_rating,
    }

    exif_info = _safe_exif(raw_bytes)

    notes: list[str] = []
    for subj in subjects:
        diff = subj["face_vs_bg_luma_diff"]
        if diff < -0.03 or (diff < -0.015 and p95 > 0.78):
            notes.append(
                f"Subject {subj['index']} face is backlit/darker than background "
                f"(luma diff {diff:+.2f}, skin {subj['skin_luminance']:.2f}); consider face_brighten."
            )
        elif subj["skin_luminance"] < 0.35:
            notes.append(
                f"Subject {subj['index']} face is underexposed (skin luma {subj['skin_luminance']:.2f}); "
                f"consider face_brighten or lifting shadows."
            )
    if highlight_clip >= 0.02:
        notes.append(
            f"Highlights clipping in {highlight_clip * 100:.1f}% of frame; use negative highlights or exposure."
        )
    if shadow_clip >= 0.05:
        notes.append(
            f"Deep crushed shadows in {shadow_clip * 100:.1f}% of frame; lift shadows or blacks to recover detail."
        )
    if mean_luma < 0.28:
        notes.append("Overall exposure is dark/low-key; consider positive exposure or shadows lift.")
    elif mean_luma > 0.72:
        notes.append("Overall exposure is bright/high-key; watch highlight roll-off.")
    if warmth > 10.0:
        notes.append(f"Warm color balance (Lab b* {warmth:+.1f}); cool via negative temperature if neutral tone desired.")
    elif warmth < -8.0:
        notes.append(f"Cool color cast (Lab b* {warmth:+.1f}); warm via positive temperature.")
    if abs(tint) > 10.0:
        cast_name = "magenta" if tint > 0 else "green"
        notes.append(f"Noticeable {cast_name} tint (Lab a* {tint:+.1f}); counter with tint adjustment.")
    top_band, top_band_val = max(hue_band_presence.items(), key=lambda kv: kv[1])
    if top_band_val >= 0.15:
        notes.append(
            f"Prominent {top_band} presence ({top_band_val * 100:.1f}%); target hsl.{top_band} for selective grading."
        )
    if sharp_rating == "soft":
        notes.append("Image appears soft (low edge acutance); gentle sharpen or texture boost may help.")

    recommended_presets = _suggest_presets(mean_luma, warmth, hue_band_presence)

    if loaded_externally:
        del work, small, work_rgb_f, y_work, gray_work_norm, full_face_mask, raw_bytes
        gc.collect()

    return {
        "dimensions": dimensions,
        "exposure": exposure,
        "color": color,
        "portrait": portrait_info,
        "sharpness": sharpness,
        "exif": exif_info,
        "notes": notes,
        "recommended_presets": recommended_presets,
    }


# ---------------------------------------------------------------------------
# Float32 Lightroom Develop Pipeline (Darkroom V2.1)
# ---------------------------------------------------------------------------

def _is_noop_recipe(cfg: dict[str, Any]) -> bool:
    for key in (
        "exposure", "contrast", "highlights", "shadows", "whites", "blacks", "fade",
        "temperature", "tint", "vibrance", "saturation", "clarity", "texture",
        "sharpen", "vignette", "face_brighten", "face_warmth", "background_exposure", "grain",
    ):
        if abs(cfg.get(key, 0.0)) > 1e-6:
            return False
    hsl = cfg.get("hsl") or {}
    for band_vals in hsl.values():
        if any(abs(v) > 1e-6 for v in band_vals.values()):
            return False
    st = cfg.get("split_tone") or {}
    if abs(st.get("highlights_sat", 0.0)) > 1e-6 or abs(st.get("shadows_sat", 0.0)) > 1e-6:
        return False
    return True


def _has_active_band(hsl: dict[str, dict[str, float]], band: str) -> bool:
    vals = hsl.get(band)
    return bool(vals and any(abs(v) > 1e-6 for v in vals.values()))


def _build_subject_shield_mask(
    shape: tuple[int, int],
    faces: list[dict[str, Any]],
    face_mask: np.ndarray,
) -> np.ndarray:
    """Broad soft head+shoulders shield mask for clean background_exposure separation."""
    h, w = shape
    shield = np.zeros((h, w), dtype=np.float32)
    max_dim = 0.0
    for face in faces:
        fx, fy, fw, fh = face["x"], face["y"], face["w"], face["h"]
        max_dim = max(max_dim, fw, fh)
        _draw_ellipse(shield, (fx + 0.5 * fw, fy + 0.45 * fh), (0.85 * fw, 0.90 * fh), 0.0, 1.0)
        _draw_ellipse(shield, (fx + 0.5 * fw, fy + 1.85 * fh), (1.55 * fw, 1.35 * fh), 0.0, 1.0)
    sigma = max(12.0, 0.55 * max_dim)
    if max(h, w) > 640:
        half = cv2.resize(shield, (max(2, w // 2), max(2, h // 2)), interpolation=cv2.INTER_AREA)
        half = cv2.GaussianBlur(half, (0, 0), sigmaX=sigma * 0.5, sigmaY=sigma * 0.5)
        shield = cv2.resize(half, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        shield = cv2.GaussianBlur(shield, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.clip(np.maximum(shield, face_mask), 0.0, 1.0)


def _apply_tone_curve(
    rgb: np.ndarray,
    highlights: float,
    shadows: float,
    whites: float,
    blacks: float,
    contrast: float,
    fade: float,
) -> np.ndarray:
    """Smooth, strictly monotonic perceptual luminance tone curve + matte film fade."""
    has_luma_curve = any(abs(x) > 1e-6 for x in (highlights, shadows, whites, blacks, contrast))
    if has_luma_curve:
        y = _rec709_luma_rgb(rgb)
        y_new = y.copy()

        if abs(shadows) > 1e-6:
            s = shadows * 0.01
            if s > 0.0:
                w_sh = (y_new / (y_new + 0.06)) * np.power(1.0 - y_new, 2.2)
                y_new = y_new + s * 0.34 * w_sh
            else:
                y_new = y_new + s * 0.60 * y_new * np.power(1.0 - y_new, 2.0)
            y_new = np.clip(y_new, 0.0, 1.0)

        if abs(highlights) > 1e-6:
            h_amt = highlights * 0.01
            if h_amt < 0.0:
                w_hi = np.power(y_new, 2.1) * (0.25 + 0.75 * (1.0 - y_new) / (1.0 - y_new + 0.05))
                y_new = y_new + h_amt * 0.25 * w_hi
            else:
                y_new = y_new + h_amt * 0.55 * (1.0 - y_new) * (y_new * y_new)
            y_new = np.clip(y_new, 0.0, 1.0)

        if abs(whites) > 1e-6:
            w_amt = whites * 0.01
            if w_amt > 0.0:
                y_new = y_new + w_amt * 0.24 * np.power(y_new, 1.6) * (1.0 - 0.55 * y_new)
            else:
                y_new = y_new + w_amt * 0.18 * np.power(y_new, 1.6)
            y_new = np.clip(y_new, 0.0, 1.0)

        if abs(blacks) > 1e-6:
            b_amt = blacks * 0.01
            if b_amt > 0.0:
                y_new = y_new + b_amt * 0.15 * np.power(1.0 - y_new, 2.2)
            else:
                y_new = y_new + b_amt * 0.45 * y_new * np.power(1.0 - y_new, 2.0)
            y_new = np.clip(y_new, 0.0, 1.0)

        if abs(contrast) > 1e-6:
            c = contrast * 0.01
            y_new = np.clip(y_new - c * 0.11 * np.sin(2.0 * np.pi * y_new), 0.0, 1.0)

        ratio = np.where(y > 1e-4, y_new / np.maximum(y, 1e-4), 1.0)
        ratio = np.clip(ratio, 0.0, 4.0)
        rgb_scaled = rgb * ratio[..., None]
        rgb_added = rgb + (y_new - y)[..., None]
        ratio_weight = (0.75 * np.clip(y / 0.08, 0.0, 1.0))[..., None]
        rgb = np.clip(ratio_weight * rgb_scaled + (1.0 - ratio_weight) * rgb_added, 0.0, 1.0)
        del y, y_new, ratio, rgb_scaled, rgb_added, ratio_weight

    if fade > 1e-6:
        floor = (fade * 0.01) * 0.16
        rgb = np.clip(rgb + floor * np.power(1.0 - rgb, 2.2), 0.0, 1.0)

    return rgb.astype(np.float32)


def _apply_hsl(
    rgb: np.ndarray,
    hsl_cfg: dict[str, dict[str, float]],
    skin_protect_mask: np.ndarray | None,
    protect_skin_in_hsl: bool,
) -> np.ndarray:
    """8-band Lightroom HSL with raised-cosine windows, smooth chroma gate, and face protection."""
    active_bands: list[tuple[int, str, float, float, float]] = []
    for idx, (name, _) in enumerate(HSL_BANDS):
        vals = hsl_cfg.get(name)
        if not vals:
            continue
        dh = float(vals.get("hue", 0.0))
        ds = float(vals.get("saturation", 0.0))
        dl = float(vals.get("luminance", 0.0))
        if abs(dh) > 1e-6 or abs(ds) > 1e-6 or abs(dl) > 1e-6:
            active_bands.append((idx, name, dh, ds, dl))

    if not active_bands:
        return rgb

    h, s, lum, chroma = _rgb_to_hsl(rgb)
    chroma_gate = _smoothstep(0.02, 0.14, chroma)
    del chroma

    skin_atten: np.ndarray | None = None
    if protect_skin_in_hsl and skin_protect_mask is not None:
        skin_atten = 1.0 - 0.88 * skin_protect_mask

    d_hue = np.zeros_like(h)
    d_sat = np.zeros_like(s)
    d_lum = np.zeros_like(lum)

    for idx, name, dh, ds, dl in active_bands:
        w = _hue_band_weight(h, idx)
        if skin_atten is not None and name in ("red", "yellow"):
            w = w * skin_atten
        if abs(dh) > 1e-6:
            d_hue += w * ((dh * 0.01) * 30.0)
        if abs(ds) > 1e-6:
            d_sat += w * (ds * 0.01)
        if abs(dl) > 1e-6:
            d_lum += w * (dl * 0.01)

    d_hue *= chroma_gate
    d_sat *= chroma_gate
    d_lum *= chroma_gate

    h_new = np.mod(h + d_hue, 360.0)
    s_new = np.where(
        d_sat >= 0.0,
        np.clip(s * (1.0 + d_sat * 0.75) + d_sat * 0.25 * s * (1.0 - s), 0.0, 1.0),
        np.clip(s * (1.0 + d_sat), 0.0, 1.0),
    )
    l_new = np.where(
        d_lum >= 0.0,
        np.clip(lum + 0.55 * d_lum * (1.0 - lum) * np.sqrt(np.clip(lum * 2.0, 0.0, 1.0)), 0.0, 1.0),
        np.clip(lum * (1.0 + 0.65 * d_lum), 0.0, 1.0),
    )
    # Prevent HSL darkening of high-luminance skin from inflating RGB chroma into pink blotches.
    orig_c_factor = 1.0 - np.abs(2.0 * lum - 1.0)
    new_c_factor = 1.0 - np.abs(2.0 * l_new - 1.0)
    chroma_cap = np.where(
        (d_lum < -1e-6) & (new_c_factor > orig_c_factor + 1e-4),
        orig_c_factor / np.maximum(new_c_factor, 1e-4),
        1.0,
    )
    s_new = np.clip(s_new * chroma_cap, 0.0, 1.0)
    del h, s, lum, chroma_gate, d_hue, d_sat, d_lum, orig_c_factor, new_c_factor, chroma_cap
    return _hsl_to_rgb(h_new, s_new, l_new)


def _apply_vibrance_and_saturation(
    rgb: np.ndarray,
    vibrance: float,
    saturation: float,
    skin_protect_mask: np.ndarray | None = None,
) -> np.ndarray:
    if abs(vibrance) > 1e-6:
        v = vibrance * 0.01
        bgr_f = rgb[..., ::-1]
        hsv = cv2.cvtColor(bgr_f, cv2.COLOR_BGR2HSV)
        h_deg = hsv[..., 0]
        s = hsv[..., 1]

        if v > 0.0:
            # Guard 340 deg .. 52 deg so flushed pinkish nose/forehead skin is also protected.
            skin_dist = np.abs(np.mod(h_deg - 16.0 + 180.0, 360.0) - 180.0)
            skin_w = 0.5 * (1.0 + np.cos(np.pi * np.clip(skin_dist / 36.0, 0.0, 1.0)))
            if skin_protect_mask is not None:
                skin_w = np.maximum(skin_w, 0.85 * skin_protect_mask)
            skin_atten = 1.0 - 0.78 * skin_w
            sat_room = np.power(1.0 - s, 1.3) * np.clip(s / 0.05, 0.0, 1.0)
            hsv[..., 1] = np.clip(s + v * 0.55 * sat_room * skin_atten, 0.0, 1.0)
        else:
            hsv[..., 1] = np.clip(s * (1.0 + v * 0.65 * (0.4 + 0.6 * s)), 0.0, 1.0)

        rgb = np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[..., ::-1], 0.0, 1.0)
        del hsv

    if abs(saturation) > 1e-6:
        sat = saturation * 0.01
        y = _rec709_luma_rgb(rgb)[..., None]
        factor = (1.0 + sat) if sat <= 0.0 else (1.0 + sat * 0.85)
        rgb = np.clip(y + factor * (rgb - y), 0.0, 1.0)

    return rgb.astype(np.float32)


def _apply_lab_stage(
    rgb: np.ndarray,
    split_tone: dict[str, float] | None,
    clarity: float,
    texture: float,
    sharpen: float,
) -> np.ndarray:
    """Shared single CIELAB pass for split toning (with V2.1 dark-hair guard), clarity, texture, and sharpen."""
    st = split_tone or {}
    hi_sat = float(st.get("highlights_sat", 0.0))
    sh_sat = float(st.get("shadows_sat", 0.0))
    has_split = (hi_sat > 1e-6) or (sh_sat > 1e-6)
    has_clarity = abs(clarity) > 1e-6
    has_texture = abs(texture) > 1e-6
    has_sharpen = abs(sharpen) > 1e-6

    if not (has_split or has_clarity or has_texture or has_sharpen):
        return rgb

    h, w = rgb.shape[:2]
    short_side = float(min(h, w))
    lab = cv2.cvtColor(rgb[..., ::-1], cv2.COLOR_BGR2LAB)
    l_ch = lab[..., 0]
    l_norm = np.clip(l_ch * 0.01, 0.0, 1.0)

    if has_split:
        balance = float(st.get("balance", 0.0)) * 0.01
        mid = max(0.25, min(0.75, 0.5 - balance * 0.20))

        if sh_sat > 1e-6:
            sh_raw = np.clip((mid - l_norm) / max(mid, 1e-4), 0.0, 1.0)
            # V2.1 dark-hair neutral protection: keep pitch-black / dark hair roots untinted.
            deep_guard = _smoothstep(0.05, 0.22, l_norm)
            w_sh = sh_raw * sh_raw * (3.0 - 2.0 * sh_raw) * deep_guard
            sh_ua, sh_ub = _hue_to_lab_unit_vector(float(st.get("shadows_hue", 210.0)))
            scale_sh = (sh_sat * 0.01) * 18.0
            lab[..., 1] += scale_sh * sh_ua * w_sh
            lab[..., 2] += scale_sh * sh_ub * w_sh

        if hi_sat > 1e-6:
            hi_raw = np.clip((l_norm - mid) / max(1.0 - mid, 1e-4), 0.0, 1.0)
            w_hi = hi_raw * hi_raw * (3.0 - 2.0 * hi_raw) * np.clip((1.0 - l_norm) / 0.04, 0.0, 1.0)
            hi_ua, hi_ub = _hue_to_lab_unit_vector(float(st.get("highlights_hue", 40.0)))
            scale_hi = (hi_sat * 0.01) * 24.0
            lab[..., 1] += scale_hi * hi_ua * w_hi
            lab[..., 2] += scale_hi * hi_ub * w_hi

        lab[..., 1] = np.clip(lab[..., 1], -127.0, 127.0)
        lab[..., 2] = np.clip(lab[..., 2], -127.0, 127.0)

    if has_clarity:
        sigma = max(4.0, 0.025 * short_side)
        if max(h, w) > 512:
            half_l = cv2.resize(l_ch, (max(2, w // 2), max(2, h // 2)), interpolation=cv2.INTER_AREA)
            half_blur = cv2.GaussianBlur(half_l, (0, 0), sigmaX=sigma * 0.5, sigmaY=sigma * 0.5)
            l_blur = cv2.resize(half_blur, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            l_blur = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=sigma, sigmaY=sigma)
        mid_w = np.clip(4.0 * l_norm * (1.0 - l_norm), 0.0, 1.0)
        l_ch = np.clip(l_ch + (clarity * 0.01) * 0.55 * mid_w * (l_ch - l_blur), 0.0, 100.0)

    if has_texture:
        sigma = max(1.2, 0.004 * short_side)
        l_blur = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=sigma, sigmaY=sigma)
        l_ch = np.clip(l_ch + (texture * 0.01) * 0.50 * (l_ch - l_blur), 0.0, 100.0)

    if has_sharpen:
        sigma = max(0.8, 0.0014 * short_side)
        l_blur = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=sigma, sigmaY=sigma)
        diff = l_ch - l_blur
        if sharpen > 0.0:
            edge_gate = np.clip((np.abs(diff) - 0.8) / 2.2, 0.0, 1.0)
            l_ch = np.clip(l_ch + (sharpen * 0.01) * 0.90 * diff * edge_gate, 0.0, 100.0)
        else:
            l_ch = np.clip(l_ch + (sharpen * 0.01) * 0.70 * diff, 0.0, 100.0)

    lab[..., 0] = l_ch
    out_bgr = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0.0, 1.0)
    del lab
    return out_bgr[..., ::-1].astype(np.float32)


def _apply_vignette(rgb: np.ndarray, vignette: float) -> np.ndarray:
    if abs(vignette) <= 1e-6:
        return rgb
    h, w = rgb.shape[:2]
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    r2 = (xx * xx + yy * yy) * 0.5
    falloff = np.power(np.clip((r2 - 0.12) / 0.88, 0.0, 1.0), 1.6)
    v = vignette * 0.01
    if v < 0.0:
        gain = 1.0 + v * 0.68 * falloff
        return np.clip(rgb * gain[..., None], 0.0, 1.0).astype(np.float32)
    lift = v * 0.45 * falloff
    return np.clip(rgb + (1.0 - rgb) * lift[..., None], 0.0, 1.0).astype(np.float32)


def _apply_grain(rgb: np.ndarray, grain: float) -> np.ndarray:
    """Deterministic, seeded, resolution-invariant monochrome organic film grain."""
    if grain <= 1e-6:
        return rgb
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest > _GRAIN_REF_SIDE:
        scale = _GRAIN_REF_SIDE / float(longest)
        gh = max(2, int(round(h * scale)))
        gw = max(2, int(round(w * scale)))
    else:
        gh, gw = h, w

    rng = np.random.default_rng(_GRAIN_SEED)
    noise = rng.standard_normal((gh, gw), dtype=np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), sigmaX=0.45, sigmaY=0.45)
    std = float(noise.std())
    if std > 1e-6:
        noise *= (1.0 / std)
    if gh != h or gw != w:
        noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)

    y = _rec709_luma_rgb(rgb)
    env = np.power(np.clip(4.0 * y * (1.0 - y), 0.0, 1.0), 0.55)
    amp = (grain * 0.01) * 0.065
    delta = (noise * amp * env)[..., None]
    return np.clip(rgb + delta, 0.0, 1.0).astype(np.float32)


def develop_image(
    bgr: np.ndarray,
    recipe: dict[str, Any] | str | None,
    alpha: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a Lightroom-style V2.1 float32 develop recipe to a BGR uint8 image deterministically."""
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("bgr must be a 3-channel (H, W, 3) uint8 image")

    cfg = merge_recipe(recipe, None)
    if _is_noop_recipe(cfg):
        return bgr.copy()

    h, w = bgr.shape[:2]
    is_large = (h * w) >= _LARGE_IMAGE_PIXELS
    exposure = cfg.get("exposure", 0.0)
    contrast = cfg.get("contrast", 0.0)
    highlights = cfg.get("highlights", 0.0)
    shadows = cfg.get("shadows", 0.0)
    whites = cfg.get("whites", 0.0)
    blacks = cfg.get("blacks", 0.0)
    fade = cfg.get("fade", 0.0)
    temperature = cfg.get("temperature", 0.0)
    tint = cfg.get("tint", 0.0)
    vibrance = cfg.get("vibrance", 0.0)
    saturation = cfg.get("saturation", 0.0)
    hsl_cfg: dict[str, dict[str, float]] = cfg.get("hsl") or {}
    protect_skin_in_hsl = bool(cfg.get("protect_skin_in_hsl", True))
    split_tone: dict[str, float] | None = cfg.get("split_tone")
    clarity = cfg.get("clarity", 0.0)
    texture = cfg.get("texture", 0.0)
    sharpen = cfg.get("sharpen", 0.0)
    vignette = cfg.get("vignette", 0.0)
    face_brighten = cfg.get("face_brighten", 0.0)
    face_warmth = cfg.get("face_warmth", 0.0)
    face_feather = cfg.get("face_feather", 0.35)
    face_protect_features = bool(cfg.get("face_protect_features", True))
    face_selector = cfg.get("face_selector", "all")
    face_confidence = cfg.get("face_confidence", 0.65)
    background_exposure = cfg.get("background_exposure", 0.0)
    grain = cfg.get("grain", 0.0)

    need_face_fill = (face_brighten > 1e-6) or (abs(face_warmth) > 1e-6)
    need_bg_exposure = abs(background_exposure) > 1e-6
    need_hsl_skin_protect = (
        protect_skin_in_hsl
        and (_has_active_band(hsl_cfg, "red") or _has_active_band(hsl_cfg, "yellow") or vibrance > 1e-6)
    )

    all_faces: list[dict[str, Any]] = []
    selected_faces: list[dict[str, Any]] = []
    skin_protect_mask: np.ndarray | None = None
    subject_shield_mask: np.ndarray | None = None
    working_bgr = bgr

    # --- Stage 0: Face detection + guided-filter CIELAB fill light ---
    if need_face_fill or need_bg_exposure or need_hsl_skin_protect:
        threads = cv2.getNumThreads()
        try:
            cv2.setNumThreads(1)
            all_faces = detect_faces(bgr, confidence=face_confidence)
            if need_face_fill or need_bg_exposure:
                selected_faces = _select_faces(all_faces, face_selector)

            gray_norm = (
                cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
                if (selected_faces or (need_hsl_skin_protect and all_faces))
                else None
            )
            alpha_norm = (
                alpha.astype(np.float32) * (1.0 / 255.0)
                if (alpha is not None and alpha.shape[:2] == (h, w))
                else None
            )

            selected_mask: np.ndarray | None = None
            if selected_faces and gray_norm is not None:
                selected_mask = np.zeros((h, w), dtype=np.float32)
                for face in selected_faces:
                    (y0, y1, x0, x1), fm = _single_face_mask(
                        gray_norm, face, face_feather, face_protect_features
                    )
                    selected_mask[y0:y1, x0:x1] = np.maximum(selected_mask[y0:y1, x0:x1], fm)
                if alpha_norm is not None:
                    selected_mask *= alpha_norm
                if need_face_fill:
                    working_bgr = _apply_fill_light(working_bgr, selected_mask, face_brighten, face_warmth)
                if need_bg_exposure:
                    subject_shield_mask = _build_subject_shield_mask((h, w), selected_faces, selected_mask)
                del selected_mask

            if need_hsl_skin_protect and all_faces and gray_norm is not None:
                skin_protect_mask = np.zeros((h, w), dtype=np.float32)
                for face in all_faces:
                    (y0, y1, x0, x1), fm = _single_face_mask(gray_norm, face, 0.30, False)
                    skin_protect_mask[y0:y1, x0:x1] = np.maximum(skin_protect_mask[y0:y1, x0:x1], fm)
                if alpha_norm is not None:
                    skin_protect_mask *= alpha_norm
            del gray_norm, alpha_norm
        finally:
            cv2.setNumThreads(threads)

    has_linear_ops = (
        abs(exposure) > 1e-6
        or abs(temperature) > 1e-6
        or abs(tint) > 1e-6
        or (need_bg_exposure and subject_shield_mask is not None)
    )
    has_post_ops = (
        has_linear_ops
        or any(abs(v) > 1e-6 for v in (contrast, highlights, shadows, whites, blacks, fade))
        or any(_has_active_band(hsl_cfg, b) for b in HSL_BAND_NAMES)
        or abs(vibrance) > 1e-6
        or abs(saturation) > 1e-6
        or bool(split_tone and (split_tone.get("highlights_sat", 0.0) > 1e-6 or split_tone.get("shadows_sat", 0.0) > 1e-6))
        or any(abs(v) > 1e-6 for v in (clarity, texture, sharpen, vignette, grain))
    )
    if not has_post_ops:
        return working_bgr.copy() if working_bgr is bgr else np.ascontiguousarray(working_bgr, dtype=np.uint8)

    # --- Stage 1: Linear-light WB (V2.1 dark-hair neutral protection), Exposure, Background Exposure ---
    if has_linear_ops:
        lin = _SRGB_U8_TO_LINEAR[working_bgr[..., ::-1]]

        if abs(temperature) > 1e-6 or abs(tint) > 1e-6:
            t_norm = temperature * 0.01
            ti_norm = tint * 0.01
            r_g = 2.0 ** (t_norm * 0.35 + ti_norm * 0.12)
            # V2.1 Planckian green attenuation on negative temp avoids cyan-green casts on dark/ash hair.
            g_g = 2.0 ** (-ti_norm * 0.22 + min(0.0, t_norm) * 0.06)
            b_g = 2.0 ** (-t_norm * 0.40 + ti_norm * 0.12)
            luma_norm = 0.2126 * r_g + 0.7152 * g_g + 0.0722 * b_g
            gains = np.array([r_g / luma_norm, g_g / luma_norm, b_g / luma_norm], dtype=np.float32)

            # Attenuate WB tint in near-clipped speculars AND deep darks so pure whites & dark hair stay clean.
            max_ch = np.maximum(np.maximum(lin[..., 0], lin[..., 1]), lin[..., 2])
            spec_fade = 1.0 - 0.65 * np.power(np.clip((max_ch - 0.82) / 0.18, 0.0, 1.0), 2.0)
            shadow_fade = 0.45 + 0.55 * _smoothstep(0.015, 0.14, max_ch)
            wb_weight = spec_fade * shadow_fade
            eff_gains = 1.0 + (gains[None, None, :] - 1.0) * wb_weight[..., None]
            lin *= eff_gains
            del max_ch, spec_fade, shadow_fade, wb_weight, eff_gains

        if abs(exposure) > 1e-6:
            ev_gain = float(2.0 ** exposure)
            if exposure > 0.0:
                y_lin = _rec709_luma_rgb(lin)
                y_lifted = y_lin * ev_gain
                knee = max(0.42, 0.85 - 0.35 * min(exposure, 1.2))
                y_rolled = _reinhard_shoulder(y_lifted, knee)
                scale_y = np.where(y_lin > 1e-6, y_rolled / np.maximum(y_lin, 1e-6), ev_gain)
                lin *= scale_y[..., None]
                max_c = np.maximum(np.maximum(lin[..., 0], lin[..., 1]), lin[..., 2])
                over = max_c > 1.0
                if np.any(over):
                    y_c = np.clip(y_rolled, 0.0, 0.999)
                    blend = np.where(over, (1.0 - y_c) / np.maximum(max_c - y_c, 1e-5), 1.0)
                    blend = np.clip(blend, 0.0, 1.0)[..., None]
                    lin = y_c[..., None] + blend * (lin - y_c[..., None])
                del y_lin, y_lifted, y_rolled, scale_y, max_c, over
            else:
                lin *= ev_gain

        if need_bg_exposure and subject_shield_mask is not None:
            bg_mask = 1.0 - subject_shield_mask
            bg_gain = np.power(2.0, background_exposure * bg_mask).astype(np.float32)
            lin *= bg_gain[..., None]
            if background_exposure > 0.0:
                lin = _reinhard_shoulder(lin, 0.86)
            del bg_mask, bg_gain, subject_shield_mask

        rgb = _linear_to_srgb_fast(lin)
        del lin
    else:
        rgb = working_bgr[..., ::-1].astype(np.float32) * (1.0 / 255.0)

    if working_bgr is not bgr:
        del working_bgr
    if is_large:
        gc.collect()

    # --- Stage 2: Tone Curve & Fade ---
    rgb = _apply_tone_curve(rgb, highlights, shadows, whites, blacks, contrast, fade)

    # --- Stage 3: 8-Band Lightroom HSL ---
    if hsl_cfg:
        rgb = _apply_hsl(rgb, hsl_cfg, skin_protect_mask, protect_skin_in_hsl)
    if is_large:
        gc.collect()

    # --- Stage 4: Global Vibrance & Saturation ---
    rgb = _apply_vibrance_and_saturation(rgb, vibrance, saturation, skin_protect_mask)
    del skin_protect_mask

    # --- Stage 5 & 6: Shared CIELAB Split Tone + Clarity + Texture + Sharpen ---
    rgb = _apply_lab_stage(rgb, split_tone, clarity, texture, sharpen)
    if is_large:
        gc.collect()

    # --- Stage 7: Vignette ---
    rgb = _apply_vignette(rgb, vignette)

    # --- Stage 8: Deterministic Resolution-Invariant Film Grain ---
    rgb = _apply_grain(rgb, grain)

    # Single final 8-bit quantization.
    out_bgr = np.rint(np.clip(rgb[..., ::-1], 0.0, 1.0) * 255.0).astype(np.uint8)
    del rgb
    if is_large:
        gc.collect()
    return np.ascontiguousarray(out_bgr)


# ---------------------------------------------------------------------------
# Editorial Contact Sheet Renderer (4x1 Portrait Strip + High-Contrast Badges)
# ---------------------------------------------------------------------------

def _load_font(size: int, *, bold: bool = False, prefer_cjk: bool = False) -> tuple[Any, bool]:
    """Load a crisp TrueType font and report whether it supports CJK glyphs."""
    cjk_candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
    ]
    latin_candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial Bold.ttf",
            "/Library/Fonts/Arial.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf",
        ]
    )
    if prefer_cjk:
        for path in cjk_candidates:
            if os.path.isfile(path):
                try:
                    return ImageFont.truetype(path, size=size), True
                except Exception:
                    continue
    for path in latin_candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size), False
            except Exception:
                continue
    return ImageFont.load_default(), False


def _has_non_ascii(text: str) -> bool:
    return any(ord(ch) > 127 for ch in text)


def _extract_badge_text(label: str, idx: int) -> str:
    clean = str(label or "").strip()
    if clean.lower() == "original":
        return "ORIG"
    m = re.match(r"^#?(\d+)\b", clean)
    if m:
        return f"#{m.group(1)}"
    return f"#{idx + 1}"


def render_contact_sheet(
    panels: list[tuple[str, np.ndarray]],
    max_cell_side: int = 768,
    *,
    fmt: str = "jpeg",
    quality: int = 92,
    show_badges: bool = True,
) -> bytes:
    """Render a crisp numbered comparison sheet on dark charcoal (#141416).

    For 4 vertical portrait panels (aspect < 0.85), lays out a 4x1 wide horizontal
    strip so chat UIs display every portrait large inline; landscape uses 2x2.
    """
    if not panels:
        raise ValueError("panels must contain at least one (label, bgr) item")
    if max_cell_side < 64:
        raise ValueError("max_cell_side must be >= 64")

    n = len(panels)
    first_h, first_w = panels[0][1].shape[:2]
    aspect = first_w / float(max(first_h, 1))

    if n == 1:
        cols, rows = 1, 1
    elif n == 2:
        cols, rows = 2, 1
    elif n == 3:
        cols, rows = 3, 1
    elif n == 4:
        cols, rows = (4, 1) if aspect < 0.85 else (2, 2)
    elif n in (5, 6):
        cols, rows = (2, 3) if aspect > 1.35 else (3, 2)
    else:
        cols = int(math.ceil(math.sqrt(n)))
        rows = int(math.ceil(n / float(cols)))

    if first_w >= first_h:
        cell_w = max_cell_side
        cell_h = max(64, int(round(max_cell_side / max(aspect, 1e-3))))
    else:
        cell_h = max_cell_side
        cell_w = max(64, int(round(max_cell_side * aspect)))

    ref_side = max(cell_w, cell_h)
    pad = max(18, int(round(ref_side * 0.032)))
    gap = max(16, int(round(ref_side * 0.024)))
    label_h = max(44, int(round(ref_side * 0.068)))
    font_size = max(16, int(round(label_h * 0.44)))
    badge_font_size = max(20, int(round(ref_side * 0.044)))

    any_non_ascii = any(_has_non_ascii(str(lbl or "")) for lbl, _ in panels)
    font, font_has_cjk = _load_font(font_size, bold=False, prefer_cjk=any_non_ascii)
    badge_font, _ = _load_font(badge_font_size, bold=True, prefer_cjk=False)

    card_w = cell_w
    card_h = cell_h + label_h
    canvas_w = pad * 2 + cols * card_w + (cols - 1) * gap
    canvas_h = pad * 2 + rows * card_h + (rows - 1) * gap

    bg_color = (20, 20, 22)          # #141416
    card_bg = (28, 28, 32)           # #1C1C20
    border_color = (50, 50, 58)      # #32323A
    text_primary = (244, 244, 248)   # #F4F4F8
    text_muted = (182, 184, 194)     # #B6B8C2
    badge_bg = (16, 16, 20)          # high-contrast charcoal pill
    badge_border = (255, 214, 102)   # warm gold hairline
    badge_text = (255, 255, 255)
    orig_border = (180, 184, 196)

    canvas = Image.new("RGB", (canvas_w, canvas_h), bg_color)
    draw = ImageDraw.Draw(canvas)

    for idx, (label, bgr) in enumerate(panels):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (card_w + gap)
        y0 = pad + r * (card_h + gap)

        draw.rectangle([x0 - 1, y0 - 1, x0 + card_w, y0 + card_h], fill=card_bg, outline=border_color, width=1)

        ph, pw = bgr.shape[:2]
        scale = min(cell_w / float(pw), cell_h / float(ph))
        tw = max(1, int(round(pw * scale)))
        th = max(1, int(round(ph * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized_bgr = cv2.resize(bgr, (tw, th), interpolation=interp)
        rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        tile = Image.fromarray(rgb, mode="RGB")

        ox = x0 + (cell_w - tw) // 2
        oy = y0 + (cell_h - th) // 2
        canvas.paste(tile, (ox, oy))

        # High-contrast corner badge (#1..#4 / ORIG)
        if show_badges:
            btxt = _extract_badge_text(label, idx)
            bb = draw.textbbox((0, 0), btxt, font=badge_font)
            bw_txt = bb[2] - bb[0]
            bh_txt = bb[3] - bb[1]
            bpad_x = max(12, int(round(badge_font_size * 0.48)))
            bpad_y = max(7, int(round(badge_font_size * 0.28)))
            bx0 = ox + max(10, int(round(ref_side * 0.018)))
            by0 = oy + max(10, int(round(ref_side * 0.018)))
            bx1 = bx0 + bw_txt + bpad_x * 2
            by1 = by0 + bh_txt + bpad_y * 2
            radius = max(8, int(round((by1 - by0) * 0.35)))
            outline_col = orig_border if btxt == "ORIG" else badge_border
            draw.rounded_rectangle(
                [bx0, by0, bx1, by1],
                radius=radius,
                fill=badge_bg,
                outline=outline_col,
                width=2,
            )
            draw.text((bx0 + bpad_x - bb[0], by0 + bpad_y - bb[1]), btxt, font=badge_font, fill=badge_text)

        # Clean label strip below the image.
        strip_y0 = y0 + cell_h
        draw.line([(x0, strip_y0), (x0 + card_w - 1, strip_y0)], fill=border_color, width=1)

        text = str(label or "").strip()
        if text and (not font_has_cjk) and _has_non_ascii(text):
            # Avoid tofu boxes on minimal Linux containers lacking CJK fonts.
            ascii_clean = text.replace("·", "-").encode("ascii", "ignore").decode("ascii").strip()
            text = ascii_clean or _extract_badge_text(label, idx)

        if text:
            max_text_w = card_w - 28
            display_text = text
            bbox = draw.textbbox((0, 0), display_text, font=font)
            while (bbox[2] - bbox[0]) > max_text_w and len(display_text) > 4:
                display_text = display_text[:-2].rstrip() + "..."
                bbox = draw.textbbox((0, 0), display_text, font=font)

            text_h = bbox[3] - bbox[1]
            tx = x0 + 14
            ty = strip_y0 + (label_h - text_h) // 2 - bbox[1]
            fill_col = text_muted if display_text.lower() == "original" else text_primary
            draw.text((tx, ty), display_text, font=font, fill=fill_col)

    out = io.BytesIO()
    norm_fmt = (fmt or "jpeg").strip().lower()
    if norm_fmt == "jpg":
        norm_fmt = "jpeg"
    if norm_fmt == "png":
        canvas.save(out, format="PNG", optimize=True)
    elif norm_fmt == "jpeg":
        canvas.save(out, format="JPEG", quality=max(1, min(100, int(quality))), optimize=True, subsampling=0)
    else:
        raise ValueError(f"Unsupported contact sheet format {fmt!r}; expected 'png' or 'jpeg'")
    return out.getvalue()


# ---------------------------------------------------------------------------
# High-Level ChatGPT Code Interpreter APIs (File-Path Friendly & Memory-Safe)
# ---------------------------------------------------------------------------

def render_variants(
    image_path: str | os.PathLike[str],
    variants: list[str | dict[str, Any]] | None = None,
    out_path: str | os.PathLike[str] | None = None,
    *,
    preview_max_side: int = 1024,
    max_cell_side: int = 768,
    include_original: bool = False,
    fmt: str = "png",
    quality: int = 92,
) -> dict[str, Any]:
    """Render 1-6 darkroom portrait styles into a numbered comparison sheet.

    Defaults to 4 distinct curated presets (`DEFAULT_VARIANT_PRESETS`) laid out as a
    4x1 horizontal strip for vertical portraits with high-contrast badges `#1`..`#4`.
    Downscales immediately after load so 24MP-40MP images stay memory-safe in sandboxes.
    """
    raw_specs = list(variants) if variants is not None else list(DEFAULT_VARIANT_PRESETS)
    if not (1 <= len(raw_specs) <= 6):
        raise ValueError("variants must contain between 1 and 6 style specs")

    resolved_specs: list[tuple[int, str | None, str, str, dict[str, Any]]] = []
    for idx, item in enumerate(raw_specs, start=1):
        if isinstance(item, str):
            key = item.strip()
            if key not in PRESET_RECIPES:
                raise ValueError(
                    f"Unknown preset {item!r}; available: {', '.join(PRESET_RECIPES)}"
                )
            preset_entry = PRESET_RECIPES[key]
            recipe = merge_recipe(None, preset_entry["recipe"])
            resolved_specs.append((idx, key, preset_entry["label"], preset_entry["name"], recipe))
        elif isinstance(item, dict):
            preset_key = str(item.get("preset") or "").strip() or None
            base_recipe = PRESET_RECIPES[preset_key]["recipe"] if (preset_key and preset_key in PRESET_RECIPES) else None
            if preset_key and preset_key not in PRESET_RECIPES:
                raise ValueError(
                    f"Unknown preset {preset_key!r}; available: {', '.join(PRESET_RECIPES)}"
                )
            recipe = merge_recipe(base_recipe, item.get("recipe"))
            if item.get("overrides"):
                recipe = merge_recipe(recipe, item.get("overrides"))
            default_label = PRESET_RECIPES[preset_key]["label"] if preset_key else f"Look {idx}"
            default_name = PRESET_RECIPES[preset_key]["name"] if preset_key else default_label
            label = str(item.get("label") or item.get("name") or default_label).strip()[:48]
            display_name = str(item.get("name") or default_name).strip()[:48]
            resolved_specs.append((idx, preset_key, label, display_name, recipe))
        else:
            raise ValueError(f"Variant #{idx} must be a preset key string or spec dict")

    bgr, alpha, _icc, raw_bytes = read_image_file(image_path)
    del raw_bytes
    prev_bgr = resize_preview(bgr, max_side=max(256, int(preview_max_side)))
    prev_alpha: np.ndarray | None = None
    if alpha is not None:
        if prev_bgr.shape[:2] != alpha.shape[:2]:
            prev_alpha = cv2.resize(alpha, (prev_bgr.shape[1], prev_bgr.shape[0]), interpolation=cv2.INTER_AREA)
        else:
            prev_alpha = alpha.copy()
    del bgr, alpha
    gc.collect()

    panels: list[tuple[str, np.ndarray]] = []
    if include_original:
        panels.append(("Original", prev_bgr))

    variant_results: list[dict[str, Any]] = []
    for idx, preset_key, label, display_name, recipe in resolved_specs:
        graded = develop_image(prev_bgr, recipe, alpha=prev_alpha)
        panels.append((f"{idx} - {label}", graded))
        variant_results.append({
            "index": idx,
            "preset": preset_key,
            "label": label,
            "name": display_name,
            "recipe": recipe,
            "recipe_code": export_recipe_code(recipe),
        })

    sheet_bytes = render_contact_sheet(
        panels,
        max_cell_side=min(int(max_cell_side), int(preview_max_side)),
        fmt=fmt,
        quality=quality,
        show_badges=True,
    )

    n_panels = len(panels)
    ph, pw = prev_bgr.shape[:2]
    aspect = pw / float(max(ph, 1))
    if n_panels == 4:
        layout = "4x1" if aspect < 0.85 else "2x2"
    elif n_panels <= 3:
        layout = f"{n_panels}x1"
    elif n_panels in (5, 6):
        layout = "2x3" if aspect > 1.35 else "3x2"
    else:
        cols = int(math.ceil(math.sqrt(n_panels)))
        rows = int(math.ceil(n_panels / float(cols)))
        layout = f"{cols}x{rows}"

    norm_fmt = "jpeg" if (fmt or "png").strip().lower() in ("jpg", "jpeg") else "png"
    ext = "jpg" if norm_fmt == "jpeg" else "png"
    if out_path is None:
        stem = _safe_stem(image_path)
        dest_path = os.path.join("/tmp", f"{stem}_variants.{ext}")
    else:
        dest_path = os.path.abspath(os.fspath(out_path))
    os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
    with open(dest_path, "wb") as f:
        f.write(sheet_bytes)

    with Image.open(io.BytesIO(sheet_bytes)) as probe:
        sheet_w, sheet_h = probe.size

    del panels, prev_bgr, prev_alpha
    gc.collect()

    return {
        "sheet_path": dest_path,
        "width": int(sheet_w),
        "height": int(sheet_h),
        "layout": layout,
        "format": norm_fmt,
        "bytes": len(sheet_bytes),
        "variants": variant_results,
    }


def develop_photo(
    image_path: str | os.PathLike[str],
    recipe: dict[str, Any] | str | None = None,
    overrides: dict[str, Any] | None = None,
    out_path: str | os.PathLike[str] | None = None,
    *,
    output_format: str = "png",
    quality: int = 95,
    max_side: int | None = None,
) -> dict[str, Any]:
    """Develop a full-resolution portrait from disk using V2.1 float32 darkroom math.

    `recipe` accepts a recipe dict, a `PRESET_RECIPES` key (e.g. `'warm_film'`),
    or a shareable `'PS1:...'` recipe code. `overrides` deep-merges on top.
    Preserves EXIF orientation, ICC profile, and optional alpha channel.
    """
    merged = merge_recipe(recipe, overrides)

    norm_fmt = (output_format or "png").strip().lower()
    if norm_fmt == "jpg":
        norm_fmt = "jpeg"
    if norm_fmt not in ("png", "jpeg", "webp"):
        raise ValueError(f"Unsupported output_format {output_format!r}; expected 'png', 'jpeg', or 'webp'")

    bgr, alpha, icc, raw_bytes = read_image_file(image_path)
    del raw_bytes

    if max_side is not None and max(bgr.shape[:2]) > int(max_side):
        bgr = resize_preview(bgr, max_side=int(max_side))
        if alpha is not None:
            alpha = cv2.resize(alpha, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_AREA)

    out_bgr = develop_image(bgr, merged, alpha=alpha)
    del bgr
    gc.collect()

    out_h, out_w = out_bgr.shape[:2]
    out_bytes = write_image_bytes(
        out_bgr,
        alpha if norm_fmt in ("png", "webp") else None,
        icc,
        fmt=norm_fmt,
        quality=int(quality),
    )
    del out_bgr, alpha
    gc.collect()

    ext = "jpg" if norm_fmt == "jpeg" else norm_fmt
    if out_path is None:
        stem = _safe_stem(image_path)
        dest_path = os.path.join("/tmp", f"{stem}_developed.{ext}")
    else:
        dest_path = os.path.abspath(os.fspath(out_path))
    os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
    with open(dest_path, "wb") as f:
        f.write(out_bytes)

    return {
        "out_path": dest_path,
        "format": norm_fmt,
        "width": int(out_w),
        "height": int(out_h),
        "bytes": len(out_bytes),
        "recipe": merged,
        "recipe_code": export_recipe_code(merged),
    }


def brighten_face(
    image_path: str | os.PathLike[str],
    amount: float = 0.45,
    warmth: float = 0.0,
    *,
    feather: float = 0.35,
    protect_features: bool = True,
    face_selector: str = "all",
    confidence: float = 0.65,
    out_path: str | os.PathLike[str] | None = None,
    output_format: str = "png",
    quality: int = 95,
) -> dict[str, Any]:
    """Apply standalone edge-aware CIELAB face fill light to a portrait photo."""
    recipe = merge_recipe(None, {
        "face_brighten": float(amount),
        "face_warmth": float(warmth),
        "face_feather": float(feather),
        "face_protect_features": bool(protect_features),
        "face_selector": face_selector,
        "face_confidence": float(confidence),
    })

    if out_path is None:
        norm_fmt = "jpg" if (output_format or "png").strip().lower() in ("jpg", "jpeg") else (output_format or "png").strip().lower()
        out_path = os.path.join("/tmp", f"{_safe_stem(image_path)}_brightened.{norm_fmt}")

    # Count selected faces cheaply on a preview pass for metadata parity with portrait.py.
    bgr, alpha, icc, raw_bytes = read_image_file(image_path)
    del raw_bytes
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        all_faces = detect_faces(bgr, confidence=float(confidence))
        selected = _select_faces(all_faces, face_selector)
    finally:
        cv2.setNumThreads(threads)

    out_bgr = develop_image(bgr, recipe, alpha=alpha)
    del bgr
    gc.collect()

    norm_fmt = "jpeg" if (output_format or "png").strip().lower() == "jpg" else (output_format or "png").strip().lower()
    out_h, out_w = out_bgr.shape[:2]
    out_bytes = write_image_bytes(
        out_bgr,
        alpha if norm_fmt in ("png", "webp") else None,
        icc,
        fmt=norm_fmt,
        quality=int(quality),
    )
    del out_bgr, alpha
    gc.collect()

    dest_path = os.path.abspath(os.fspath(out_path))
    os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
    with open(dest_path, "wb") as f:
        f.write(out_bytes)

    return {
        "out_path": dest_path,
        "format": norm_fmt,
        "width": int(out_w),
        "height": int(out_h),
        "bytes": len(out_bytes),
        "faces": len(selected),
        "recipe": recipe,
        "recipe_code": export_recipe_code(recipe),
    }


# ===========================================================================
# PART 2: PORTRAIT BURST CULLING ENGINE (sourced from src/cull_core.py)
# ===========================================================================

# ---------------------------------------------------------------------------
# Internal Constants (prefixed with _CULL_ to stay collision-free if merged)
# ---------------------------------------------------------------------------

_CULL_DETECT_MAX_SIDE = 960
_CULL_SHADOW_GAMMA = 0.55
_CULL_MAX_PER_SHEET = 6

_CULL_EXIF_TAGS: dict[int, str] = {
    int(k): str(v) for k, v in getattr(ExifTags, "TAGS", {}).items()
}
_CULL_EXIF_IFD_TAG = 0x8769  # ExifOffset sub-IFD

_CULL_FLAG_SHORT_LABELS: dict[str, str] = {
    "blurry_eyes": "BLUR",
    "soft_focus": "SOFT",
    "overexposed_face": "OVEREXP",
    "underexposed_face": "UNDEREXP",
    "possible_blink": "BLINK?",
    "face_edge_clipped": "CLIP",
    "no_face_detected": "NO FACE",
}

_CULL_CRITICAL_FLAGS: frozenset[str] = frozenset({
    "blurry_eyes",
    "overexposed_face",
    "underexposed_face",
    "no_face_detected",
})


# ---------------------------------------------------------------------------
# 1. Robust Image Ingestion & EXIF Metadata
# ---------------------------------------------------------------------------

def _cull_safe_float(val: Any) -> float | None:
    """Convert Pillow IFDRational, tuple(num, den), or numeric value to float."""
    if val is None:
        return None
    try:
        if isinstance(val, (tuple, list)) and len(val) == 2:
            den = float(val[1])
            return float(val[0]) / den if den != 0.0 else None
        return float(val)
    except Exception:
        return None


def _cull_format_exposure(val: Any) -> str | None:
    """Format EXIF exposure time into readable shutter string like '1/250s'."""
    sec = _cull_safe_float(val)
    if sec is None or sec <= 0.0:
        return None
    if sec < 0.5:
        denom = max(1, int(round(1.0 / sec)))
        return f"1/{denom}s"
    return f"{sec:.2f}s"


def _cull_extract_exif(img: Image.Image) -> dict[str, Any]:
    """Safely extract lightweight portrait EXIF metadata without ever raising."""
    meta: dict[str, Any] = {
        "original_orientation": 1,
        "timestamp": None,
        "camera": None,
        "focal_length_mm": None,
        "f_number": None,
        "exposure_time": None,
        "iso": None,
    }
    try:
        exif = img.getexif()
        if not exif:
            return meta

        base: dict[str, Any] = {}
        for tag_id, value in exif.items():
            name = _CULL_EXIF_TAGS.get(int(tag_id), str(tag_id))
            base[name] = value

        # Merge Exif sub-IFD (focal length, FNumber, ExposureTime, ISO, DateTimeOriginal).
        sub_ifd: dict[str, Any] = {}
        if hasattr(exif, "get_ifd"):
            try:
                raw_sub = exif.get_ifd(_CULL_EXIF_IFD_TAG)
                if isinstance(raw_sub, dict):
                    for tag_id, value in raw_sub.items():
                        name = _CULL_EXIF_TAGS.get(int(tag_id), str(tag_id))
                        sub_ifd[name] = value
            except Exception:
                pass

        orient = base.get("Orientation")
        if isinstance(orient, int) and 1 <= orient <= 8:
            meta["original_orientation"] = orient

        ts = (
            sub_ifd.get("DateTimeOriginal")
            or sub_ifd.get("DateTimeDigitized")
            or base.get("DateTimeOriginal")
            or base.get("DateTime")
        )
        if ts is not None:
            meta["timestamp"] = str(ts).strip() or None

        make = str(base.get("Make") or "").strip()
        model = str(base.get("Model") or "").strip()
        if make and model:
            camera = model if model.lower().startswith(make.lower()) else f"{make} {model}"
        else:
            camera = model or make or None
        meta["camera"] = camera

        fl = _cull_safe_float(sub_ifd.get("FocalLength") or base.get("FocalLength"))
        if fl is not None and fl > 0.0:
            meta["focal_length_mm"] = round(fl, 1)

        fn = _cull_safe_float(sub_ifd.get("FNumber") or base.get("FNumber"))
        if fn is not None and fn > 0.0:
            meta["f_number"] = round(fn, 2)

        exp = _cull_format_exposure(sub_ifd.get("ExposureTime") or base.get("ExposureTime"))
        if exp is not None:
            meta["exposure_time"] = exp

        iso_raw = (
            sub_ifd.get("ISOSpeedRatings")
            or sub_ifd.get("PhotographicSensitivity")
            or base.get("ISOSpeedRatings")
            or base.get("PhotographicSensitivity")
        )
        if isinstance(iso_raw, (tuple, list)) and iso_raw:
            iso_raw = iso_raw[0]
        if iso_raw is not None:
            try:
                meta["iso"] = int(iso_raw)
            except Exception:
                pass
    except Exception:
        pass
    return meta


def load_portrait_rgb(path: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Load JPG/PNG/WebP portrait as upright RGB uint8 array with safe EXIF metadata.

    Always applies ``PIL.ImageOps.exif_transpose`` so vertical smartphone and
    camera portraits remain upright regardless of EXIF Orientation tags.

    Args:
        path: Path to an image file.

    Returns:
        Tuple of ``(rgb_array, metadata)`` where ``rgb_array`` has shape
        ``(H, W, 3)`` and dtype ``np.uint8`` in RGB order.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file cannot be decoded as an image.
    """
    path_str = os.fspath(path)
    if not os.path.isfile(path_str):
        raise FileNotFoundError(f"Image file not found: {path_str}")

    file_size = os.path.getsize(path_str)
    if file_size <= 0:
        raise ValueError(f"Image file is empty: {path_str}")

    readable_path, used_sips_heic = _resolve_readable_image_path(path_str)

    try:
        with Image.open(readable_path) as raw_img:
            if used_sips_heic:
                img_format = Path(path_str).suffix.lstrip(".").upper() or "HEIC"
            else:
                img_format = str(raw_img.format or Path(path_str).suffix.lstrip(".").upper() or "UNKNOWN")
            exif_meta = _cull_extract_exif(raw_img)
            if used_sips_heic and not exif_meta.get("timestamp"):
                sips_ts = _sips_extract_creation_timestamp(path_str)
                if sips_ts:
                    exif_meta["timestamp"] = sips_ts
            orig_orientation = int(exif_meta.get("original_orientation", 1))

            # Apply EXIF orientation before converting to RGB array.
            upright = ImageOps.exif_transpose(raw_img)

            # Handle unusual modes (16-bit grayscale, palette, RGBA, CMYK) cleanly.
            if upright.mode == "RGBA":
                bg = Image.new("RGB", upright.size, (20, 20, 22))
                bg.paste(upright, mask=upright.split()[3])
                rgb_img = bg
            elif upright.mode in ("I;16", "I;16L", "I;16B", "I"):
                arr16 = np.asarray(upright, dtype=np.float32)
                max_val = float(arr16.max()) if arr16.size else 1.0
                scale = 255.0 / max(max_val, 1.0)
                u8 = np.clip(np.rint(arr16 * scale), 0, 255).astype(np.uint8)
                rgb_img = Image.fromarray(u8, mode="L").convert("RGB")
            elif upright.mode != "RGB":
                rgb_img = upright.convert("RGB")
            else:
                rgb_img = upright

            rgb = np.ascontiguousarray(np.asarray(rgb_img, dtype=np.uint8))
    except Exception as exc:
        raise ValueError(f"Failed to read image '{os.path.basename(path_str)}': {exc}") from exc

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] < 8 or rgb.shape[1] < 8:
        raise ValueError(f"Unsupported or degenerate image dimensions for '{os.path.basename(path_str)}': {rgb.shape}")

    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    metadata: dict[str, Any] = {
        **exif_meta,
        "width": w,
        "height": h,
        "format": img_format,
        "file_size_bytes": int(file_size),
        "exif_transposed": orig_orientation != 1,
    }
    return rgb, metadata


# ---------------------------------------------------------------------------
# 2. Face & Eye Detection (3-Tier Fallback: YuNet -> Haar -> Upper-Center)
# ---------------------------------------------------------------------------

def _cull_resolve_yunet_model(yunet_model_path: str | None = None) -> str | None:
    """Locate YuNet ONNX weights across explicit path, /mnt/data, yunet_weights, and /tmp."""
    direct_candidates = [
        yunet_model_path,
        os.environ.get("YUNET_MODEL_PATH"),
        os.environ.get("CW_YUNET_MODEL"),
        "/mnt/data/yunet.onnx",
    ]
    for cand in direct_candidates:
        if cand and os.path.isfile(cand) and os.path.getsize(cand) > 10_000:
            return cand

    # Try self-extracting yunet_weights module (standard GPT Builder upload).
    here = os.path.dirname(os.path.abspath(__file__))
    search_dirs = [
        "/mnt/data",
        here,
        os.path.abspath(os.path.join(here, "..", "bundle")),
    ]
    added_dirs: list[str] = []
    try:
        for d in search_dirs:
            if os.path.isdir(d) and d not in sys.path:
                sys.path.insert(0, d)
                added_dirs.append(d)
        import yunet_weights  # type: ignore

        if hasattr(yunet_weights, "ensure_yunet_model"):
            extracted = yunet_weights.ensure_yunet_model()
            if extracted and os.path.isfile(extracted) and os.path.getsize(extracted) > 10_000:
                return str(extracted)
    except Exception:
        pass
    finally:
        for d in added_dirs:
            try:
                sys.path.remove(d)
            except ValueError:
                pass

    # Fallback direct file checks.
    fallback_candidates = [
        "/tmp/yunet.onnx",
        os.path.join(here, "yunet.onnx"),
        os.path.abspath(os.path.join(here, "..", "ref", "yunet.onnx")),
        os.path.abspath(os.path.join(here, "..", "bundle", "yunet.onnx")),
    ]
    for cand in fallback_candidates:
        if os.path.isfile(cand) and os.path.getsize(cand) > 10_000:
            return cand

    return None


def _cull_pick_primary_face(faces: list[dict[str, Any]], img_w: int, img_h: int) -> dict[str, Any]:
    """Select the primary portrait subject (large, confident, reasonably central)."""
    img_area = float(max(img_w * img_h, 1))

    def _rank_key(face: dict[str, Any]) -> float:
        x, y, w, h = face["bbox"]
        area_frac = (w * h) / img_area
        cx = (x + 0.5 * w) / max(img_w, 1)
        cy = (y + 0.5 * h) / max(img_h, 1)
        # Gentle centrality weight so foreground subject beats tiny background faces.
        dist_center = math.hypot(cx - 0.5, (cy - 0.42) * 1.1)
        center_weight = max(0.55, 1.0 - 0.45 * dist_center)
        conf = float(face.get("score", 0.8))
        return area_frac * (0.5 + 0.5 * conf) * center_weight

    return max(faces, key=_rank_key)


def _cull_detect_yunet(
    rgb: np.ndarray,
    model_path: str,
    confidence: float,
) -> list[dict[str, Any]]:
    """Tier 1: OpenCV FaceDetectorYN (YuNet) returning bbox + 5 landmarks."""
    if not hasattr(cv2, "FaceDetectorYN"):
        return []

    h, w = rgb.shape[:2]
    scale = min(1.0, _CULL_DETECT_MAX_SIDE / float(max(w, h)))
    sw = max(16, int(round(w * scale)))
    sh = max(16, int(round(h * scale)))

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    resized = bgr if scale == 1.0 else cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    def _run_once(img_bgr: np.ndarray, score_thresh: float) -> Any:
        detector = cv2.FaceDetectorYN.create(
            model_path,
            "",
            (sw, sh),
            float(score_thresh),
            0.3,
            5000,
        )
        _, detections = detector.detect(img_bgr)
        return detections

    found = _run_once(resized, confidence)

    # Retry with shadow gamma lift for backlit portraits where face hides in shadows.
    if (found is None or len(found) == 0) and float(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).mean()) < 155.0:
        lifted = np.rint(
            np.clip(np.power(resized.astype(np.float32) / 255.0, _CULL_SHADOW_GAMMA), 0.0, 1.0) * 255.0
        ).astype(np.uint8)
        found = _run_once(lifted, min(confidence, 0.45))

    # One more pass at slightly lower threshold for side profiles / soft faces.
    if (found is None or len(found) == 0) and confidence > 0.38:
        found = _run_once(resized, 0.38)

    if found is None or len(found) == 0:
        return []

    sx = w / float(sw)
    sy = h / float(sh)
    faces: list[dict[str, Any]] = []
    for row in found:
        fx = float(row[0]) * sx
        fy = float(row[1]) * sy
        fw = float(row[2]) * sx
        fh = float(row[3]) * sy
        if fw < 8.0 or fh < 8.0:
            continue
        faces.append({
            "bbox": (fx, fy, fw, fh),
            "keypoints": {
                "right_eye": (float(row[4]) * sx, float(row[5]) * sy),
                "left_eye": (float(row[6]) * sx, float(row[7]) * sy),
                "nose": (float(row[8]) * sx, float(row[9]) * sy),
                "right_mouth": (float(row[10]) * sx, float(row[11]) * sy),
                "left_mouth": (float(row[12]) * sx, float(row[13]) * sy),
            },
            "eyes_estimated": False,
            "score": float(row[14]),
        })
    return faces


def _cull_find_haar_xml(filename: str) -> str | None:
    """Locate an OpenCV Haar cascade XML file safely across environments."""
    candidates: list[str] = []
    cv_data = getattr(cv2, "data", None)
    haar_dir = getattr(cv_data, "haarcascades", None)
    if haar_dir:
        candidates.append(os.path.join(haar_dir, filename))
    candidates.extend([
        os.path.join("/usr/share/opencv4/haarcascades", filename),
        os.path.join("/usr/local/share/opencv4/haarcascades", filename),
        os.path.join("/usr/share/opencv/haarcascades", filename),
    ])
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _cull_detect_haar(rgb: np.ndarray) -> list[dict[str, Any]]:
    """Tier 2: OpenCV Haar frontal face + eye cascade fallback."""
    face_xml = (
        _cull_find_haar_xml("haarcascade_frontalface_default.xml")
        or _cull_find_haar_xml("haarcascade_frontalface_alt2.xml")
    )
    if not face_xml:
        return []

    face_cascade = cv2.CascadeClassifier(face_xml)
    if face_cascade.empty():
        return []

    eye_xml = (
        _cull_find_haar_xml("haarcascade_eye.xml")
        or _cull_find_haar_xml("haarcascade_eye_tree_eyeglasses.xml")
    )
    eye_cascade = cv2.CascadeClassifier(eye_xml) if eye_xml else None
    if eye_cascade is not None and eye_cascade.empty():
        eye_cascade = None

    h, w = rgb.shape[:2]
    scale = min(1.0, _CULL_DETECT_MAX_SIDE / float(max(w, h)))
    sw = max(16, int(round(w * scale)))
    sh = max(16, int(round(h * scale)))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small_gray = gray if scale == 1.0 else cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    eq_gray = cv2.equalizeHist(small_gray)

    min_face = max(24, int(round(min(sw, sh) * 0.06)))
    rects = face_cascade.detectMultiScale(
        eq_gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(min_face, min_face),
    )
    if rects is None or len(rects) == 0:
        return []

    sx = w / float(sw)
    sy = h / float(sh)
    faces: list[dict[str, Any]] = []

    for (rx, ry, rw, rh) in rects:
        fx, fy, fw, fh = float(rx) * sx, float(ry) * sy, float(rw) * sx, float(rh) * sy
        eyes_estimated = True
        right_eye = (fx + 0.32 * fw, fy + 0.38 * fh)
        left_eye = (fx + 0.68 * fw, fy + 0.38 * fh)

        if eye_cascade is not None:
            upper_h = max(12, int(round(rh * 0.62)))
            roi = eq_gray[int(ry):int(ry) + upper_h, int(rx):int(rx) + int(rw)]
            if roi.size > 0:
                eye_rects = eye_cascade.detectMultiScale(
                    roi,
                    scaleFactor=1.08,
                    minNeighbors=3,
                    minSize=(max(8, int(rw * 0.12)), max(8, int(rh * 0.08))),
                )
                if eye_rects is not None and len(eye_rects) >= 2:
                    # Pick the two largest plausible eyes sorted left-to-right.
                    top_two = sorted(eye_rects, key=lambda e: int(e[2]) * int(e[3]), reverse=True)[:2]
                    top_two.sort(key=lambda e: int(e[0]))
                    e0, e1 = top_two[0], top_two[1]
                    if abs((e1[0] + 0.5 * e1[2]) - (e0[0] + 0.5 * e0[2])) >= 0.18 * rw:
                        right_eye = ((rx + e0[0] + 0.5 * e0[2]) * sx, (ry + e0[1] + 0.5 * e0[3]) * sy)
                        left_eye = ((rx + e1[0] + 0.5 * e1[2]) * sx, (ry + e1[1] + 0.5 * e1[3]) * sy)
                        eyes_estimated = False

        faces.append({
            "bbox": (fx, fy, fw, fh),
            "keypoints": {
                "right_eye": right_eye,
                "left_eye": left_eye,
                "nose": (fx + 0.50 * fw, fy + 0.58 * fh),
                "right_mouth": (fx + 0.35 * fw, fy + 0.78 * fh),
                "left_mouth": (fx + 0.65 * fw, fy + 0.78 * fh),
            },
            "eyes_estimated": eyes_estimated,
            "score": 0.75,
        })

    return faces


def _cull_fallback_upper_center(rgb: np.ndarray) -> dict[str, Any]:
    """Tier 3: Upper-center portrait crop when no face is detected (back/profile)."""
    h, w = rgb.shape[:2]
    box_side = max(32.0, min(w, h) * 0.44)
    cx = 0.5 * w
    cy = 0.32 * h
    x = max(0.0, min(w - box_side, cx - 0.5 * box_side))
    y = max(0.0, min(h - box_side, cy - 0.5 * box_side))
    bw = min(box_side, float(w) - x)
    bh = min(box_side, float(h) - y)
    return {
        "detector": "fallback_upper_center",
        "face_detected": False,
        "face_count": 0,
        "bbox": (x, y, bw, bh),
        "keypoints": None,
        "eyes_estimated": True,
        "score": 0.0,
    }


def detect_portrait_face(
    rgb: np.ndarray,
    yunet_model_path: str | None = None,
    confidence: float = 0.55,
) -> dict[str, Any]:
    """Detect primary portrait face and eye keypoints using a 3-tier fallback.

    Tier 1: OpenCV YuNet (``cv2.FaceDetectorYN``) -> bbox + 5 landmarks.
    Tier 2: OpenCV Haar cascades (frontal face + eyes).
    Tier 3: Upper-center portrait fallback (sets ``face_detected=False``).

    Args:
        rgb: Upright RGB uint8 image array ``(H, W, 3)``.
        yunet_model_path: Optional explicit path to ``yunet.onnx``.
        confidence: YuNet detection confidence threshold.

    Returns:
        Dict containing ``detector``, ``face_detected``, ``face_count``,
        ``bbox`` ``(x, y, w, h)``, ``keypoints`` (dict or None),
        ``eyes_estimated``, and ``score``.
    """
    h, w = rgb.shape[:2]

    # Tier 1: YuNet
    model_path = _cull_resolve_yunet_model(yunet_model_path)
    if model_path:
        try:
            yunet_faces = _cull_detect_yunet(rgb, model_path, confidence)
            if yunet_faces:
                primary = _cull_pick_primary_face(yunet_faces, w, h)
                return {
                    "detector": "yunet",
                    "face_detected": True,
                    "face_count": len(yunet_faces),
                    "bbox": primary["bbox"],
                    "keypoints": primary["keypoints"],
                    "eyes_estimated": False,
                    "score": primary["score"],
                }
        except Exception:
            pass

    # Tier 2: Haar cascades
    try:
        haar_faces = _cull_detect_haar(rgb)
        if haar_faces:
            primary = _cull_pick_primary_face(haar_faces, w, h)
            return {
                "detector": "haar",
                "face_detected": True,
                "face_count": len(haar_faces),
                "bbox": primary["bbox"],
                "keypoints": primary["keypoints"],
                "eyes_estimated": bool(primary.get("eyes_estimated", True)),
                "score": primary["score"],
            }
    except Exception:
        pass

    # Tier 3: Upper-center fallback
    return _cull_fallback_upper_center(rgb)


# ---------------------------------------------------------------------------
# 3. Objective Burst-Portrait Metrics
# ---------------------------------------------------------------------------

def _cull_patch_sharpness(
    gray_patch: np.ndarray,
    ref_luma: float = 128.0,
) -> tuple[float, float, float]:
    """Compute exposure-invariant (combined_sharpness, laplacian_var, tenengrad) on a native-res grayscale patch.

    Normalizes patch intensity by ``max(0.75, ref_luma / 128.0)`` before computing
    quadratic gradient/Laplacian energy so overexposed/high-gain frames cannot
    artificially outscore properly exposed sharp frames, while dark shadows are
    not noise-amplified.
    """
    if gray_patch.size < 16 or gray_patch.shape[0] < 4 or gray_patch.shape[1] < 4:
        return 0.0, 0.0, 0.0

    luma_scale = max(0.75, float(ref_luma) / 128.0)
    f32 = gray_patch.astype(np.float32) / luma_scale
    lap = cv2.Laplacian(f32, cv2.CV_32F, ksize=3)
    lap_var = float(lap.var())

    gx = cv2.Sobel(f32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f32, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy))

    # Scale Tenengrad (~10-15x larger than Laplacian variance on 8-bit images) to comparable units.
    combined = 0.55 * lap_var + 0.45 * (tenengrad / 12.0)
    return combined, lap_var, tenengrad


def _cull_clamp_box(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    w: int,
    h: int,
) -> tuple[int, int, int, int]:
    ix0 = max(0, min(w - 1, int(math.floor(x0))))
    iy0 = max(0, min(h - 1, int(math.floor(y0))))
    ix1 = max(ix0 + 1, min(w, int(math.ceil(x1))))
    iy1 = max(iy0 + 1, min(h, int(math.ceil(y1))))
    return ix0, iy0, ix1, iy1


def _cull_eye_openness_metrics(
    eye_patch: np.ndarray,
    face_luma: float,
) -> dict[str, float]:
    """Lightweight heuristic signals for eye openness / possible blink.

    NEVER used for blind auto-deletion; strictly surfaces a hint for the VLM
    to verify visually on the 1:1 face strip.
    """
    if eye_patch.size < 25 or eye_patch.shape[0] < 5 or eye_patch.shape[1] < 5:
        return {
            "openness_raw": 0.0,
            "contrast_ratio": 0.0,
            "eye_luma_ratio": 1.0,
            "sclera_ratio": 0.0,
        }

    f32 = eye_patch.astype(np.float32)
    # Focus on inner core (trim outer 15% eyebrow/cheek margin).
    ph, pw = f32.shape
    my = max(1, int(round(ph * 0.14)))
    mx = max(1, int(round(pw * 0.12)))
    core = f32[my:max(my + 2, ph - my), mx:max(mx + 2, pw - mx)]

    p05, p50, p95 = np.percentile(core, [5, 50, 95])
    mean_val = float(core.mean())
    std_val = float(core.std())
    denom = max(face_luma, 30.0)

    # Dynamic range across dark pupil/iris and bright sclera/catchlight.
    contrast_ratio = float(p95 - p05) / denom

    # Bright sclera / catchlight pixels significantly above local median.
    sclera_thresh = max(float(p50) + 0.55 * std_val, min(235.0, face_luma * 1.02))
    sclera_ratio = float(np.mean(core >= sclera_thresh))

    # Vertical edge energy captures open eyelids + pupil boundaries.
    gx = cv2.Sobel(core, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(core, cv2.CV_32F, 0, 1, ksize=3)
    edge_norm = float(np.mean(np.abs(gy)) + 0.5 * np.mean(np.abs(gx))) / max(denom * 0.45, 10.0)

    # Luminance ratio of eye core vs surrounding face skin (detects closed/darkened eyes).
    eye_luma_ratio = mean_val / denom

    # Open eyes combine high pupil-to-sclera contrast, visible bright sclera/catchlights,
    # crisp eyelid/iris edges, and non-collapsed luminance.
    luma_factor = min(1.15, max(0.20, eye_luma_ratio / 0.72))
    openness_raw = (
        48.0 * min(contrast_ratio, 1.8)
        + 30.0 * min(edge_norm, 2.0)
        + 22.0 * min(sclera_ratio * 4.5, 1.2)
    ) * luma_factor

    return {
        "openness_raw": float(openness_raw),
        "contrast_ratio": float(contrast_ratio),
        "eye_luma_ratio": float(eye_luma_ratio),
        "sclera_ratio": float(sclera_ratio),
    }


def analyze_burst_candidate(
    rgb: np.ndarray,
    face_info: dict[str, Any] | None = None,
    index: int = 1,
    filename: str = "",
    path: str = "",
    metadata: dict[str, Any] | None = None,
    yunet_model_path: str | None = None,
) -> dict[str, Any]:
    """Compute objective portrait quality metrics on a single candidate at native resolution.

    Measures Eye-ROI sharpness (Laplacian variance + Tenengrad) directly on
    native-resolution eye patches so shallow-DOF bokeh never penalizes a sharp
    portrait, along with face exposure, highlight/shadow clipping, backlit ratio,
    framing checks, and heuristic eye-openness signals.

    Args:
        rgb: Upright RGB uint8 image ``(H, W, 3)``.
        face_info: Optional output of :func:`detect_portrait_face`. Computed
            automatically if omitted.
        index: 1-based candidate index in the burst.
        filename: Display filename.
        path: Original file path.
        metadata: Optional EXIF metadata dict from :func:`load_portrait_rgb`.
        yunet_model_path: Optional YuNet path if ``face_info`` is not provided.

    Returns:
        Structured metrics dict for this candidate.
    """
    if face_info is None:
        face_info = detect_portrait_face(rgb, yunet_model_path=yunet_model_path)

    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    fx, fy, fw, fh = face_info["bbox"]
    face_detected = bool(face_info.get("face_detected", False))
    keypoints = face_info.get("keypoints")

    # Compute Rec.709 luminance directly from RGB float32 on relevant ROIs.
    # 1) Face-core exposure & clipping (elliptical core inside bbox to focus on skin).
    bx0, by0, bx1, by1 = _cull_clamp_box(fx, fy, fx + fw, fy + fh, w, h)
    face_rgb = rgb[by0:by1, bx0:bx1]
    fh_i, fw_i = face_rgb.shape[:2]

    yy, xx = np.ogrid[:fh_i, :fw_i]
    cy_f = fh_i * 0.48
    cx_f = fw_i * 0.50
    rx_f = max(1.0, fw_i * 0.40)
    ry_f = max(1.0, fh_i * 0.44)
    ellipse_mask = (((xx - cx_f) / rx_f) ** 2 + ((yy - cy_f) / ry_f) ** 2) <= 1.0
    if not np.any(ellipse_mask):
        ellipse_mask = np.ones((fh_i, fw_i), dtype=bool)

    face_f32 = face_rgb.astype(np.float32)
    face_luma_map = 0.2126 * face_f32[..., 0] + 0.7152 * face_f32[..., 1] + 0.0722 * face_f32[..., 2]
    face_max_ch = np.max(face_rgb, axis=2)

    core_luma = face_luma_map[ellipse_mask]
    core_max_ch = face_max_ch[ellipse_mask]

    face_luma = float(np.mean(core_luma)) if core_luma.size else 128.0
    highlight_clip_pct = float(np.mean((core_max_ch >= 250) | (core_luma >= 245.0)) * 100.0) if core_luma.size else 0.0
    shadow_crush_pct = float(np.mean(core_luma <= 20.0) * 100.0) if core_luma.size else 0.0

    # 2) Background luminance (sampled cleanly on downscaled frame outside expanded face+torso box).
    bg_scale = min(1.0, 480.0 / float(max(w, h)))
    bg_w = max(16, int(round(w * bg_scale)))
    bg_h = max(16, int(round(h * bg_scale)))
    small_rgb = rgb if bg_scale == 1.0 else cv2.resize(rgb, (bg_w, bg_h), interpolation=cv2.INTER_AREA)
    small_luma = (
        0.2126 * small_rgb[..., 0].astype(np.float32)
        + 0.7152 * small_rgb[..., 1].astype(np.float32)
        + 0.0722 * small_rgb[..., 2].astype(np.float32)
    )
    bg_mask = np.ones((bg_h, bg_w), dtype=bool)
    ex0, ey0, ex1, ey1 = _cull_clamp_box(
        (fx - 0.55 * fw) * bg_scale,
        (fy - 0.45 * fh) * bg_scale,
        (fx + 1.55 * fw) * bg_scale,
        (fy + 1.75 * fh) * bg_scale,
        bg_w,
        bg_h,
    )
    bg_mask[ey0:ey1, ex0:ex1] = False
    if np.count_nonzero(bg_mask) >= 32:
        bg_luma = float(np.mean(small_luma[bg_mask]))
    else:
        bg_luma = float(np.mean(small_luma))
    face_to_bg_ratio = face_luma / max(bg_luma, 1.0)

    # 3) Native-resolution Eye-ROI sharpness (Laplacian variance + Tenengrad) & eye-openness hints.
    eye_sharp_scores: list[tuple[float, float, float]] = []
    openness_list: list[dict[str, float]] = []

    if face_detected and keypoints and "right_eye" in keypoints and "left_eye" in keypoints:
        re = keypoints["right_eye"]
        le = keypoints["left_eye"]
        eye_dist = math.hypot(le[0] - re[0], le[1] - re[1])
        eye_dist = max(0.24 * fw, min(0.70 * fw, eye_dist))
        half_w = max(12.0, 0.36 * eye_dist)
        half_h = max(10.0, 0.26 * eye_dist)

        for ex, ey in (re, le):
            px0, py0, px1, py1 = _cull_clamp_box(ex - half_w, ey - half_h, ex + half_w, ey + half_h, w, h)
            patch_rgb = rgb[py0:py1, px0:px1]
            if patch_rgb.size >= 36:
                patch_gray = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY)
                eye_sharp_scores.append(_cull_patch_sharpness(patch_gray, ref_luma=face_luma))
                openness_list.append(_cull_eye_openness_metrics(patch_gray, face_luma))

    if eye_sharp_scores:
        # Favor the near/sharper eye (65/35 blend) so f/1.4 3/4-angle portraits aren't penalized.
        eye_sharp_scores.sort(key=lambda t: t[0], reverse=True)
        if len(eye_sharp_scores) >= 2:
            eye_sharpness_raw = 0.65 * eye_sharp_scores[0][0] + 0.35 * eye_sharp_scores[1][0]
            eye_lap_var = 0.65 * eye_sharp_scores[0][1] + 0.35 * eye_sharp_scores[1][1]
            eye_tenengrad = 0.65 * eye_sharp_scores[0][2] + 0.35 * eye_sharp_scores[1][2]
        else:
            eye_sharpness_raw, eye_lap_var, eye_tenengrad = eye_sharp_scores[0]
    else:
        # Fallback ROI: upper-mid face band at native resolution.
        ux0, uy0, ux1, uy1 = _cull_clamp_box(
            fx + 0.14 * fw,
            fy + 0.20 * fh,
            fx + 0.86 * fw,
            fy + 0.56 * fh,
            w,
            h,
        )
        band_gray = cv2.cvtColor(rgb[uy0:uy1, ux0:ux1], cv2.COLOR_RGB2GRAY)
        eye_sharpness_raw, eye_lap_var, eye_tenengrad = _cull_patch_sharpness(band_gray, ref_luma=face_luma)

    if openness_list:
        eye_openness_raw = float(np.mean([m["openness_raw"] for m in openness_list]))
        eye_contrast_ratio = float(np.mean([m["contrast_ratio"] for m in openness_list]))
        eye_luma_ratio = float(np.mean([m["eye_luma_ratio"] for m in openness_list]))
        eye_sclera_ratio = float(np.mean([m["sclera_ratio"] for m in openness_list]))
    else:
        eye_openness_raw = 0.0
        eye_contrast_ratio = 0.0
        eye_luma_ratio = 1.0
        eye_sclera_ratio = 0.0

    # 4) Framing check: face bbox touching image boundary.
    edge_margin_x = max(2.0, 0.012 * w)
    edge_margin_y = max(2.0, 0.012 * h)
    face_edge_clipped = bool(
        face_detected
        and (
            fx <= edge_margin_x
            or fy <= edge_margin_y
            or (fx + fw) >= (w - edge_margin_x)
            or (fy + fh) >= (h - edge_margin_y)
        )
    )

    candidate: dict[str, Any] = {
        "index": int(index),
        "filename": filename or os.path.basename(path) or f"photo_{index}",
        "path": path,
        "width": w,
        "height": h,
        "exif_transposed": bool((metadata or {}).get("exif_transposed", False)),
        "detector": str(face_info.get("detector", "fallback_upper_center")),
        "face_detected": face_detected,
        "face_count": int(face_info.get("face_count", 0)),
        "face_box": [int(round(fx)), int(round(fy)), int(round(fw)), int(round(fh))],
        "eye_sharpness_raw": round(float(eye_sharpness_raw), 2),
        "eye_sharpness_rel": 100.0,  # Normalized across burst group in _cull_finalize_group_metrics
        "eye_laplacian_var": round(float(eye_lap_var), 2),
        "eye_tenengrad": round(float(eye_tenengrad), 2),
        "face_luma": round(float(face_luma), 1),
        "bg_luma": round(float(bg_luma), 1),
        "face_to_bg_ratio": round(float(face_to_bg_ratio), 2),
        "highlight_clip_pct": round(float(highlight_clip_pct), 2),
        "shadow_crush_pct": round(float(shadow_crush_pct), 2),
        "eye_openness_raw": round(float(eye_openness_raw), 2),
        "eye_openness_rel": 100.0,   # Normalized across burst group
        "eye_contrast_ratio": round(float(eye_contrast_ratio), 3),
        "eye_luma_ratio": round(float(eye_luma_ratio), 3),
        "eye_sclera_ratio": round(float(eye_sclera_ratio), 3),
        "blink_hint": False,
        "blink_hint_note": "Heuristic only — verify visually on 1:1 face strip",
        "face_edge_clipped": face_edge_clipped,
        "flags": [],
        "technical_score": 0.0,
        "metadata": dict(metadata or {}),
    }

    # Populate single-shot flags & score (re-normalized when part of a multi-shot burst).
    _cull_finalize_group_metrics([candidate])
    return candidate


def _cull_finalize_group_metrics(candidates: list[dict[str, Any]]) -> None:
    """Normalize burst-relative sharpness & blink heuristics, assign flags and technical_score."""
    if not candidates:
        return

    # Prefer non-clipped face shots as the 100% sharpness reference when available,
    # so a clipped/overexposed outlier never depresses sharp well-exposed shots.
    clean_ref_sharps = [
        float(c["eye_sharpness_raw"])
        for c in candidates
        if c["face_detected"] and float(c["highlight_clip_pct"]) < 25.0
    ]
    max_sharp = (
        max(clean_ref_sharps)
        if clean_ref_sharps
        else max((float(c["eye_sharpness_raw"]) for c in candidates), default=0.0)
    )
    face_open_vals = [
        float(c["eye_openness_raw"])
        for c in candidates
        if c["face_detected"] and float(c["eye_openness_raw"]) > 0.0
    ]
    max_open = max(face_open_vals, default=0.0)
    median_eye_luma_ratio = (
        float(np.median([float(c["eye_luma_ratio"]) for c in candidates if c["face_detected"]]))
        if any(c["face_detected"] for c in candidates)
        else 0.8
    )

    multi_shot = len(candidates) >= 2

    for c in candidates:
        raw_sharp = float(c["eye_sharpness_raw"])
        rel_sharp = (100.0 * raw_sharp / max_sharp) if max_sharp > 1e-6 else 0.0
        rel_sharp = max(0.0, min(100.0, rel_sharp))
        c["eye_sharpness_rel"] = round(rel_sharp, 1)

        raw_open = float(c["eye_openness_raw"])
        rel_open = (100.0 * raw_open / max_open) if (c["face_detected"] and max_open > 1e-6) else 0.0
        rel_open = max(0.0, min(100.0, rel_open))
        c["eye_openness_rel"] = round(rel_open, 1)

        flags: list[str] = []

        if not c["face_detected"]:
            flags.append("no_face_detected")

        # Sharpness red flags (absolute + burst-relative).
        if raw_sharp < 28.0 or (multi_shot and rel_sharp < 50.0) or (multi_shot and rel_sharp < 60.0 and raw_sharp < 180.0):
            flags.append("blurry_eyes")
        elif (multi_shot and rel_sharp < 76.0) or raw_sharp < 65.0:
            flags.append("soft_focus")

        # Exposure & skin clipping flags.
        face_luma = float(c["face_luma"])
        hi_clip = float(c["highlight_clip_pct"])
        sh_crush = float(c["shadow_crush_pct"])
        f2b = float(c["face_to_bg_ratio"])

        if hi_clip >= 8.0 or face_luma >= 216.0:
            flags.append("overexposed_face")
        if face_luma <= 62.0 or (sh_crush >= 20.0 and face_luma < 88.0) or (f2b < 0.45 and face_luma < 88.0):
            flags.append("underexposed_face")

        # Heuristic eye-openness / blink hint (verify visually!).
        blink_hint = False
        if c["face_detected"]:
            eye_luma_ratio = float(c["eye_luma_ratio"])
            eye_contrast = float(c["eye_contrast_ratio"])
            eye_sclera = float(c["eye_sclera_ratio"])
            if multi_shot and max_open > 12.0:
                # Catches both uniform skin-eyelid blinks and darkened/closed eye strips.
                if rel_open < 66.0:
                    blink_hint = True
                elif eye_luma_ratio < max(0.32, median_eye_luma_ratio * 0.62):
                    blink_hint = True
                elif eye_contrast < 0.30 and eye_sclera < 0.04 and rel_open < 78.0:
                    blink_hint = True
            else:
                if raw_open < 16.0 or (eye_contrast < 0.24 and eye_sclera < 0.03):
                    blink_hint = True

        c["blink_hint"] = blink_hint
        if blink_hint:
            flags.append("possible_blink")

        if c["face_edge_clipped"]:
            flags.append("face_edge_clipped")

        c["flags"] = flags

        # Composite objective technical score (0..100).
        # 1) Eye sharpness (55 pts)
        abs_sharp_factor = min(1.0, raw_sharp / 75.0) if raw_sharp < 75.0 else 1.0
        sharp_pts = 55.0 * (rel_sharp / 100.0) * (0.45 + 0.55 * abs_sharp_factor)

        # 2) Face exposure & highlight/shadow headroom (25 pts)
        exp_pts = 25.0
        if face_luma > 188.0:
            exp_pts -= min(18.0, (face_luma - 188.0) * 0.42)
        elif face_luma < 92.0:
            exp_pts -= min(18.0, (92.0 - face_luma) * 0.35)
        if hi_clip > 2.0:
            exp_pts -= min(18.0, (hi_clip - 2.0) * 0.95)
        if sh_crush > 5.0:
            exp_pts -= min(12.0, (sh_crush - 5.0) * 0.45)
        exp_pts = max(0.0, exp_pts)

        # 3) Eye openness heuristic (10 pts — gentle, never dominates over focus/exposure)
        if c["face_detected"]:
            open_pts = 10.0 * (rel_open / 100.0)
            if blink_hint:
                open_pts = min(open_pts, 3.5)
        else:
            open_pts = 4.0

        # 4) Face detection & framing cleanliness (10 pts)
        frame_pts = 10.0 if c["face_detected"] else 2.0
        if c["face_edge_clipped"]:
            frame_pts -= 5.0
        frame_pts = max(0.0, frame_pts)

        total_score = max(0.0, min(100.0, sharp_pts + exp_pts + open_pts + frame_pts))
        c["technical_score"] = round(total_score, 1)


# ---------------------------------------------------------------------------
# 4. Vision-Optimized Comparison Contact Sheet Renderer
# ---------------------------------------------------------------------------

def _cull_load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp sans-serif font with safe fallback across Linux/macOS/Pillow versions."""
    if bold:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial Bold.ttf",
            "/Library/Fonts/Arial.ttf",
        ]
    else:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf",
        ]
    for font_path in candidates:
        if os.path.isfile(font_path):
            try:
                return ImageFont.truetype(font_path, size=size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _cull_extract_face_crop(
    rgb: np.ndarray,
    face_info: dict[str, Any],
    crop_size: int,
) -> np.ndarray:
    """Extract a native-resolution 1:1 face+eye+hair/chin square crop resized to crop_size."""
    h, w = rgb.shape[:2]
    fx, fy, fw, fh = face_info["bbox"]
    keypoints = face_info.get("keypoints")

    # Center horizontally on eye midpoint (if available) blended with face bbox center;
    # vertically slightly above bbox center so hair crown, eyes, mouth, and chin all fit nicely.
    cx = fx + 0.50 * fw
    cy = fy + 0.44 * fh
    if keypoints and "right_eye" in keypoints and "left_eye" in keypoints:
        eye_cx = 0.5 * (keypoints["right_eye"][0] + keypoints["left_eye"][0])
        cx = 0.65 * eye_cx + 0.35 * cx

    # Tight portrait crop: 1.45x max(fw, fh) makes eyes large & crisp while keeping hair/chin context.
    side = max(48.0, max(fw, fh) * 1.45)
    side_i = int(round(side))

    if side_i <= min(w, h):
        x0 = int(round(cx - side_i * 0.5))
        y0 = int(round(cy - side_i * 0.5))
        x0 = max(0, min(w - side_i, x0))
        y0 = max(0, min(h - side_i, y0))
        crop = rgb[y0:y0 + side_i, x0:x0 + side_i]
    else:
        # Face fills almost entire image: pad cleanly with studio charcoal so aspect stays 1:1.
        half = side_i // 2
        x0 = int(round(cx)) - half
        y0 = int(round(cy)) - half
        x1 = x0 + side_i
        y1 = y0 + side_i

        canvas = np.full((side_i, side_i, 3), (20, 20, 22), dtype=np.uint8)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(w, x1), min(h, y1)
        dx0, dy0 = sx0 - x0, sy0 - y0
        if sx1 > sx0 and sy1 > sy0:
            canvas[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = rgb[sy0:sy1, sx0:sx1]
        crop = canvas

    interp = cv2.INTER_AREA if crop.shape[0] > crop_size else cv2.INTER_CUBIC
    return cv2.resize(crop, (crop_size, crop_size), interpolation=interp)


def _cull_extract_full_thumb(rgb: np.ndarray, max_side: int) -> np.ndarray:
    """Create an aspect-preserving RGB thumbnail for memory-safe sheet rendering."""
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / float(max(w, h)))
    if scale >= 1.0:
        return rgb.copy()
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)


def _cull_draw_corner_badge(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    label: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    accent: tuple[int, int, int] = (255, 255, 255),
) -> None:
    """Draw a high-contrast rounded corner badge (#1, #2, ...) legible to VLMs and humans."""
    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x = max(10, int(round(th * 0.45)))
    pad_y = max(6, int(round(th * 0.28)))

    rx0, ry0 = x, y
    rx1, ry1 = x + tw + 2 * pad_x, y + th + 2 * pad_y
    radius = max(6, int(round((ry1 - ry0) * 0.24)))

    draw.rounded_rectangle(
        [rx0, ry0, rx1, ry1],
        radius=radius,
        fill=(12, 12, 15),
        outline=accent,
        width=2,
    )
    tx = rx0 + pad_x - bbox[0]
    ty = ry0 + pad_y - bbox[1]
    draw.text((tx, ty), label, font=font, fill=(255, 255, 255))


def _cull_status_summary(cand: dict[str, Any]) -> tuple[str, tuple[int, int, int]]:
    """Return (short_status_tag, rgb_color) for contact-sheet captions."""
    flags = cand.get("flags") or []
    if not flags:
        return "Exp OK", (110, 231, 183)  # soft mint green

    short_tags = [_CULL_FLAG_SHORT_LABELS.get(f, f.upper()) for f in flags[:2]]
    tag_str = "/".join(short_tags)
    if any(f in _CULL_CRITICAL_FLAGS for f in flags):
        return tag_str, (248, 113, 113)  # coral red
    return tag_str, (251, 191, 36)  # warm amber


def _cull_chunk_indices(total: int, max_per_sheet: int = _CULL_MAX_PER_SHEET) -> list[list[int]]:
    """Split N photos into balanced sheets of at most max_per_sheet (e.g. 8 -> [4, 4])."""
    if total <= max_per_sheet:
        return [list(range(total))]
    num_sheets = int(math.ceil(total / float(max_per_sheet)))
    base = total // num_sheets
    rem = total % num_sheets
    chunks: list[list[int]] = []
    start = 0
    for s in range(num_sheets):
        size = base + (1 if s < rem else 0)
        chunks.append(list(range(start, start + size)))
        start += size
    return chunks


def _cull_draw_fitted_text(
    draw: ImageDraw.ImageDraw,
    x: int,
    y_center: int,
    max_width: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int],
) -> None:
    """Draw single-line text vertically centered at y_center, truncating gracefully if needed."""
    display = text
    bbox = draw.textbbox((0, 0), display, font=font)
    while (bbox[2] - bbox[0]) > max_width and len(display) > 4:
        display = display[:-2].rstrip() + "…"
        bbox = draw.textbbox((0, 0), display, font=font)
    th = bbox[3] - bbox[1]
    ty = int(round(y_center - th * 0.5 - bbox[1]))
    draw.text((x, ty), display, font=font, fill=fill)


def _cull_render_sheet(
    items: list[dict[str, Any]],
    out_path: str,
    total_count: int,
    sheet_idx: int,
    sheet_total: int,
    max_full_width: int,
    face_crop_size: int,
) -> str:
    """Render one composite comparison PNG: Top Full-Frame Grid + Bottom 1:1 Face Strip."""
    k = len(items)
    pad = 24
    gap = 16

    # Compute column width so all K aligned columns fit strictly within max_full_width.
    usable_w = max(320, int(max_full_width) - 2 * pad - max(0, k - 1) * gap)
    preferred_col_w = max(int(face_crop_size), 420 if k <= 3 else int(face_crop_size))
    cell_w = max(180, min(preferred_col_w, usable_w // max(k, 1)))

    # Determine full-frame cell height from median aspect ratio of photos in this sheet.
    aspects = [
        item["cand"]["width"] / float(max(item["cand"]["height"], 1))
        for item in items
    ]
    med_aspect = float(np.median(aspects)) if aspects else 0.75
    med_aspect = max(0.56, min(1.65, med_aspect))
    full_h = max(180, int(round(cell_w / med_aspect)))
    face_h = cell_w  # 1:1 square face strip aligned directly under each full-frame card!

    header_h = 44
    divider_h = 38
    caption_h = 34

    canvas_w = pad * 2 + k * cell_w + max(0, k - 1) * gap
    canvas_h = (
        pad
        + header_h
        + (full_h + caption_h)
        + divider_h
        + (face_h + caption_h)
        + pad
    )

    bg_color = (20, 20, 22)          # #141416
    card_bg = (28, 28, 32)           # #1C1C20
    border_color = (52, 52, 60)      # #34343C
    rule_color = (58, 58, 68)        # #3A3A44
    text_primary = (238, 240, 246)   # #EEF0F6
    text_muted = (165, 168, 180)     # #A5A8B4

    canvas = Image.new("RGB", (canvas_w, canvas_h), bg_color)
    draw = ImageDraw.Draw(canvas)

    header_font = _cull_load_font(max(15, min(20, int(round(cell_w * 0.055)))), bold=True)
    sub_font = _cull_load_font(max(12, min(15, int(round(cell_w * 0.042)))), bold=False)
    badge_font = _cull_load_font(max(20, min(30, int(round(cell_w * 0.082)))), bold=True)
    cap_font = _cull_load_font(max(13, min(17, int(round(cell_w * 0.045)))), bold=True)

    # Top header bar
    first_num = items[0]["cand"]["index"]
    last_num = items[-1]["cand"]["index"]
    sheet_tag = f"  [Sheet {sheet_idx}/{sheet_total}]" if sheet_total > 1 else ""
    title = f"PORTRAIT BURST CULLING  •  #{first_num}–#{last_num} of {total_count}{sheet_tag}"
    subtitle = "Top: Full Frame  |  Bottom: 1:1 Face & Eye Crop"

    _cull_draw_fitted_text(draw, pad, pad + header_h // 2 - 2, canvas_w - 2 * pad, title, header_font, text_primary)
    sub_bbox = draw.textbbox((0, 0), subtitle, font=sub_font)
    sub_w = sub_bbox[2] - sub_bbox[0]
    title_bbox = draw.textbbox((0, 0), title, font=header_font)
    if (title_bbox[2] - title_bbox[0]) + sub_w + 40 < (canvas_w - 2 * pad):
        sub_h = sub_bbox[3] - sub_bbox[1]
        draw.text(
            (canvas_w - pad - sub_w, pad + header_h // 2 - sub_h // 2 - sub_bbox[1] - 2),
            subtitle,
            font=sub_font,
            fill=text_muted,
        )

    top_row_y = pad + header_h
    divider_y = top_row_y + full_h + caption_h
    bot_row_y = divider_y + divider_h

    # Middle section divider
    line_y = divider_y + 10
    draw.line([(pad, line_y), (canvas_w - pad, line_y)], fill=rule_color, width=1)
    div_label = "1:1 HIGH-RES FACE & EYE STRIP  (Check eye focus, catchlights, blink, smile & stray hairs)"
    _cull_draw_fitted_text(draw, pad, divider_y + 24, canvas_w - 2 * pad, div_label, sub_font, text_muted)

    for col, item in enumerate(items):
        cand = item["cand"]
        idx = int(cand["index"])
        badge_text = f"#{idx}"
        eye_rel = int(round(float(cand["eye_sharpness_rel"])))
        face_luma = int(round(float(cand["face_luma"])))
        status_str, status_color = _cull_status_summary(cand)

        x0 = pad + col * (cell_w + gap)

        # ---- TOP CARD: Full-Frame Image ----
        draw.rectangle(
            [x0 - 1, top_row_y - 1, x0 + cell_w, top_row_y + full_h + caption_h],
            fill=card_bg,
            outline=border_color,
            width=1,
        )
        full_rgb = item["full_thumb"]
        fh_t, fw_t = full_rgb.shape[:2]
        f_scale = min(cell_w / float(fw_t), full_h / float(fh_t))
        tw = max(1, int(round(fw_t * f_scale)))
        th = max(1, int(round(fh_t * f_scale)))
        interp = cv2.INTER_AREA if f_scale < 1.0 else cv2.INTER_CUBIC
        full_tile = Image.fromarray(cv2.resize(full_rgb, (tw, th), interpolation=interp), mode="RGB")
        ox = x0 + (cell_w - tw) // 2
        oy = top_row_y + (full_h - th) // 2
        canvas.paste(full_tile, (ox, oy))

        _cull_draw_corner_badge(draw, x0 + 10, top_row_y + 10, badge_text, badge_font)

        # Top card bottom caption: "#1 | Eye 98 | Exp OK"
        cap_top_y = top_row_y + full_h
        draw.line([(x0, cap_top_y), (x0 + cell_w - 1, cap_top_y)], fill=border_color, width=1)
        left_cap = f"#{idx} | Eye {eye_rel} | "
        left_bbox = draw.textbbox((0, 0), left_cap, font=cap_font)
        left_w = left_bbox[2] - left_bbox[0]
        cap_cy = cap_top_y + caption_h // 2

        if left_w + 54 < cell_w - 18:
            _cull_draw_fitted_text(draw, x0 + 10, cap_cy, left_w + 4, left_cap, cap_font, text_primary)
            _cull_draw_fitted_text(
                draw,
                x0 + 10 + left_w,
                cap_cy,
                max(24, cell_w - 20 - left_w),
                status_str,
                cap_font,
                status_color,
            )
        else:
            _cull_draw_fitted_text(
                draw,
                x0 + 10,
                cap_cy,
                cell_w - 20,
                f"#{idx} | Eye {eye_rel} | {status_str}",
                cap_font,
                text_primary,
            )

        # ---- BOTTOM CARD: 1:1 High-Res Face & Eye Crop ----
        draw.rectangle(
            [x0 - 1, bot_row_y - 1, x0 + cell_w, bot_row_y + face_h + caption_h],
            fill=card_bg,
            outline=border_color,
            width=1,
        )
        face_rgb = item["face_crop"]
        if face_rgb.shape[0] != face_h or face_rgb.shape[1] != cell_w:
            interp_f = cv2.INTER_AREA if face_rgb.shape[0] > face_h else cv2.INTER_CUBIC
            face_rgb_resized = cv2.resize(face_rgb, (cell_w, face_h), interpolation=interp_f)
        else:
            face_rgb_resized = face_rgb
        canvas.paste(Image.fromarray(face_rgb_resized, mode="RGB"), (x0, bot_row_y))

        _cull_draw_corner_badge(draw, x0 + 10, bot_row_y + 10, badge_text, badge_font)

        # Bottom card caption: "Eye 98 | Luma 142 | Exp OK"
        cap_bot_y = bot_row_y + face_h
        draw.line([(x0, cap_bot_y), (x0 + cell_w - 1, cap_bot_y)], fill=border_color, width=1)
        bot_left = f"Eye {eye_rel} | L{face_luma} | "
        bl_bbox = draw.textbbox((0, 0), bot_left, font=cap_font)
        bl_w = bl_bbox[2] - bl_bbox[0]
        bot_cy = cap_bot_y + caption_h // 2
        if bl_w + 54 < cell_w - 18:
            _cull_draw_fitted_text(draw, x0 + 10, bot_cy, bl_w + 4, bot_left, cap_font, text_muted)
            _cull_draw_fitted_text(
                draw,
                x0 + 10 + bl_w,
                bot_cy,
                max(24, cell_w - 20 - bl_w),
                status_str,
                cap_font,
                status_color,
            )
        else:
            _cull_draw_fitted_text(
                draw,
                x0 + 10,
                bot_cy,
                cell_w - 20,
                f"Eye {eye_rel} | {status_str}",
                cap_font,
                status_color if cand.get("flags") else text_primary,
            )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True, compress_level=6)
    return out_path


def _cull_build_summary_table(candidates: list[dict[str, Any]], top3: list[int]) -> str:
    """Build a concise markdown table summarizing objective metrics across the burst."""
    lines = [
        "| # | File | Eye Sharp (Rel / Raw) | Face Luma | Hi Clip % | Flags | Tech Score |",
        "|---:|---|---:|---:|---:|---|---:|",
    ]
    top_set = set(top3)
    for c in candidates:
        idx = int(c["index"])
        mark = " ★" if idx == (top3[0] if top3 else -1) else (" *" if idx in top_set else "")
        flags_str = ", ".join(c["flags"]) if c["flags"] else "OK"
        lines.append(
            f"| #{idx}{mark} | {c['filename']} | "
            f"{c['eye_sharpness_rel']:.1f} ({c['eye_sharpness_raw']:.0f}) | "
            f"{c['face_luma']:.1f} | {c['highlight_clip_pct']:.1f}% | "
            f"{flags_str} | {c['technical_score']:.1f} |"
        )
    return "\n".join(lines)


def cull_portraits(
    image_paths: list[str] | str,
    out_dir: str = "/tmp/cull",
    max_full_width: int = 2200,
    face_crop_size: int = 360,
    yunet_model_path: str | None = None,
) -> dict[str, Any]:
    """Analyze a portrait burst and generate vision-optimized comparison contact sheet(s).

    Each sheet aligns numbered full-frame photos (top) directly over 1:1
    high-resolution face & eye crops (bottom) in the exact same ``#1..#N`` order.
    Bursts larger than 6 photos are automatically split into balanced sheets so
    every 1:1 face stays large and legible for VLM visual inspection.

    Args:
        image_paths: Ordered list of portrait file paths (2+ for burst culling,
            though 1+ is also supported).
        out_dir: Directory where comparison PNG sheet(s) will be saved.
        max_full_width: Maximum width in pixels of each rendered contact sheet.
        face_crop_size: Target pixel size for each 1:1 face crop tile.
        yunet_model_path: Optional explicit path to ``yunet.onnx``.

    Returns:
        Dict with keys: ``sheet_paths``, ``candidates``, ``recommended_top3``,
        ``summary_table``, ``skipped``, ``total_input``, ``total_analyzed``,
        and ``detector_summary``.
    """
    if isinstance(image_paths, (str, os.PathLike)):
        paths = [os.fspath(image_paths)]
    else:
        paths = [os.fspath(p) for p in image_paths]

    if not paths:
        raise ValueError("image_paths must contain at least one image path")

    max_full_width = max(800, int(max_full_width))
    face_crop_size = max(160, int(face_crop_size))
    os.makedirs(out_dir, exist_ok=True)

    # Resolve YuNet path once per batch for speed.
    resolved_yunet = _cull_resolve_yunet_model(yunet_model_path)

    rendered_items: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    detector_summary: dict[str, int] = {}

    # Thumbnail cap for full-frame previews keeps RAM small even on 40MP bursts.
    full_thumb_max_side = max(720, min(1200, int(face_crop_size * 2.5)))

    valid_idx = 0
    for raw_path in paths:
        try:
            rgb, meta = load_portrait_rgb(raw_path)
        except Exception as exc:
            skipped.append({
                "path": raw_path,
                "filename": os.path.basename(raw_path),
                "error": str(exc),
            })
            continue

        valid_idx += 1
        face_info = detect_portrait_face(rgb, yunet_model_path=resolved_yunet)
        det_name = str(face_info.get("detector", "fallback_upper_center"))
        detector_summary[det_name] = detector_summary.get(det_name, 0) + 1

        cand = analyze_burst_candidate(
            rgb=rgb,
            face_info=face_info,
            index=valid_idx,
            filename=os.path.basename(raw_path),
            path=os.path.abspath(raw_path),
            metadata=meta,
            yunet_model_path=resolved_yunet,
        )

        # Extract compact crops immediately and release full-res RGB array to prevent OOM.
        full_thumb = _cull_extract_full_thumb(rgb, max_side=full_thumb_max_side)
        face_crop = _cull_extract_face_crop(rgb, face_info, crop_size=face_crop_size)
        del rgb

        candidates.append(cand)
        rendered_items.append({
            "cand": cand,
            "full_thumb": full_thumb,
            "face_crop": face_crop,
        })

        if valid_idx % 4 == 0:
            gc.collect()

    if not candidates:
        reasons = "; ".join(f"{s['filename']}: {s['error']}" for s in skipped)
        raise ValueError(f"No readable images could be loaded ({reasons})")

    # Recompute burst-relative sharpness, blink heuristics, flags, and scores across the whole group.
    _cull_finalize_group_metrics(candidates)

    ranked = sorted(
        candidates,
        key=lambda c: (-float(c["technical_score"]), -float(c["eye_sharpness_raw"]), int(c["index"])),
    )
    recommended_top3 = [int(c["index"]) for c in ranked[:3]]
    summary_table = _cull_build_summary_table(candidates, recommended_top3)

    # Render 1 or more balanced comparison PNG sheets (<= 6 photos per sheet).
    chunks = _cull_chunk_indices(len(rendered_items), max_per_sheet=_CULL_MAX_PER_SHEET)
    sheet_paths: list[str] = []
    sheet_total = len(chunks)

    for s_idx, idxs in enumerate(chunks, start=1):
        sheet_name = "cull_sheet.png" if sheet_total == 1 else f"cull_sheet_{s_idx}.png"
        sheet_file = os.path.join(out_dir, sheet_name)
        chunk_items = [rendered_items[i] for i in idxs]
        _cull_render_sheet(
            items=chunk_items,
            out_path=sheet_file,
            total_count=len(rendered_items),
            sheet_idx=s_idx,
            sheet_total=sheet_total,
            max_full_width=max_full_width,
            face_crop_size=face_crop_size,
        )
        sheet_paths.append(os.path.abspath(sheet_file))

    del rendered_items
    gc.collect()

    return {
        "sheet_paths": sheet_paths,
        "candidates": candidates,
        "recommended_top3": recommended_top3,
        "summary_table": summary_table,
        "skipped": skipped,
        "total_input": len(paths),
        "total_analyzed": len(candidates),
        "detector_summary": detector_summary,
    }


# ---------------------------------------------------------------------------
# 5. Lossless Winner Export
# ---------------------------------------------------------------------------

def export_winner(
    image_path: str,
    out_path: str | None = None,
    as_png: bool = False,
) -> dict[str, Any]:
    """Export the winning portrait untouched (zero re-encoding loss) or as lossless PNG.

    By default (``as_png=False``), copies the original file byte-for-byte using
    ``shutil.copy2`` so original JPEG/WebP/PNG compression, EXIF metadata, and
    ICC color profiles are 100% preserved.

    Args:
        image_path: Path to the winning original image.
        out_path: Optional output file path or target directory. Defaults to
            ``/tmp/cull/best_shot_<orig_name>`` (or ``.png`` when ``as_png=True``).
        as_png: If True, saves an EXIF-transposed lossless PNG preserving any
            embedded ICC profile instead of raw byte copy.

    Returns:
        Dict with ``path``, ``original_path``, ``filename``, ``width``,
        ``height``, ``size_bytes``, ``size_mb``, ``format``, ``lossless_copy``,
        and ``reencoded``.
    """
    src = os.path.abspath(os.fspath(image_path))
    if not os.path.isfile(src):
        raise FileNotFoundError(f"Winner image not found: {src}")

    orig_name = os.path.basename(src)
    stem, ext = os.path.splitext(orig_name)

    if out_path is None:
        default_dir = "/tmp/cull"
        os.makedirs(default_dir, exist_ok=True)
        target_name = f"best_shot_{stem}.png" if as_png else f"best_shot_{orig_name}"
        dest = os.path.join(default_dir, target_name)
    else:
        raw_out = os.fspath(out_path)
        if os.path.isdir(raw_out) or raw_out.endswith(os.sep):
            os.makedirs(raw_out, exist_ok=True)
            target_name = f"best_shot_{stem}.png" if as_png else f"best_shot_{orig_name}"
            dest = os.path.join(raw_out, target_name)
        else:
            dest = raw_out
            if as_png and os.path.splitext(dest)[1].lower() != ".png":
                dest = os.path.splitext(dest)[0] + ".png"
            parent = os.path.dirname(os.path.abspath(dest))
            if parent:
                os.makedirs(parent, exist_ok=True)

    dest = os.path.abspath(dest)

    # Read upright dimensions & format safely (including HEIC via pillow-heif or macOS sips).
    readable_src, used_sips_heic = _resolve_readable_image_path(src)
    with Image.open(readable_src) as img:
        if used_sips_heic:
            orig_format = ext.lstrip(".").upper() or "HEIC"
        else:
            orig_format = str(img.format or ext.lstrip(".").upper() or "UNKNOWN")
        icc_profile = img.info.get("icc_profile")
        upright = ImageOps.exif_transpose(img)
        width, height = int(upright.size[0]), int(upright.size[1])

        if as_png:
            save_kwargs: dict[str, Any] = {"format": "PNG", "compress_level": 6}
            if icc_profile:
                save_kwargs["icc_profile"] = icc_profile
            upright.save(dest, **save_kwargs)
            out_format = "PNG"
        else:
            out_format = orig_format

    if not as_png:
        same_file = os.path.exists(dest) and os.path.samefile(src, dest)
        if not same_file:
            shutil.copy2(src, dest)

    size_bytes = int(os.path.getsize(dest))
    return {
        "path": dest,
        "original_path": src,
        "filename": os.path.basename(dest),
        "width": width,
        "height": height,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024.0 * 1024.0), 3),
        "format": out_format,
        "lossless_copy": not as_png,
        "reencoded": bool(as_png),
    }

# ---------------------------------------------------------------------------
# 6. Automatic Multi-Burst Grouping (EXIF Time Gap + Visual Similarity)
# ---------------------------------------------------------------------------

def _cull_parse_exif_epoch(ts: str | None) -> float | None:
    """Parse EXIF capture datetime string into local epoch seconds."""
    if not ts or not isinstance(ts, str):
        return None
    cleaned = ts.strip()
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(cleaned[:19], fmt).timestamp()
        except ValueError:
            continue
    return None


def _cull_visual_fingerprint(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build compact color-vector (24x24 RGB) + 8x8 dHash fingerprint for burst grouping."""
    small = cv2.resize(rgb, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    # Zero-mean unit-norm color vector is invariant to mild exposure shifts while sensitive to scene changes.
    vec = small.reshape(-1)
    vec = vec - float(np.mean(vec))
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec = vec / norm

    gray9x8 = cv2.resize(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (9, 8), interpolation=cv2.INTER_AREA
    )
    dhash = (gray9x8[:, 1:] > gray9x8[:, :-1]).reshape(-1)
    return vec, dhash


def _cull_fingerprint_similarity(
    fp_a: tuple[np.ndarray, np.ndarray],
    fp_b: tuple[np.ndarray, np.ndarray],
) -> float:
    """Combined visual similarity in [0.0, 1.0] (color/lighting cosine + structural dHash)."""
    vec_a, hash_a = fp_a
    vec_b, hash_b = fp_b
    cos_sim = float(np.dot(vec_a, vec_b))
    cos_norm = max(0.0, min(1.0, (cos_sim + 1.0) * 0.5))
    # Map cosine directly when positive (same scene is typically >0.65 raw cosine).
    color_score = max(0.0, min(1.0, cos_sim)) if cos_sim >= 0.0 else cos_norm * 0.25
    dhash_sim = float(np.mean(hash_a == hash_b))
    return float(max(0.0, min(1.0, 0.65 * color_score + 0.35 * dhash_sim)))


def group_bursts(
    image_paths: list[str] | str,
    max_time_gap_sec: float = 15.0,
    min_similarity: float = 0.72,
) -> dict[str, Any]:
    """Partition a mixed shoot folder into sequential portrait burst groups.

    Uses EXIF capture timestamp proximity combined with fast perceptual scene
    similarity (color/framing cosine + 8x8 dHash) so multi-scene folders are
    split cleanly into independent bursts before culling.
    """
    if isinstance(image_paths, (str, os.PathLike)):
        raw_paths = [os.fspath(image_paths)]
    else:
        raw_paths = [os.fspath(p) for p in image_paths]

    if not raw_paths:
        raise ValueError("image_paths must contain at least one image path")

    items: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for order_idx, p in enumerate(raw_paths):
        abs_p = os.path.abspath(p)
        try:
            rgb, meta = load_portrait_rgb(abs_p)
            fp = _cull_visual_fingerprint(rgb)
            epoch = _cull_parse_exif_epoch(meta.get("timestamp"))
            items.append({
                "order": order_idx,
                "path": abs_p,
                "filename": os.path.basename(abs_p),
                "timestamp": meta.get("timestamp"),
                "epoch": epoch,
                "fp": fp,
            })
        except Exception as exc:
            skipped.append({"path": abs_p, "filename": os.path.basename(abs_p), "error": str(exc)})

    if not items:
        raise ValueError("No valid readable images found for burst grouping")

    # Sort chronologically when EXIF timestamps are available; preserve input order otherwise.
    has_any_ts = any(it["epoch"] is not None for it in items)
    if has_any_ts:
        items.sort(key=lambda it: (0 if it["epoch"] is not None else 1, it["epoch"] or 0.0, it["order"]))

    groups_raw: list[list[dict[str, Any]]] = []
    for item in items:
        if not groups_raw:
            groups_raw.append([item])
            continue

        prev_group = groups_raw[-1]
        prev = prev_group[-1]
        anchor = prev_group[0]
        sim_prev = _cull_fingerprint_similarity(prev["fp"], item["fp"])
        sim_anchor = _cull_fingerprint_similarity(anchor["fp"], item["fp"])
        sim = max(sim_prev, sim_anchor)

        same_burst = False
        if prev["epoch"] is not None and item["epoch"] is not None:
            dt = abs(item["epoch"] - prev["epoch"])
            if dt <= float(max_time_gap_sec) and sim >= max(0.50, float(min_similarity) - 0.14):
                same_burst = True
        else:
            if sim >= float(min_similarity):
                same_burst = True

        if same_burst:
            prev_group.append(item)
        else:
            groups_raw.append([item])

    groups_out: list[dict[str, Any]] = []
    for gid, grp in enumerate(groups_raw, start=1):
        ts_list = [g["timestamp"] for g in grp if g["timestamp"]]
        groups_out.append({
            "group_id": gid,
            "count": len(grp),
            "single_shot": len(grp) == 1,
            "time_start": ts_list[0] if ts_list else None,
            "time_end": ts_list[-1] if ts_list else None,
            "paths": [g["path"] for g in grp],
            "filenames": [g["filename"] for g in grp],
        })

    return {
        "group_count": len(groups_out),
        "total_input": len(raw_paths),
        "total_grouped": len(items),
        "groups": groups_out,
        "skipped": skipped,
    }


def cull_burst_groups(
    image_paths: list[str] | str,
    out_dir: str = "/tmp/cull",
    max_time_gap_sec: float = 15.0,
    min_similarity: float = 0.72,
    max_full_width: int = 2200,
    face_crop_size: int = 360,
    yunet_model_path: str | None = None,
) -> dict[str, Any]:
    """Automatically split a multi-scene shoot into burst groups and cull each group independently."""
    grouping = group_bursts(
        image_paths=image_paths,
        max_time_gap_sec=max_time_gap_sec,
        min_similarity=min_similarity,
    )
    out_root = os.path.abspath(os.fspath(out_dir))
    os.makedirs(out_root, exist_ok=True)

    group_results: list[dict[str, Any]] = []
    all_sheet_paths: list[str] = []
    total_analyzed = 0
    multi_shot_groups = 0
    single_shot_groups = 0

    for grp in grouping["groups"]:
        gid = grp["group_id"]
        g_paths = grp["paths"]
        if len(g_paths) == 1:
            single_shot_groups += 1
            rgb, meta = load_portrait_rgb(g_paths[0])
            face_info = detect_portrait_face(rgb, yunet_model_path=yunet_model_path)
            cand = analyze_burst_candidate(
                rgb=rgb,
                face_info=face_info,
                index=1,
                filename=os.path.basename(g_paths[0]),
                path=g_paths[0],
                metadata=meta,
                yunet_model_path=yunet_model_path,
            )
            cand["eye_sharpness_rel"] = 100.0
            cand["eye_openness_rel"] = 100.0
            cand["technical_score"] = 100.0 if not cand["flags"] else max(60.0, 100.0 - 10.0 * len(cand["flags"]))
            total_analyzed += 1
            group_results.append({
                "group_id": gid,
                "count": 1,
                "single_shot": True,
                "time_start": grp["time_start"],
                "time_end": grp["time_end"],
                "sheet_paths": [],
                "candidates": [cand],
                "recommended_top3": [1],
                "summary_table": f"Single standalone shot: {cand['filename']} (flags: {', '.join(cand['flags']) or 'OK'})",
                "detector_summary": {cand["detector"]: 1},
            })
        else:
            multi_shot_groups += 1
            grp_out_dir = os.path.join(out_root, f"group_{gid:02d}")
            res = cull_portraits(
                image_paths=g_paths,
                out_dir=grp_out_dir,
                max_full_width=max_full_width,
                face_crop_size=face_crop_size,
                yunet_model_path=yunet_model_path,
            )
            total_analyzed += res["total_analyzed"]
            all_sheet_paths.extend(res["sheet_paths"])
            group_results.append({
                "group_id": gid,
                "count": res["total_analyzed"],
                "single_shot": False,
                "time_start": grp["time_start"],
                "time_end": grp["time_end"],
                "sheet_paths": res["sheet_paths"],
                "candidates": res["candidates"],
                "recommended_top3": res["recommended_top3"],
                "summary_table": res["summary_table"],
                "detector_summary": res["detector_summary"],
            })

    return {
        "mode": "grouped",
        "group_count": len(group_results),
        "multi_shot_groups": multi_shot_groups,
        "single_shot_groups": single_shot_groups,
        "total_input": grouping["total_input"],
        "total_analyzed": total_analyzed,
        "all_sheet_paths": all_sheet_paths,
        "groups": group_results,
        "skipped": grouping["skipped"],
    }


__all__ = [
    "__version__",
    "HSL_BANDS",
    "HSL_BAND_NAMES",
    "PRESET_RECIPES",
    "DEFAULT_VARIANT_PRESETS",
    "list_presets",
    "resolve_yunet_model",
    "detect_faces",
    "read_image_bytes",
    "read_image_file",
    "write_image_bytes",
    "resize_preview",
    "merge_recipe",
    "export_recipe_code",
    "import_recipe_code",
    "analyze_photo",
    "develop_image",
    "render_contact_sheet",
    "render_variants",
    "develop_photo",
    "brighten_face",
    "load_portrait_rgb",
    "detect_portrait_face",
    "analyze_burst_candidate",
    "cull_portraits",
    "group_bursts",
    "cull_burst_groups",
    "export_winner",
]
