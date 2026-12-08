#!/usr/bin/env python3
"""
Zana Mobile Daily Vertical Video Generator (9:16, 1080x1920)
Generates 5 visually distinct animated promo videos daily from a Google Sheet.
"""

import argparse
import csv
import io
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import List, Optional, Tuple

import arabic_reshaper
import numpy as np
import requests
from arabic_reshaper import letters as ar_letters
from bidi.algorithm import get_display
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, features

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SHEET_ID = "1RkGwtLZfZ_DaScAnFH9zKdDuAtO90NjZLCxTRBSdJNU"
SHEET_CSV_URL = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=csv"

VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
FPS = 30
DURATION_SECONDS = 8.0

BRAND_NAME = "زانا مۆبایل"
TOP_HEADLINE = "ژمارەی نایابی ئاسیاسێڵ بە هەرزانترین نرخ"
BOTTOM_ADDRESS = "کەرکوک - بازاڕی ڕەحیم ئاوە"
BOTTOM_DELIVERY = "گەیاندنی خێرا بۆ هەموو کوردستان"

KURDISTAN_TZ = timezone(timedelta(hours=3))

# Arabic-Indic & Extended Arabic-Indic (Persian/Kurdish) digits to ASCII
DIGIT_TRANSLATION = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
BIDI_CONTROL_RE = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")

# Detect native HarfBuzz/FriBidi (libraqm) support in Pillow for full OpenType Kurdish shaping.
# Falls back cleanly to FontAwareKurdishReshaper (arabic_reshaper + python-bidi) when unavailable.
HAS_RAQM = bool(features.check("raqm"))


def read_ttf_cmap(font_path: str) -> set:
    """Read supported Unicode codepoints directly from a TTF/OTF cmap table (pure Python)."""
    try:
        with open(font_path, "rb") as f:
            data = f.read()
        num_tables = struct.unpack(">H", data[4:6])[0]
        cmap_off = None
        for i in range(num_tables):
            off = 12 + i * 16
            if data[off : off + 4] == b"cmap":
                cmap_off = struct.unpack(">I", data[off + 8 : off + 12])[0]
                break
        if cmap_off is None:
            return set()
        num_sub = struct.unpack(">H", data[cmap_off + 2 : cmap_off + 4])[0]
        codepoints = set()
        for i in range(num_sub):
            so = cmap_off + 4 + i * 8
            _, _, sub_off = struct.unpack(">HHI", data[so : so + 8])
            st = cmap_off + sub_off
            fmt = struct.unpack(">H", data[st : st + 2])[0]
            if fmt == 4:
                seg_cnt = struct.unpack(">H", data[st + 6 : st + 8])[0] // 2
                end_codes = struct.unpack(f">{seg_cnt}H", data[st + 14 : st + 14 + seg_cnt * 2])
                start_codes = struct.unpack(
                    f">{seg_cnt}H", data[st + 16 + seg_cnt * 2 : st + 16 + seg_cnt * 4]
                )
                id_deltas = struct.unpack(
                    f">{seg_cnt}h", data[st + 16 + seg_cnt * 4 : st + 16 + seg_cnt * 6]
                )
                id_ro = struct.unpack(
                    f">{seg_cnt}H", data[st + 16 + seg_cnt * 6 : st + 16 + seg_cnt * 8]
                )
                for idx in range(seg_cnt):
                    sc, ec = start_codes[idx], end_codes[idx]
                    if sc == 0xFFFF:
                        continue
                    for cp in range(sc, ec + 1):
                        if id_ro[idx] == 0:
                            gid = (cp + id_deltas[idx]) & 0xFFFF
                        else:
                            ro_pos = st + 16 + seg_cnt * 6 + idx * 2 + id_ro[idx] + (cp - sc) * 2
                            gid = struct.unpack(">H", data[ro_pos : ro_pos + 2])[0]
                        if gid != 0:
                            codepoints.add(cp)
            elif fmt == 12:
                n_groups = struct.unpack(">I", data[st + 12 : st + 16])[0]
                for g in range(n_groups):
                    go = st + 16 + g * 12
                    start_c, end_c, start_gid = struct.unpack(">III", data[go : go + 12])
                    for cp in range(start_c, min(end_c, 0x10FFFF) + 1):
                        if start_gid + (cp - start_c) != 0:
                            codepoints.add(cp)
        return codepoints
    except Exception:
        return set()


class FontAwareKurdishReshaper(arabic_reshaper.ArabicReshaper):
    """
    Kurdish-capable ArabicReshaper that inspects the target font's cmap table so:
    - Kurdish fonts with full Kurdish shaping glyphs (e.g. NRT-Bd, Rudaw, Rabar) get 100% native forms
      for ێ، ڵ، ڕ، ە، ۆ، ه، ک، ی.
    - Standard Arabic/Windows fonts without Kurdish PUA glyphs fall back cleanly without any tofu boxes.
    """

    def __init__(self, font_path: Optional[str] = None) -> None:
        super().__init__(
            configuration={
                "language": "Kurdish",
                "delete_harakat": False,
                "support_ligatures": True,
                "shift_harakat_position": False,
            }
        )
        cmap = read_ttf_cmap(font_path) if font_path else set()
        if not cmap:
            return

        kurdish_map = dict(ar_letters.LETTERS_KURDISH)
        arabic_map = ar_letters.LETTERS_ARABIC
        resolved = {}

        for base_ch, forms in kurdish_map.items():
            ar_forms = arabic_map.get(base_ch, ("", "", "", ""))
            new_forms = []
            for idx, glyph in enumerate(forms):
                if not glyph:
                    new_forms.append("")
                    continue
                if ord(glyph) in cmap:
                    new_forms.append(glyph)
                elif idx < len(ar_forms) and ar_forms[idx] and ord(ar_forms[idx]) in cmap:
                    new_forms.append(ar_forms[idx])
                elif base_ch == "\u06d5" and idx == 3 and 0xFEEA in cmap:
                    # Final Kurdish AE (ـە) visually matches final HEH (U+FEEA)
                    new_forms.append("\ufeea")
                elif ord(base_ch) in cmap:
                    new_forms.append(base_ch)
                else:
                    new_forms.append(glyph)
            resolved[base_ch] = tuple(new_forms)

        self.letters = resolved


RESHAPER: arabic_reshaper.ArabicReshaper = FontAwareKurdishReshaper()


def configure_reshaper_for_font(font_path: str) -> None:
    global RESHAPER
    RESHAPER = FontAwareKurdishReshaper(font_path)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass
class PhoneEntry:
    phone_display: str
    price_iqd: int

    @property
    def price_display(self) -> str:
        return f"{self.price_iqd:,} دینار"


@dataclass
class ThemeConfig:
    key: str
    name: str
    bg_top: Tuple[int, int, int]
    bg_mid: Tuple[int, int, int]
    bg_bottom: Tuple[int, int, int]
    accent: Tuple[int, int, int]
    accent_secondary: Tuple[int, int, int]
    text_primary: Tuple[int, int, int]
    text_secondary: Tuple[int, int, int]
    card_bg: Tuple[int, int, int, int]
    card_border: Tuple[int, int, int, int]
    price_bg_start: Tuple[int, int, int]
    price_bg_end: Tuple[int, int, int]
    price_text: Tuple[int, int, int]
    footer_bg: Tuple[int, int, int, int]


THEMES: List[ThemeConfig] = [
    # 1. Royal Crimson & Gold (Asiacell Prestige)
    ThemeConfig(
        key="royal_crimson",
        name="Royal Crimson Gold",
        bg_top=(26, 4, 14),
        bg_mid=(108, 14, 42),
        bg_bottom=(30, 5, 16),
        accent=(255, 209, 102),
        accent_secondary=(255, 138, 91),
        text_primary=(255, 252, 245),
        text_secondary=(255, 224, 163),
        card_bg=(38, 6, 20, 210),
        card_border=(255, 209, 102, 225),
        price_bg_start=(255, 209, 102),
        price_bg_end=(244, 149, 66),
        price_text=(34, 8, 16),
        footer_bg=(28, 5, 15, 200),
    ),
    # 2. Cyber Midnight & Electric Cyan/Magenta
    ThemeConfig(
        key="cyber_neon",
        name="Cyber Neon Pulse",
        bg_top=(6, 11, 35),
        bg_mid=(14, 30, 74),
        bg_bottom=(7, 14, 42),
        accent=(0, 245, 212),
        accent_secondary=(255, 46, 147),
        text_primary=(245, 252, 255),
        text_secondary=(152, 245, 235),
        card_bg=(10, 20, 52, 215),
        card_border=(0, 245, 212, 230),
        price_bg_start=(0, 245, 212),
        price_bg_end=(0, 187, 249),
        price_text=(6, 14, 36),
        footer_bg=(8, 16, 44, 205),
    ),
    # 3. Emerald Luxury & Champagne Gold
    ThemeConfig(
        key="emerald_gold",
        name="Emerald Boutique",
        bg_top=(4, 26, 20),
        bg_mid=(12, 68, 50),
        bg_bottom=(5, 24, 18),
        accent=(247, 215, 148),
        accent_secondary=(116, 214, 172),
        text_primary=(255, 253, 246),
        text_secondary=(247, 224, 174),
        card_bg=(6, 36, 27, 215),
        card_border=(247, 215, 148, 225),
        price_bg_start=(247, 215, 148),
        price_bg_end=(219, 168, 78),
        price_text=(8, 32, 24),
        footer_bg=(5, 30, 22, 205),
    ),
    # 4. Sunset Violet & Warm Amber
    ThemeConfig(
        key="sunset_violet",
        name="Sunset Violet Wave",
        bg_top=(27, 10, 54),
        bg_mid=(96, 24, 92),
        bg_bottom=(154, 40, 74),
        accent=(255, 175, 56),
        accent_secondary=(255, 107, 157),
        text_primary=(255, 252, 250),
        text_secondary=(255, 219, 158),
        card_bg=(36, 12, 56, 208),
        card_border=(255, 175, 56, 225),
        price_bg_start=(255, 183, 64),
        price_bg_end=(255, 104, 107),
        price_text=(28, 10, 44),
        footer_bg=(32, 10, 48, 200),
    ),
    # 5. Obsidian Carbon & Ruby Red
    ThemeConfig(
        key="obsidian_ruby",
        name="Obsidian Ruby VIP",
        bg_top=(10, 11, 16),
        bg_mid=(28, 30, 40),
        bg_bottom=(12, 12, 18),
        accent=(238, 56, 78),
        accent_secondary=(241, 245, 249),
        text_primary=(248, 250, 252),
        text_secondary=(255, 184, 192),
        card_bg=(18, 20, 28, 225),
        card_border=(238, 56, 78, 235),
        price_bg_start=(238, 56, 78),
        price_bg_end=(190, 24, 58),
        price_text=(255, 255, 255),
        footer_bg=(16, 18, 26, 215),
    ),
]


# ---------------------------------------------------------------------------
# Google Sheet Parsing
# ---------------------------------------------------------------------------
def clean_phone_number(raw: str) -> Optional[str]:
    text = BIDI_CONTROL_RE.sub("", raw or "")
    text = text.translate(DIGIT_TRANSLATION)
    # Keep digits, spaces, and hyphens only; strip trailing dots/junk
    text = re.sub(r"[^\d\s\-]", "", text)
    text = re.sub(r"\s+", " ", text).strip(" -")
    digits_only = re.sub(r"\D", "", text)
    if len(digits_only) < 8:
        return None
    return text


def parse_price_iqd(raw: str) -> Optional[int]:
    text = BIDI_CONTROL_RE.sub("", raw or "").strip()
    text = text.translate(DIGIT_TRANSLATION)
    # Extract leading or embedded numeric value (handles "15", "10هەزار", "55 هەزار", etc.)
    match = re.search(r"(\d+(?:\.\d+)?)", text.replace(",", ""))
    if not match:
        return None
    val = float(match.group(1))
    if val <= 0:
        return None
    return int(round(val * 1000))


def fetch_sheet_entries(sheet_id: str = SHEET_ID) -> List[PhoneEntry]:
    url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    resp.encoding = "utf-8"

    rows = list(csv.reader(io.StringIO(resp.text)))
    entries: List[PhoneEntry] = []
    seen_digits = set()

    for row in rows[1:]:  # Skip header row
        if len(row) < 2:
            continue
        phone = clean_phone_number(row[0])
        price_iqd = parse_price_iqd(row[1])
        if not phone or not price_iqd:
            continue
        digits_key = re.sub(r"\D", "", phone)
        if digits_key in seen_digits:
            continue
        seen_digits.add(digits_key)
        entries.append(PhoneEntry(phone_display=phone, price_iqd=price_iqd))

    return entries


# ---------------------------------------------------------------------------
# Kurdish Text & Font Utilities
# ---------------------------------------------------------------------------
def load_font(font_path: str, size: int) -> ImageFont.FreeTypeFont:
    """Load TrueType font using RAQM (HarfBuzz) when available, else BASIC for arabic_reshaper+bidi."""
    try:
        engine = ImageFont.Layout.RAQM if HAS_RAQM else ImageFont.Layout.BASIC
        return ImageFont.truetype(font_path, size=size, layout_engine=engine)
    except (AttributeError, TypeError):
        return ImageFont.truetype(font_path, size=size)


def prepare_text(text: str, is_kurdish: bool = True) -> Tuple[str, Optional[str]]:
    """Prepare text and optional Pillow direction kwarg for crisp Kurdish or LTR rendering."""
    if HAS_RAQM:
        return text, ("rtl" if is_kurdish else "ltr")
    if is_kurdish:
        reshaped = RESHAPER.reshape(text)
        # Private Use Area Kurdish glyphs (U+E000..U+F8FF) have Bidi class 'L';
        # isolate adjacent PUA glyphs with RLM (\u200f) so python-bidi keeps strict RTL order (e.g. ئاسیاسێڵ).
        protected = re.sub(r"([\ue000-\uf8ff])(?=[\ue000-\uf8ff])", "\\1\u200f", reshaped)
        displayed = get_display(protected, base_dir="R").replace("\u200f", "")
        return displayed, None
    return text, None


def measure_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    is_kurdish: bool = True,
) -> Tuple[int, int]:
    rendered, direction = prepare_text(text, is_kurdish=is_kurdish)
    kwargs = {"direction": direction} if direction else {}
    bbox = draw.textbbox((0, 0), rendered, font=font, **kwargs)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def wrap_kurdish_lines(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> List[str]:
    """Wrap logical Kurdish text into lines that fit max_width."""
    dummy_draw = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    words = text.split()
    if not words:
        return []

    lines: List[str] = []
    current: List[str] = []
    for word in words:
        trial = " ".join(current + [word])
        w, _ = measure_text(dummy_draw, trial, font, is_kurdish=True)
        if w <= max_width or not current:
            current.append(word)
        else:
            lines.append(" ".join(current))
            current = [word]
    if current:
        lines.append(" ".join(current))
    return lines


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    center_x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, ...],
    shadow_offset: Tuple[int, int] = (0, 4),
    shadow_fill: Tuple[int, int, int, int] = (0, 0, 0, 140),
    is_kurdish: bool = True,
) -> int:
    """Draw horizontally centered text with drop shadow; returns bottom y."""
    rendered, direction = prepare_text(text, is_kurdish=is_kurdish)
    kwargs = {"direction": direction} if direction else {}
    bbox = draw.textbbox((0, 0), rendered, font=font, **kwargs)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = int(center_x - w / 2 - bbox[0])
    draw_y = int(y - bbox[1])

    if shadow_offset != (0, 0):
        draw.text(
            (x + shadow_offset[0], draw_y + shadow_offset[1]),
            rendered,
            font=font,
            fill=shadow_fill,
            **kwargs,
        )
    draw.text((x, draw_y), rendered, font=font, fill=fill, **kwargs)
    return y + h


# ---------------------------------------------------------------------------
# Easing & Graphic Helpers
# ---------------------------------------------------------------------------
def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def ease_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def ease_out_back(t: float, overshoot: float = 1.55) -> float:
    t = clamp01(t)
    c3 = overshoot + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + overshoot * ((t - 1.0) ** 2)


def ease_in_out_sine(t: float) -> float:
    t = clamp01(t)
    return -(math.cos(math.pi * t) - 1.0) / 2.0


def create_vertical_gradient(
    width: int,
    height: int,
    c_top: Tuple[int, int, int],
    c_mid: Tuple[int, int, int],
    c_bottom: Tuple[int, int, int],
) -> Image.Image:
    """Create a smooth 3-stop vertical gradient with subtle radial vignette."""
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]

    top = np.array(c_top, dtype=np.float32)
    mid = np.array(c_mid, dtype=np.float32)
    bot = np.array(c_bottom, dtype=np.float32)

    upper = np.clip(y / 0.5, 0.0, 1.0)
    lower = np.clip((y - 0.5) / 0.5, 0.0, 1.0)

    grad_upper = top[None, :] * (1.0 - upper) + mid[None, :] * upper
    grad_lower = mid[None, :] * (1.0 - lower) + bot[None, :] * lower
    grad_1d = np.where(y < 0.5, grad_upper, grad_lower)  # (H, 3)

    img = np.broadcast_to(grad_1d[:, None, :], (height, width, 3)).copy()

    # Subtle radial spotlight in center & soft darkened corners
    dist2 = (x ** 2) * 0.65 + ((y - 0.45) * 1.65) ** 2
    vignette = np.clip(1.12 - 0.38 * dist2, 0.55, 1.15)[:, :, None]
    img = np.clip(img * vignette, 0, 255).astype(np.uint8)
    return Image.fromarray(img, mode="RGB")


def create_horizontal_pill(
    width: int,
    height: int,
    radius: int,
    c_start: Tuple[int, int, int],
    c_end: Tuple[int, int, int],
) -> Image.Image:
    """Create an antialiased rounded-rectangle pill filled with a horizontal gradient."""
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    s = np.array(c_start, dtype=np.float32)
    e = np.array(c_end, dtype=np.float32)
    grad_1d = s[None, :] * (1.0 - x.T) + e[None, :] * x.T  # (W, 3)
    rgb = np.broadcast_to(grad_1d[None, :, :], (height, width, 3)).astype(np.uint8)
    pill = Image.fromarray(rgb, mode="RGB").convert("RGBA")

    # 4x supersampled rounded mask
    scale = 4
    mask = Image.new("L", (width * scale, height * scale), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rounded_rectangle(
        (0, 0, width * scale - 1, height * scale - 1),
        radius=radius * scale,
        fill=255,
    )
    mask = mask.resize((width, height), Image.Resampling.LANCZOS)
    pill.putalpha(mask)
    return pill


def create_rounded_logo(
    logo_path: str,
    size: int,
    corner_radius: int,
    border_color: Tuple[int, int, int],
    glow_color: Tuple[int, int, int],
) -> Image.Image:
    """Load logo.jpg, center-crop to square, round corners cleanly, and add a theme glow + border."""
    img = Image.open(logo_path).convert("RGBA")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    img = img.resize((size, size), Image.Resampling.LANCZOS)

    # Smooth 4x supersampled rounded corners mask
    ss = 4
    mask = Image.new("L", (size * ss, size * ss), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, size * ss - 1, size * ss - 1),
        radius=corner_radius * ss,
        fill=255,
    )
    mask = mask.resize((size, size), Image.Resampling.LANCZOS)
    img.putalpha(mask)

    pad = 44
    canvas_size = size + pad * 2
    canvas = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))

    # Soft outer theme glow
    glow = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    gdraw.rounded_rectangle(
        (pad - 6, pad - 6, pad + size + 6, pad + size + 6),
        radius=corner_radius + 6,
        fill=(glow_color[0], glow_color[1], glow_color[2], 145),
    )
    glow = glow.filter(ImageFilter.GaussianBlur(radius=18))
    canvas.alpha_composite(glow)

    # Crisp border plate behind logo
    bdraw = ImageDraw.Draw(canvas)
    bdraw.rounded_rectangle(
        (pad - 6, pad - 6, pad + size + 6, pad + size + 6),
        radius=corner_radius + 5,
        fill=(border_color[0], border_color[1], border_color[2], 245),
    )

    # Paste rounded logo
    canvas.paste(img, (pad, pad), img)
    return canvas


def draw_location_icon(draw: ImageDraw.ImageDraw, cx: int, cy: int, color: Tuple[int, int, int]) -> None:
    """Draw a crisp vector map-pin icon (no emoji font dependency)."""
    r = 16
    draw.ellipse((cx - r, cy - r - 6, cx + r, cy + r - 6), fill=(*color, 255))
    draw.polygon([(cx - r + 2, cy - 1), (cx + r - 2, cy - 1), (cx, cy + 22)], fill=(*color, 255))
    draw.ellipse((cx - 6, cy - 12, cx + 6, cy), fill=(20, 20, 26, 255))


def draw_delivery_icon(draw: ImageDraw.ImageDraw, cx: int, cy: int, color: Tuple[int, int, int]) -> None:
    """Draw a crisp vector lightning/fast-delivery icon."""
    pts = [
        (cx + 4, cy - 22),
        (cx - 14, cy + 2),
        (cx - 1, cy + 2),
        (cx - 5, cy + 22),
        (cx + 15, cy - 3),
        (cx + 2, cy - 3),
    ]
    draw.polygon(pts, fill=(*color, 255))


# ---------------------------------------------------------------------------
# Pre-rendered Layer Builders
# ---------------------------------------------------------------------------
def build_brand_layer(font_path: str, theme: ThemeConfig) -> Image.Image:
    w, h = 520, 86
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    font = load_font(font_path, 46)

    # Subtle pill behind brand name
    pill_w, pill_h = 360, 68
    px = (w - pill_w) // 2
    py = (h - pill_h) // 2
    draw.rounded_rectangle(
        (px, py, px + pill_w, py + pill_h),
        radius=34,
        fill=(theme.card_bg[0], theme.card_bg[1], theme.card_bg[2], 185),
        outline=(theme.accent[0], theme.accent[1], theme.accent[2], 210),
        width=2,
    )
    _, bh = measure_text(draw, BRAND_NAME, font, is_kurdish=True)
    by = int(py + (pill_h - bh) / 2 - 2)
    draw_centered_text(
        draw,
        w // 2,
        by,
        BRAND_NAME,
        font,
        fill=(*theme.accent, 255),
        shadow_offset=(0, 2),
    )
    return layer


def build_headline_layer(font_path: str, theme: ThemeConfig) -> Image.Image:
    w, h = 980, 220
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    font = load_font(font_path, 56)
    lines = wrap_kurdish_lines(TOP_HEADLINE, font, max_width=740)
    line_gap = 22

    # Measure total height for vertical centering
    heights = [measure_text(draw, ln, font, is_kurdish=True)[1] for ln in lines]
    total_h = sum(heights) + line_gap * max(0, len(lines) - 1)
    y = (h - total_h) // 2

    for idx, ln in enumerate(lines):
        color = theme.text_primary if idx == 0 else theme.text_secondary
        y = draw_centered_text(
            draw,
            w // 2,
            y,
            ln,
            font,
            fill=(*color, 255),
            shadow_offset=(0, 5),
            shadow_fill=(0, 0, 0, 165),
        )
        y += line_gap
    return layer


def build_phone_card_layer(
    entry: PhoneEntry,
    font_path: str,
    theme: ThemeConfig,
) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    """Build the central hero card with phone number. Returns (image, card_box)."""
    w, h = 980, 410
    pad = 24
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))

    # Soft shadow behind card
    shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    sdraw.rounded_rectangle(
        (pad, pad + 10, w - pad, h - pad + 10),
        radius=44,
        fill=(0, 0, 0, 150),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=18))
    layer.alpha_composite(shadow)

    # Outer accent glow
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    gdraw.rounded_rectangle(
        (pad - 2, pad - 2, w - pad + 2, h - pad + 2),
        radius=46,
        outline=(theme.accent[0], theme.accent[1], theme.accent[2], 145),
        width=8,
    )
    glow = glow.filter(ImageFilter.GaussianBlur(radius=12))
    layer.alpha_composite(glow)

    draw = ImageDraw.Draw(layer)
    card_box = (pad, pad, w - pad, h - pad)
    draw.rounded_rectangle(
        card_box,
        radius=44,
        fill=theme.card_bg,
        outline=theme.card_border,
        width=4,
    )

    # Inner subtle highlight frame
    draw.rounded_rectangle(
        (pad + 14, pad + 14, w - pad - 14, h - pad - 14),
        radius=34,
        outline=(255, 255, 255, 36),
        width=2,
    )

    # Top micro-label inside card
    label_font = load_font(font_path, 34)
    draw_centered_text(
        draw,
        w // 2,
        pad + 36,
        "ژمارەی تایبەت • ئاسیاسێڵ",
        label_font,
        fill=(*theme.text_secondary, 235),
        shadow_offset=(0, 2),
    )

    # Accent divider line
    div_y = pad + 98
    draw.line(
        [(w // 2 - 170, div_y), (w // 2 + 170, div_y)],
        fill=(*theme.accent, 140),
        width=3,
    )

    # Auto-fit phone number font size so long numbers never clip
    max_num_w = (w - pad * 2) - 96
    font_size = 112
    num_font = load_font(font_path, font_size)
    while font_size > 56:
        nw, _ = measure_text(draw, entry.phone_display, num_font, is_kurdish=False)
        if nw <= max_num_w:
            break
        font_size -= 4
        num_font = load_font(font_path, font_size)

    # Phone number centered in lower-middle of card (LTR, never reversed!)
    _, num_h = measure_text(draw, entry.phone_display, num_font, is_kurdish=False)
    num_y = int(div_y + ((h - pad - div_y) - num_h) / 2 - 8)
    draw_centered_text(
        draw,
        w // 2,
        num_y,
        entry.phone_display,
        num_font,
        fill=(*theme.text_primary, 255),
        shadow_offset=(0, 6),
        shadow_fill=(0, 0, 0, 190),
        is_kurdish=False,
    )

    return layer, card_box


def build_price_layer(entry: PhoneEntry, font_path: str, theme: ThemeConfig) -> Image.Image:
    pill_w, pill_h = 690, 146
    pad = 28
    w, h = pill_w + pad * 2, pill_h + pad * 2
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))

    # Glow behind price pill
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(glow).rounded_rectangle(
        (pad, pad, pad + pill_w, pad + pill_h),
        radius=pill_h // 2,
        fill=(theme.accent[0], theme.accent[1], theme.accent[2], 145),
    )
    glow = glow.filter(ImageFilter.GaussianBlur(radius=18))
    layer.alpha_composite(glow)

    pill = create_horizontal_pill(
        pill_w,
        pill_h,
        radius=pill_h // 2,
        c_start=theme.price_bg_start,
        c_end=theme.price_bg_end,
    )
    layer.paste(pill, (pad, pad), pill)

    draw = ImageDraw.Draw(layer)
    # Crisp inner highlight border
    draw.rounded_rectangle(
        (pad + 5, pad + 5, pad + pill_w - 5, pad + pill_h - 5),
        radius=(pill_h // 2) - 4,
        outline=(255, 255, 255, 115),
        width=2,
    )

    price_text = f"نرخ: {entry.price_display}"
    font_size = 64
    pfont = load_font(font_path, font_size)
    while font_size > 40:
        pw, _ = measure_text(draw, price_text, pfont, is_kurdish=True)
        if pw <= pill_w - 80:
            break
        font_size -= 3
        pfont = load_font(font_path, font_size)

    _, th = measure_text(draw, price_text, pfont, is_kurdish=True)
    ty = int(pad + (pill_h - th) / 2 - 4)
    draw_centered_text(
        draw,
        w // 2,
        ty,
        price_text,
        pfont,
        fill=(*theme.price_text, 255),
        shadow_offset=(0, 2),
        shadow_fill=(0, 0, 0, 60),
    )
    return layer


def build_footer_card(
    text: str,
    font_path: str,
    theme: ThemeConfig,
    icon_type: str,
) -> Image.Image:
    w, h = 940, 116
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    draw.rounded_rectangle(
        (4, 4, w - 4, h - 4),
        radius=32,
        fill=theme.footer_bg,
        outline=(theme.accent[0], theme.accent[1], theme.accent[2], 165),
        width=3,
    )

    # Icon badge on the right side (natural for RTL reading!)
    icon_cx = w - 66
    icon_cy = h // 2
    draw.ellipse(
        (icon_cx - 32, icon_cy - 32, icon_cx + 32, icon_cy + 32),
        fill=(theme.accent[0], theme.accent[1], theme.accent[2], 48),
        outline=(theme.accent[0], theme.accent[1], theme.accent[2], 170),
        width=2,
    )
    if icon_type == "location":
        draw_location_icon(draw, icon_cx, icon_cy, theme.accent)
    else:
        draw_delivery_icon(draw, icon_cx, icon_cy, theme.accent)

    # Auto-fit Kurdish text centered in the left/main area
    font_size = 42
    font = load_font(font_path, font_size)
    max_tw = w - 165
    while font_size > 28:
        tw, _ = measure_text(draw, text, font, is_kurdish=True)
        if tw <= max_tw:
            break
        font_size -= 2
        font = load_font(font_path, font_size)

    _, th = measure_text(draw, text, font, is_kurdish=True)
    ty = int((h - th) / 2 - 4)
    text_center_x = (w - 108) // 2 + 12

    draw_centered_text(
        draw,
        text_center_x,
        ty,
        text,
        font,
        fill=(*theme.text_primary, 255),
        shadow_offset=(0, 3),
        shadow_fill=(0, 0, 0, 150),
    )
    return layer


# ---------------------------------------------------------------------------
# Layer Compositing Helper
# ---------------------------------------------------------------------------
def paste_animated_layer(
    canvas: Image.Image,
    layer: Image.Image,
    center_x: float,
    center_y: float,
    scale: float = 1.0,
    alpha: float = 1.0,
) -> None:
    """Composite an RGBA layer onto an RGB canvas with smooth scale and opacity."""
    if alpha <= 0.01 or scale <= 0.01:
        return

    src = layer
    if abs(scale - 1.0) > 0.004:
        nw = max(1, int(round(src.width * scale)))
        nh = max(1, int(round(src.height * scale)))
        src = src.resize((nw, nh), Image.Resampling.BILINEAR)

    if alpha < 0.995:
        a = src.getchannel("A")
        a = a.point(lambda p: int(p * alpha))
        src = src.copy()
        src.putalpha(a)

    x = int(round(center_x - src.width / 2))
    y = int(round(center_y - src.height / 2))
    canvas.paste(src, (x, y), src)


# ---------------------------------------------------------------------------
# 5 Distinct Animated Backgrounds
# ---------------------------------------------------------------------------
def build_particles(seed: int, count: int) -> List[dict]:
    rng = random.Random(seed)
    items = []
    for _ in range(count):
        items.append(
            {
                "x": rng.uniform(0, VIDEO_WIDTH),
                "y": rng.uniform(0, VIDEO_HEIGHT),
                "r": rng.uniform(8, 48),
                "speed": rng.uniform(45, 175),
                "phase": rng.uniform(0, math.tau),
                "alpha": rng.randint(24, 92),
                "drift": rng.uniform(-35, 35),
            }
        )
    return items


def draw_theme_background_fx(
    frame: Image.Image,
    theme: ThemeConfig,
    t: float,
    particles: List[dict],
) -> None:
    """Draw theme-specific animated background graphics directly onto the frame."""
    draw = ImageDraw.Draw(frame, "RGBA")
    ac = theme.accent
    ac2 = theme.accent_secondary

    if theme.key == "royal_crimson":
        # Rising golden bokeh orbs + diagonal soft luxury sheen beams
        for i in range(3):
            sweep = ((t * 210 + i * 520) % (VIDEO_WIDTH + 900)) - 450
            pts = [
                (sweep, 0),
                (sweep + 180, 0),
                (sweep - 340, VIDEO_HEIGHT),
                (sweep - 520, VIDEO_HEIGHT),
            ]
            draw.polygon(pts, fill=(ac[0], ac[1], ac[2], 14))

        for p in particles:
            py = (p["y"] - t * p["speed"]) % (VIDEO_HEIGHT + 120) - 60
            px = p["x"] + math.sin(t * 1.4 + p["phase"]) * 28
            r = p["r"] * (0.85 + 0.15 * math.sin(t * 2.2 + p["phase"]))
            a = int(p["alpha"] * (0.65 + 0.35 * math.sin(t * 2.5 + p["phase"])))
            draw.ellipse((px - r, py - r, px + r, py + r), fill=(ac[0], ac[1], ac[2], a))
            draw.ellipse(
                (px - r * 0.45, py - r * 0.45, px + r * 0.45, py + r * 0.45),
                fill=(255, 250, 230, min(140, a + 30)),
            )

    elif theme.key == "cyber_neon":
        # Moving futuristic grid + neon diagonal diamond sparks
        grid_step = 90
        offset_y = int((t * 70) % grid_step)
        for gy in range(-grid_step, VIDEO_HEIGHT + grid_step, grid_step):
            y = gy + offset_y
            draw.line([(0, y), (VIDEO_WIDTH, y)], fill=(ac[0], ac[1], ac[2], 22), width=2)
        for gx in range(0, VIDEO_WIDTH + grid_step, grid_step):
            draw.line([(gx, 0), (gx, VIDEO_HEIGHT)], fill=(ac[0], ac[1], ac[2], 16), width=2)

        # Dual glowing accent bars sliding along top & bottom edges
        scan_y = int((t * 260) % VIDEO_HEIGHT)
        draw.rectangle((0, scan_y, VIDEO_WIDTH, scan_y + 4), fill=(ac[0], ac[1], ac[2], 55))

        for idx, p in enumerate(particles):
            px = (p["x"] + t * p["drift"] * 1.6) % VIDEO_WIDTH
            py = (p["y"] - t * p["speed"] * 0.9) % VIDEO_HEIGHT
            sz = p["r"] * 0.48
            col = ac if idx % 2 == 0 else ac2
            diamond = [(px, py - sz), (px + sz, py), (px, py + sz), (px - sz, py)]
            draw.polygon(diamond, fill=(col[0], col[1], col[2], p["alpha"] + 15))

    elif theme.key == "emerald_gold":
        # Rotating concentric luxury gold rings centered behind the hero card
        cx, cy = VIDEO_WIDTH // 2, 920
        for idx, radius in enumerate((290, 390, 500, 620)):
            rot = (t * (18 if idx % 2 == 0 else -14) + idx * 40) % 360
            box = (cx - radius, cy - radius, cx + radius, cy + radius)
            draw.arc(box, start=rot, end=rot + 110, fill=(ac[0], ac[1], ac[2], 55), width=3)
            draw.arc(
                box,
                start=rot + 180,
                end=rot + 280,
                fill=(ac2[0], ac2[1], ac2[2], 38),
                width=2,
            )

        # Floating champagne stardust
        for p in particles:
            py = (p["y"] - t * (p["speed"] * 0.55)) % VIDEO_HEIGHT
            px = p["x"] + math.cos(t * 1.1 + p["phase"]) * 22
            r = max(3.0, p["r"] * 0.25)
            twinkle = 0.5 + 0.5 * math.sin(t * 4.0 + p["phase"])
            a = int((p["alpha"] + 45) * twinkle)
            draw.ellipse((px - r, py - r, px + r, py + r), fill=(ac[0], ac[1], ac[2], a))

    elif theme.key == "sunset_violet":
        # Flowing liquid sine-wave ribbons across top and bottom + luminous bubbles
        for wave_idx in range(3):
            base_y = 260 + wave_idx * 55
            pts = []
            for x in range(0, VIDEO_WIDTH + 40, 36):
                wy = base_y + math.sin(x * 0.0065 + t * (1.8 + wave_idx * 0.4) + wave_idx) * 42
                pts.append((x, wy))
            pts.extend([(VIDEO_WIDTH, 0), (0, 0)])
            col = ac if wave_idx % 2 == 0 else ac2
            draw.polygon(pts, fill=(col[0], col[1], col[2], 22))

        for wave_idx in range(3):
            base_y = VIDEO_HEIGHT - 220 - wave_idx * 55
            pts = []
            for x in range(0, VIDEO_WIDTH + 40, 36):
                wy = base_y + math.cos(x * 0.006 + t * (1.6 + wave_idx * 0.35) + wave_idx) * 38
                pts.append((x, wy))
            pts.extend([(VIDEO_WIDTH, VIDEO_HEIGHT), (0, VIDEO_HEIGHT)])
            col = ac2 if wave_idx % 2 == 0 else ac
            draw.polygon(pts, fill=(col[0], col[1], col[2], 24))

        for p in particles:
            py = (p["y"] - t * p["speed"] * 0.7) % (VIDEO_HEIGHT + 100) - 50
            px = p["x"] + math.sin(t * 1.8 + p["phase"]) * 36
            r = p["r"] * 0.8
            draw.ellipse(
                (px - r, py - r, px + r, py + r),
                outline=(ac[0], ac[1], ac[2], p["alpha"] + 25),
                width=3,
            )

    elif theme.key == "obsidian_ruby":
        # Dramatic racing light streaks + rising glowing ruby embers
        for i in range(6):
            offset = ((t * 360 + i * 320) % (VIDEO_WIDTH + 1000)) - 500
            pts = [
                (offset, 0),
                (offset + 28, 0),
                (offset - 480, VIDEO_HEIGHT),
                (offset - 508, VIDEO_HEIGHT),
            ]
            col = ac if i % 2 == 0 else ac2
            draw.polygon(pts, fill=(col[0], col[1], col[2], 24 if i % 2 == 0 else 12))

        # Subtle corner ruby brackets
        draw.line([(48, 48), (150, 48)], fill=(*ac, 140), width=5)
        draw.line([(48, 48), (48, 150)], fill=(*ac, 140), width=5)
        draw.line([(VIDEO_WIDTH - 48, 48), (VIDEO_WIDTH - 150, 48)], fill=(*ac, 140), width=5)
        draw.line([(VIDEO_WIDTH - 48, 48), (VIDEO_WIDTH - 48, 150)], fill=(*ac, 140), width=5)
        draw.line([(48, VIDEO_HEIGHT - 48), (150, VIDEO_HEIGHT - 48)], fill=(*ac, 140), width=5)
        draw.line([(48, VIDEO_HEIGHT - 48), (48, VIDEO_HEIGHT - 150)], fill=(*ac, 140), width=5)
        draw.line(
            [(VIDEO_WIDTH - 48, VIDEO_HEIGHT - 48), (VIDEO_WIDTH - 150, VIDEO_HEIGHT - 48)],
            fill=(*ac, 140),
            width=5,
        )
        draw.line(
            [(VIDEO_WIDTH - 48, VIDEO_HEIGHT - 48), (VIDEO_WIDTH - 48, VIDEO_HEIGHT - 150)],
            fill=(*ac, 140),
            width=5,
        )

        for p in particles:
            py = (p["y"] - t * p["speed"] * 1.25) % VIDEO_HEIGHT
            px = p["x"] + math.sin(t * 3.0 + p["phase"]) * 18
            r = max(3.0, p["r"] * 0.22)
            draw.ellipse((px - r, py - r, px + r, py + r), fill=(ac[0], ac[1], ac[2], p["alpha"] + 55))


# ---------------------------------------------------------------------------
# FFmpeg Resolution & Encoding
# ---------------------------------------------------------------------------
def resolve_ffmpeg() -> str:
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "FFmpeg not found. Install system ffmpeg or `pip install imageio-ffmpeg`."
        ) from exc


# ---------------------------------------------------------------------------
# Video Generation Pipeline
# ---------------------------------------------------------------------------
def render_video(
    entry: PhoneEntry,
    theme: ThemeConfig,
    logo_path: str,
    font_path: str,
    output_path: Path,
    video_index: int,
    duration: float = DURATION_SECONDS,
    fps: int = FPS,
    preview_frame_path: Optional[Path] = None,
) -> None:
    """Render a single 1080x1920 vertical promo video using Pillow + FFmpeg."""
    base_bg = create_vertical_gradient(
        VIDEO_WIDTH, VIDEO_HEIGHT, theme.bg_top, theme.bg_mid, theme.bg_bottom
    )
    logo_layer = create_rounded_logo(
        logo_path,
        size=228,
        corner_radius=48,
        border_color=theme.accent,
        glow_color=theme.accent_secondary,
    )
    brand_layer = build_brand_layer(font_path, theme)
    headline_layer = build_headline_layer(font_path, theme)
    phone_card_layer, card_box = build_phone_card_layer(entry, font_path, theme)
    price_layer = build_price_layer(entry, font_path, theme)
    addr_layer = build_footer_card(BOTTOM_ADDRESS, font_path, theme, icon_type="location")
    deliv_layer = build_footer_card(BOTTOM_DELIVERY, font_path, theme, icon_type="delivery")

    # Pre-build rounded mask for clipping the shimmer cleanly inside the phone card
    card_inner_w = card_box[2] - card_box[0]
    card_inner_h = card_box[3] - card_box[1]
    shimmer_mask = Image.new("L", (card_inner_w, card_inner_h), 0)
    ImageDraw.Draw(shimmer_mask).rounded_rectangle(
        (4, 4, card_inner_w - 5, card_inner_h - 5),
        radius=42,
        fill=255,
    )

    particles = build_particles(seed=1000 + video_index * 97, count=26)

    # Target vertical anchor coordinates (1080 x 1920 safe zone)
    cx = VIDEO_WIDTH / 2.0
    y_logo = 235.0
    y_brand = 408.0
    y_headline = 575.0
    y_card = 945.0
    y_price = 1245.0
    y_addr = 1540.0
    y_deliv = 1695.0

    total_frames = int(round(duration * fps))
    preview_idx = int(total_frames * 0.55)
    ffmpeg_bin = resolve_ffmpeg()

    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=channel_layout=stereo:sample_rate=44100",
        "-shortest",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "64k",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        for frame_idx in range(total_frames):
            t = frame_idx / float(fps)
            frame = base_bg.copy()

            # 1. Animated theme background
            draw_theme_background_fx(frame, theme, t, particles)

            # 2. Per-theme distinct entrance & idle motion choreography
            if theme.key == "royal_crimson":
                # Smooth golden prestige entrance + card shimmer
                p_logo = ease_out_back(t / 0.85)
                logo_scale = 0.72 + 0.28 * p_logo + 0.018 * math.sin(t * 2.4)
                logo_x, logo_y, logo_a = cx, y_logo, clamp01(t / 0.45)

                p_head = ease_out_cubic((t - 0.25) / 0.7)
                head_x, head_y, head_a, head_s = cx, y_headline - (1 - p_head) * 55, p_head, 1.0

                p_card = ease_out_back((t - 0.55) / 0.85, overshoot=1.35)
                card_x, card_y = cx, y_card
                card_s = 0.65 + 0.35 * p_card
                card_a = clamp01((t - 0.55) / 0.35)

                p_price = ease_out_back((t - 1.0) / 0.75, overshoot=1.6)
                price_x, price_y = cx, y_price
                price_s = (0.5 + 0.5 * p_price) * (1.0 + 0.032 * math.sin(max(0.0, t - 1.7) * 4.2))
                price_a = clamp01((t - 1.0) / 0.3)

                p_f1 = ease_out_cubic((t - 1.35) / 0.65)
                p_f2 = ease_out_cubic((t - 1.55) / 0.65)
                f1_x, f1_y, f1_a = cx, y_addr + (1 - p_f1) * 75, p_f1
                f2_x, f2_y, f2_a = cx, y_deliv + (1 - p_f2) * 75, p_f2

            elif theme.key == "cyber_neon":
                # Crisp lateral cyber slides
                p_logo = ease_out_cubic(t / 0.7)
                logo_x, logo_y = cx, y_logo - (1 - p_logo) * 90
                logo_scale, logo_a = 1.0 + 0.015 * math.sin(t * 3.2), p_logo

                p_head = ease_out_cubic((t - 0.2) / 0.65)
                head_x, head_y, head_a, head_s = cx + (1 - p_head) * 260, y_headline, p_head, 1.0

                p_card = ease_out_cubic((t - 0.45) / 0.75)
                card_x, card_y = cx - (1 - p_card) * 320, y_card
                card_s, card_a = 1.0, p_card

                p_price = ease_out_cubic((t - 0.85) / 0.7)
                price_x, price_y = cx + (1 - p_price) * 320, y_price
                price_s = 1.0 + 0.028 * math.sin(max(0.0, t - 1.5) * 5.0)
                price_a = p_price

                p_f1 = ease_out_cubic((t - 1.2) / 0.65)
                p_f2 = ease_out_cubic((t - 1.4) / 0.65)
                f1_x, f1_y, f1_a = cx - (1 - p_f1) * 240, y_addr, p_f1
                f2_x, f2_y, f2_a = cx + (1 - p_f2) * 240, y_deliv, p_f2

            elif theme.key == "emerald_gold":
                # Luxury floating levitation & expanding dividers
                p_logo = ease_in_out_sine(t / 0.85)
                logo_x, logo_y = cx, y_logo + math.sin(t * 2.0) * 6
                logo_scale, logo_a = 0.88 + 0.12 * p_logo, p_logo

                p_head = ease_out_cubic((t - 0.3) / 0.75)
                head_x, head_y, head_a, head_s = cx, y_headline, p_head, 0.92 + 0.08 * p_head

                p_card = ease_out_cubic((t - 0.6) / 0.85)
                float_y = math.sin(t * 2.1) * 10.0
                card_x, card_y = cx, y_card + (1 - p_card) * 55 + float_y
                card_s, card_a = 0.9 + 0.1 * p_card, p_card

                p_price = ease_out_back((t - 1.05) / 0.8, overshoot=1.25)
                price_x, price_y = cx, y_price + float_y * 0.55
                price_s = 0.72 + 0.28 * p_price
                price_a = clamp01((t - 1.05) / 0.35)

                p_f1 = ease_out_cubic((t - 1.4) / 0.7)
                p_f2 = ease_out_cubic((t - 1.65) / 0.7)
                f1_x, f1_y, f1_a = cx, y_addr + (1 - p_f1) * 45, p_f1
                f2_x, f2_y, f2_a = cx, y_deliv + (1 - p_f2) * 45, p_f2

            elif theme.key == "sunset_violet":
                # Bouncy energetic promo with pulsing ring behind price
                p_logo = ease_out_back(t / 0.8, overshoot=1.7)
                logo_x, logo_y = cx, y_logo - (1 - clamp01(t / 0.55)) * 75
                logo_scale, logo_a = 0.65 + 0.35 * p_logo, clamp01(t / 0.35)

                p_head = ease_out_back((t - 0.25) / 0.7, overshoot=1.15)
                head_x, head_y = cx, y_headline
                head_s, head_a = 0.82 + 0.18 * p_head, clamp01((t - 0.25) / 0.35)

                p_card = ease_out_back((t - 0.5) / 0.85, overshoot=1.4)
                card_x, card_y = cx, y_card + math.sin(t * 2.8) * 7
                card_s, card_a = 0.7 + 0.3 * p_card, clamp01((t - 0.5) / 0.3)

                p_price = ease_out_back((t - 0.95) / 0.75, overshoot=1.8)
                price_x, price_y = cx, y_price
                price_s = (0.55 + 0.45 * p_price) * (1.0 + 0.036 * math.sin(max(0.0, t - 1.7) * 4.8))
                price_a = clamp01((t - 0.95) / 0.28)

                # Expanding glowing ripple behind price pill
                if t > 1.3:
                    ring_prog = ((t - 1.3) * 0.7) % 1.0
                    ring_draw = ImageDraw.Draw(frame, "RGBA")
                    rw = 340 + ring_prog * 145
                    rh = 72 + ring_prog * 58
                    ra = int((1.0 - ring_prog) * 110)
                    ring_draw.rounded_rectangle(
                        (cx - rw, y_price - rh, cx + rw, y_price + rh),
                        radius=int(rh),
                        outline=(*theme.accent, ra),
                        width=4,
                    )

                p_f1 = ease_out_cubic((t - 1.3) / 0.65)
                p_f2 = ease_out_cubic((t - 1.55) / 0.65)
                f1_x, f1_y, f1_a = cx, y_addr + (1 - p_f1) * 90, p_f1
                f2_x, f2_y, f2_a = cx, y_deliv + (1 - p_f2) * 90, p_f2

            else:  # obsidian_ruby
                # Dramatic VIP staggered slam + heartbeat price pulse
                p_logo = ease_out_cubic(t / 0.65)
                logo_x, logo_y = cx, y_logo - (1 - p_logo) * 60
                logo_scale, logo_a = 1.15 - 0.15 * p_logo, p_logo

                p_head = ease_out_cubic((t - 0.25) / 0.6)
                head_x, head_y, head_a, head_s = cx, y_headline - (1 - p_head) * 35, p_head, 1.0

                p_card = ease_out_cubic((t - 0.5) / 0.7)
                card_x, card_y = cx, y_card
                card_s, card_a = 1.18 - 0.18 * p_card, p_card

                p_price = ease_out_back((t - 0.9) / 0.7, overshoot=1.45)
                # Subtle double-beat heartbeat pulse
                beat = max(0.0, math.sin(max(0.0, t - 1.6) * 5.2)) ** 6
                price_x, price_y = cx, y_price + (1 - clamp01((t - 0.9) / 0.5)) * 60
                price_s = (0.7 + 0.3 * p_price) * (1.0 + 0.045 * beat)
                price_a = clamp01((t - 0.9) / 0.28)

                p_f1 = ease_out_cubic((t - 1.25) / 0.6)
                p_f2 = ease_out_cubic((t - 1.45) / 0.6)
                f1_x, f1_y, f1_a = cx, y_addr + (1 - p_f1) * 60, p_f1
                f2_x, f2_y, f2_a = cx, y_deliv + (1 - p_f2) * 60, p_f2

            # Optional decorative horizontal accent line under headline
            if t > 0.45:
                line_p = ease_out_cubic((t - 0.45) / 0.7)
                half_len = int(230 * line_p)
                ldraw = ImageDraw.Draw(frame, "RGBA")
                ldraw.line(
                    [(cx - half_len, 706), (cx + half_len, 706)],
                    fill=(*theme.accent, int(170 * line_p)),
                    width=3,
                )

            # 3. Composite all layers
            paste_animated_layer(frame, logo_layer, logo_x, logo_y, scale=logo_scale, alpha=logo_a)
            paste_animated_layer(
                frame,
                brand_layer,
                cx,
                y_brand,
                scale=1.0,
                alpha=clamp01((t - 0.15) / 0.5),
            )
            paste_animated_layer(frame, headline_layer, head_x, head_y, scale=head_s, alpha=head_a)
            paste_animated_layer(frame, phone_card_layer, card_x, card_y, scale=card_s, alpha=card_a)

            # Periodic shimmering light bar clipped cleanly inside the phone card
            if t > 1.6 and card_a > 0.95 and abs(card_s - 1.0) < 0.02:
                shimmer_cycle = (t - 1.6) % 2.8
                if shimmer_cycle < 0.85:
                    sp = shimmer_cycle / 0.85
                    sx = int(-120 + sp * (card_inner_w + 240))
                    shimmer_img = Image.new("RGBA", (card_inner_w, card_inner_h), (0, 0, 0, 0))
                    sdraw = ImageDraw.Draw(shimmer_img)
                    sdraw.polygon(
                        [
                            (sx - 40, 0),
                            (sx + 40, 0),
                            (sx - 35, card_inner_h),
                            (sx - 115, card_inner_h),
                        ],
                        fill=(255, 255, 255, 32),
                    )
                    clipped_alpha = ImageChops.multiply(shimmer_img.getchannel("A"), shimmer_mask)
                    shimmer_img.putalpha(clipped_alpha)
                    frame.paste(
                        shimmer_img,
                        (int(round(card_x - card_inner_w / 2)), int(round(card_y - card_inner_h / 2))),
                        shimmer_img,
                    )

            paste_animated_layer(frame, price_layer, price_x, price_y, scale=price_s, alpha=price_a)
            paste_animated_layer(frame, addr_layer, f1_x, f1_y, scale=1.0, alpha=f1_a)
            paste_animated_layer(frame, deliv_layer, f2_x, f2_y, scale=1.0, alpha=f2_a)

            if preview_frame_path and frame_idx == preview_idx:
                frame.save(preview_frame_path)

            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        stderr_data = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg failed (code {ret}): {stderr_data}")


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------
def resolve_asset(
    explicit_path: Optional[str],
    default_candidates: List[str],
    label: str,
    fallback_globs: Optional[List[str]] = None,
) -> str:
    if explicit_path:
        p = Path(explicit_path)
        if not p.is_file():
            raise FileNotFoundError(f"{label} not found at: {p}")
        return str(p)
    for cand in default_candidates:
        p = Path(cand)
        if p.is_file():
            return str(p)
    if fallback_globs:
        for pattern in fallback_globs:
            matches = sorted(Path(".").glob(pattern))
            if matches:
                return str(matches[0])
    raise FileNotFoundError(
        f"Missing required {label}. Expected one of: {', '.join(default_candidates)}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate daily vertical promo videos for Zana Mobile.")
    parser.add_argument("--sheet-id", default=SHEET_ID, help="Google Sheet ID")
    parser.add_argument("--count", type=int, default=5, help="Number of videos to generate")
    parser.add_argument("--duration", type=float, default=DURATION_SECONDS, help="Video duration in seconds")
    parser.add_argument("--fps", type=int, default=FPS, help="Frames per second")
    parser.add_argument("--logo", default=None, help="Path to logo image (default: logo.jpg)")
    parser.add_argument("--font", default=None, help="Path to Kurdish TrueType font (default: font.ttf)")
    parser.add_argument("--output", default="output", help="Output directory for MP4 files")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for reproducible selection")
    parser.add_argument("--save-previews", action="store_true", help="Save a mid-video PNG preview for each video")
    args = parser.parse_args()

    logo_path = resolve_asset(args.logo, ["logo.jpg", "logo.jpeg", "logo.png"], "logo file (logo.jpg)")
    font_path = resolve_asset(
        args.font,
        ["font.ttf", "font.otf", "NRT-Bd.ttf"],
        "Kurdish font file (font.ttf)",
        fallback_globs=["*.ttf", "*.otf"],
    )
    print(f"Using logo: {logo_path} | font: {font_path}")
    configure_reshaper_for_font(font_path)

    shaping_mode = "HarfBuzz/libraqm (OpenType)" if HAS_RAQM else "arabic_reshaper (Kurdish cmap-aware) + python-bidi"
    print(f"Kurdish text engine: {shaping_mode}")
    print(f"Fetching entries from Google Sheet ({args.sheet_id})...")
    entries = fetch_sheet_entries(args.sheet_id)
    if not entries:
        raise RuntimeError("No valid phone number + price rows found in Google Sheet.")
    print(f"Loaded {len(entries)} valid numbers from sheet.")

    rng = random.Random(args.seed)
    count = min(args.count, len(entries))
    selected = rng.sample(entries, count)

    # Shuffle theme order slightly or use all 5 distinct themes cleanly
    themes = THEMES[:]
    if count <= len(themes):
        chosen_themes = themes[:count]
    else:
        chosen_themes = [themes[i % len(themes)] for i in range(count)]

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    today_str = datetime.now(KURDISTAN_TZ).strftime("%Y-%m-%d")

    for idx, (entry, theme) in enumerate(zip(selected, chosen_themes), start=1):
        safe_num = re.sub(r"\D", "", entry.phone_display)
        filename = f"zana_mobile_{today_str}_v{idx}_{safe_num}.mp4"
        out_path = out_dir / filename
        preview_path = (out_dir / f"preview_v{idx}_{theme.key}.png") if args.save_previews else None

        print(
            f"[{idx}/{count}] Rendering {filename} | "
            f"Number: {entry.phone_display} | Price: {entry.price_iqd:,} IQD | Theme: {theme.name}"
        )
        render_video(
            entry=entry,
            theme=theme,
            logo_path=logo_path,
            font_path=font_path,
            output_path=out_path,
            video_index=idx,
            duration=args.duration,
            fps=args.fps,
            preview_frame_path=preview_path,
        )
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"    Saved -> {out_path} ({size_mb:.2f} MB)")

    print(f"\nDone! Generated {count} videos in '{out_dir}'.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
