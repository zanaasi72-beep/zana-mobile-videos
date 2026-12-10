#!/usr/bin/env python3
"""
Zana Mobile Daily Vertical Video Generator (9:16, 1080x1920)
Generates 5 visually distinct animated promo videos daily from a Google Sheet.
"""

import argparse
import base64
import csv
import io
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unicodedata
import wave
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
DURATION_SECONDS = 14.0

BRAND_NAME = "زانا مۆبایل"
TOP_HEADLINE = "ژمارەی نایابی ئاسیاسێڵ بە هەرزانترین نرخ"
BOTTOM_ADDRESS = "کەرکوک - بازاڕی ڕەحیم ئاوە"
BOTTOM_DELIVERY = "گەیاندنی خێرا بۆ هەموو کوردستان"
VOICE_OUTRO_KURDISH = "بریکارمان هەیە لە هەموو کوردستان، لەسەر ناوی خۆت تۆماری دەکەین."

TTS_REPO_BASE = "https://huggingface.co/RevgeAI/vekol-tts-ckb-edge/resolve/main"
F5_TTS_REPO_BASE = "https://huggingface.co/Phoonnx/f5tts-ckb-openbible-graphemes/resolve/main"
TTS_CACHE_DIR = Path(".tts_cache")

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
    section_col: int = 0
    top_note: str = ""

    @property
    def groups(self) -> List[str]:
        parts = [re.sub(r"\D", "", g) for g in re.split(r"[\s\-]+", self.phone_display.strip())]
        return [p for p in parts if p]

    @property
    def price_display(self) -> str:
        thousands = self.price_iqd / 1000.0
        if abs(thousands - round(thousands)) < 1e-6:
            num_str = f"{int(round(thousands)):,}"
        else:
            num_str = f"{thousands:g}"
        return f"{num_str} هەزار"


@dataclass
class AudioTimeline:
    group_windows: List[Tuple[float, float]]  # (start_sec, end_sec) for each phone number group
    price_start_sec: float
    outro_start_sec: float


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
    if not raw or "\n" in raw or "\r" in raw:
        return None
    text = BIDI_CONTROL_RE.sub("", raw)
    text = text.translate(DIGIT_TRANSLATION)
    # Keep digits, spaces, and hyphens only; strip trailing dots/junk
    text = re.sub(r"[^\d\s\-]", "", text)
    text = re.sub(r"\s+", " ", text).strip(" -")
    digits_only = re.sub(r"\D", "", text)
    # Valid Iraqi mobile numbers are 10-11 digits starting with 07 (e.g. 0770/0771/0777/0750)
    if not (10 <= len(digits_only) <= 11 and digits_only.startswith("07")):
        return None
    return text


def parse_price_iqd(raw: str) -> Optional[int]:
    if not raw or "\n" in raw or "\r" in raw:
        return None
    text = BIDI_CONTROL_RE.sub("", raw).strip()
    # Skip sold items (e.g. "فرۆشراوە")
    if "فرۆش" in text:
        return None
    text = text.translate(DIGIT_TRANSLATION)
    # Extract numeric value in thousands (handles "20", "25هەزار", "70..", etc.)
    match = re.search(r"(\d+(?:\.\d+)?)", text.replace(",", ""))
    if not match:
        return None
    val = float(match.group(1))
    if val <= 0 or val > 50000:
        return None
    return int(round(val * 1000))


def clean_sheet_note(raw: str) -> str:
    """Clean a note cell from Google Sheet (col+2 or header) for crisp Kurdish rendering."""
    if not raw:
        return ""
    text = BIDI_CONTROL_RE.sub("", raw)
    # Normalize Arabic variants to Sorani Kurdish letters so Kurdish fonts render zero tofu
    text = text.replace("ك", "ک").replace("ي", "ی").replace("ى", "ی").replace("ة", "ە")
    # Remove decorative symbols/checkmarks and stretched tatweels
    text = re.sub(r"[✔✅✓⭐★☆•🔥💎⚡📱]+", " ", text)
    text = re.sub(r"ـ+", "", text)
    # Collapse newlines cleanly
    lines = [ln.strip(" -–—•.") for ln in text.splitlines() if ln.strip(" -–—•.")]
    if not lines:
        return ""
    joined = " - ".join(lines)
    joined = re.sub(r"\s+", " ", joined).strip(" -–—.")
    # Ignore pure numbers/punctuation or overly long multi-sentence disclaimers
    letters = re.findall(r"[\u0600-\u06FFA-Za-z]", joined)
    if len(letters) < 3 or len(joined) > 46:
        return ""
    return joined


def derive_top_note(note_raw: str, header_raw: str) -> str:
    """Choose the best top highlight badge from the row's col+2 note or section header."""
    note = clean_sheet_note(note_raw)
    hdr = clean_sheet_note(header_raw)

    # If col+2 has a specific descriptive note (e.g. "کۆدە نایابەکەی هەولێر", "فوول تایبەت VIP")
    if note and note not in ("تایبەت", "تایبه ت") and "کەپسن" not in note:
        return note

    # Otherwise map meaningful section headers cleanly
    hdr_lower = hdr.lower()
    if "سلێمانی" in hdr:
        return "کۆدە نایابەکەی سلێمانی"
    if "کەرکوک" in hdr or "كەركوك" in hdr:
        return "کۆدە نایابەکەی کەرکوک"
    if "هەولێر" in hdr:
        return "کۆدە نایابەکەی هەولێر"
    if "vip" in hdr_lower:
        return "ژمارەی VIP ی ئاسیاسێڵ"
    if "جووت" in hdr:
        return "ژمارەی جووتی ئاسیاسێڵ"
    if "موال" in hdr:
        return "ژمارەی موالیدی ئاسیاسێڵ"
    if "برۆنزی" in hdr:
        return "ژمارەی برۆنزی ئاسیاسێڵ"
    if note == "تایبەت":
        return "ژمارەی تایبەتی ئاسیاسێڵ"
    return ""


def fetch_sheet_entries(sheet_id: str = SHEET_ID) -> List[PhoneEntry]:
    """Scan ALL columns across the Google Sheet for (mobile number, price, optional note) tuples."""
    url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    resp.encoding = "utf-8"

    rows = list(csv.reader(io.StringIO(resp.text)))
    headers = rows[0] if rows else []
    entries: List[PhoneEntry] = []
    seen_digits = set()

    for row in rows[1:]:  # Skip header row
        col = 0
        while col + 1 < len(row):
            phone = clean_phone_number(row[col])
            if phone:
                price_iqd = parse_price_iqd(row[col + 1])
                if price_iqd:
                    digits_key = re.sub(r"\D", "", phone)
                    if digits_key not in seen_digits:
                        seen_digits.add(digits_key)
                        note_raw = row[col + 2] if col + 2 < len(row) else ""
                        hdr_raw = headers[col] if col < len(headers) else ""
                        top_note = derive_top_note(note_raw, hdr_raw)
                        entries.append(
                            PhoneEntry(
                                phone_display=phone,
                                price_iqd=price_iqd,
                                section_col=col,
                                top_note=top_note,
                            )
                        )
                    col += 2
                    continue
            col += 1

    return entries


def select_diverse_entries(
    entries: List[PhoneEntry],
    count: int,
    rng: random.Random,
) -> List[PhoneEntry]:
    """Pick `count` numbers spread across different sections/columns of the sheet."""
    by_section: dict = {}
    for e in entries:
        by_section.setdefault(e.section_col, []).append(e)

    section_keys = list(by_section.keys())
    rng.shuffle(section_keys)
    for k in section_keys:
        rng.shuffle(by_section[k])

    selected: List[PhoneEntry] = []
    while len(selected) < count and section_keys:
        next_keys = []
        for k in section_keys:
            if len(selected) >= count:
                break
            bucket = by_section[k]
            if bucket:
                selected.append(bucket.pop())
                if bucket:
                    next_keys.append(k)
        section_keys = next_keys
    return selected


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


def draw_star_icon(draw: ImageDraw.ImageDraw, cx: int, cy: int, outer_r: int, color: Tuple[int, int, int]) -> None:
    """Draw a crisp 5-point vector star (no emoji font dependency)."""
    inner_r = outer_r * 0.44
    pts = []
    for i in range(10):
        ang = -math.pi / 2 + i * (math.pi / 5)
        r = outer_r if i % 2 == 0 else inner_r
        pts.append((cx + math.cos(ang) * r, cy + math.sin(ang) * r))
    draw.polygon(pts, fill=(*color, 255))


def build_top_note_layer(note_text: str, font_path: str, theme: ThemeConfig) -> Image.Image:
    """Build a vibrant top highlight ribbon for special sheet notes (e.g. 'کۆدە نایابەکەی هەولێر')."""
    pill_w, pill_h = 820, 86
    pad = 22
    w, h = pill_w + pad * 2, pill_h + pad * 2
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))

    # Soft radiant glow
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(glow).rounded_rectangle(
        (pad, pad, pad + pill_w, pad + pill_h),
        radius=pill_h // 2,
        fill=(theme.accent[0], theme.accent[1], theme.accent[2], 145),
    )
    glow = glow.filter(ImageFilter.GaussianBlur(radius=14))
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
    draw.rounded_rectangle(
        (pad + 3, pad + 3, pad + pill_w - 3, pad + pill_h - 3),
        radius=(pill_h // 2) - 3,
        outline=(255, 255, 255, 130),
        width=2,
    )

    # Decorative vector stars on left & right ends
    draw_star_icon(draw, pad + 42, pad + pill_h // 2, 13, theme.price_text)
    draw_star_icon(draw, pad + pill_w - 42, pad + pill_h // 2, 13, theme.price_text)

    # Auto-fit Kurdish note text cleanly
    font_size = 44
    font = load_font(font_path, font_size)
    max_tw = pill_w - 130
    while font_size > 26:
        tw, _ = measure_text(draw, note_text, font, is_kurdish=True)
        if tw <= max_tw:
            break
        font_size -= 2
        font = load_font(font_path, font_size)

    _, th = measure_text(draw, note_text, font, is_kurdish=True)
    ty = int(pad + (pill_h - th) / 2 - 3)
    draw_centered_text(
        draw,
        w // 2,
        ty,
        note_text,
        font,
        fill=(*theme.price_text, 255),
        shadow_offset=(0, 2),
        shadow_fill=(0, 0, 0, 50),
        is_kurdish=True,
    )
    return layer


def build_headline_layer(font_path: str, theme: ThemeConfig, compact: bool = False) -> Image.Image:
    w, h = 980, (165 if compact else 220)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    font = load_font(font_path, 46 if compact else 56)
    lines = wrap_kurdish_lines(TOP_HEADLINE, font, max_width=(860 if compact else 740))
    line_gap = 16 if compact else 22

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


def build_phone_card_and_groups(
    entry: PhoneEntry,
    font_path: str,
    theme: ThemeConfig,
) -> Tuple[Image.Image, Tuple[int, int, int, int], List[dict]]:
    """
    Build the empty glassmorphic Hero Card + individual per-group text sprites (white & glowing accent)
    with exact relative offsets so groups can pop in one-by-one synced to the voiceover!
    """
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

    # Auto-fit phone number font size across all groups so long numbers never clip
    groups = entry.groups or [entry.phone_display]
    full_str = " ".join(groups)
    max_num_w = (w - pad * 2) - 96
    font_size = 112
    num_font = load_font(font_path, font_size)
    while font_size > 54:
        nw, _ = measure_text(draw, full_str, num_font, is_kurdish=False)
        if nw <= max_num_w:
            break
        font_size -= 4
        num_font = load_font(font_path, font_size)

    # Compute exact horizontal layout for each group relative to card center
    space_w = max(20, int(round(draw.textlength(" ", font=num_font) * 1.15)))
    group_widths = [measure_text(draw, g, num_font, is_kurdish=False)[0] for g in groups]
    total_w = sum(group_widths) + space_w * max(0, len(groups) - 1)
    _, full_h = measure_text(draw, full_str, num_font, is_kurdish=False)
    # Center vertical offset relative to card center (h / 2)
    num_center_y = div_y + (h - pad - div_y) / 2.0 - 4.0
    rel_y = num_center_y - (h / 2.0)

    cursor_x = (w - total_w) / 2.0
    group_sprites: List[dict] = []

    for g_text, gw in zip(groups, group_widths):
        # Build crisp white sprite + radiant accent-glow sprite for active speaking highlight
        sp_pad = 36
        sp_w = gw + sp_pad * 2
        sp_h = full_h + sp_pad * 2

        white_img = Image.new("RGBA", (sp_w, sp_h), (0, 0, 0, 0))
        wdraw = ImageDraw.Draw(white_img)
        bbox = wdraw.textbbox((0, 0), g_text, font=num_font)
        tx = int(round((sp_w - (bbox[2] - bbox[0])) / 2 - bbox[0]))
        ty = int(round((sp_h - (bbox[3] - bbox[1])) / 2 - bbox[1]))
        wdraw.text((tx, ty + 6), g_text, font=num_font, fill=(0, 0, 0, 195))
        wdraw.text((tx, ty), g_text, font=num_font, fill=(*theme.text_primary, 255))

        glow_img = Image.new("RGBA", (sp_w, sp_h), (0, 0, 0, 0))
        halo = Image.new("RGBA", (sp_w, sp_h), (0, 0, 0, 0))
        hdraw = ImageDraw.Draw(halo)
        hdraw.text((tx, ty), g_text, font=num_font, fill=(*theme.accent, 235))
        halo = halo.filter(ImageFilter.GaussianBlur(radius=11))
        glow_img.alpha_composite(halo)
        gdraw2 = ImageDraw.Draw(glow_img)
        gdraw2.text((tx, ty + 5), g_text, font=num_font, fill=(0, 0, 0, 180))
        gdraw2.text((tx, ty), g_text, font=num_font, fill=(*theme.accent, 255))

        rel_x = (cursor_x + gw / 2.0) - (w / 2.0)
        group_sprites.append(
            {
                "text": g_text,
                "rel_x": rel_x,
                "rel_y": rel_y,
                "white": white_img,
                "glow": glow_img,
            }
        )
        cursor_x += gw + space_w

    return layer, card_box, group_sprites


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
# Audio / Music Support (Custom MP3/WAV + Built-in Copyright-Free Promo Beats)
# ---------------------------------------------------------------------------
AUDIO_EXTENSIONS = (".mp3", ".wav", ".m4a", ".aac", ".ogg")


def discover_music_files(music_arg: Optional[str] = None) -> List[Path]:
    """Find user-provided music files (single file, music/ directory, or root music.*)."""
    if music_arg:
        p = Path(music_arg)
        if p.is_file():
            return [p]
        if p.is_dir():
            return sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in AUDIO_EXTENSIONS)
        raise FileNotFoundError(f"Music path not found: {p}")

    found: List[Path] = []
    music_dir = Path("music")
    if music_dir.is_dir():
        found.extend(
            sorted(f for f in music_dir.iterdir() if f.is_file() and f.suffix.lower() in AUDIO_EXTENSIONS)
        )
    if not found:
        for name in ("music.mp3", "music.wav", "music.m4a", "audio.mp3", "bg.mp3"):
            p = Path(name)
            if p.is_file():
                found.append(p)
    return found


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def synthesize_theme_music_stereo(
    theme_key: str,
    duration: float,
    sample_rate: int = 44100,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a clean, warm, copyright-free stereo promo music track tailored to each theme.
    Used automatically when no custom MP3 files are provided in `music/` or `music.mp3`.
    """
    # Musical presets per theme: (bpm, chord progressions in MIDI notes, bass MIDI, arp pattern)
    presets = {
        "royal_crimson": (
            100.0,
            [(62, 65, 69, 72), (58, 62, 65, 69), (55, 58, 62, 65), (57, 61, 64, 67)],
            [38, 34, 43, 45],
            [74, 77, 81, 77, 74, 72, 74, 77],
        ),
        "cyber_neon": (
            114.0,
            [(57, 60, 64, 67), (53, 57, 60, 64), (60, 64, 67, 71), (55, 59, 62, 67)],
            [45, 41, 36, 43],
            [69, 72, 76, 79, 76, 72, 74, 76],
        ),
        "emerald_gold": (
            96.0,
            [(64, 67, 71, 74), (60, 64, 67, 71), (57, 60, 64, 67), (59, 63, 66, 71)],
            [40, 36, 45, 47],
            [76, 79, 83, 79, 76, 74, 76, 79],
        ),
        "sunset_violet": (
            110.0,
            [(53, 56, 60, 63), (61, 65, 68, 72), (56, 60, 63, 68), (63, 67, 70, 75)],
            [41, 37, 44, 39],
            [77, 80, 84, 80, 75, 77, 80, 82],
        ),
        "obsidian_ruby": (
            104.0,
            [(60, 63, 67, 70), (56, 60, 63, 67), (63, 67, 70, 74), (55, 59, 62, 65)],
            [36, 44, 39, 43],
            [72, 75, 79, 75, 72, 70, 72, 75],
        ),
    }

    bpm, chords, basses, arp = presets.get(theme_key, presets["royal_crimson"])
    n_samples = int(round(duration * sample_rate))
    beat_sec = 60.0 / bpm
    bar_sec = beat_sec * 4.0

    left = np.zeros(n_samples, dtype=np.float32)
    right = np.zeros(n_samples, dtype=np.float32)

    # 1. Warm Rhodes/pad chords + deep sub-bass (1 chord per bar)
    num_bars = int(math.ceil(duration / bar_sec))
    for bar_idx in range(num_bars):
        start_s = int(round(bar_idx * bar_sec * sample_rate))
        end_s = min(n_samples, int(round((bar_idx + 1) * bar_sec * sample_rate)))
        seg_len = end_s - start_s
        if seg_len <= 0:
            continue

        t_bar = np.arange(seg_len, dtype=np.float32) / float(sample_rate)
        attack = np.clip(t_bar / 0.14, 0.0, 1.0)
        decay = np.exp(-t_bar * 0.55)
        release = np.clip((t_bar[-1] - t_bar) / 0.12, 0.0, 1.0)
        pad_env = attack * decay * release

        chord = chords[bar_idx % len(chords)]
        chord_l = np.zeros(seg_len, dtype=np.float32)
        chord_r = np.zeros(seg_len, dtype=np.float32)
        for note_i, midi in enumerate(chord):
            hz = _midi_to_hz(midi)
            # Subtle stereo detune for rich, warm width
            w_l = np.sin(2.0 * np.pi * hz * t_bar) + 0.22 * np.sin(2.0 * np.pi * (hz * 2.0) * t_bar)
            w_r = np.sin(2.0 * np.pi * (hz * 1.0022) * t_bar + 0.4) + 0.22 * np.sin(
                2.0 * np.pi * (hz * 2.004) * t_bar
            )
            pan = 0.38 + 0.24 * (note_i / max(1, len(chord) - 1))
            chord_l += w_l * (1.0 - pan * 0.4)
            chord_r += w_r * (0.6 + pan * 0.4)

        left[start_s:end_s] += (chord_l / len(chord)) * pad_env * 0.28
        right[start_s:end_s] += (chord_r / len(chord)) * pad_env * 0.28

        # Smooth bass on beats 1 and 3
        bass_hz = _midi_to_hz(basses[bar_idx % len(basses)])
        for sub_beat in (0, 2):
            bs = start_s + int(round(sub_beat * beat_sec * sample_rate))
            be = min(n_samples, bs + int(round(beat_sec * 1.85 * sample_rate)))
            bl = be - bs
            if bl <= 0:
                continue
            tb = np.arange(bl, dtype=np.float32) / float(sample_rate)
            b_env = np.clip(tb / 0.025, 0.0, 1.0) * np.exp(-tb * 2.1)
            bass_wave = (np.sin(2.0 * np.pi * bass_hz * tb) + 0.18 * np.sin(4.0 * np.pi * bass_hz * tb)) * b_env * 0.26
            left[bs:be] += bass_wave
            right[bs:be] += bass_wave

    # 2. Gentle melodic pluck arpeggio (eighth notes)
    step_sec = beat_sec / 2.0
    num_steps = int(math.ceil(duration / step_sec))
    for step_idx in range(num_steps):
        if step_idx % 8 in (3, 7):  # Musical breathing space
            continue
        ss = int(round(step_idx * step_sec * sample_rate))
        se = min(n_samples, ss + int(round(0.42 * sample_rate)))
        sl = se - ss
        if sl <= 0:
            continue
        ts = np.arange(sl, dtype=np.float32) / float(sample_rate)
        midi = arp[step_idx % len(arp)]
        hz = _midi_to_hz(midi)
        env = np.clip(ts / 0.008, 0.0, 1.0) * np.exp(-ts * 7.5)
        pluck = (np.sin(2.0 * np.pi * hz * ts) + 0.30 * np.sin(4.0 * np.pi * hz * ts) * np.exp(-ts * 12.0)) * env * 0.11
        pan_l = 0.65 if step_idx % 2 == 0 else 0.35
        left[ss:se] += pluck * pan_l
        right[ss:se] += pluck * (1.0 - pan_l)

    # 3. Soft modern kick & crisp light shaker percussion
    rng = np.random.default_rng(abs(hash(theme_key)) % (2**32))
    num_beats = int(math.ceil(duration / beat_sec))
    kick_len = int(round(0.14 * sample_rate))
    tk = np.arange(kick_len, dtype=np.float32) / float(sample_rate)
    # Pitch-dropping soft sine kick (118Hz -> 44Hz)
    kick_phase = 2.0 * np.pi * (44.0 * tk + (74.0 / 28.0) * (1.0 - np.exp(-28.0 * tk)))
    kick_wave = np.sin(kick_phase) * np.clip(tk / 0.004, 0.0, 1.0) * np.exp(-tk * 24.0) * 0.34

    hat_len = int(round(0.045 * sample_rate))
    th = np.arange(hat_len, dtype=np.float32) / float(sample_rate)
    hat_env = np.exp(-th * 85.0) * 0.045

    for b in range(num_beats):
        # Kick on every beat (soft modern promo pulse)
        ks = int(round(b * beat_sec * sample_rate))
        ke = min(n_samples, ks + kick_len)
        if ke > ks:
            kw = kick_wave[: ke - ks]
            left[ks:ke] += kw
            right[ks:ke] += kw

        # Light off-beat shaker
        hs = int(round((b + 0.5) * beat_sec * sample_rate))
        he = min(n_samples, hs + hat_len)
        if he > hs:
            noise = rng.standard_normal(he - hs).astype(np.float32)
            # Simple 1st-order high-pass so shaker sounds airy and crisp
            hp = np.diff(noise, prepend=0.0)
            hw = hp * hat_env[: he - hs]
            left[hs:he] += hw * 0.9
            right[hs:he] += hw * 1.1

    # 4. Return raw stereo float arrays (mastering & ducking happen in build_final_audio_wav)
    return left, right


# ---------------------------------------------------------------------------
# Sorani Kurdish Number-to-Words & Neural TTS (ONNX) + Sound Effects
# ---------------------------------------------------------------------------
KURDISH_DIGITS = {
    "0": "سفر",
    "1": "یەک",
    "2": "دوو",
    "3": "سێ",
    "4": "چوار",
    "5": "پێنج",
    "6": "شەش",
    "7": "حەوت",
    "8": "هەشت",
    "9": "نۆ",
}

KURDISH_ONES = [
    "سفر", "یەک", "دوو", "سێ", "چوار", "پێنج", "شەش", "حەوت", "هەشت", "نۆ",
    "دە", "یازدە", "دوازدە", "سێزدە", "چواردە", "پازدە", "شازدە", "حەڤدە", "هەژدە", "نۆزدە",
]

KURDISH_TENS = {
    20: "بیست",
    30: "سی",
    40: "چل",
    50: "پەنجا",
    60: "شەست",
    70: "حەفتا",
    80: "هەشتا",
    90: "نەوەد",
}


def number_to_kurdish(n: int) -> str:
    """Convert a non-negative integer into natural spoken Sorani Kurdish words."""
    if n < 0:
        return number_to_kurdish(-n)
    if n < 20:
        return KURDISH_ONES[n]
    if n < 100:
        tens = (n // 10) * 10
        rem = n % 10
        return KURDISH_TENS[tens] if rem == 0 else f"{KURDISH_TENS[tens]} و {KURDISH_ONES[rem]}"
    if n < 1000:
        hundreds = n // 100
        rem = n % 100
        if hundreds == 1:
            h_word = "سەد"
        elif hundreds == 7:
            h_word = "حەوسەد"
        else:
            h_word = f"{KURDISH_ONES[hundreds]}سەد"
        return h_word if rem == 0 else f"{h_word} و {number_to_kurdish(rem)}"
    if n < 1_000_000:
        thousands = n // 1000
        rem = n % 1000
        t_word = "هەزار" if thousands == 1 else f"{number_to_kurdish(thousands)} هەزار"
        return t_word if rem == 0 else f"{t_word} و {number_to_kurdish(rem)}"
    millions = n // 1_000_000
    rem = n % 1_000_000
    m_word = "ملیۆنێک" if millions == 1 else f"{number_to_kurdish(millions)} ملیۆن"
    return m_word if rem == 0 else f"{m_word} و {number_to_kurdish(rem)}"


def digits_to_kurdish(s: str) -> str:
    return " ".join(KURDISH_DIGITS[ch] for ch in s if ch in KURDISH_DIGITS)


def phone_to_kurdish_speech(phone_display: str) -> str:
    """Read an Iraqi/Kurdish mobile number naturally in Sorani Kurdish."""
    groups = [re.sub(r"\D", "", g) for g in re.split(r"[\s\-]+", phone_display.strip())]
    groups = [g for g in groups if g]
    if not groups:
        return ""

    spoken_parts: List[str] = []
    for idx, g in enumerate(groups):
        if idx == 0:
            # Prefix like 0770 / 0771 / 0777 is always spoken digit-by-digit in Kurdistan
            spoken_parts.append(digits_to_kurdish(g))
        elif g.startswith("0") or len(g) == 1:
            # Groups with leading zeros (e.g. 006, 000, 05) spoken digit-by-digit
            spoken_parts.append(digits_to_kurdish(g))
        elif len(g) in (2, 3):
            spoken_parts.append(number_to_kurdish(int(g)))
        elif len(g) == 4 and int(g) % 1000 == 0:
            # Clean thousands like 6000, 7000 -> "شەش هەزار"
            spoken_parts.append(number_to_kurdish(int(g)))
        else:
            spoken_parts.append(digits_to_kurdish(g))

    return "، ".join(spoken_parts)


def build_kurdish_narration_segments(entry: PhoneEntry) -> List[str]:
    spoken_phone = phone_to_kurdish_speech(entry.phone_display)
    spoken_price = number_to_kurdish(entry.price_iqd)
    return [
        f"ژمارەی نایابی ئاسیاسێڵ: {spoken_phone}.",
        f"نرخی تەنها {spoken_price} دینارە.",
        VOICE_OUTRO_KURDISH,
    ]


class KurdishTTSEngine:
    """Fast CPU Sorani Kurdish (ckb) neural TTS using Vekol Piper ONNX model."""

    def __init__(self, cache_dir: Path = TTS_CACHE_DIR) -> None:
        import onnxruntime as ort

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        model_path = self.cache_dir / "model.onnx"
        cfg_path = self.cache_dir / "model.onnx.json"

        for fname, dst in (("model.onnx.json", cfg_path), ("model.onnx", model_path)):
            if not dst.is_file() or dst.stat().st_size == 0:
                print(f"Downloading Kurdish TTS asset: {fname} ...")
                resp = requests.get(f"{TTS_REPO_BASE}/{fname}", timeout=180, stream=True)
                resp.raise_for_status()
                tmp_dst = dst.with_suffix(dst.suffix + ".part")
                with open(tmp_dst, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                tmp_dst.replace(dst)

        self.cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.pmap = self.cfg["phoneme_id_map"]
        self.sample_rate = int(self.cfg["audio"]["sample_rate"])
        # Slightly cleaner & steadier prosody than default 0.667 / 0.80
        self.noise_scale = 0.55
        self.noise_w = 0.70

        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self.has_sid = any(inp.name == "sid" for inp in self.session.get_inputs())

    def synthesize_line(self, text: str, length_scale: float = 1.0) -> np.ndarray:
        norm = unicodedata.normalize("NFD", text.strip())
        ids = [self.pmap["^"][0], 0]
        for ch in norm:
            if ch in self.pmap:
                ids.append(self.pmap[ch][0])
                ids.append(0)
        ids.append(self.pmap["$"][0])

        x = np.array([ids], dtype=np.int64)
        xl = np.array([len(ids)], dtype=np.int64)
        scales = np.array([self.noise_scale, float(length_scale), self.noise_w], dtype=np.float32)
        feeds = {"input": x, "input_lengths": xl, "scales": scales}
        if self.has_sid:
            feeds["sid"] = np.array([0], dtype=np.int64)

        audio = self.session.run(None, feeds)[0].squeeze().astype(np.float32)
        # Trim trailing/leading near-silence cleanly
        thresh = 0.008
        nz = np.where(np.abs(audio) > thresh)[0]
        if len(nz) > 0:
            pad = int(self.sample_rate * 0.06)
            s_idx = max(0, int(nz[0]) - pad)
            e_idx = min(len(audio), int(nz[-1]) + pad)
            audio = audio[s_idx:e_idx]
        return audio

    def synthesize_segments_to_fit(
        self,
        segments: List[str],
        max_duration: float,
        target_sr: int = 44100,
    ) -> np.ndarray:
        """Synthesize multiple Kurdish lines with clean pauses, auto-fitting inside max_duration."""
        gaps = [0.22, 0.28]

        def _render_all(lscale: float) -> np.ndarray:
            pieces = []
            for idx, seg in enumerate(segments):
                pieces.append(self.synthesize_line(seg, length_scale=lscale))
                if idx < len(segments) - 1:
                    gap_sec = gaps[idx] if idx < len(gaps) else 0.25
                    pieces.append(np.zeros(int(self.sample_rate * gap_sec), dtype=np.float32))
            return np.concatenate(pieces) if pieces else np.zeros(1, dtype=np.float32)

        raw = _render_all(1.0)
        raw_sec = len(raw) / float(self.sample_rate)
        if raw_sec > max_duration and raw_sec > 0.1:
            # Gently speed up speaking rate (preserves natural pitch) so narration never clips
            new_scale = max(0.75, (max_duration / raw_sec) * 0.96)
            raw = _render_all(new_scale)

        # Resample 22050 Hz -> 44100 Hz cleanly
        if self.sample_rate != target_sr and len(raw) > 1:
            out_len = int(round(len(raw) * target_sr / float(self.sample_rate)))
            x_old = np.linspace(0.0, 1.0, len(raw), dtype=np.float64)
            x_new = np.linspace(0.0, 1.0, out_len, dtype=np.float64)
            resampled = np.interp(x_new, x_old, raw).astype(np.float32)
        else:
            resampled = raw

        # Normalize speech loudness clearly above background music
        peak = float(np.max(np.abs(resampled))) if len(resampled) else 0.0
        if peak > 1e-4:
            resampled = resampled * (0.88 / peak)
        return resampled


class KurdishF5VoiceCloner:
    """
    Zero-shot Central Kurdish (Sorani) voice cloner using Phoonnx F5-TTS ONNX.
    Clones the exact deep studio voice of `outro.mp3` to read every phone number
    (naturally: 80 80 -> 'هەشتا، هەشتا') and price in the exact same voice!
    Uses FP32 F5_Preprocess & F5_Decode (Vocos) for crystal-clear static-free audio
    paired with int8 DiT (`model_int8.onnx`) for fast CPU execution.
    """

    def __init__(
        self,
        ref_audio_path: Path,
        ffmpeg_bin: str,
        ref_text: str = VOICE_OUTRO_KURDISH,
        cache_dir: Path = TTS_CACHE_DIR,
        nfe: int = 20,
    ) -> None:
        from phoonnx.config import SpeakerReference, SynthesisConfig
        from phoonnx.voice import TTSVoice

        self._SpeakerReference = SpeakerReference
        self._SynthesisConfig = SynthesisConfig

        f5_dir = Path(cache_dir) / "f5_ckb"
        f5_dir.mkdir(parents=True, exist_ok=True)

        downloads = [
            ("config.json", "config.json"),
            ("vocab.txt", "vocab.txt"),
            ("F5_Preprocess.onnx", "F5_Preprocess.onnx"),
            ("F5_Decode.onnx", "F5_Decode.onnx"),
            ("model_int8.onnx", "model.onnx"),
        ]
        for src_fn, dst_fn in downloads:
            dst = f5_dir / dst_fn
            if not dst.is_file() or dst.stat().st_size == 0:
                print(f"Downloading Kurdish voice-cloning asset: {src_fn} ...")
                resp = requests.get(f"{F5_TTS_REPO_BASE}/{src_fn}", timeout=300, stream=True)
                resp.raise_for_status()
                tmp = dst.with_suffix(dst.suffix + ".part")
                with open(tmp, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 512):
                        if chunk:
                            f.write(chunk)
                tmp.replace(dst)

        # Write runtime config with absolute paths and clean NFE setting
        cfg_src = f5_dir / "config.json"
        cfg_run = f5_dir / "config_runtime.json"
        cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
        cfg["engine_params"]["preprocess_path"] = str((f5_dir / "F5_Preprocess.onnx").resolve())
        cfg["engine_params"]["decode_path"] = str((f5_dir / "F5_Decode.onnx").resolve())
        cfg["inference"]["nfe"] = int(nfe)
        cfg["engine_params"]["nfe"] = int(nfe)
        cfg_run.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")

        # Convert reference voice (outro.mp3) once to clean 24kHz mono WAV
        ref_wav = f5_dir / "ref_outro_24k.wav"
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(ref_audio_path),
                "-ar",
                "24000",
                "-ac",
                "1",
                str(ref_wav),
            ],
            check=True,
        )

        self.sample_rate = 24000
        self.ref = SpeakerReference(audio=str(ref_wav.resolve()), text=ref_text)
        self.voice = TTSVoice.load(model_path=str((f5_dir / "model.onnx").resolve()), config_path=str(cfg_run.resolve()))

    def synthesize_cloned(self, text: str, target_sr: int = 44100) -> np.ndarray:
        """Synthesize Sorani Kurdish text cloned in the exact speaker voice of `outro.mp3`."""
        fd, tmp_wav = tempfile.mkstemp(prefix="zana_f5_", suffix=".wav")
        os.close(fd)
        tmp_p = Path(tmp_wav)
        try:
            syn_cfg = self._SynthesisConfig(reference=self.ref)
            with wave.open(str(tmp_p), "wb") as wf:
                self.voice.synthesize_wav(text.strip(), wf, syn_config=syn_cfg)
            with wave.open(str(tmp_p), "rb") as wf:
                sr_in = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        finally:
            if tmp_p.exists():
                try:
                    tmp_p.unlink()
                except OSError:
                    pass

        if sr_in != target_sr and len(pcm) > 1:
            out_len = int(round(len(pcm) * target_sr / float(sr_in)))
            pcm = np.interp(
                np.linspace(0.0, 1.0, out_len, dtype=np.float64),
                np.linspace(0.0, 1.0, len(pcm), dtype=np.float64),
                pcm,
            ).astype(np.float32)

        return trim_and_normalize_voice_clip(pcm, sample_rate=target_sr, trim_silence=True)


def load_kurdish_voice_cloner(
    outro_voice_path: Optional[Path],
    ffmpeg_bin: str,
    cache_dir: Path = TTS_CACHE_DIR,
) -> Optional[KurdishF5VoiceCloner]:
    if outro_voice_path is None:
        return None
    try:
        return KurdishF5VoiceCloner(
            ref_audio_path=outro_voice_path,
            ffmpeg_bin=ffmpeg_bin,
            cache_dir=cache_dir,
        )
    except Exception as exc:
        print(f"WARNING: Kurdish F5 voice cloning unavailable ({exc}). Falling back to Vekol TTS.")
        return None


def build_natural_kurdish_phone_groups(groups: List[str]) -> List[str]:
    """
    Convert Iraqi mobile number groups into 100% natural spoken Sorani Kurdish:
    - 0770 -> 'سفر حەوسەد و حەفتا'
    - 0777 -> 'سفر حەوسەد و حەفتا و حەوت'
    - 0771 -> 'سفر حەوسەد و حەفتا و یەک'
    - 487  -> 'چوارسەد و هەشتا و حەوت'
    - 80   -> 'هەشتا'
    """
    spoken: List[str] = []
    for idx, g in enumerate(groups):
        if idx == 0 and len(g) == 4 and g.startswith("0") and g[1] != "0":
            # Natural Iraqi Kurdish prefix reading: 0770 -> 'سفر حەوسەد و حەفتا'
            spoken.append(f"سفر {number_to_kurdish(int(g[1:]))}")
        elif idx == 0 or g.startswith("0") or len(g) == 1:
            spoken.append(digits_to_kurdish(g))
        elif len(g) in (2, 3):
            spoken.append(number_to_kurdish(int(g)))
        elif len(g) == 4 and int(g) % 1000 == 0:
            spoken.append(number_to_kurdish(int(g)))
        else:
            spoken.append(digits_to_kurdish(g))
    return spoken


def format_f5_phone_sentence(spoken_groups: List[str]) -> str:
    """Join spoken Kurdish groups with commas + trailing period for clean single-pass F5-TTS."""
    if not spoken_groups:
        return ""
    return "، ".join(spoken_groups) + "."


def align_group_windows_by_energy(
    audio: np.ndarray,
    spoken_groups: List[str],
    start_offset_sec: float,
    sample_rate: int = 44100,
) -> List[Tuple[float, float]]:
    """
    Lock visual group reveal timestamps (`0770` -> `487` -> `80` -> `80`) onto the actual
    low-energy silence pauses inside the synthesized waveform!
    """
    total_sec = len(audio) / float(sample_rate)
    if not spoken_groups or total_sec <= 0.1:
        return []
    if len(spoken_groups) == 1:
        return [(start_offset_sec, start_offset_sec + total_sec)]

    weights = [max(3, len(s.replace(" ", ""))) for s in spoken_groups]
    w_sum = float(sum(weights))

    # Compute smooth short-time RMS energy (30ms window)
    win = max(1, int(round(0.03 * sample_rate)))
    sq = audio.astype(np.float64) ** 2
    csum = np.cumsum(np.pad(sq, (win // 2, win - win // 2)))
    rms = np.sqrt(np.maximum(0.0, (csum[win:] - csum[:-win]) / float(win)))

    cuts = [0.0]
    cum_w = 0.0
    for w in weights[:-1]:
        cum_w += w
        est_sec = total_sec * (cum_w / w_sum)
        # Search ±0.32s around proportional estimate for the quietest inter-group valley
        lo = max(cuts[-1] + 0.25, est_sec - 0.32)
        hi = min(total_sec - 0.25, est_sec + 0.32)
        lo_i = int(round(lo * sample_rate))
        hi_i = int(round(hi * sample_rate))
        if hi_i > lo_i + 10:
            valley_i = lo_i + int(np.argmin(rms[lo_i:hi_i]))
            cuts.append(valley_i / float(sample_rate))
        else:
            cuts.append(est_sec)
    cuts.append(total_sec)

    windows: List[Tuple[float, float]] = []
    for a, b in zip(cuts, cuts[1:]):
        windows.append((start_offset_sec + a, start_offset_sec + b))
    return windows


class ElevenLabsKurdishTTS:
    """
    Studio-quality Sorani Kurdish (ckb) TTS using ElevenLabs v3 API (`/with-timestamps`).
    Uses the user's exact ElevenLabs voice (`ELEVENLABS_VOICE_ID`) so the phone number,
    price, and `outro.mp3` share the exact same broadcast studio voice, with exact
    character-level millisecond timestamps to pop each group (0770 -> 487 -> 80 -> 80 -> price)
    in perfect sync!
    """

    DEFAULT_VOICE_ID = "cgSgspJ2msm6clMCkdW9"  # Jessica - Playful, Bright, Warm (Free API premade)
    DEFAULT_MODEL_ID = "eleven_v4"  # Native Sorani Kurdish (ckb) support!

    def __init__(
        self,
        api_key: str,
        voice_id: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.voice_id = (voice_id or "").strip() or self.DEFAULT_VOICE_ID
        self.model_id = (model_id or "").strip() or self.DEFAULT_MODEL_ID

    def _call_api(self, text: str, with_timestamps: bool = True, include_lang: bool = True) -> requests.Response:
        suffix = "/with-timestamps" if with_timestamps else ""
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{self.voice_id}{suffix}"
        headers = {
            "xi-api-key": self.api_key,
            "Content-Type": "application/json",
            "Accept": "application/json" if with_timestamps else "audio/mpeg",
        }
        payload: dict = {
            "text": text,
            "model_id": self.model_id,
            "voice_settings": {
                "stability": 0.35,
                "similarity_boost": 0.75,
            },
        }
        if include_lang:
            payload["language_code"] = "ckb"
        return requests.post(
            url,
            headers=headers,
            params={"output_format": "mp3_44100_128"},
            json=payload,
            timeout=60,
        )

    def synthesize_synced_kurdish(
        self,
        spoken_groups: List[str],
        price_text: str,
        ffmpeg_bin: str,
        sample_rate: int = 44100,
    ) -> Tuple[np.ndarray, List[Tuple[float, float]], float]:
        """
        Synthesize phone groups + price in ONE API call (~65 chars) and return:
        (mono_float32_audio, relative_group_windows, relative_price_start_sec).
        """
        # Build text while tracking exact character spans for each group & the price
        parts: List[str] = []
        group_char_spans: List[Tuple[int, int]] = []
        cursor = 0
        for idx, g_word in enumerate(spoken_groups):
            if idx > 0:
                sep = "، "
                parts.append(sep)
                cursor += len(sep)
            start_c = cursor
            parts.append(g_word)
            cursor += len(g_word)
            group_char_spans.append((start_c, cursor))

        sep_price = ". "
        parts.append(sep_price)
        cursor += len(sep_price)
        price_start_c = cursor
        parts.append(price_text)
        full_text = "".join(parts)

        # Call ElevenLabs v4 /with-timestamps with native Sorani Kurdish (language_code='ckb')
        resp = self._call_api(full_text, with_timestamps=True, include_lang=True)
        if resp.status_code in (400, 422):
            resp = self._call_api(full_text, with_timestamps=True, include_lang=False)

        alignment = None
        if resp.status_code == 200:
            data = resp.json()
            mp3_bytes = base64.b64decode(data["audio_base64"])
            alignment = data.get("alignment") or data.get("normalized_alignment")
        else:
            # Fallback to standard TTS endpoint if /with-timestamps is unavailable
            resp2 = self._call_api(full_text, with_timestamps=False, include_lang=True)
            if resp2.status_code in (400, 422):
                resp2 = self._call_api(full_text, with_timestamps=False, include_lang=False)
            resp2.raise_for_status()
            mp3_bytes = resp2.content

        # Decode MP3 bytes to normalized mono float32 at sample_rate
        fd, tmp_mp3 = tempfile.mkstemp(prefix="zana_el_", suffix=".mp3")
        os.close(fd)
        tmp_p = Path(tmp_mp3)
        try:
            tmp_p.write_bytes(mp3_bytes)
            audio = decode_audio_clip_mono(tmp_p, ffmpeg_bin, sample_rate=sample_rate, trim_silence=False)
        finally:
            if tmp_p.exists():
                try:
                    tmp_p.unlink()
                except OSError:
                    pass

        total_dur = len(audio) / float(sample_rate)

        # Extract exact millisecond group & price timestamps from ElevenLabs alignment
        group_windows: List[Tuple[float, float]] = []
        price_rel_sec: Optional[float] = None

        if alignment:
            starts = alignment.get("character_start_times_seconds") or []
            ends = alignment.get("character_end_times_seconds") or []
            n_al = min(len(starts), len(ends))
            if n_al >= max(1, price_start_c + 1):
                for sc, ec in group_char_spans:
                    s_idx = min(sc, n_al - 1)
                    e_idx = min(max(sc, ec - 1), n_al - 1)
                    gs = float(starts[s_idx])
                    ge = max(gs + 0.18, float(ends[e_idx]))
                    group_windows.append((gs, ge))
                price_rel_sec = float(starts[min(price_start_c, n_al - 1)])

        # Safe energy-based fallback if alignment was omitted
        if len(group_windows) != len(spoken_groups) or price_rel_sec is None:
            all_chunks = spoken_groups + [price_text]
            all_wins = align_group_windows_by_energy(audio, all_chunks, start_offset_sec=0.0, sample_rate=sample_rate)
            group_windows = all_wins[: len(spoken_groups)]
            price_rel_sec = all_wins[-1][0] if all_wins else max(0.5, total_dur * 0.72)

        return audio, group_windows, price_rel_sec


def load_elevenlabs_tts(
    api_key: Optional[str] = None,
    voice_id: Optional[str] = None,
    model_id: Optional[str] = None,
) -> Optional[ElevenLabsKurdishTTS]:
    key = (api_key or os.environ.get("ELEVENLABS_API_KEY") or "").strip()
    if not key:
        return None
    vid = (voice_id or os.environ.get("ELEVENLABS_VOICE_ID") or "").strip() or None
    mid = (model_id or os.environ.get("ELEVENLABS_MODEL_ID") or "").strip() or None
    return ElevenLabsKurdishTTS(api_key=key, voice_id=vid, model_id=mid)


def load_kurdish_tts(enabled: bool = True, cache_dir: Path = TTS_CACHE_DIR) -> Optional[KurdishTTSEngine]:
    if not enabled:
        return None
    try:
        return KurdishTTSEngine(cache_dir=cache_dir)
    except Exception as exc:
        print(f"WARNING: Kurdish TTS unavailable ({exc}). Continuing with music + SFX only.")
        return None


def add_number_entrance_sfx(
    left: np.ndarray,
    right: np.ndarray,
    start_sec: float,
    sample_rate: int = 44100,
) -> None:
    """Mix a crisp cinematic Whoosh + Sparkling Chime Pop SFX when the phone number arrives."""
    n_total = len(left)
    start_idx = int(round(start_sec * sample_rate))
    if start_idx >= n_total:
        return

    # 1. Smooth rising air-whoosh (0.28s)
    w_len = int(round(0.28 * sample_rate))
    w_end = min(n_total, start_idx + w_len)
    if w_end > start_idx:
        wl = w_end - start_idx
        tw = np.arange(wl, dtype=np.float32) / float(sample_rate)
        rng = np.random.default_rng(7701)
        noise = rng.standard_normal(wl).astype(np.float32)
        # Smooth bell-shaped whoosh envelope + rising sweep tone
        w_env = np.sin(np.pi * (tw / 0.28)) ** 1.6
        # Band-limited airy swoosh via smoothed noise + rising harmonic glide (220Hz -> 980Hz)
        kernel = np.ones(9, dtype=np.float32) / 9.0
        smooth_n = np.convolve(noise, kernel, mode="same")
        sweep_phase = 2.0 * np.pi * (220.0 * tw + 1350.0 * (tw ** 2))
        whoosh = (smooth_n * 0.45 + np.sin(sweep_phase) * 0.22) * w_env * 0.46
        # Subtle stereo pan sweep (left -> right)
        pan = np.linspace(0.35, 0.65, wl, dtype=np.float32)
        left[start_idx:w_end] += whoosh * (1.0 - pan * 0.4)
        right[start_idx:w_end] += whoosh * (0.6 + pan * 0.4)

    # 2. Bright luxury crystal pop/chime hit at peak of arrival (+0.14s)
    c_start = start_idx + int(round(0.14 * sample_rate))
    c_len = int(round(0.45 * sample_rate))
    c_end = min(n_total, c_start + c_len)
    if c_end > c_start:
        cl = c_end - c_start
        tc = np.arange(cl, dtype=np.float32) / float(sample_rate)
        attack = np.clip(tc / 0.004, 0.0, 1.0)
        # Crisp pop body (380 -> 140 Hz) + bright shimmering bell chord (C6, G6, E7)
        pop_phase = 2.0 * np.pi * (140.0 * tc + (240.0 / 35.0) * (1.0 - np.exp(-35.0 * tc)))
        pop = np.sin(pop_phase) * np.exp(-tc * 34.0) * 0.34
        chime = (
            np.sin(2.0 * np.pi * 1046.5 * tc) * np.exp(-tc * 9.5) * 0.22
            + np.sin(2.0 * np.pi * 1568.0 * tc) * np.exp(-tc * 11.5) * 0.16
            + np.sin(2.0 * np.pi * 2637.0 * tc) * np.exp(-tc * 15.0) * 0.08
        )
        hit = (pop + chime) * attack
        left[c_start:c_end] += hit
        right[c_start:c_end] += hit


def add_price_pop_sfx(
    left: np.ndarray,
    right: np.ndarray,
    start_sec: float,
    sample_rate: int = 44100,
) -> None:
    """Subtle bright notification sparkle when the price pill appears."""
    n_total = len(left)
    start_idx = int(round(start_sec * sample_rate))
    c_len = int(round(0.26 * sample_rate))
    c_end = min(n_total, start_idx + c_len)
    if c_end <= start_idx:
        return
    tc = np.arange(c_end - start_idx, dtype=np.float32) / float(sample_rate)
    env = np.clip(tc / 0.005, 0.0, 1.0) * np.exp(-tc * 14.0)
    spark = (
        np.sin(2.0 * np.pi * 1318.5 * tc) * 0.14
        + np.sin(2.0 * np.pi * 1975.5 * tc) * 0.10
    ) * env
    left[start_idx:c_end] += spark
    right[start_idx:c_end] += spark


def decode_custom_music_pcm(
    music_path: Path,
    duration: float,
    ffmpeg_bin: str,
    sample_rate: int = 44100,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode custom MP3/WAV/M4A looped to exact duration into stereo float32 arrays."""
    cmd = [
        ffmpeg_bin,
        "-loglevel",
        "error",
        "-stream_loop",
        "-1",
        "-i",
        str(music_path),
        "-t",
        f"{duration:.3f}",
        "-ar",
        str(sample_rate),
        "-ac",
        "2",
        "-f",
        "f32le",
        "-",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    n_samples = int(round(duration * sample_rate))
    pcm = np.frombuffer(res.stdout, dtype="<f4")
    if len(pcm) < n_samples * 2:
        padded = np.zeros(n_samples * 2, dtype=np.float32)
        padded[: len(pcm)] = pcm
        pcm = padded
    else:
        pcm = pcm[: n_samples * 2]
    stereo = pcm.reshape(-1, 2)
    return stereo[:, 0].copy(), stereo[:, 1].copy()


def discover_outro_voice_file() -> Optional[Path]:
    """Auto-detect an optional human-recorded closing voice clip (e.g. outro.mp3 or voice/outro.mp3)."""
    candidates = [
        "outro.mp3", "outro.wav", "outro.m4a", "outro.ogg",
        "voice/outro.mp3", "voice/outro.wav", "voice/outro.m4a",
        "voice_outro.mp3", "voice_outro.wav",
    ]
    for name in candidates:
        p = Path(name)
        if p.is_file():
            return p
    return None


def discover_intro_voice_file() -> Optional[Path]:
    """Auto-detect an optional human-recorded intro voice clip (e.g. intro.mp3 or voice/intro.mp3)."""
    for name in ("voice/intro.mp3", "voice/intro.wav", "voice/intro.m4a", "intro.mp3", "intro.wav", "intro.m4a"):
        p = Path(name)
        if p.is_file():
            return p
    return None


def discover_human_digit_files() -> dict:
    """
    Auto-detect human-recorded Kurdish digit voice clips 0..9.
    Checks both `voice/0.mp3`..`voice/9.mp3` and root `0.mp3`..`9.mp3` (plus .wav/.m4a/.aac/.ogg).
    """
    found: dict = {}
    search_dirs = [Path("voice"), Path(".")]
    for d in "0123456789":
        for folder in search_dirs:
            if not folder.is_dir():
                continue
            for ext in AUDIO_EXTENSIONS:
                p = folder / f"{d}{ext}"
                if p.is_file():
                    found[d] = p
                    break
            if d in found:
                break
    return found


def trim_and_normalize_voice_clip(
    audio: np.ndarray,
    sample_rate: int = 44100,
    trim_silence: bool = True,
) -> np.ndarray:
    """Trim leading/trailing silence cleanly, apply micro-fades, and balance loudness."""
    if len(audio) == 0:
        return audio
    out = audio.astype(np.float32, copy=True)
    peak = float(np.max(np.abs(out)))
    if peak < 1e-4:
        return np.zeros(1, dtype=np.float32)

    if trim_silence:
        thresh = max(0.015, peak * 0.035)
        nz = np.where(np.abs(out) > thresh)[0]
        if len(nz) > 0:
            pad_pre = int(round(0.025 * sample_rate))
            pad_post = int(round(0.035 * sample_rate))
            s_idx = max(0, int(nz[0]) - pad_pre)
            e_idx = min(len(out), int(nz[-1]) + pad_post)
            out = out[s_idx:e_idx]

    # Gentle RMS loudness matching with safe peak ceiling so all digits 0-9 match evenly
    rms = float(np.sqrt(np.mean(out ** 2))) if len(out) else 0.0
    if rms > 1e-4:
        target_rms = 0.22
        gain = min(target_rms / rms, 0.88 / float(np.max(np.abs(out))))
        out = out * gain

    # Micro fade-in (10ms) and fade-out (15ms) to eliminate clicks between concatenated digits
    fi = min(len(out) // 3, int(round(0.010 * sample_rate)))
    fo = min(len(out) // 3, int(round(0.015 * sample_rate)))
    if fi > 1:
        out[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    if fo > 1:
        out[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return out


def decode_audio_clip_mono(
    clip_path: Path,
    ffmpeg_bin: str,
    sample_rate: int = 44100,
    trim_silence: bool = False,
) -> np.ndarray:
    """Decode a voice recording to normalized mono float32 at sample_rate."""
    cmd = [
        ffmpeg_bin,
        "-loglevel",
        "error",
        "-i",
        str(clip_path),
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-f",
        "f32le",
        "-",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    audio = np.frombuffer(res.stdout, dtype="<f4").copy()
    return trim_and_normalize_voice_clip(audio, sample_rate=sample_rate, trim_silence=trim_silence)


def time_stretch_mono_atempo(
    audio: np.ndarray,
    tempo: float,
    ffmpeg_bin: str,
    sample_rate: int = 44100,
) -> np.ndarray:
    """Speed up mono float32 audio slightly with FFmpeg atempo while preserving natural voice pitch."""
    tempo = max(0.5, min(2.0, float(tempo)))
    cmd = [
        ffmpeg_bin,
        "-loglevel",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-i",
        "-",
        "-af",
        f"atempo={tempo:.4f}",
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-",
    ]
    res = subprocess.run(cmd, input=audio.astype("<f4").tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return np.frombuffer(res.stdout, dtype="<f4").copy()


def assemble_human_phone_audio(
    phone_display: str,
    digit_clips: dict,
    ffmpeg_bin: str,
    intro_clip: Optional[np.ndarray] = None,
    max_duration: float = 7.2,
    sample_rate: int = 44100,
) -> np.ndarray:
    """Concatenate human-recorded digit clips (0-9) with natural group pauses, fitting max_duration."""
    groups = [re.sub(r"\D", "", g) for g in re.split(r"[\s\-]+", phone_display.strip())]
    groups = [g for g in groups if g]
    if not groups:
        return np.zeros(1, dtype=np.float32)

    def _join(intra_gap: float, group_gap: float) -> np.ndarray:
        pieces: List[np.ndarray] = []
        if intro_clip is not None and len(intro_clip) > 10:
            pieces.append(intro_clip)
            pieces.append(np.zeros(int(round(0.18 * sample_rate)), dtype=np.float32))
        for g_idx, grp in enumerate(groups):
            for d_idx, ch in enumerate(grp):
                clip = digit_clips.get(ch)
                if clip is None:
                    continue
                pieces.append(clip)
                if d_idx < len(grp) - 1 and intra_gap > 0:
                    pieces.append(np.zeros(int(round(intra_gap * sample_rate)), dtype=np.float32))
            if g_idx < len(groups) - 1 and group_gap > 0:
                pieces.append(np.zeros(int(round(group_gap * sample_rate)), dtype=np.float32))
        return np.concatenate(pieces) if pieces else np.zeros(1, dtype=np.float32)

    assembled = _join(intra_gap=0.045, group_gap=0.22)
    dur = len(assembled) / float(sample_rate)
    if dur > max_duration:
        assembled = _join(intra_gap=0.015, group_gap=0.12)
        dur = len(assembled) / float(sample_rate)
    if dur > max_duration and max_duration > 1.5:
        tempo = min(1.65, (dur / max_duration) * 1.02)
        assembled = time_stretch_mono_atempo(assembled, tempo=tempo, ffmpeg_bin=ffmpeg_bin, sample_rate=sample_rate)

    return assembled


def group_to_kurdish_spoken(group: str, is_prefix: bool) -> str:
    """Convert one phone-number group into crisp, stable spoken Sorani Kurdish words."""
    if is_prefix:
        # Commas + period give Vekol TTS clean rhythm and prevent clipping the first 'س' in سفر
        return "، ".join(KURDISH_DIGITS[ch] for ch in group if ch in KURDISH_DIGITS) + "."
    if len(group) == 1:
        return f"ژمارە {KURDISH_DIGITS.get(group, group)}."
    if group.startswith("0"):
        return "، ".join(KURDISH_DIGITS[ch] for ch in group if ch in KURDISH_DIGITS) + "."
    if len(group) in (2, 3):
        word = number_to_kurdish(int(group))
        # Short single-word numbers (<7 chars like چل، سی، دە، بیست، پەنجا) are much clearer digit-by-digit
        if len(word) < 7:
            return " ".join(KURDISH_DIGITS[ch] for ch in group if ch in KURDISH_DIGITS) + "."
        return word + "."
    if len(group) == 4 and int(group) % 1000 == 0:
        return number_to_kurdish(int(group)) + "."
    return "، ".join(KURDISH_DIGITS[ch] for ch in group if ch in KURDISH_DIGITS) + "."


def price_to_kurdish_spoken(price_iqd: int) -> str:
    """Short natural Kurdish price line matching '20 هەزار' / '150 هەزار' on screen."""
    spoken_num = number_to_kurdish(price_iqd)
    return f"نرخی تەنها {spoken_num}ە."


def studio_eq_voice_mono(
    audio: np.ndarray,
    ffmpeg_bin: str,
    sample_rate: int = 44100,
) -> np.ndarray:
    """Warm broadcast-studio EQ + gentle compression so TTS matches the richness of outro.mp3."""
    if len(audio) < 64:
        return audio
    filt = (
        "highpass=f=85,"
        "lowpass=f=7600,"
        "equalizer=f=170:width_type=o:width=1.2:g=4.0,"
        "equalizer=f=3000:width_type=o:width=1.4:g=2.2,"
        "acompressor=threshold=-18dB:ratio=2.8:attack=5:release=60:makeup=2"
    )
    cmd = [
        ffmpeg_bin,
        "-loglevel",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-i",
        "-",
        "-af",
        filt,
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-",
    ]
    res = subprocess.run(
        cmd, input=audio.astype("<f4").tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True
    )
    out = np.frombuffer(res.stdout, dtype="<f4").copy()
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 1e-4:
        out = out * (0.88 / peak)
    return out


def add_group_pop_sfx(
    left: np.ndarray,
    right: np.ndarray,
    start_sec: float,
    pitch_step: int = 0,
    sample_rate: int = 44100,
) -> None:
    """Crisp, pleasant musical pop/chime SFX synchronized with each phone-number group appearing."""
    n_total = len(left)
    start_idx = int(round(start_sec * sample_rate))
    c_len = int(round(0.24 * sample_rate))
    c_end = min(n_total, start_idx + c_len)
    if c_end <= start_idx:
        return
    tc = np.arange(c_end - start_idx, dtype=np.float32) / float(sample_rate)
    # Rising pentatonic chime across groups (C6 -> D6 -> E6 -> G6 -> A6)
    notes = (1046.5, 1174.7, 1318.5, 1568.0, 1760.0)
    hz = notes[pitch_step % len(notes)]
    attack = np.clip(tc / 0.004, 0.0, 1.0)
    pop_phase = 2.0 * np.pi * (145.0 * tc + (240.0 / 38.0) * (1.0 - np.exp(-38.0 * tc)))
    pop = np.sin(pop_phase) * np.exp(-tc * 34.0) * 0.28
    sparkle = (
        np.sin(2.0 * np.pi * hz * tc) * np.exp(-tc * 14.0) * 0.18
        + np.sin(2.0 * np.pi * (hz * 1.5) * tc) * np.exp(-tc * 20.0) * 0.08
    )
    hit = (pop + sparkle) * attack
    left[start_idx:c_end] += hit
    right[start_idx:c_end] += hit


def build_final_audio_wav(
    entry: PhoneEntry,
    theme_key: str,
    duration: float,
    out_wav: Path,
    ffmpeg_bin: str,
    music_path: Optional[Path] = None,
    tts_engine: Optional[KurdishTTSEngine] = None,
    voice_cloner: Optional[KurdishF5VoiceCloner] = None,
    elevenlabs_tts: Optional[ElevenLabsKurdishTTS] = None,
    voice_mode: str = "synced",
    outro_voice_path: Optional[Path] = None,
    human_digit_clips: Optional[dict] = None,
    human_intro_clip: Optional[np.ndarray] = None,
    sample_rate: int = 44100,
) -> AudioTimeline:
    """
    Build the complete 44.1kHz stereo audio track AND return exact AudioTimeline
    so every phone number group (e.g. 0770 -> 445 -> 29 -> 43) and the price badge
    pop onto screen in exact sync with the Kurdish voice & sound effects!
    """
    n_samples = int(round(duration * sample_rate))
    groups = entry.groups or [entry.phone_display]

    if music_path is not None:
        bg_l, bg_r = decode_custom_music_pcm(music_path, duration, ffmpeg_bin, sample_rate)
    else:
        bg_l, bg_r = synthesize_theme_music_stereo(theme_key, duration, sample_rate)

    voice_track = np.zeros(n_samples, dtype=np.float32)

    # 1. Decide whether a custom human/ElevenLabs outro.mp3 should play at the end
    outro_start_sec = duration - 0.50
    use_external_outro = (outro_voice_path is not None) and (
        elevenlabs_tts is not None or voice_mode != "sorani"
    )
    if use_external_outro and outro_voice_path is not None:
        clip = decode_audio_clip_mono(outro_voice_path, ffmpeg_bin, sample_rate, trim_silence=True)
        end_margin = int(round(0.45 * sample_rate))
        start_idx = max(int(round(1.5 * sample_rate)), n_samples - end_margin - len(clip))
        end_idx = min(n_samples, start_idx + len(clip))
        if end_idx > start_idx:
            voice_track[start_idx:end_idx] = clip[: end_idx - start_idx]
            outro_start_sec = start_idx / float(sample_rate)

    group_windows: List[Tuple[float, float]] = []
    price_start_sec = 0.85 + len(groups) * 0.85
    voice_start_sec = 0.80
    available_sec = max(3.2, outro_start_sec - voice_start_sec - 0.35)

    # 2A-00. ELEVENLABS v4 NATIVE SORANI KURDISH (ckb) -> EXACT Jessica voice + exact ms timestamps!
    if elevenlabs_tts is not None and not (human_digit_clips and len(human_digit_clips) == 10):
        spoken_groups = build_natural_kurdish_phone_groups(groups)
        price_text = price_to_kurdish_spoken(entry.price_iqd)
        try:
            el_audio, rel_group_wins, rel_price_s = elevenlabs_tts.synthesize_synced_kurdish(
                spoken_groups=spoken_groups,
                price_text=price_text,
                ffmpeg_bin=ffmpeg_bin,
                sample_rate=sample_rate,
            )
            tempo = 1.0
            raw_dur = len(el_audio) / float(sample_rate)
            if raw_dur > available_sec and available_sec > 2.0:
                tempo = min(1.35, (raw_dur / available_sec) * 1.02)
                el_audio = time_stretch_mono_atempo(
                    el_audio, tempo=tempo, ffmpeg_bin=ffmpeg_bin, sample_rate=sample_rate
                )

            limit_idx = int(round((outro_start_sec - 0.14) * sample_rate))
            ps = int(round(voice_start_sec * sample_rate))
            pe = min(limit_idx, ps + len(el_audio))
            if pe > ps:
                voice_track[ps:pe] += el_audio[: pe - ps]

            group_windows = [
                (voice_start_sec + gs / tempo, voice_start_sec + ge / tempo)
                for gs, ge in rel_group_wins
            ]
            price_start_sec = min(outro_start_sec - 0.65, voice_start_sec + rel_price_s / tempo)
        except Exception as exc:
            print(f"WARNING: ElevenLabs TTS failed for {entry.phone_display} ({exc}). Using fallback.")

    # 2A-000. PURE NATIVE SORANI KURDISH OFFLINE FALLBACK (Vekol ONNX + Warm Studio EQ)
    if not group_windows and voice_mode in ("auto", "sorani") and tts_engine is not None and not (human_digit_clips and len(human_digit_clips) == 10):
        spoken_groups = build_natural_kurdish_phone_groups(groups)
        # Prefixing "ژمارە:" warms up the first syllable so "سفر" is always crisp and natural!
        phone_sentence = f"ژمارە: {'، '.join(spoken_groups)}."
        price_sentence = price_to_kurdish_spoken(entry.price_iqd)
        outro_sentence = VOICE_OUTRO_KURDISH

        def _synth_vekol_parts(lscale: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            def _one(txt: str) -> np.ndarray:
                raw = tts_engine.synthesize_line(txt, length_scale=lscale)
                out_len = max(1, int(round(len(raw) * sample_rate / float(tts_engine.sample_rate))))
                rs = np.interp(
                    np.linspace(0.0, 1.0, out_len, dtype=np.float64),
                    np.linspace(0.0, 1.0, len(raw), dtype=np.float64),
                    raw,
                ).astype(np.float32)
                return trim_and_normalize_voice_clip(rs, sample_rate=sample_rate, trim_silence=True)

            return _one(phone_sentence), _one(price_sentence), _one(outro_sentence)

        gap_price = 0.25
        gap_outro = 0.38
        total_budget = max(5.0, duration - voice_start_sec - 0.48)
        p_wav, pr_wav, o_wav = _synth_vekol_parts(1.06)
        total_need = (len(p_wav) + len(pr_wav) + len(o_wav)) / float(sample_rate) + gap_price + gap_outro
        if total_need > total_budget:
            scale_factor = max(0.76, (total_budget / total_need) * 0.96)
            gap_price = 0.18
            gap_outro = 0.28
            p_wav, pr_wav, o_wav = _synth_vekol_parts(1.06 * scale_factor)

        # Apply warm studio EQ to each part so the entire 14s video is one rich, cohesive Kurdish voice
        p_wav = studio_eq_voice_mono(p_wav, ffmpeg_bin, sample_rate)
        pr_wav = studio_eq_voice_mono(pr_wav, ffmpeg_bin, sample_rate)
        o_wav = studio_eq_voice_mono(o_wav, ffmpeg_bin, sample_rate)

        max_end_idx = int(round((duration - 0.42) * sample_rate))
        ps = int(round(voice_start_sec * sample_rate))
        pe = min(max_end_idx, ps + len(p_wav))
        if pe > ps:
            voice_track[ps:pe] += p_wav[: pe - ps]

        # Align groups skipping the initial "ژمارە:" prefix (~0.52s) so 0770 pops right when "سفر" begins!
        prefix_skip_sec = min(0.55, (len(p_wav) / float(sample_rate)) * 0.14)
        skip_i = int(round(prefix_skip_sec * sample_rate))
        phone_body = p_wav[skip_i : max(skip_i + 1, pe - ps)]
        group_windows = align_group_windows_by_energy(
            phone_body,
            spoken_groups,
            start_offset_sec=voice_start_sec + prefix_skip_sec,
            sample_rate=sample_rate,
        )

        price_start_sec = (pe / float(sample_rate)) + gap_price
        prs = int(round(price_start_sec * sample_rate))
        pre = min(max_end_idx, prs + len(pr_wav))
        if pre > prs:
            voice_track[prs:pre] += pr_wav[: pre - prs]

        # Place matching Sorani Kurdish outro cleanly in the final stretch
        outro_ideal_s = max((pre / float(sample_rate)) + gap_outro, (duration - 0.45) - (len(o_wav) / float(sample_rate)))
        os_idx = int(round(outro_ideal_s * sample_rate))
        oe_idx = min(max_end_idx, os_idx + len(o_wav))
        if oe_idx > os_idx:
            voice_track[os_idx:oe_idx] += o_wav[: oe_idx - os_idx]
            outro_start_sec = os_idx / float(sample_rate)

    # 2A-0. ZERO-SHOT CLONED VOICE (`outro.mp3` speaker via Kurdish F5-TTS!) -> exact same voice throughout!
    if not group_windows and voice_cloner is not None and voice_mode in ("synced", "full") and not (human_digit_clips and len(human_digit_clips) == 10):
        spoken_groups = build_natural_kurdish_phone_groups(groups)
        phone_sentence = format_f5_phone_sentence(spoken_groups)
        price_sentence = price_to_kurdish_spoken(entry.price_iqd).rstrip(".")

        phone_wav = voice_cloner.synthesize_cloned(phone_sentence, target_sr=sample_rate)
        price_wav = voice_cloner.synthesize_cloned(price_sentence, target_sr=sample_rate)

        gap_before_price = 0.28
        raw_total = (len(phone_wav) + len(price_wav)) / float(sample_rate) + gap_before_price
        if raw_total > available_sec and available_sec > 2.0:
            tempo = min(1.38, (raw_total / available_sec) * 1.03)
            phone_wav = time_stretch_mono_atempo(phone_wav, tempo=tempo, ffmpeg_bin=ffmpeg_bin, sample_rate=sample_rate)
            price_wav = time_stretch_mono_atempo(price_wav, tempo=tempo, ffmpeg_bin=ffmpeg_bin, sample_rate=sample_rate)
            gap_before_price = 0.20

        limit_idx = int(round((outro_start_sec - 0.14) * sample_rate))
        ps = int(round(voice_start_sec * sample_rate))
        pe = min(limit_idx, ps + len(phone_wav))
        if pe > ps:
            voice_track[ps:pe] += phone_wav[: pe - ps]

        group_windows = align_group_windows_by_energy(
            phone_wav[: max(1, pe - ps)],
            spoken_groups,
            start_offset_sec=voice_start_sec,
            sample_rate=sample_rate,
        )

        price_start_sec = min(outro_start_sec - 0.65, (pe / float(sample_rate)) + gap_before_price)
        prs = int(round(price_start_sec * sample_rate))
        pre = min(limit_idx, prs + len(price_wav))
        if pre > prs:
            voice_track[prs:pre] += price_wav[: pre - prs]

    # 2A. Optional human 0.mp3..9.mp3 clips (if ever provided) -> synced per group
    elif human_digit_clips and len(human_digit_clips) == 10:
        group_arrays: List[np.ndarray] = []
        for grp in groups:
            pieces = []
            for d_idx, ch in enumerate(grp):
                c = human_digit_clips.get(ch)
                if c is not None:
                    pieces.append(c)
                    if d_idx < len(grp) - 1:
                        pieces.append(np.zeros(int(round(0.035 * sample_rate)), dtype=np.float32))
            group_arrays.append(np.concatenate(pieces) if pieces else np.zeros(int(0.3 * sample_rate), dtype=np.float32))

        gap_s = 0.24
        raw_total = sum(len(a) / float(sample_rate) for a in group_arrays) + gap_s * max(0, len(group_arrays) - 1)
        tempo = 1.0
        if raw_total > available_sec - 0.4:
            tempo = min(1.55, (raw_total / max(1.5, available_sec - 0.4)) * 1.03)
        cursor_s = voice_start_sec
        for arr in group_arrays:
            if tempo > 1.01:
                arr = time_stretch_mono_atempo(arr, tempo=tempo, ffmpeg_bin=ffmpeg_bin, sample_rate=sample_rate)
            g_start = cursor_s
            s_idx = int(round(g_start * sample_rate))
            e_idx = min(int(round((outro_start_sec - 0.15) * sample_rate)), s_idx + len(arr))
            if e_idx > s_idx:
                voice_track[s_idx:e_idx] += arr[: e_idx - s_idx]
            g_end = e_idx / float(sample_rate)
            group_windows.append((g_start, g_end))
            cursor_s = g_end + gap_s
        price_start_sec = min(outro_start_sec - 0.8, cursor_s + 0.05)

    # 2B. Automatic Studio-EQ Sorani Kurdish Synced Voiceover (Zero extra files needed!)
    elif tts_engine is not None and voice_mode in ("synced", "full"):
        group_texts = [group_to_kurdish_spoken(g, is_prefix=(i == 0)) for i, g in enumerate(groups)]
        price_text = price_to_kurdish_spoken(entry.price_iqd)

        def _synth_synced(lscale: float) -> Tuple[List[np.ndarray], np.ndarray]:
            g_wavs = []
            for gt in group_texts:
                raw_g = tts_engine.synthesize_line(gt, length_scale=lscale)
                out_len = max(1, int(round(len(raw_g) * sample_rate / float(tts_engine.sample_rate))))
                rs_g = np.interp(
                    np.linspace(0.0, 1.0, out_len, dtype=np.float64),
                    np.linspace(0.0, 1.0, len(raw_g), dtype=np.float64),
                    raw_g,
                ).astype(np.float32)
                rs_g = trim_and_normalize_voice_clip(rs_g, sample_rate=sample_rate, trim_silence=True)
                g_wavs.append(rs_g)
            raw_p = tts_engine.synthesize_line(price_text, length_scale=lscale)
            p_len = max(1, int(round(len(raw_p) * sample_rate / float(tts_engine.sample_rate))))
            rs_p = np.interp(
                np.linspace(0.0, 1.0, p_len, dtype=np.float64),
                np.linspace(0.0, 1.0, len(raw_p), dtype=np.float64),
                raw_p,
            ).astype(np.float32)
            rs_p = trim_and_normalize_voice_clip(rs_p, sample_rate=sample_rate, trim_silence=True)
            return g_wavs, rs_p

        gap_group = 0.22
        gap_before_price = 0.30
        g_wavs, p_wav = _synth_synced(1.04)
        total_need = (
            sum(len(w) / float(sample_rate) for w in g_wavs)
            + gap_group * max(0, len(g_wavs) - 1)
            + gap_before_price
            + len(p_wav) / float(sample_rate)
        )
        if total_need > available_sec:
            # Gently tighten pace so every group + price finishes cleanly BEFORE outro.mp3
            scale_factor = max(0.76, (available_sec / total_need) * 0.96)
            gap_group = 0.16
            gap_before_price = 0.22
            g_wavs, p_wav = _synth_synced(1.04 * scale_factor)

        # Assemble speech buffer first, apply warm studio EQ once across the whole narration
        speech_buf = np.zeros(n_samples, dtype=np.float32)
        cursor_s = voice_start_sec
        limit_idx = int(round((outro_start_sec - 0.12) * sample_rate))

        for gw in g_wavs:
            g_start = cursor_s
            s_idx = int(round(g_start * sample_rate))
            e_idx = min(limit_idx, s_idx + len(gw))
            if e_idx > s_idx:
                speech_buf[s_idx:e_idx] += gw[: e_idx - s_idx]
            g_end = e_idx / float(sample_rate)
            group_windows.append((g_start, g_end))
            cursor_s = g_end + gap_group

        price_start_sec = min(outro_start_sec - 0.65, cursor_s + (gap_before_price - gap_group))
        ps_idx = int(round(price_start_sec * sample_rate))
        pe_idx = min(limit_idx, ps_idx + len(p_wav))
        if pe_idx > ps_idx:
            speech_buf[ps_idx:pe_idx] += p_wav[: pe_idx - ps_idx]

        # Apply studio EQ to the active speech region so it sounds warm, rich, and clean
        active_end = min(n_samples, max(pe_idx + int(0.2 * sample_rate), limit_idx))
        if active_end > int(voice_start_sec * sample_rate) + 128:
            st_i = max(0, int(voice_start_sec * sample_rate) - int(0.05 * sample_rate))
            eq_seg = studio_eq_voice_mono(speech_buf[st_i:active_end], ffmpeg_bin, sample_rate)
            seg_len = min(len(eq_seg), active_end - st_i)
            voice_track[st_i : st_i + seg_len] += eq_seg[:seg_len]

        # If no custom outro.mp3 exists, synthesize Kurdish closing line at the end too
        if outro_voice_path is None:
            raw_o = tts_engine.synthesize_segments_to_fit(
                [VOICE_OUTRO_KURDISH], max_duration=min(5.0, duration - (pe_idx / float(sample_rate)) - 0.5), target_sr=sample_rate
            )
            eq_o = studio_eq_voice_mono(raw_o, ffmpeg_bin, sample_rate)
            os_idx = max(pe_idx + int(0.35 * sample_rate), n_samples - int(0.45 * sample_rate) - len(eq_o))
            oe_idx = min(n_samples, os_idx + len(eq_o))
            if oe_idx > os_idx:
                voice_track[os_idx:oe_idx] += eq_o[: oe_idx - os_idx]
                outro_start_sec = os_idx / float(sample_rate)

    # 2C. Clean, rhythmic group-by-group reveal synced with musical Pop SFX (100% mistake-free!)
    else:
        cursor_s = 1.05
        n_groups = max(1, len(groups))
        # Spread group reveals rhythmically between 1.05s and ~4.8s, followed by Price chime pop!
        step_s = min(1.05, max(0.75, 4.10 / n_groups))
        for _ in groups:
            group_windows.append((cursor_s, cursor_s + step_s * 0.78))
            cursor_s += step_s
        price_start_sec = min(outro_start_sec - 1.5, cursor_s + 0.25)

    # Smooth sidechain ducking envelope (lowers background music cleanly during speech)
    has_voice = float(np.max(np.abs(voice_track))) > 0.01
    if has_voice:
        active = (np.abs(voice_track) > 0.025).astype(np.float32)
        win = int(sample_rate * 0.35)
        csum = np.cumsum(np.pad(active, (win // 2, win - win // 2)))
        smooth_act = np.clip((csum[win:] - csum[:-win]) / float(win) * 4.0, 0.0, 1.0)
        duck_gain = 0.76 - 0.54 * smooth_act  # 0.76 normal, 0.22 while voice speaks
    else:
        duck_gain = np.full(n_samples, 0.92, dtype=np.float32)

    mix_l = bg_l * duck_gain
    mix_r = bg_r * duck_gain

    # Sound Effects synced to the exact visual choreography:
    # - Whoosh + Pop when Hero Card enters (0.42s)
    # - Crisp rising Pop SFX at the exact moment EACH phone group (0770, 445, 29, 43) pops in!
    # - Bright Sparkle Chime SFX at the exact moment the Price badge pops in!
    add_number_entrance_sfx(mix_l, mix_r, start_sec=0.42, sample_rate=sample_rate)
    for g_idx, (g_start, _) in enumerate(group_windows):
        add_group_pop_sfx(mix_l, mix_r, start_sec=max(0.0, g_start - 0.04), pitch_step=g_idx, sample_rate=sample_rate)
    add_price_pop_sfx(mix_l, mix_r, start_sec=max(0.0, price_start_sec - 0.04), sample_rate=sample_rate)

    # Layer voice centered in stereo field
    mix_l += voice_track * 0.98
    mix_r += voice_track * 0.98

    # Master fade-in (0.35s), fade-out (0.85s), and warm soft limiter
    t_all = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
    master_env = np.clip(t_all / 0.35, 0.0, 1.0) * np.clip((duration - t_all) / 0.85, 0.0, 1.0)
    mix_l = np.tanh(mix_l * 1.22) * master_env * 0.94
    mix_r = np.tanh(mix_r * 1.22) * master_env * 0.94

    stereo = np.stack([mix_l, mix_r], axis=1)
    pcm16 = np.clip(stereo * 32767.0, -32768, 32767).astype("<i2")

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())

    return AudioTimeline(
        group_windows=group_windows,
        price_start_sec=price_start_sec,
        outro_start_sec=outro_start_sec,
    )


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
    music_path: Optional[Path] = None,
    tts_engine: Optional[KurdishTTSEngine] = None,
    voice_cloner: Optional[KurdishF5VoiceCloner] = None,
    elevenlabs_tts: Optional[ElevenLabsKurdishTTS] = None,
    voice_mode: str = "synced",
    outro_voice_path: Optional[Path] = None,
    human_digit_clips: Optional[dict] = None,
    human_intro_clip: Optional[np.ndarray] = None,
    preview_frame_path: Optional[Path] = None,
) -> None:
    """Render a single 1080x1920 vertical promo video using Pillow + FFmpeg."""
    base_bg = create_vertical_gradient(
        VIDEO_WIDTH, VIDEO_HEIGHT, theme.bg_top, theme.bg_mid, theme.bg_bottom
    )
    has_note = bool(entry.top_note)
    logo_layer = create_rounded_logo(
        logo_path,
        size=(212 if has_note else 228),
        corner_radius=46,
        border_color=theme.accent,
        glow_color=theme.accent_secondary,
    )
    brand_layer = build_brand_layer(font_path, theme)
    top_note_layer = build_top_note_layer(entry.top_note, font_path, theme) if has_note else None
    headline_layer = build_headline_layer(font_path, theme, compact=has_note)
    phone_card_layer, card_box, group_sprites = build_phone_card_and_groups(entry, font_path, theme)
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
    if has_note:
        y_logo = 205.0
        y_brand = 368.0
        y_note = 472.0
        y_headline = 605.0
        y_divider = 716.0
        y_card = 960.0
        y_price = 1260.0
        y_addr = 1545.0
        y_deliv = 1695.0
    else:
        y_logo = 235.0
        y_brand = 408.0
        y_note = 0.0
        y_headline = 575.0
        y_divider = 706.0
        y_card = 945.0
        y_price = 1245.0
        y_addr = 1540.0
        y_deliv = 1695.0

    total_frames = int(round(duration * fps))
    preview_idx = int(total_frames * 0.65)
    ffmpeg_bin = resolve_ffmpeg()

    # Build unified 44.1kHz stereo audio AND retrieve exact sync timestamps for groups & price!
    fd, tmp_name = tempfile.mkstemp(prefix="zana_audio_", suffix=".wav")
    os.close(fd)
    temp_wav: Optional[Path] = Path(tmp_name)
    timeline = build_final_audio_wav(
        entry=entry,
        theme_key=theme.key,
        duration=duration,
        out_wav=temp_wav,
        ffmpeg_bin=ffmpeg_bin,
        music_path=music_path,
        tts_engine=tts_engine,
        voice_cloner=voice_cloner,
        elevenlabs_tts=elevenlabs_tts,
        voice_mode=voice_mode,
        outro_voice_path=outro_voice_path,
        human_digit_clips=human_digit_clips,
        human_intro_clip=human_intro_clip,
    )
    t_price = timeline.price_start_sec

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
        "-i",
        str(temp_wav),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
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
        "192k",
        "-ar",
        "44100",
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

                p_price = ease_out_back((t - t_price) / 0.70, overshoot=1.6)
                price_x, price_y = cx, y_price
                price_s = (0.5 + 0.5 * p_price) * (1.0 + 0.032 * math.sin(max(0.0, t - t_price - 0.65) * 4.2))
                price_a = clamp01((t - t_price) / 0.25)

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

                p_price = ease_out_cubic((t - t_price) / 0.65)
                price_x, price_y = cx + (1 - p_price) * 320, y_price
                price_s = 1.0 + 0.028 * math.sin(max(0.0, t - t_price - 0.6) * 5.0)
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

                p_price = ease_out_back((t - t_price) / 0.72, overshoot=1.25)
                price_x, price_y = cx, y_price + float_y * 0.55
                price_s = 0.72 + 0.28 * p_price
                price_a = clamp01((t - t_price) / 0.28)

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

                p_price = ease_out_back((t - t_price) / 0.70, overshoot=1.8)
                price_x, price_y = cx, y_price
                price_s = (0.55 + 0.45 * p_price) * (1.0 + 0.036 * math.sin(max(0.0, t - t_price - 0.65) * 4.8))
                price_a = clamp01((t - t_price) / 0.25)

                # Expanding glowing ripple behind price pill once revealed
                if t > t_price + 0.2:
                    ring_prog = ((t - t_price - 0.2) * 0.7) % 1.0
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

                p_price = ease_out_back((t - t_price) / 0.68, overshoot=1.45)
                # Subtle double-beat heartbeat pulse
                beat = max(0.0, math.sin(max(0.0, t - t_price - 0.6) * 5.2)) ** 6
                price_x, price_y = cx, y_price + (1 - clamp01((t - t_price) / 0.45)) * 60
                price_s = (0.7 + 0.3 * p_price) * (1.0 + 0.045 * beat)
                price_a = clamp01((t - t_price) / 0.25)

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
                    [(cx - half_len, y_divider), (cx + half_len, y_divider)],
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
            if top_note_layer is not None:
                p_note = ease_out_back((t - 0.20) / 0.65, overshoot=1.35)
                note_s = (0.68 + 0.32 * p_note) * (1.0 + 0.016 * math.sin(max(0.0, t - 0.9) * 3.0))
                paste_animated_layer(
                    frame,
                    top_note_layer,
                    cx,
                    y_note,
                    scale=note_s,
                    alpha=clamp01((t - 0.20) / 0.28),
                )
            paste_animated_layer(frame, headline_layer, head_x, head_y, scale=head_s, alpha=head_a)
            paste_animated_layer(frame, phone_card_layer, card_x, card_y, scale=card_s, alpha=card_a)

            # Group-by-group synced phone number reveal (e.g. 0770 -> 445 -> 29 -> 43)
            for g_idx, g_sp in enumerate(group_sprites):
                if g_idx < len(timeline.group_windows):
                    g_start, g_end = timeline.group_windows[g_idx]
                else:
                    g_start, g_end = 0.85 + g_idx * 0.75, 1.45 + g_idx * 0.75
                if t < g_start:
                    continue
                dt_g = t - g_start
                pop_p = ease_out_back(dt_g / 0.34, overshoot=1.45)
                g_alpha = clamp01(dt_g / 0.14) * card_a
                gx = card_x + g_sp["rel_x"] * card_s
                gy = card_y + g_sp["rel_y"] * card_s

                # Active speaking glow smoothly settles into crisp white after group finishes
                is_active = t <= g_end + 0.18
                glow_blend = 1.0 if t <= g_end else clamp01(1.0 - (t - g_end) / 0.30)
                active_boost = 1.0 + 0.06 * glow_blend
                g_scale = card_s * (0.58 + 0.42 * pop_p) * active_boost

                if glow_blend < 0.98:
                    paste_animated_layer(
                        frame,
                        g_sp["white"],
                        gx,
                        gy,
                        scale=g_scale,
                        alpha=g_alpha * (1.0 - glow_blend),
                    )
                if glow_blend > 0.02 or is_active:
                    paste_animated_layer(
                        frame,
                        g_sp["glow"],
                        gx,
                        gy,
                        scale=g_scale,
                        alpha=g_alpha * glow_blend,
                    )

            # Periodic shimmering light bar clipped cleanly inside the phone card once full number is revealed
            last_g_end = timeline.group_windows[-1][0] if timeline.group_windows else 1.6
            if t > last_g_end + 0.4 and card_a > 0.95 and abs(card_s - 1.0) < 0.02:
                shimmer_cycle = (t - last_g_end - 0.4) % 2.8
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
        if temp_wav and temp_wav.exists():
            try:
                temp_wav.unlink()
            except OSError:
                pass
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
    parser.add_argument("--music", default=None, help="Optional MP3/WAV file or folder of music tracks")
    parser.add_argument("--elevenlabs-key", default=None, help="ElevenLabs API key (or set ELEVENLABS_API_KEY)")
    parser.add_argument("--elevenlabs-voice", default=None, help="ElevenLabs Voice ID (or set ELEVENLABS_VOICE_ID)")
    parser.add_argument("--elevenlabs-model", default=None, help="ElevenLabs Model ID (default: eleven_v3)")
    parser.add_argument(
        "--voice-mode",
        choices=["auto", "elevenlabs", "sorani", "none", "synced", "outro", "full"],
        default="auto",
        help="Voice mode: auto (ElevenLabs v4 ckb if key set, else offline Sorani Vekol)",
    )
    parser.add_argument("--tts-cache", default=str(TTS_CACHE_DIR), help="Cache directory for Kurdish TTS model")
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
    num_sections = len({e.section_col for e in entries})
    print(f"Loaded {len(entries)} unique valid numbers across {num_sections} sheet sections.")

    music_files = discover_music_files(args.music)
    if music_files:
        print(f"Audio mode: Custom music ({len(music_files)} track(s) found) + Entrance SFX")
    else:
        print("Audio mode: Built-in copyright-free theme promo beats + Entrance SFX")

    ffmpeg_bin = resolve_ffmpeg()
    outro_voice = discover_outro_voice_file()
    intro_voice_path = discover_intro_voice_file()
    digit_files = discover_human_digit_files()
    human_digit_clips: Optional[dict] = None
    human_intro_clip: Optional[np.ndarray] = None

    if len(digit_files) == 10:
        print(f"Human digit voice: Loaded all 10 clips (0-9) from '{digit_files['0'].parent}'")
        human_digit_clips = {
            d: decode_audio_clip_mono(p, ffmpeg_bin, sample_rate=44100, trim_silence=True)
            for d, p in digit_files.items()
        }
        if intro_voice_path is not None:
            print(f"Intro voice: Custom human recording ({intro_voice_path})")
            human_intro_clip = decode_audio_clip_mono(
                intro_voice_path, ffmpeg_bin, sample_rate=44100, trim_silence=True
            )
    elif len(digit_files) > 0:
        missing = [d for d in "0123456789" if d not in digit_files]
        print(f"NOTE: Found {len(digit_files)}/10 digit clips (missing: {', '.join(missing)}). Need all 0-9 to read numbers.")

    tts_engine: Optional[KurdishTTSEngine] = None
    voice_cloner: Optional[KurdishF5VoiceCloner] = None
    elevenlabs_tts: Optional[ElevenLabsKurdishTTS] = None

    if args.voice_mode in ("auto", "elevenlabs") and human_digit_clips is None:
        elevenlabs_tts = load_elevenlabs_tts(
            api_key=args.elevenlabs_key,
            voice_id=args.elevenlabs_voice,
            model_id=args.elevenlabs_model,
        )
        if elevenlabs_tts is not None:
            print(
                f"Voiceover: ElevenLabs v4 Native Sorani Kurdish (ckb) active "
                f"(model={elevenlabs_tts.model_id}, voice_id={elevenlabs_tts.voice_id})"
            )

    if elevenlabs_tts is None and args.voice_mode in ("auto", "sorani") and human_digit_clips is None:
        tts_engine = load_kurdish_tts(enabled=True, cache_dir=Path(args.tts_cache))
        if tts_engine is not None:
            print("Voiceover: Pure Native Sorani Kurdish TTS (Vekol ONNX + Studio EQ) active")
    elif elevenlabs_tts is None and human_digit_clips is None and args.voice_mode in ("synced", "full") and outro_voice is not None:
        voice_cloner = load_kurdish_voice_cloner(
            outro_voice_path=outro_voice,
            ffmpeg_bin=ffmpeg_bin,
            cache_dir=Path(args.tts_cache),
        )
        if voice_cloner is not None:
            print(f"Voiceover: Kurdish F5-TTS Zero-Shot Voice Cloning active (matching '{outro_voice.name}'!)")
    if outro_voice is not None and (elevenlabs_tts is not None or args.voice_mode != "sorani"):
        print(f"Outro voice: Custom studio recording ({outro_voice})")
    if elevenlabs_tts is None and tts_engine is None and human_digit_clips is None and voice_cloner is None and outro_voice is None:
        print("Voiceover: Off (clean music + entrance SFX)")

    rng = random.Random(args.seed)
    count = min(args.count, len(entries))
    selected = select_diverse_entries(entries, count, rng)

    if music_files:
        rng.shuffle(music_files)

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

        track_path = music_files[(idx - 1) % len(music_files)] if music_files else None
        audio_label = track_path.name if track_path else f"Built-in ({theme.key})"
        note_str = f" | Note: {entry.top_note}" if entry.top_note else ""
        print(
            f"[{idx}/{count}] Rendering {filename} | "
            f"Number: {entry.phone_display} | Price: {entry.price_display}{note_str} | "
            f"Theme: {theme.name} | Audio: {audio_label}"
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
            music_path=track_path,
            tts_engine=tts_engine,
            voice_cloner=voice_cloner,
            elevenlabs_tts=elevenlabs_tts,
            voice_mode=args.voice_mode,
            outro_voice_path=outro_voice,
            human_digit_clips=human_digit_clips,
            human_intro_clip=human_intro_clip,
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
