#!/usr/bin/env python3
"""Render bilingual AI-Compass README editorial banners from JSON config.

Reads ``tools/readme_banners_config.json`` and pure-white 3D studio backdrops
under ``picture/banners/raw/``, composes crisp HTML/CSS typography via
local Chrome Headless (``--headless=new``, zero Playwright) at 2x Retina
(2560x1080), and writes palette-optimized PNG assets into ``picture/banners/``.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image

CHROME_EXECUTABLE = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "tools" / "readme_banners_config.json"
BANNERS_DIR = REPO_ROOT / "picture" / "banners"
RAW_DIR = BANNERS_DIR / "raw"


def encode_backdrop_data_uri(raw_path: Path) -> str:
    """Return a base64 data URI for a raw backdrop image."""
    suffix = raw_path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    payload = base64.b64encode(raw_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}"


def escape(text: str) -> str:
    """HTML-escape display copy safely."""
    return html.escape(text, quote=True)


def build_hero_html(
    canvas: dict[str, Any],
    banner: dict[str, Any],
    spec: dict[str, Any],
    lang: str,
    bg_uri: str,
) -> str:
    """Build HTML document for the Hero banner layout."""
    width = canvas["width"]
    height = canvas["height"]
    radius = canvas["border_radius"]
    subtitle_size = spec.get("subtitle_size", 18)

    pillar_blocks = []
    for item in spec["pillars"]:
        pillar_blocks.append(
            f"""        <div class="pillar" style="--c: {escape(item['color'])};">
          <div class="p-bar"></div>
          <div>
            <div class="p-title">{escape(item['title'])}</div>
            <div class="p-desc">{escape(item['desc'])}</div>
          </div>
        </div>"""
        )
    pillars_html = "\n".join(pillar_blocks)

    footer_html = '<span class="f-sep">·</span>'.join(
        f"<span>{escape(part)}</span>" for part in spec["footer_items"]
    )

    return f"""<!DOCTYPE html>
<html lang="{escape(lang)}">
<head>
<meta charset="UTF-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: {width}px;
    height: {height}px;
    background: #FFFFFF;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "PingFang SC", "Helvetica Neue", sans-serif;
    color: #0F172A;
    overflow: hidden;
  }}
  .canvas {{
    position: relative;
    width: {width}px;
    height: {height}px;
    border-radius: {radius}px;
    overflow: hidden;
    background-color: #FFFFFF;
    background-image: url("{bg_uri}");
    background-size: {banner['bg_size']};
    background-position: {banner['bg_position']};
    background-repeat: no-repeat;
    border: 1px solid #E2E8F0;
  }}
  .scrim {{
    position: absolute;
    inset: 0;
    background: {banner['scrim']};
    pointer-events: none;
  }}
  .content {{
    position: relative;
    z-index: 2;
    width: 740px;
    height: 100%;
    padding: 46px 24px 36px 56px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .eyebrow {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    width: fit-content;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.13em;
    color: #2563EB;
    background: rgba(37, 99, 235, 0.07);
    border: 1px solid rgba(37, 99, 235, 0.16);
    padding: 5px 12px;
    border-radius: 999px;
    margin-bottom: 18px;
  }}
  .dot {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #2563EB;
  }}
  h1 {{
    font-size: 56px;
    font-weight: 800;
    letter-spacing: -0.035em;
    line-height: 1.05;
    color: #0F172A;
  }}
  h1 span.accent {{
    background: linear-gradient(135deg, #2563EB 0%, #0EA5E9 55%, #6366F1 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }}
  .subtitle {{
    margin-top: 12px;
    font-size: {subtitle_size}px;
    font-weight: 500;
    color: #475569;
    letter-spacing: -0.01em;
  }}
  .pillars {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px 28px;
    margin-top: 32px;
  }}
  .pillar {{
    display: flex;
    align-items: flex-start;
    gap: 12px;
  }}
  .p-bar {{
    width: 3px;
    height: 36px;
    border-radius: 3px;
    background: var(--c);
    flex-shrink: 0;
    margin-top: 3px;
  }}
  .p-title {{
    font-size: 15.5px;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.3;
  }}
  .p-desc {{
    margin-top: 3px;
    font-size: 12.5px;
    color: #64748B;
    line-height: 1.45;
  }}
  .footer {{
    display: flex;
    align-items: center;
    gap: 12px;
    padding-top: 18px;
    border-top: 1px solid #E2E8F0;
    font-family: "SF Mono", "PingFang SC", monospace;
    font-size: 12px;
    font-weight: 500;
    color: #64748B;
  }}
  .f-sep {{ color: #CBD5E1; }}
</style>
</head>
<body>
<div class="canvas">
  <div class="scrim"></div>
  <div class="content">
    <div>
      <div class="eyebrow"><span class="dot"></span>{escape(spec['eyebrow'])}</div>
      <h1>{escape(spec['title_prefix'])}<span class="accent">{escape(spec['title_accent'])}</span></h1>
      <div class="subtitle">{escape(spec['subtitle'])}</div>
      <div class="pillars">
{pillars_html}
      </div>
    </div>
    <div class="footer">{footer_html}</div>
  </div>
</div>
</body>
</html>
"""


def build_workflow_html(
    canvas: dict[str, Any],
    banner: dict[str, Any],
    spec: dict[str, Any],
    lang: str,
    bg_uri: str,
) -> str:
    """Build HTML document for the bright editorial Coding Agent Skill workflow."""
    width = canvas["width"]
    height = canvas["height"]
    radius = canvas["border_radius"]
    content_width = banner.get("content_width", 780)
    title_size = spec.get("title_size", 30)

    step_blocks = []
    total_steps = len(spec["steps"])
    for idx, step in enumerate(spec["steps"]):
        chips_html = "".join(
            f'<span class="chip">{escape(chip)}</span>' for chip in step["chips"]
        )
        connector = '<div class="s-line"></div>' if idx < total_steps - 1 else ""
        step_blocks.append(
            f"""        <div class="step" style="--c: {escape(step['color'])};">
          <div class="s-rail">
            <div class="s-num">{escape(step['num'])}</div>
            {connector}
          </div>
          <div class="s-body">
            <div class="s-left">
              <div class="s-top">
                <span class="s-title">{escape(step['title'])}</span>
                <span class="s-badge">{escape(step['badge'])}</span>
              </div>
              <div class="s-desc">{escape(step['desc'])}</div>
            </div>
            <div class="s-chips">{chips_html}</div>
          </div>
        </div>"""
        )
    steps_html = "\n".join(step_blocks)

    return f"""<!DOCTYPE html>
<html lang="{escape(lang)}">
<head>
<meta charset="UTF-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: {width}px;
    height: {height}px;
    background: #FFFFFF;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "PingFang SC", "Helvetica Neue", sans-serif;
    color: #0F172A;
    overflow: hidden;
  }}
  .canvas {{
    position: relative;
    width: {width}px;
    height: {height}px;
    border-radius: {radius}px;
    overflow: hidden;
    background-color: #FFFFFF;
    background-image: url("{bg_uri}");
    background-size: {banner['bg_size']};
    background-position: {banner['bg_position']};
    background-repeat: no-repeat;
    border: 1px solid #E2E8F0;
  }}
  .scrim {{
    position: absolute;
    inset: 0;
    background: {banner['scrim']};
    pointer-events: none;
  }}
  .content {{
    position: relative;
    z-index: 2;
    width: {content_width}px;
    height: 100%;
    padding: 38px 24px 30px 50px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .eyebrow {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.14em;
    color: #2563EB;
    margin-bottom: 8px;
  }}
  h1 {{
    font-size: {title_size}px;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #0F172A;
    line-height: 1.2;
  }}
  .subtitle {{
    margin-top: 6px;
    font-size: 13.5px;
    color: #64748B;
  }}
  .steps {{
    margin-top: 24px;
    display: flex;
    flex-direction: column;
  }}
  .step {{
    display: flex;
    align-items: stretch;
    gap: 16px;
  }}
  .s-rail {{
    display: flex;
    flex-direction: column;
    align-items: center;
    width: 30px;
    flex-shrink: 0;
    padding-top: 14px;
  }}
  .s-num {{
    width: 28px;
    height: 28px;
    border-radius: 999px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11px;
    font-weight: 700;
    color: var(--c);
    background: color-mix(in srgb, var(--c) 10%, #FFFFFF);
    border: 1px solid color-mix(in srgb, var(--c) 26%, transparent);
    flex-shrink: 0;
  }}
  .s-line {{
    width: 1.5px;
    flex: 1;
    margin: 5px 0 -10px 0;
    background: linear-gradient(180deg, color-mix(in srgb, var(--c) 35%, transparent), #CBD5E1);
  }}
  .s-body {{
    flex: 1;
    min-width: 0;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 14px;
    padding: 17px 0;
    border-top: 1px solid #EDF2F7;
  }}
  .step:last-child .s-body {{
    border-bottom: 1px solid #EDF2F7;
  }}
  .s-left {{
    min-width: 0;
    flex: 1;
  }}
  .s-top {{
    display: flex;
    align-items: center;
    gap: 9px;
  }}
  .s-title {{
    font-size: 15.5px;
    font-weight: 700;
    color: #0F172A;
  }}
  .s-badge {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.5px;
    font-weight: 600;
    color: var(--c);
    background: color-mix(in srgb, var(--c) 10%, transparent);
    padding: 2px 8px;
    border-radius: 999px;
  }}
  .s-desc {{
    margin-top: 5px;
    font-size: 12.2px;
    color: #64748B;
    line-height: 1.45;
  }}
  .s-chips {{
    display: flex;
    flex-wrap: wrap;
    justify-content: flex-end;
    gap: 6px;
    max-width: 340px;
    flex-shrink: 0;
  }}
  .chip {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11px;
    font-weight: 500;
    color: #334155;
    background: rgba(248, 250, 252, 0.94);
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    padding: 3px 8px;
    white-space: nowrap;
  }}
  .footer {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: "SF Mono", "PingFang SC", monospace;
    font-size: 11.5px;
    color: #64748B;
  }}
  .pill {{
    color: #2563EB;
    background: rgba(37, 99, 235, 0.08);
    border: 1px solid rgba(37, 99, 235, 0.18);
    padding: 4px 11px;
    border-radius: 999px;
    font-weight: 600;
    font-size: 11px;
  }}
</style>
</head>
<body>
<div class="canvas">
  <div class="scrim"></div>
  <div class="content">
    <div>
      <div class="eyebrow">{escape(spec['eyebrow'])}</div>
      <h1>{escape(spec['title'])}</h1>
      <div class="subtitle">{escape(spec['subtitle'])}</div>
      <div class="steps">
{steps_html}
      </div>
    </div>
    <div class="footer">
      <span>{escape(spec['footer_left'])}</span>
      <span class="pill">{escape(spec['footer_pill'])}</span>
    </div>
  </div>
</div>
</body>
</html>
"""


def build_pillar_html(
    canvas: dict[str, Any],
    banner: dict[str, Any],
    spec: dict[str, Any],
    lang: str,
    bg_uri: str,
) -> str:
    """Build HTML document for a 3/4/5-row bright editorial Pillar banner."""
    width = canvas["width"]
    height = canvas["height"]
    radius = canvas["border_radius"]
    content_width = banner.get("content_width", 780)
    title_size = spec.get("title_size", 31)
    row_count = len(spec["rows"])

    # Tune row spacing gently for 3-, 4-, or 5-row pillars so every card breathes cleanly.
    if row_count <= 3:
        rows_margin_top = 28
        row_pad_y = 20
        tag_size = 15.5
        desc_size = 12.5
    elif row_count == 5:
        rows_margin_top = 14
        row_pad_y = 9
        tag_size = 14.5
        desc_size = 11.8
    else:
        rows_margin_top = 18
        row_pad_y = 13
        tag_size = 15.0
        desc_size = 12.0

    row_blocks = []
    for row in spec["rows"]:
        chips_html = "".join(
            f'<span class="chip">{escape(chip)}</span>' for chip in row["chips"]
        )
        row_blocks.append(
            f"""        <div class="row" style="--c: {escape(row['color'])};">
          <div class="r-left">
            <div class="r-top">
              <span class="r-dot"></span>
              <span class="r-tag">{escape(row['tag'])}</span>
              <span class="r-cnt">{escape(row['count'])}</span>
            </div>
            <div class="r-desc">{escape(row['desc'])}</div>
          </div>
          <div class="r-chips">{chips_html}</div>
        </div>"""
        )
    rows_html = "\n".join(row_blocks)

    return f"""<!DOCTYPE html>
<html lang="{escape(lang)}">
<head>
<meta charset="UTF-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: {width}px;
    height: {height}px;
    background: #FFFFFF;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "PingFang SC", "Helvetica Neue", sans-serif;
    color: #0F172A;
    overflow: hidden;
  }}
  .canvas {{
    position: relative;
    width: {width}px;
    height: {height}px;
    border-radius: {radius}px;
    overflow: hidden;
    background-color: #FFFFFF;
    background-image: url("{bg_uri}");
    background-size: {banner['bg_size']};
    background-position: {banner['bg_position']};
    background-repeat: no-repeat;
    border: 1px solid #E2E8F0;
  }}
  .scrim {{
    position: absolute;
    inset: 0;
    background: {banner['scrim']};
    pointer-events: none;
  }}
  .content {{
    position: relative;
    z-index: 2;
    width: {content_width}px;
    height: 100%;
    padding: 38px 24px 30px 50px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .eyebrow {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.14em;
    color: #2563EB;
    margin-bottom: 8px;
  }}
  h1 {{
    font-size: {title_size}px;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #0F172A;
    line-height: 1.2;
  }}
  .subtitle {{
    margin-top: 6px;
    font-size: 13.5px;
    color: #64748B;
  }}
  .rows {{
    margin-top: {rows_margin_top}px;
    display: flex;
    flex-direction: column;
  }}
  .row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    padding: {row_pad_y}px 0;
    border-top: 1px solid #EDF2F7;
  }}
  .row:last-child {{
    border-bottom: 1px solid #EDF2F7;
  }}
  .r-left {{
    min-width: 0;
    flex: 1;
  }}
  .r-top {{
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .r-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--c);
    flex-shrink: 0;
  }}
  .r-tag {{
    font-size: {tag_size}px;
    font-weight: 700;
    color: #0F172A;
  }}
  .r-cnt {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11px;
    font-weight: 600;
    color: var(--c);
    background: color-mix(in srgb, var(--c) 10%, transparent);
    padding: 2px 8px;
    border-radius: 999px;
    white-space: nowrap;
  }}
  .r-desc {{
    margin-top: 4px;
    padding-left: 16px;
    font-size: {desc_size}px;
    color: #64748B;
  }}
  .r-chips {{
    display: flex;
    flex-wrap: wrap;
    justify-content: flex-end;
    gap: 6px;
    max-width: 350px;
    flex-shrink: 0;
  }}
  .chip {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11px;
    font-weight: 500;
    color: #334155;
    background: rgba(248, 250, 252, 0.92);
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    padding: 3px 8px;
    white-space: nowrap;
  }}
  .footer {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: "SF Mono", "PingFang SC", monospace;
    font-size: 11.5px;
    color: #64748B;
  }}
  .pill {{
    color: #2563EB;
    background: rgba(37, 99, 235, 0.08);
    border: 1px solid rgba(37, 99, 235, 0.18);
    padding: 4px 11px;
    border-radius: 999px;
    font-weight: 600;
    font-size: 11px;
  }}
</style>
</head>
<body>
<div class="canvas">
  <div class="scrim"></div>
  <div class="content">
    <div>
      <div class="eyebrow">{escape(spec['eyebrow'])}</div>
      <h1>{escape(spec['title'])}</h1>
      <div class="subtitle">{escape(spec['subtitle'])}</div>
      <div class="rows">
{rows_html}
      </div>
    </div>
    <div class="footer">
      <span>{escape(spec['footer_left'])}</span>
      <span class="pill">{escape(spec['footer_pill'])}</span>
    </div>
  </div>
</div>
</body>
</html>
"""


def build_smooth_palette(rgb: Image.Image) -> Image.Image:
    """Build a 256-color palette combining FASTOCTREE colors with a smooth studio-white ramp.

    FASTOCTREE alone can leave 15+ level gaps near pure white (RGB 235..255), causing
    visible transition steps along subtle scrim gradients. Reserving 20 slots for a
    smooth neutral/cool studio-white ramp eliminates those cliffs without dithering speckles.
    """
    base_count = 236
    base = rgb.quantize(colors=base_count, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    base_pal = list(base.getpalette() or [])[: base_count * 3]

    # 20 finely spaced near-white studio ramp colors from cool studio gray to pure white
    ramp_steps = 20
    ramp: list[int] = []
    for idx in range(ramp_steps):
        t = idx / (ramp_steps - 1)
        r = int(round(226 + (255 - 226) * t))
        g = int(round(229 + (255 - 229) * t))
        b = int(round(233 + (255 - 233) * t))
        ramp.extend((r, g, b))

    full_pal = base_pal + ramp
    if len(full_pal) < 256 * 3:
        full_pal.extend([255] * (256 * 3 - len(full_pal)))

    pal_img = Image.new("P", (1, 1))
    pal_img.putpalette(full_pal[: 256 * 3])
    return pal_img


def optimize_png_bytes(png_bytes: bytes, output_path: Path) -> int:
    """Quantize a 2x Retina PNG cleanly without speckle dithering and write to disk."""
    with Image.open(io.BytesIO(png_bytes)) as img:
        if img.mode == "RGBA":
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[3])
            rgb = bg
        else:
            rgb = img.convert("RGB")
        pal_img = build_smooth_palette(rgb)
        quantized = rgb.quantize(palette=pal_img, dither=Image.Dither.NONE)
        quantized.save(output_path, format="PNG", optimize=True, compress_level=9)
    return output_path.stat().st_size


def _discover_chrome_bin() -> str:
    """Discover local Chrome/Chromium executable without external browser drivers."""
    candidates = [
        os.environ.get("CHROME_BIN", "").strip(),
        CHROME_EXECUTABLE,
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
        shutil.which("chromium-browser") or "",
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return cand
    raise FileNotFoundError(
        "Local Chrome/Chromium binary not found (set CHROME_BIN to override)."
    )


def _render_html_to_png_bytes(
    html_doc: str,
    width: int,
    height: int,
    scale: int,
    chrome_bin: str,
) -> bytes:
    """Render an HTML banner via headless Chrome with isolated profile and 1 transient retry."""
    target_w = int(width * scale)
    target_h = int(height * scale)
    with tempfile.TemporaryDirectory(prefix="readme_banner_") as tmpdir:
        tmp = Path(tmpdir)
        html_path = tmp / "banner.html"
        png_path = tmp / "banner.png"
        html_path.write_text(html_doc, encoding="utf-8")

        last_err = ""
        for attempt in range(2):
            profile_dir = tmp / f"chrome-profile-{attempt}"
            if png_path.exists():
                png_path.unlink(missing_ok=True)
            proc = subprocess.run(
                [
                    chrome_bin,
                    "--headless=new",
                    "--disable-gpu",
                    "--no-sandbox",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--use-mock-keychain",
                    "--password-store=basic",
                    "--hide-scrollbars",
                    f"--user-data-dir={profile_dir}",
                    f"--window-size={width},{height}",
                    f"--force-device-scale-factor={scale}",
                    f"--screenshot={png_path}",
                    html_path.resolve().as_uri(),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=60,
                check=False,
            )
            if proc.returncode == 0 and png_path.is_file() and png_path.stat().st_size > 0:
                break
            last_err = (proc.stderr or "").strip()[-400:]
            if attempt == 0:
                time.sleep(0.5)
        else:
            raise RuntimeError(
                f"Headless Chrome failed to render banner after retry: {last_err or 'empty output'}"
            )

        with Image.open(png_path) as img:
            if img.size != (target_w, target_h) and img.width >= target_w and img.height >= target_h:
                cropped = img.crop((0, 0, target_w, target_h))
                buf = io.BytesIO()
                cropped.save(buf, format="PNG")
                return buf.getvalue()
        return png_path.read_bytes()


def render_banners(config_path: Path, only_ids: set[str] | None = None) -> list[tuple[str, int]]:
    """Render all configured banners (or a filtered subset) into picture/banners/."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    canvas = config["canvas"]
    width = canvas["width"]
    height = canvas["height"]
    scale = canvas.get("device_scale_factor", 2)

    BANNERS_DIR.mkdir(parents=True, exist_ok=True)
    rendered: list[tuple[str, int]] = []

    builders = {
        "hero": build_hero_html,
        "workflow": build_workflow_html,
        "pillar": build_pillar_html,
    }

    selected = [
        banner
        for banner in config["banners"]
        if only_ids is None or banner["id"] in only_ids
    ]
    if not selected:
        raise ValueError(f"No matching banner IDs found for filter: {sorted(only_ids or [])}")

    for banner in selected:
        raw_path = RAW_DIR / banner["raw_bg"]
        if not raw_path.is_file():
            raise FileNotFoundError(f"Missing raw backdrop: {raw_path}")

    chrome_bin = _discover_chrome_bin()
    for banner in selected:
        raw_path = RAW_DIR / banner["raw_bg"]
        bg_uri = encode_backdrop_data_uri(raw_path)
        builder = builders[banner["layout"]]

        for lang in ("zh", "en"):
            spec = banner[lang]
            html_doc = builder(canvas, banner, spec, lang, bg_uri)
            raw_png = _render_html_to_png_bytes(html_doc, width, height, scale, chrome_bin)
            out_path = BANNERS_DIR / spec["output"]
            size = optimize_png_bytes(raw_png, out_path)
            rendered.append((spec["output"], size))

    return rendered


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Render AI-Compass bilingual README banners."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to readme_banners_config.json",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Optional banner IDs to render (e.g. hero pillar-01-models).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    only_ids = set(args.only) if args.only else None
    rendered = render_banners(args.config, only_ids=only_ids)

    zh_total = sum(sz for name, sz in rendered if name.endswith("-zh.png"))
    en_total = sum(sz for name, sz in rendered if name.endswith("-en.png"))
    for name, sz in rendered:
        print(f"  {name:32s} {sz / 1024:7.1f} KB")
    print(f"Rendered {len(rendered)} PNGs | ZH: {zh_total / 1024 / 1024:.2f} MB | EN: {en_total / 1024 / 1024:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
