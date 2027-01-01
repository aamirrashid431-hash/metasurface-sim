#!/usr/bin/env python3
"""Enterprise User Manual Compiler for metasurface-sim.

Compiles the modular chapters in ``docs/manual/01_*.md`` .. ``08_*.md`` into:
  1. ``docs/USER_MANUAL.md`` — unified GitHub-ready Markdown with full TOC
     and verified relative figure links (``assets/demos/...``).
  2. ``docs/USER_MANUAL.html`` — self-contained, offline-capable interactive
     HTML5 enterprise documentation with sidebar navigation, live full-text
     search, light/dark themes, KaTeX math rendering, Mermaid architecture
     diagrams, copyable code blocks, lightbox figure zoom, base64-embedded
     300-DPI IEEE figures, and print-to-PDF CSS.

Usage
-----
    python docs/build_manual.py
    python docs/build_manual.py --artifact-copy /path/to/metasurface_sim_user_manual.html
"""

from __future__ import annotations

import argparse
import base64
import html
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from markdown_it import MarkdownIt

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
MANUAL_DIR = DOCS_DIR / "manual"
OUT_MD = DOCS_DIR / "USER_MANUAL.md"
OUT_HTML = DOCS_DIR / "USER_MANUAL.html"

VERSION = "1.1.0"


def slugify_github(text: str) -> str:
    """Generate a GitHub-compatible Markdown heading anchor slug."""
    # Strip inline markdown formatting / backticks / HTML tags
    clean = re.sub(r"<[^>]+>", "", text)
    clean = re.sub(r"[`*_~]", "", clean)
    clean = clean.strip().lower()
    # Keep alphanumerics, spaces, hyphens
    clean = re.sub(r"[^\w\s-]", "", clean)
    clean = re.sub(r"\s+", "-", clean)
    clean = re.sub(r"-{2,}", "-", clean).strip("-")
    return clean or "section"


def load_chapters() -> list[tuple[Path, str]]:
    """Load all numbered chapter markdown files in sorted order."""
    files = sorted(MANUAL_DIR.glob("[0-9][0-9]_*.md"))
    if not files:
        raise FileNotFoundError(f"No chapter markdown files found in {MANUAL_DIR}")
    return [(p, p.read_text(encoding="utf-8").strip()) for p in files]


def extract_toc_entries(chapters: list[tuple[Path, str]]) -> list[dict[str, Any]]:
    """Extract H1 and H2 headings from chapters outside fenced code blocks."""
    entries: list[dict[str, Any]] = []
    seen_slugs: dict[str, int] = {}

    for path, content in chapters:
        in_fence = False
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            m = re.match(r"^(#{1,3})\s+(.+?)\s*$", line)
            if not m:
                continue
            level = len(m.group(1))
            title = m.group(2).strip()
            base_slug = slugify_github(title)
            count = seen_slugs.get(base_slug, 0)
            seen_slugs[base_slug] = count + 1
            slug = base_slug if count == 0 else f"{base_slug}-{count}"
            entries.append(
                {
                    "level": level,
                    "title": title,
                    "slug": slug,
                    "file": path.name,
                }
            )
    return entries


def build_unified_markdown(chapters: list[tuple[Path, str]]) -> str:
    """Compile all chapters into a single unified GitHub-ready USER_MANUAL.md."""
    toc_entries = extract_toc_entries(chapters)
    build_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    toc_lines: list[str] = ["## Table of Contents", ""]
    for item in toc_entries:
        if item["level"] == 1:
            toc_lines.append(f"- **[{item['title']}](#{item['slug']})**")
        elif item["level"] == 2:
            toc_lines.append(f"  - [{item['title']}](#{item['slug']})")

    header = f"""# `metasurface-sim` v{VERSION} — Enterprise Technical Reference & User Manual

> **Hybrid Full-Wave Python Electromagnetic Simulator for Periodic Microwave & Terahertz Metasurfaces**
> **Version:** `v{VERSION}` | **Time-Harmonic Convention:** $e^{{+j\\omega t}}$ | **Build Date:** `{build_date}`
> **Solvers:** Conformal Periodic RWG EFIE-MoM · Aperture MFIE-MoM · 2D Anisotropic Li-RCWA · 3D Volumetric NGSolve $H(\\text{{curl}})$ FEM
> **Interactive HTML Edition:** Open [`docs/USER_MANUAL.html`](USER_MANUAL.html) in any browser for sidebar navigation, full-text search, KaTeX math rendering, interactive Mermaid diagrams, and offline embedded figures.

---

"""
    body_parts: list[str] = []
    for _, content in chapters:
        # Rewrite chapter-local ../assets/demos/ -> assets/demos/ for docs/USER_MANUAL.md
        fixed = content.replace("](../assets/demos/", "](assets/demos/")
        body_parts.append(fixed)

    unified = header + "\n".join(toc_lines) + "\n\n---\n\n" + "\n\n---\n\n".join(body_parts) + "\n"
    return unified


class _MathAndCodeProtector:
    """Protect fenced code blocks, inline code, and LaTeX math from Markdown mangling."""

    def __init__(self) -> None:
        self.blocks: dict[str, str] = {}
        self._counter = 0

    def _stash(self, payload: str, kind: str = "INLINE") -> str:
        key = f"@@MSIM{kind}{self._counter}@@"
        self._counter += 1
        self.blocks[key] = payload
        return key

    def protect(self, md_text: str) -> str:
        lines = md_text.splitlines(keepends=True)
        out: list[str] = []
        in_fence = False
        fence_lang = ""
        fence_buf: list[str] = []
        in_display_math = False
        math_buf: list[str] = []

        for line in lines:
            stripped = line.strip()

            # Handle fenced code blocks
            if not in_display_math and stripped.startswith("```"):
                if not in_fence:
                    in_fence = True
                    fence_lang = stripped[3:].strip().lower()
                    fence_buf = []
                else:
                    code_body = "".join(fence_buf)
                    if fence_lang == "mermaid":
                        rendered = (
                            '<div class="mermaid-wrapper">'
                            '<div class="mermaid">\n'
                            f"{html.escape(code_body, quote=False)}"
                            "</div></div>"
                        )
                        out.append("\n" + self._stash(rendered, "BLOCK") + "\n")
                    else:
                        lang_label = html.escape(fence_lang or "text")
                        rendered = (
                            '<div class="code-block">'
                            f'<div class="code-header"><span class="code-lang">{lang_label}</span>'
                            '<button class="copy-btn" type="button" onclick="copyCode(this)">Copy</button></div>'
                            f'<pre><code class="language-{lang_label}">{html.escape(code_body)}</code></pre>'
                            "</div>"
                        )
                        out.append("\n" + self._stash(rendered, "BLOCK") + "\n")
                    in_fence = False
                    fence_lang = ""
                    fence_buf = []
                continue

            if in_fence:
                fence_buf.append(line)
                continue

            # Handle multi-line display math $$ ... $$
            if stripped == "$$":
                if not in_display_math:
                    in_display_math = True
                    math_buf = []
                else:
                    expr = "".join(math_buf).strip()
                    rendered = f'<div class="math-display">$$\n{html.escape(expr, quote=False)}\n$$</div>'
                    out.append("\n" + self._stash(rendered, "BLOCK") + "\n")
                    in_display_math = False
                    math_buf = []
                continue

            if in_display_math:
                math_buf.append(line)
                continue

            # Single-line display math $$ ... $$
            if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
                expr = stripped[2:-2].strip()
                rendered = f'<div class="math-display">$$\n{html.escape(expr, quote=False)}\n$$</div>'
                out.append("\n" + self._stash(rendered, "BLOCK") + "\n")
                continue

            # Protect inline code spans first, then inline $...$ math
            out.append(self._protect_inline(line))

        return "".join(out)

    def _protect_inline(self, line: str) -> str:
        # 1. Stash inline backtick spans so `$` inside code is untouched
        inline_codes: dict[str, str] = {}

        def _repl_code(m: re.Match[str]) -> str:
            token = f"@@MSIMCODE{len(inline_codes)}@@"
            inline_codes[token] = m.group(0)
            return token

        line = re.sub(r"`[^`\n]+`", _repl_code, line)

        # 2. Stash inline LaTeX math $...$ (avoid matching escaped \$ or empty $$)
        def _repl_math(m: re.Match[str]) -> str:
            expr = m.group(1)
            return self._stash(
                f'<span class="math-inline">${html.escape(expr, quote=False)}$</span>',
                "MATH",
            )

        line = re.sub(r"(?<!\\)\$(?!\$)([^$\n]+?)(?<!\\)\$", _repl_math, line)

        # 3. Restore inline code spans so MarkdownIt renders them as <code>...</code>
        for token, orig in inline_codes.items():
            line = line.replace(token, orig)
        return line

    def restore(self, html_text: str) -> str:
        # Unwrap <p>@@MSIMBLOCKn@@</p> so block elements stay valid HTML5
        html_text = re.sub(r"<p>(@@MSIMBLOCK\d+@@)</p>", r"\1", html_text)
        for key, payload in self.blocks.items():
            html_text = html_text.replace(key, payload)
        return html_text


def _inline_images_and_figures(html_text: str) -> tuple[str, int]:
    """Convert relative PNG <img> tags into base64-embedded lightbox <figure> blocks."""
    embedded_count = 0

    def _repl(m: re.Match[str]) -> str:
        nonlocal embedded_count
        src = m.group("src")
        alt = m.group("alt") or ""
        # Resolve relative to docs/
        rel = src.replace("../assets/", "assets/")
        img_path = (DOCS_DIR / rel).resolve()
        if not img_path.exists():
            raise FileNotFoundError(f"Referenced figure not found on disk: {src} -> {img_path}")
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        ext = img_path.suffix.lstrip(".").lower() or "png"
        mime = "image/png" if ext == "png" else f"image/{ext}"
        embedded_count += 1
        safe_alt = html.escape(alt)
        return (
            '<figure class="manual-figure">'
            f'<img src="data:{mime};base64,{b64}" alt="{safe_alt}" loading="lazy" onclick="openLightbox(this)" />'
            f'<figcaption>{safe_alt} <span class="zoom-hint">(click to zoom)</span></figcaption>'
            "</figure>"
        )

    # Match <p><img src="..." alt="..." ...></p> or standalone <img ...>
    pattern = re.compile(
        r'(?:<p>)?<img\s+[^>]*?src="(?P<src>[^"]+)"[^>]*?alt="(?P<alt>[^"]*)"[^>]*?/?>\s*(?:</p>)?',
        re.IGNORECASE,
    )
    html_text = pattern.sub(_repl, html_text)

    # Also handle alt before src if MarkdownIt emits that order
    pattern_alt_first = re.compile(
        r'(?:<p>)?<img\s+[^>]*?alt="(?P<alt>[^"]*)"[^>]*?src="(?P<src>[^"]+)"[^>]*?/?>\s*(?:</p>)?',
        re.IGNORECASE,
    )
    html_text = pattern_alt_first.sub(_repl, html_text)
    return html_text, embedded_count


def _inject_heading_ids(html_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Attach unique deterministic IDs to H1–H3 tags and return TOC metadata."""
    toc: list[dict[str, Any]] = []
    seen: dict[str, int] = {}

    def _repl(m: re.Match[str]) -> str:
        level = int(m.group(1))
        inner = m.group(2)
        plain = re.sub(r"<[^>]+>", "", inner)
        plain_unescaped = html.unescape(plain).strip()
        base = slugify_github(plain_unescaped)
        count = seen.get(base, 0)
        seen[base] = count + 1
        slug = base if count == 0 else f"{base}-{count}"
        toc.append({"level": level, "title": plain_unescaped, "slug": slug})
        return f'<h{level} id="{slug}">{inner}<a class="anchor-link" href="#{slug}" aria-label="Link to section">#</a></h{level}>'

    updated = re.sub(r"<h([1-3])>(.*?)</h\1>", _repl, html_text, flags=re.DOTALL)
    return updated, toc


def _wrap_tables(html_text: str) -> str:
    """Wrap HTML tables in horizontally scrollable containers."""
    html_text = html_text.replace("<table>", '<div class="table-wrap"><table>')
    html_text = html_text.replace("</table>", "</table></div>")
    return html_text


def _build_sidebar_nav(toc: list[dict[str, Any]]) -> str:
    """Render collapsible hierarchical HTML sidebar navigation from H1/H2 entries."""
    parts: list[str] = []
    current_open = False
    for item in toc:
        if item["level"] == 1:
            if current_open:
                parts.append("</ul></details>")
            title_esc = html.escape(item["title"])
            parts.append(
                f'<details class="nav-chapter" open>'
                f'<summary><a class="nav-h1" href="#{item["slug"]}" data-slug="{item["slug"]}">{title_esc}</a></summary>'
                f'<ul class="nav-sublist">'
            )
            current_open = True
        elif item["level"] == 2 and current_open:
            title_esc = html.escape(item["title"])
            parts.append(
                f'<li><a class="nav-h2" href="#{item["slug"]}" data-slug="{item["slug"]}">{title_esc}</a></li>'
            )
    if current_open:
        parts.append("</ul></details>")
    return "\n".join(parts)


def build_interactive_html(chapters: list[tuple[Path, str]]) -> tuple[str, int]:
    """Build self-contained enterprise HTML5 documentation."""
    md = MarkdownIt("commonmark", {"html": True, "typographer": False}).enable(
        ["table", "strikethrough"]
    )
    protector = _MathAndCodeProtector()

    chapter_sections: list[str] = []
    for idx, (path, content) in enumerate(chapters, start=1):
        fixed = content.replace("](../assets/demos/", "](assets/demos/")
        protected = protector.protect(fixed)
        rendered = md.render(protected)
        rendered = protector.restore(rendered)
        chapter_sections.append(
            f'<section class="chapter-section" id="chapter-{idx}" data-chapter="{idx}" data-source="{html.escape(path.name)}">\n'
            f"{rendered}\n"
            "</section>"
        )

    body_html = "\n".join(chapter_sections)
    body_html, embedded_count = _inline_images_and_figures(body_html)
    body_html, toc = _inject_heading_ids(body_html)
    body_html = _wrap_tables(body_html)
    sidebar_html = _build_sidebar_nav(toc)
    build_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    html_doc = f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>metasurface-sim v{VERSION} — Enterprise Technical Reference &amp; User Manual</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous" />
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js" crossorigin="anonymous"></script>
  <style>
    :root {{
      --bg: #f8fafc;
      --surface: #ffffff;
      --surface-alt: #f1f5f9;
      --border: #e2e8f0;
      --text: #0f172a;
      --text-muted: #475569;
      --accent: #1d4ed8;
      --accent-soft: #eff6ff;
      --accent-border: #bfdbfe;
      --code-bg: #0f172a;
      --code-text: #e2e8f0;
      --inline-code-bg: #eef2ff;
      --inline-code-text: #1e3a8a;
      --shadow: 0 4px 20px rgba(15, 23, 42, 0.06);
      --sidebar-width: 310px;
    }}
    [data-theme="dark"] {{
      --bg: #0b1120;
      --surface: #111827;
      --surface-alt: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --text-muted: #94a3b8;
      --accent: #60a5fa;
      --accent-soft: rgba(59, 130, 246, 0.14);
      --accent-border: #1d4ed8;
      --code-bg: #020617;
      --code-text: #e2e8f0;
      --inline-code-bg: #1e293b;
      --inline-code-text: #93c5fd;
      --shadow: 0 6px 24px rgba(0, 0, 0, 0.45);
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, "Helvetica Neue", Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.68;
      font-size: 15.5px;
    }}
    #reading-progress {{
      position: fixed;
      top: 0; left: 0;
      height: 3px;
      width: 0%;
      background: linear-gradient(90deg, #1d4ed8, #0ea5e9, #10b981);
      z-index: 1000;
      transition: width 0.08s linear;
    }}
    .layout {{
      display: flex;
      min-height: 100vh;
    }}
    /* Sidebar */
    .sidebar {{
      width: var(--sidebar-width);
      flex-shrink: 0;
      position: sticky;
      top: 0;
      height: 100vh;
      overflow-y: auto;
      background: var(--surface);
      border-right: 1px solid var(--border);
      padding: 20px 16px 32px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }}
    .brand {{
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
    }}
    .brand-title {{
      font-size: 1.15rem;
      font-weight: 800;
      letter-spacing: -0.02em;
      color: var(--text);
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .badge {{
      display: inline-block;
      font-size: 0.7rem;
      font-weight: 700;
      padding: 2px 7px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent);
      border: 1px solid var(--accent-border);
      vertical-align: middle;
    }}
    .brand-sub {{
      font-size: 0.78rem;
      color: var(--text-muted);
      margin-top: 4px;
    }}
    .toolbar {{
      display: flex;
      gap: 6px;
    }}
    .tool-btn {{
      flex: 1;
      border: 1px solid var(--border);
      background: var(--surface-alt);
      color: var(--text);
      border-radius: 7px;
      padding: 6px 8px;
      font-size: 0.76rem;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
    }}
    .tool-btn:hover {{
      border-color: var(--accent);
      color: var(--accent);
    }}
    .search-box {{
      position: relative;
    }}
    .search-box input {{
      width: 100%;
      padding: 8px 10px 8px 30px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--surface-alt);
      color: var(--text);
      font-size: 0.84rem;
      outline: none;
    }}
    .search-box input:focus {{
      border-color: var(--accent);
      background: var(--surface);
      box-shadow: 0 0 0 3px var(--accent-soft);
    }}
    .search-icon {{
      position: absolute;
      left: 10px;
      top: 50%;
      transform: translateY(-50%);
      font-size: 0.85rem;
      color: var(--text-muted);
      pointer-events: none;
    }}
    #search-results {{
      display: none;
      max-height: 280px;
      overflow-y: auto;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--surface);
      box-shadow: var(--shadow);
      padding: 6px;
    }}
    .search-hit {{
      display: block;
      padding: 7px 9px;
      border-radius: 6px;
      text-decoration: none;
      color: var(--text);
      font-size: 0.8rem;
      border-bottom: 1px solid var(--border);
    }}
    .search-hit:last-child {{ border-bottom: none; }}
    .search-hit:hover {{ background: var(--accent-soft); }}
    .search-hit strong {{ display: block; color: var(--accent); margin-bottom: 2px; }}
    .search-hit span {{ color: var(--text-muted); font-size: 0.74rem; }}
    .nav-tree {{
      display: flex;
      flex-direction: column;
      gap: 6px;
    }}
    .nav-chapter summary {{
      cursor: pointer;
      list-style: none;
      font-size: 0.83rem;
      font-weight: 700;
      padding: 5px 6px;
      border-radius: 6px;
      display: flex;
      align-items: flex-start;
      gap: 6px;
    }}
    .nav-chapter summary::before {{
      content: "▸";
      font-size: 0.75rem;
      color: var(--text-muted);
      margin-top: 2px;
      transition: transform 0.15s;
    }}
    .nav-chapter[open] summary::before {{ transform: rotate(90deg); }}
    .nav-chapter summary:hover {{ background: var(--surface-alt); }}
    .nav-h1 {{
      text-decoration: none;
      color: var(--text);
    }}
    .nav-sublist {{
      list-style: none;
      margin: 2px 0 6px 14px;
      padding: 0 0 0 10px;
      border-left: 1px solid var(--border);
    }}
    .nav-h2 {{
      display: block;
      padding: 3.5px 8px;
      border-radius: 5px;
      font-size: 0.78rem;
      color: var(--text-muted);
      text-decoration: none;
      transition: all 0.12s;
    }}
    .nav-h2:hover, .nav-h2.active, .nav-h1.active {{
      color: var(--accent);
      background: var(--accent-soft);
      font-weight: 600;
    }}
    /* Main content */
    .main {{
      flex: 1;
      min-width: 0;
      padding: 36px 48px 80px;
      max-width: 1080px;
      margin: 0 auto;
    }}
    .hero {{
      background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 58%, #0369a1 100%);
      color: #f8fafc;
      border-radius: 16px;
      padding: 36px 40px;
      margin-bottom: 36px;
      box-shadow: 0 14px 36px rgba(15, 23, 42, 0.18);
    }}
    .hero-kicker {{
      font-size: 0.78rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.1em;
      color: #93c5fd;
      margin-bottom: 8px;
    }}
    .hero h1 {{
      margin: 0 0 10px;
      font-size: 2.15rem;
      line-height: 1.2;
      color: #ffffff;
      border: none;
      padding: 0;
    }}
    .hero p {{
      margin: 0 0 18px;
      color: #dbeafe;
      font-size: 1rem;
      max-width: 780px;
    }}
    .hero-pills {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }}
    .pill {{
      background: rgba(255, 255, 255, 0.14);
      border: 1px solid rgba(255, 255, 255, 0.24);
      color: #f8fafc;
      padding: 4px 11px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
    }}
    .chapter-section {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 34px 38px;
      margin-bottom: 28px;
      box-shadow: var(--shadow);
    }}
    h1, h2, h3 {{
      scroll-margin-top: 24px;
      letter-spacing: -0.015em;
    }}
    .chapter-section h1 {{
      font-size: 1.72rem;
      margin-top: 0;
      padding-bottom: 12px;
      border-bottom: 2px solid var(--accent-border);
      color: var(--text);
    }}
    .chapter-section h2 {{
      font-size: 1.32rem;
      margin-top: 2rem;
      padding-bottom: 6px;
      border-bottom: 1px solid var(--border);
      color: var(--text);
    }}
    .chapter-section h3 {{
      font-size: 1.08rem;
      margin-top: 1.45rem;
      color: var(--accent);
    }}
    .anchor-link {{
      margin-left: 8px;
      opacity: 0;
      text-decoration: none;
      color: var(--text-muted);
      font-weight: 400;
      font-size: 0.85em;
      transition: opacity 0.15s;
    }}
    h1:hover .anchor-link, h2:hover .anchor-link, h3:hover .anchor-link {{ opacity: 0.7; }}
    a {{ color: var(--accent); }}
    p code, li code, td code, blockquote code {{
      background: var(--inline-code-bg);
      color: var(--inline-code-text);
      padding: 1.5px 5.5px;
      border-radius: 5px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 0.87em;
    }}
    .code-block {{
      margin: 18px 0;
      border-radius: 10px;
      overflow: hidden;
      border: 1px solid #1e293b;
      background: var(--code-bg);
    }}
    .code-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 6px 14px;
      background: #1e293b;
      color: #94a3b8;
      font-size: 0.74rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}
    .copy-btn {{
      background: #334155;
      color: #f8fafc;
      border: none;
      border-radius: 5px;
      padding: 3px 9px;
      font-size: 0.72rem;
      cursor: pointer;
      font-weight: 600;
    }}
    .copy-btn:hover {{ background: #475569; }}
    .code-block pre {{
      margin: 0;
      padding: 14px 16px;
      overflow-x: auto;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 0.84rem;
      line-height: 1.55;
      color: var(--code-text);
    }}
    .table-wrap {{
      overflow-x: auto;
      margin: 18px 0;
      border: 1px solid var(--border);
      border-radius: 10px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.88rem;
    }}
    th {{
      background: var(--surface-alt);
      color: var(--text);
      text-align: left;
      padding: 10px 13px;
      font-weight: 700;
      border-bottom: 2px solid var(--border);
      white-space: nowrap;
    }}
    td {{
      padding: 9px 13px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }}
    tr:last-child td {{ border-bottom: none; }}
    tr:hover td {{ background: var(--accent-soft); }}
    blockquote {{
      margin: 18px 0;
      padding: 12px 18px;
      border-left: 4px solid var(--accent);
      background: var(--accent-soft);
      border-radius: 0 8px 8px 0;
      color: var(--text);
    }}
    blockquote p {{ margin: 4px 0; }}
    .math-display {{
      overflow-x: auto;
      margin: 16px 0;
      padding: 10px 14px;
      background: var(--surface-alt);
      border-radius: 8px;
      border: 1px solid var(--border);
      text-align: center;
    }}
    .mermaid-wrapper {{
      margin: 20px 0;
      padding: 16px;
      background: #ffffff;
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow-x: auto;
      text-align: center;
    }}
    .manual-figure {{
      margin: 22px 0;
      padding: 14px;
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 12px;
      text-align: center;
    }}
    .manual-figure img {{
      max-width: 100%;
      height: auto;
      border-radius: 6px;
      background: #ffffff;
      cursor: zoom-in;
      box-shadow: 0 2px 10px rgba(15, 23, 42, 0.08);
    }}
    .manual-figure figcaption {{
      margin-top: 10px;
      font-size: 0.84rem;
      color: var(--text-muted);
      font-weight: 500;
    }}
    .zoom-hint {{
      font-size: 0.76rem;
      color: var(--accent);
      font-style: italic;
    }}
    hr {{
      border: none;
      border-top: 1px solid var(--border);
      margin: 26px 0;
    }}
    .footer {{
      text-align: center;
      color: var(--text-muted);
      font-size: 0.82rem;
      margin-top: 32px;
      padding-top: 18px;
      border-top: 1px solid var(--border);
    }}
    /* Lightbox modal */
    #lightbox {{
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(2, 6, 23, 0.88);
      z-index: 2000;
      align-items: center;
      justify-content: center;
      flex-direction: column;
      padding: 24px;
      cursor: zoom-out;
    }}
    #lightbox.open {{ display: flex; }}
    #lightbox img {{
      max-width: 95vw;
      max-height: 85vh;
      border-radius: 8px;
      background: #ffffff;
      box-shadow: 0 20px 60px rgba(0, 0, 0, 0.5);
    }}
    #lightbox-caption {{
      margin-top: 12px;
      color: #e2e8f0;
      font-size: 0.92rem;
      text-align: center;
      max-width: 85vw;
    }}
    /* Responsive */
    @media (max-width: 980px) {{
      .layout {{ flex-direction: column; }}
      .sidebar {{
        position: relative;
        width: 100%;
        height: auto;
        border-right: none;
        border-bottom: 1px solid var(--border);
      }}
      .main {{ padding: 20px 18px 56px; }}
      .chapter-section {{ padding: 22px 20px; }}
    }}
    /* Print / PDF styling */
    @media print {{
      #reading-progress, .sidebar, .toolbar, .copy-btn, .anchor-link, .zoom-hint, #lightbox {{
        display: none !important;
      }}
      body {{ background: #ffffff; color: #000000; font-size: 11pt; }}
      .main {{ max-width: 100%; padding: 0; }}
      .hero {{ box-shadow: none; break-after: avoid; }}
      .chapter-section {{
        box-shadow: none;
        border: none;
        padding: 0;
        break-before: page;
      }}
      .chapter-section:first-of-type {{ break-before: auto; }}
      .manual-figure, .table-wrap, .code-block, .math-display {{ break-inside: avoid; }}
    }}
  </style>
</head>
<body>
  <div id="reading-progress"></div>
  <div class="layout">
    <aside class="sidebar">
      <div class="brand">
        <div class="brand-title">metasurface-sim <span class="badge">v{VERSION}</span></div>
        <div class="brand-sub">Enterprise Technical Reference &amp; User Manual</div>
      </div>
      <div class="toolbar">
        <button class="tool-btn" type="button" onclick="toggleTheme()" title="Toggle Light/Dark Theme">◐ Theme</button>
        <button class="tool-btn" type="button" onclick="toggleAllChapters()" title="Expand or Collapse TOC">☰ TOC</button>
        <button class="tool-btn" type="button" onclick="window.print()" title="Print or Save as PDF">⎙ PDF</button>
      </div>
      <div class="search-box">
        <span class="search-icon">⌕</span>
        <input id="search-input" type="search" placeholder="Search manual (press /)..." autocomplete="off" />
      </div>
      <div id="search-results"></div>
      <nav class="nav-tree" aria-label="Manual Table of Contents">
        {sidebar_html}
      </nav>
    </aside>

    <main class="main">
      <header class="hero">
        <div class="hero-kicker">Production Technical Documentation · Build {build_date}</div>
        <h1>metasurface-sim v{VERSION} User Manual</h1>
        <p>
          Complete electromagnetic theory, mathematical formulations, numerical validation benchmarks,
          worked microwave &amp; THz case studies, CAD/image-to-simulation workflows, and API/CLI
          reference for independent full-wave verification of periodic metasurfaces.
        </p>
        <div class="hero-pills">
          <span class="pill">Convention: exp(+jωt)</span>
          <span class="pill">Conformal RWG EFIE-MoM</span>
          <span class="pill">2D Anisotropic Li-RCWA</span>
          <span class="pill">3D NGSolve H(curl) FEM</span>
          <span class="pill">6 Verified Live Demos</span>
          <span class="pill">{embedded_count} Embedded 300-DPI IEEE Figures</span>
        </div>
      </header>

      {body_html}

      <footer class="footer">
        <strong>metasurface-sim v{VERSION}</strong> · MIT License · Generated from modular documentation sources in <code>docs/manual/</code> on {build_date}.
      </footer>
    </main>
  </div>

  <div id="lightbox" onclick="closeLightbox()">
    <img id="lightbox-img" src="" alt="" />
    <div id="lightbox-caption"></div>
  </div>

  <script>
    // Theme toggle
    function toggleTheme() {{
      const root = document.documentElement;
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try {{ localStorage.setItem("msim-theme", next); }} catch (e) {{}}
    }}
    try {{
      const saved = localStorage.getItem("msim-theme");
      if (saved === "dark" || saved === "light") {{
        document.documentElement.setAttribute("data-theme", saved);
      }}
    }} catch (e) {{}}

    // Expand / Collapse all sidebar chapters
    let tocExpanded = true;
    function toggleAllChapters() {{
      tocExpanded = !tocExpanded;
      document.querySelectorAll(".nav-chapter").forEach(d => d.open = tocExpanded);
    }}

    // Copy code button
    function copyCode(btn) {{
      const code = btn.closest(".code-block").querySelector("code").innerText;
      navigator.clipboard.writeText(code).then(() => {{
        const orig = btn.textContent;
        btn.textContent = "Copied!";
        setTimeout(() => btn.textContent = orig, 1400);
      }}).catch(() => {{}});
    }}

    // Lightbox modal
    function openLightbox(img) {{
      document.getElementById("lightbox-img").src = img.src;
      document.getElementById("lightbox-caption").textContent = img.alt || "";
      document.getElementById("lightbox").classList.add("open");
    }}
    function closeLightbox() {{
      document.getElementById("lightbox").classList.remove("open");
    }}
    document.addEventListener("keydown", (e) => {{
      if (e.key === "Escape") closeLightbox();
      if (e.key === "/" && document.activeElement.tagName !== "INPUT") {{
        e.preventDefault();
        document.getElementById("search-input").focus();
      }}
    }});

    // Reading progress bar
    window.addEventListener("scroll", () => {{
      const h = document.documentElement;
      const pct = (h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight)) * 100;
      document.getElementById("reading-progress").style.width = pct.toFixed(1) + "%";
    }}, {{ passive: true }});

    // Scroll-spy active section highlighting
    const navLinks = Array.from(document.querySelectorAll(".nav-h1, .nav-h2"));
    const headings = Array.from(document.querySelectorAll(".chapter-section h1, .chapter-section h2"));
    if ("IntersectionObserver" in window) {{
      const observer = new IntersectionObserver((entries) => {{
        for (const entry of entries) {{
          if (entry.isIntersecting) {{
            const id = entry.target.id;
            navLinks.forEach(a => a.classList.toggle("active", a.getAttribute("data-slug") === id));
          }}
        }}
      }}, {{ rootMargin: "0px 0px -75% 0px", threshold: 0.05 }});
      headings.forEach(h => observer.observe(h));
    }}

    // Instant client-side search across all sections
    const searchIndex = headings.map((h, i) => {{
      let text = "";
      let el = h.nextElementSibling;
      while (el && !["H1", "H2"].includes(el.tagName)) {{
        text += " " + (el.innerText || "");
        el = el.nextElementSibling;
      }}
      return {{
        id: h.id,
        title: h.innerText.replace(/#$/, "").trim(),
        body: text.replace(/\\s+/g, " ").trim()
      }};
    }});
    const searchInput = document.getElementById("search-input");
    const searchResults = document.getElementById("search-results");
    searchInput.addEventListener("input", () => {{
      const q = searchInput.value.trim().toLowerCase();
      if (q.length < 2) {{
        searchResults.style.display = "none";
        searchResults.innerHTML = "";
        return;
      }}
      const hits = [];
      for (const item of searchIndex) {{
        const hay = (item.title + " " + item.body).toLowerCase();
        const pos = hay.indexOf(q);
        if (pos !== -1) {{
          const start = Math.max(0, pos - item.title.length - 40);
          const snippet = item.body.slice(Math.max(0, start), Math.max(0, start) + 115);
          hits.push({{ ...item, snippet }});
        }}
        if (hits.length >= 12) break;
      }}
      if (hits.length === 0) {{
        searchResults.innerHTML = '<div class="search-hit"><span>No matching sections found.</span></div>';
      }} else {{
        searchResults.innerHTML = hits.map(h =>
          `<a class="search-hit" href="#${{h.id}}" onclick="document.getElementById('search-results').style.display='none'">` +
          `<strong>${{h.title}}</strong><span>${{h.snippet}}…</span></a>`
        ).join("");
      }}
      searchResults.style.display = "block";
    }});

    // Render KaTeX & Mermaid once deferred scripts finish loading
    window.addEventListener("DOMContentLoaded", () => {{
      const tryRender = () => {{
        if (typeof renderMathInElement === "function") {{
          renderMathInElement(document.body, {{
            delimiters: [
              {{ left: "$$", right: "$$", display: true }},
              {{ left: "$", right: "$", display: false }},
              {{ left: "\\\\[", right: "\\\\]", display: true }},
              {{ left: "\\\\(", right: "\\\\)", display: false }}
            ],
            throwOnError: false
          }});
        }}
        if (typeof mermaid !== "undefined") {{
          mermaid.initialize({{ startOnLoad: false, theme: "default", securityLevel: "loose" }});
          mermaid.run({{ querySelector: ".mermaid" }});
        }}
      }};
      setTimeout(tryRender, 80);
    }});
  </script>
</body>
</html>
"""
    return html_doc, embedded_count


def build_all(artifact_copy: Path | None = None) -> dict[str, Any]:
    """Compile both USER_MANUAL.md and USER_MANUAL.html and return build stats."""
    chapters = load_chapters()
    unified_md = build_unified_markdown(chapters)
    OUT_MD.write_text(unified_md, encoding="utf-8")

    interactive_html, embedded_count = build_interactive_html(chapters)
    OUT_HTML.write_text(interactive_html, encoding="utf-8")

    if artifact_copy is not None:
        artifact_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT_HTML, artifact_copy)

    return {
        "chapters": len(chapters),
        "md_path": str(OUT_MD),
        "md_bytes": OUT_MD.stat().st_size,
        "html_path": str(OUT_HTML),
        "html_bytes": OUT_HTML.stat().st_size,
        "embedded_figures": embedded_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile metasurface-sim Enterprise User Manual")
    parser.add_argument(
        "--artifact-copy",
        type=Path,
        default=None,
        help="Optional destination path to also copy the compiled USER_MANUAL.html",
    )
    args = parser.parse_args()
    stats = build_all(artifact_copy=args.artifact_copy)
    print(
        f"Built User Manual from {stats['chapters']} chapters:\n"
        f"  Markdown : {stats['md_path']} ({stats['md_bytes'] / 1024:.1f} KB)\n"
        f"  HTML5    : {stats['html_path']} ({stats['html_bytes'] / 1024:.1f} KB, "
        f"{stats['embedded_figures']} base64-embedded PNG figures)"
    )


if __name__ == "__main__":
    main()
