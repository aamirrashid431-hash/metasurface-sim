"""Automated verification suite for enterprise user manual, docs links, and runnable demos."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
MANUAL_DIR = DOCS_DIR / "manual"
EXAMPLES_DIR = REPO_ROOT / "examples"
ASSETS_DIR = DOCS_DIR / "assets" / "demos"

EXPECTED_CHAPTERS = [
    "01_overview_and_installation.md",
    "02_materials_theory_and_api.md",
    "03_cad_and_conformal_meshing.md",
    "04_solvers_theory.md",
    "05_analysis_sweeps_and_plotting.md",
    "06_benchmarking_cad_and_integration.md",
    "07_worked_demos_and_case_studies.md",
    "08_cli_api_reference_and_troubleshooting.md",
]

EXPECTED_DEMOS = [
    "demo_01_analytical_validation.py",
    "demo_02_comment_article_audit.py",
    "demo_03_resistor_loaded_absorber.py",
    "demo_04_graphene_thz_tunable.py",
    "demo_05_all_dielectric_3way_fem.py",
    "demo_06_figure1_image_to_simulation.py",
]


def test_all_eight_manual_chapters_exist_and_nonempty() -> None:
    for fname in EXPECTED_CHAPTERS:
        path = MANUAL_DIR / fname
        assert path.exists(), f"Missing chapter: {path}"
        text = path.read_text(encoding="utf-8")
        assert len(text) > 3000, f"Chapter unexpectedly short: {fname} ({len(text)} chars)"
        assert text.lstrip().startswith("# Chapter "), f"Missing H1 chapter header in {fname}"


def test_all_six_demo_scripts_valid_python_with_outputs() -> None:
    for idx, fname in enumerate(EXPECTED_DEMOS, start=1):
        script = EXAMPLES_DIR / fname
        assert script.exists(), f"Missing demo script: {script}"
        src = script.read_text(encoding="utf-8")
        # Ensure clean Python syntax
        ast.parse(src, filename=str(script))

        demo_dir = ASSETS_DIR / f"demo_{idx:02d}"
        metrics_path = demo_dir / "metrics.json"
        assert metrics_path.exists(), f"Missing live metrics.json for {fname}"
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0

        pngs = list(demo_dir.glob("*.png"))
        fig_pngs = list(demo_dir.glob("fig_*.png"))
        assert len(fig_pngs) >= 1, f"No matplotlib fig_*.png figures found in {demo_dir}"
        for png in pngs:
            raw = png.read_bytes()
            assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {png}"
            min_bytes = 10_000 if png.name.startswith("fig_") else 1_000
            assert len(raw) > min_bytes, f"Figure too small / corrupt: {png} ({len(raw)} bytes)"


def _extract_markdown_image_paths(md_text: str) -> list[str]:
    return re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md_text)


def test_zero_broken_image_links_in_chapters_and_unified_manual() -> None:
    # Check chapter-level image links
    chapter_images_total = 0
    for md_file in sorted(MANUAL_DIR.glob("*.md")):
        for rel in _extract_markdown_image_paths(md_file.read_text(encoding="utf-8")):
            if rel.startswith(("http://", "https://", "data:")):
                continue
            target = (md_file.parent / rel).resolve()
            assert target.exists(), f"Broken image link in {md_file.name}: {rel} -> {target}"
            assert target.stat().st_size > 0
            chapter_images_total += 1
    assert chapter_images_total == 11

    # Check unified USER_MANUAL.md image links
    unified_md = DOCS_DIR / "USER_MANUAL.md"
    assert unified_md.exists(), "docs/USER_MANUAL.md not generated"
    unified_text = unified_md.read_text(encoding="utf-8")
    unified_images = _extract_markdown_image_paths(unified_text)
    assert len(unified_images) == 11
    for rel in unified_images:
        target = (unified_md.parent / rel).resolve()
        assert target.exists(), f"Broken image link in USER_MANUAL.md: {rel} -> {target}"


def test_readme_links_resolve_to_existing_files() -> None:
    readme = REPO_ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    links = re.findall(r"\[[^\]]+\]\(([^)#]+)\)", text)
    assert len(links) >= 15
    for link in links:
        if link.startswith(("http://", "https://", "mailto:")):
            continue
        target = (REPO_ROOT / link).resolve()
        assert target.exists(), f"Broken relative link in README.md: {link}"


def test_interactive_html_manual_integrity_and_self_contained_figures() -> None:
    html_path = DOCS_DIR / "USER_MANUAL.html"
    assert html_path.exists(), "docs/USER_MANUAL.html not generated"
    content = html_path.read_text(encoding="utf-8")

    # Zero leftover placeholder tokens or raw unrendered markdown images
    assert "@@MSIM" not in content
    assert len(re.findall(r"!\[[^\]]+\]\([^)]+\)", content)) == 0

    # All 11 figures embedded inline as base64 PNGs
    assert content.count("data:image/png;base64,") == 11

    # All 8 chapters present + KaTeX + Mermaid + search index
    assert content.count('class="chapter-section"') == 8
    assert "katex.min.js" in content
    assert "mermaid.min.js" in content
    assert 'class="mermaid"' in content
    assert 'id="search-input"' in content

    # All sidebar TOC links point to valid heading IDs in the document
    toc_hrefs = re.findall(r'class="nav-h[12]" href="#([^"]+)"', content)
    ids = set(re.findall(r' id="([^"]+)"', content))
    assert len(toc_hrefs) >= 40
    missing = [h for h in toc_hrefs if h not in ids]
    assert missing == [], f"Sidebar TOC targets missing in HTML: {missing}"


def test_manual_build_script_runs_cleanly(tmp_path: Path) -> None:
    build_script = DOCS_DIR / "build_manual.py"
    assert build_script.exists()
    spec = importlib.util.spec_from_file_location("build_manual", build_script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    copy_dest = tmp_path / "manual_copy.html"
    stats = mod.build_all(artifact_copy=copy_dest)
    assert stats["chapters"] == 8
    assert stats["embedded_figures"] == 11
    assert copy_dest.exists() and copy_dest.stat().st_size > 1_000_000
