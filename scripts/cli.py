#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "opencv-python-headless>=4.8.0",
#   "Pillow>=10.0.0",
#   "numpy>=1.24.0",
#   "pillow-heif>=0.16.0",
# ]
# ///
"""Portrait Darkroom Skill CLI.

Zero-setup (`uv run scripts/cli.py ...`) command-line interface wrapping
`portrait_studio.py` (YuNet face/eye detector + HEIC support + Auto Multi-Burst
Grouping + Portrait Burst Culling + Darkroom V2.1 float32 engine).

Subcommands:
  cull           Analyze a burst folder or image list (supports --group for multi-scene shoots)
  export-winner  Copy winning original untouched (byte-for-byte) or lossless PNG
  analyze        Run exposure, backlit face, color cast & preset diagnostics
  variants       Render 1-6 numbered darkroom style variants into a contact sheet
  develop        Develop a single photo or batch folder at full resolution
  brighten       Apply standalone edge-aware CIELAB face fill light
  presets        List all built-in curated portrait presets
  decode-recipe  Decode a `PS1:...` recipe code into readable JSON parameters
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from typing import Any

# Ensure sibling `portrait_studio.py` and `yunet_weights.py` are importable from any CWD.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SKILL_DIR = os.path.dirname(_SCRIPT_DIR)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

_CLI_VERSION = "2.2.1"

_REQUIRED_PACKAGES: tuple[tuple[str, str], ...] = (
    ("cv2", "opencv-python-headless"),
    ("PIL", "Pillow"),
    ("numpy", "numpy"),
)

ps: Any = None


def check_missing_dependencies() -> list[tuple[str, str]]:
    """Return list of missing (import_name, pip_package) pairs."""
    missing: list[tuple[str, str]] = []
    for mod_name, pip_name in _REQUIRED_PACKAGES:
        if importlib.util.find_spec(mod_name) is None:
            missing.append((mod_name, pip_name))
    return missing


def _format_missing_deps_message(missing: list[tuple[str, str]]) -> dict[str, Any]:
    req_path = os.path.join(_SKILL_DIR, "requirements.txt")
    cli_path = os.path.abspath(__file__)
    pip_pkgs = [pkg for _, pkg in missing]
    mod_names = [mod for mod, _ in missing]
    return {
        "error": f"Missing required Python package(s): {', '.join(pip_pkgs)} (modules: {', '.join(mod_names)}).",
        "missing_packages": pip_pkgs,
        "recommended_zero_setup": f"uv run {cli_path} <subcommand> ...",
        "pip_install": f"pip install -r {req_path}",
    }


def _load_studio() -> Any:
    """Lazy-load `portrait_studio` after verifying dependencies."""
    global ps
    if ps is not None:
        return ps
    missing = check_missing_dependencies()
    if missing:
        raise RuntimeError(json.dumps(_format_missing_deps_message(missing), ensure_ascii=False))
    import portrait_studio as _ps  # noqa: E402
    ps = _ps
    return ps


IMAGE_EXTENSIONS: frozenset[str] = frozenset({
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".tif",
    ".tiff",
    ".bmp",
    ".heic",
    ".heif",
})

_OUTPUT_PREFIXES: tuple[str, ...] = (
    "best_shot_",
    "variants_",
    "developed_",
    "cull_sheet",
    "brightened_",
)

_OUTPUT_STEM_SUFFIXES: tuple[str, ...] = (
    "_variants",
    "_developed",
    "_brightened",
    "_cull_sheet",
)


def _safe_stem(path_or_name: str) -> str:
    base = os.path.splitext(os.path.basename(os.path.normpath(path_or_name)))[0]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._-")
    return cleaned or "portrait"


def _normalize_format(fmt: str) -> str:
    norm = (fmt or "png").strip().lower()
    if norm == "jpg":
        return "jpeg"
    if norm not in ("png", "jpeg", "webp"):
        raise ValueError(f"Unsupported format {fmt!r}; expected 'png', 'jpeg', or 'webp'")
    return norm


def _ext_for_format(norm_fmt: str) -> str:
    return "jpg" if norm_fmt == "jpeg" else norm_fmt


def _is_ignored_dir_file(filename: str) -> bool:
    if filename.startswith("."):
        return True
    lower = filename.lower()
    stem, ext = os.path.splitext(lower)
    if ext not in IMAGE_EXTENSIONS:
        return True
    if lower.startswith(_OUTPUT_PREFIXES):
        return True
    if stem.endswith(_OUTPUT_STEM_SUFFIXES):
        return True
    return False


def _collect_dir_images(directory: str) -> list[str]:
    entries = sorted(os.listdir(directory), key=lambda n: n.lower())
    paths: list[str] = []
    for name in entries:
        if _is_ignored_dir_file(name):
            continue
        full = os.path.abspath(os.path.join(directory, name))
        if os.path.isfile(full):
            paths.append(full)
    return paths


def _expand_image_inputs(inputs: list[str]) -> list[str]:
    resolved: list[str] = []
    seen: set[str] = set()
    for raw in inputs:
        expanded = os.path.abspath(os.path.expanduser(raw))
        if os.path.isdir(expanded):
            dir_imgs = _collect_dir_images(expanded)
            for p in dir_imgs:
                if p not in seen:
                    seen.add(p)
                    resolved.append(p)
        elif os.path.isfile(expanded):
            if expanded not in seen:
                seen.add(expanded)
                resolved.append(expanded)
        else:
            raise FileNotFoundError(f"Input path not found: {raw}")
    return resolved


def _resolve_out_file(
    out_arg: str | None,
    src_path: str,
    suffix: str,
    norm_fmt: str,
) -> str | None:
    if out_arg is None:
        return None
    raw = os.path.expanduser(out_arg)
    is_dir_hint = raw.endswith(os.sep) or raw.endswith("/") or os.path.isdir(raw)
    if is_dir_hint:
        os.makedirs(raw, exist_ok=True)
        ext = _ext_for_format(norm_fmt)
        return os.path.abspath(os.path.join(raw, f"{_safe_stem(src_path)}_{suffix}.{ext}"))
    return os.path.abspath(raw)


def _parse_json_or_file(raw: str, label: str) -> dict[str, Any]:
    text = raw.strip()
    if not text:
        raise ValueError(f"{label} cannot be empty")
    if os.path.isfile(text):
        with open(text, "r", encoding="utf-8") as f:
            text = f.read().strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON for {label}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must be a JSON object (got {type(parsed).__name__})")
    return parsed


def _parse_recipe_arg(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if not text:
        raise ValueError("--recipe cannot be empty")
    if os.path.isfile(text):
        with open(text, "r", encoding="utf-8") as f:
            text = f.read().strip()
    return ps.import_recipe_code(text)


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------

def cmd_presets(args: argparse.Namespace) -> int:
    items = ps.list_presets()
    enriched = []
    for item in items:
        entry = dict(item)
        entry["is_default_variant"] = item["key"] in ps.DEFAULT_VARIANT_PRESETS
        entry["recipe_code"] = ps.export_recipe_code(item["recipe"])
        enriched.append(entry)

    if args.json:
        _print_json({
            "default_variants": list(ps.DEFAULT_VARIANT_PRESETS),
            "presets": enriched,
        })
        return 0

    print("Available Portrait Darkroom Presets (* = included in default 4-up variants):\n")
    for item in enriched:
        mark = "*" if item["is_default_variant"] else " "
        print(f"  [{mark}] {item['key']:<20} {item['label']:<20} {item['name']}")
        print(f"      {item['description']}")
    return 0


def cmd_decode_recipe(args: argparse.Namespace) -> int:
    recipe = ps.import_recipe_code(args.code)
    canonical_code = ps.export_recipe_code(recipe)
    payload = {
        "recipe_code": canonical_code,
        "recipe": recipe,
    }
    if args.json:
        _print_json(payload)
        return 0

    print(f"Recipe code: {canonical_code}")
    print(json.dumps(recipe, ensure_ascii=False, indent=2))
    return 0


def cmd_cull(args: argparse.Namespace) -> int:
    image_paths = _expand_image_inputs(args.paths)
    if not image_paths:
        raise ValueError("No supported portrait image files found in the given path(s)")

    out_dir = os.path.abspath(os.path.expanduser(args.out))

    if args.group:
        result = ps.cull_burst_groups(
            image_paths=image_paths,
            out_dir=out_dir,
            max_time_gap_sec=args.group_gap,
            min_similarity=args.group_sim,
            max_full_width=args.max_width,
            face_crop_size=args.face_size,
        )
        if args.json:
            _print_json(result)
            return 0

        print(
            f"Grouped {result['total_analyzed']}/{result['total_input']} photo(s) into "
            f"{result['group_count']} burst group(s) "
            f"({result['multi_shot_groups']} multi-shot, {result['single_shot_groups']} standalone):\n"
        )
        for grp in result["groups"]:
            gid = grp["group_id"]
            time_note = ""
            if grp.get("time_start"):
                time_note = f" | {grp['time_start']}"
                if grp.get("time_end") and grp["time_end"] != grp["time_start"]:
                    time_note += f" .. {grp['time_end']}"
            print(f"=== Group #{gid} ({grp['count']} shot{'s' if grp['count'] != 1 else ''}{time_note}) ===")
            print(grp["summary_table"])
            if not grp["single_shot"]:
                top3_str = ", ".join(f"#{i}" for i in grp["recommended_top3"])
                print(f"Recommended Top 3: {top3_str}")
                for sp in grp["sheet_paths"]:
                    print(f"  Sheet: {sp}")
            print()
        if result["skipped"]:
            print("Skipped:")
            for item in result["skipped"]:
                print(f"  - {item['filename']}: {item['error']}")
        return 0

    result = ps.cull_portraits(
        image_paths=image_paths,
        out_dir=out_dir,
        max_full_width=args.max_width,
        face_crop_size=args.face_size,
    )

    if args.json:
        _print_json(result)
        return 0

    print(result["summary_table"])
    print()
    top3_str = ", ".join(f"#{i}" for i in result["recommended_top3"])
    print(f"Recommended Top 3 (technical metrics): {top3_str}")
    det_str = ", ".join(f"{k}={v}" for k, v in result["detector_summary"].items())
    print(f"Analyzed: {result['total_analyzed']}/{result['total_input']} ({det_str})")
    print("Contact sheet(s):")
    for sp in result["sheet_paths"]:
        print(f"  - {sp}")
    if result["skipped"]:
        print("Skipped:")
        for item in result["skipped"]:
            print(f"  - {item['filename']}: {item['error']}")
    return 0


def cmd_export_winner(args: argparse.Namespace) -> int:
    src = os.path.abspath(os.path.expanduser(args.image))
    if not os.path.isfile(src):
        raise FileNotFoundError(f"Winner image not found: {args.image}")

    out_arg = os.path.expanduser(args.out) if args.out else None
    result = ps.export_winner(src, out_path=out_arg, as_png=args.png)

    if args.json:
        _print_json(result)
        return 0

    mode = "lossless PNG (EXIF upright)" if result["reencoded"] else "untouched byte-for-byte original"
    print(f"Exported winner: {result['path']}")
    print(f"  Format: {result['format']} ({mode})")
    print(f"  Size:   {result['width']}x{result['height']} ({result['size_mb']} MB)")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    src = os.path.abspath(os.path.expanduser(args.image))
    if not os.path.isfile(src):
        raise FileNotFoundError(f"Image not found: {args.image}")

    report = ps.analyze_photo(src)

    if args.json:
        _print_json(report)
        return 0

    dims = report["dimensions"]
    exp = report["exposure"]
    col = report["color"]
    port = report["portrait"]
    sharp = report["sharpness"]
    print(f"Image:       {src}")
    print(f"Dimensions:  {dims['width']}x{dims['height']} ({dims['megapixels']} MP)")
    print(
        f"Exposure:    mean_luma={exp['mean_luminance']:.3f}, "
        f"highlight_clip={exp['highlight_clipping'] * 100:.1f}%, "
        f"shadow_clip={exp['shadow_clipping'] * 100:.1f}%"
    )
    print(f"Color:       warmth(b*)={col['warmth']:+.1f}, tint(a*)={col['tint']:+.1f}")
    print(f"Sharpness:   {sharp['rating']} (Laplacian var={sharp['laplacian_var']})")
    print(f"Faces:       {port['faces']}")
    for subj in port["subjects"]:
        print(
            f"  - Face #{subj['index']} ({subj['detector']}): "
            f"skin_luma={subj['skin_luminance']:.3f}, "
            f"vs_bg={subj['face_vs_bg_luma_diff']:+.3f}"
        )
    print(f"Recommended: {', '.join(report['recommended_presets'])}")
    if report["notes"]:
        print("Notes:")
        for note in report["notes"]:
            print(f"  - {note}")
    return 0


def cmd_variants(args: argparse.Namespace) -> int:
    src = os.path.abspath(os.path.expanduser(args.image))
    if not os.path.isfile(src):
        raise FileNotFoundError(f"Image not found: {args.image}")

    norm_fmt = _normalize_format(args.format)
    if norm_fmt == "webp":
        raise ValueError("variants sheet supports 'png' or 'jpeg'")

    preset_list: list[str] | None = None
    if args.presets:
        preset_list = [p.strip() for p in args.presets.split(",") if p.strip()]
        if not preset_list:
            raise ValueError("--presets must contain at least one preset key")

    out_path = _resolve_out_file(args.out, src, "variants", norm_fmt)
    result = ps.render_variants(
        src,
        variants=preset_list,
        out_path=out_path,
        preview_max_side=args.preview_max_side,
        max_cell_side=args.cell_side,
        include_original=args.include_original,
        fmt=norm_fmt,
        quality=args.quality,
    )

    if args.json:
        _print_json(result)
        return 0

    print(f"Variants sheet: {result['sheet_path']}")
    print(f"  Layout: {result['layout']}  Dimensions: {result['width']}x{result['height']}  Format: {result['format']}")
    print("Looks:")
    for v in result["variants"]:
        preset_tag = f" ({v['preset']})" if v.get("preset") else ""
        print(f"  #{v['index']} {v['label']} / {v['name']}{preset_tag}")
        print(f"      recipe: {v['recipe_code']}")
    return 0


def cmd_develop(args: argparse.Namespace) -> int:
    target = os.path.abspath(os.path.expanduser(args.target))
    if not os.path.exists(target):
        raise FileNotFoundError(f"Target image or directory not found: {args.target}")

    norm_fmt = _normalize_format(args.format)

    base_recipe: dict[str, Any] | str | None = None
    if args.preset:
        preset_key = args.preset.strip()
        if preset_key not in ps.PRESET_RECIPES:
            avail = ", ".join(ps.PRESET_RECIPES.keys())
            raise ValueError(f"Unknown preset {preset_key!r}; available: {avail}")
        base_recipe = preset_key

    if args.recipe:
        parsed_recipe = _parse_recipe_arg(args.recipe)
        base_recipe = ps.merge_recipe(base_recipe, parsed_recipe) if base_recipe is not None else parsed_recipe

    overrides = _parse_json_or_file(args.override, "--override") if args.override else None

    if base_recipe is None and overrides is None:
        raise ValueError("Specify at least one of --preset, --recipe, or --override")

    # Validate & normalize the complete recipe upfront (fail fast before batch processing).
    merged_recipe = ps.merge_recipe(base_recipe, overrides)
    canonical_code = ps.export_recipe_code(merged_recipe)

    if os.path.isfile(target):
        out_path = _resolve_out_file(args.out, target, "developed", norm_fmt)
        result = ps.develop_photo(
            target,
            recipe=merged_recipe,
            out_path=out_path,
            output_format=norm_fmt,
            quality=args.quality,
            max_side=args.max_side,
        )
        if args.json:
            _print_json(result)
            return 0

        size_mb = round(result["bytes"] / (1024.0 * 1024.0), 3)
        print(f"Developed:   {result['out_path']}")
        print(f"  Format:    {result['format']}  Size: {result['width']}x{result['height']} ({size_mb} MB)")
        print(f"  Recipe:    {result['recipe_code']}")
        return 0

    if os.path.isdir(target):
        images = _collect_dir_images(target)
        if not images:
            raise ValueError(f"No supported portrait images found in directory: {target}")

        if args.out:
            out_dir = os.path.abspath(os.path.expanduser(args.out))
            if os.path.isfile(out_dir):
                raise ValueError(f"--out must be a directory when developing a folder: {out_dir}")
        else:
            out_dir = os.path.join("/tmp", f"{_safe_stem(target)}_developed")
        os.makedirs(out_dir, exist_ok=True)

        ext = _ext_for_format(norm_fmt)
        results: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        used_names: set[str] = set()

        for img_path in images:
            stem = _safe_stem(img_path)
            candidate_name = f"{stem}_developed.{ext}"
            suffix_idx = 2
            while candidate_name.lower() in used_names:
                candidate_name = f"{stem}_{suffix_idx}_developed.{ext}"
                suffix_idx += 1
            used_names.add(candidate_name.lower())
            dest_path = os.path.join(out_dir, candidate_name)
            try:
                res = ps.develop_photo(
                    img_path,
                    recipe=merged_recipe,
                    out_path=dest_path,
                    output_format=norm_fmt,
                    quality=args.quality,
                    max_side=args.max_side,
                )
                results.append({
                    "source": img_path,
                    "out_path": res["out_path"],
                    "width": res["width"],
                    "height": res["height"],
                    "bytes": res["bytes"],
                    "format": res["format"],
                })
            except Exception as exc:
                errors.append({"source": img_path, "error": str(exc)})

        batch_payload = {
            "mode": "batch",
            "input_dir": target,
            "out_dir": out_dir,
            "count": len(results),
            "failed": len(errors),
            "format": norm_fmt,
            "recipe": merged_recipe,
            "recipe_code": canonical_code,
            "results": results,
            "errors": errors,
        }

        if args.json:
            _print_json(batch_payload)
            return 0 if results else 1

        print(f"Batch developed {len(results)}/{len(images)} photo(s) -> {out_dir}")
        for item in results:
            print(f"  - {os.path.basename(item['source'])} -> {item['out_path']} ({item['width']}x{item['height']})")
        if errors:
            print("Errors:")
            for err in errors:
                print(f"  - {err['source']}: {err['error']}")
        print(f"Recipe: {canonical_code}")
        return 0 if results else 1

    raise ValueError(f"Unsupported target path: {args.target}")


def cmd_brighten(args: argparse.Namespace) -> int:
    src = os.path.abspath(os.path.expanduser(args.image))
    if not os.path.isfile(src):
        raise FileNotFoundError(f"Image not found: {args.image}")

    norm_fmt = _normalize_format(args.format)
    out_path = _resolve_out_file(args.out, src, "brightened", norm_fmt)

    result = ps.brighten_face(
        src,
        amount=args.amount,
        warmth=args.warmth,
        feather=args.feather,
        protect_features=not args.no_protect_features,
        face_selector=args.face_selector,
        out_path=out_path,
        output_format=norm_fmt,
        quality=args.quality,
    )

    if args.json:
        _print_json(result)
        return 0

    size_mb = round(result["bytes"] / (1024.0 * 1024.0), 3)
    print(f"Brightened:  {result['out_path']}")
    print(f"  Faces:     {result['faces']}  Format: {result['format']}  Size: {result['width']}x{result['height']} ({size_mb} MB)")
    print(f"  Recipe:    {result['recipe_code']}")
    return 0


# ---------------------------------------------------------------------------
# Argument Parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="portrait-darkroom",
        description="Deterministic local portrait burst culling & Lightroom-grade V2.1 darkroom CLI.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"portrait-darkroom {_CLI_VERSION}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # cull
    p_cull = sub.add_parser(
        "cull",
        help="Analyze a portrait burst (files or directories) and render aligned contact sheet(s).",
    )
    p_cull.add_argument("paths", nargs="+", help="Image file(s) and/or directory path(s) (JPG/PNG/WebP/TIFF/HEIC).")
    p_cull.add_argument("--out", default="/tmp/cull", help="Output directory for contact sheet PNG(s) (default: /tmp/cull).")
    p_cull.add_argument(
        "--group",
        action="store_true",
        help="Auto-split mixed multi-scene folders into separate burst groups by EXIF time gap & visual similarity.",
    )
    p_cull.add_argument(
        "--group-gap",
        type=float,
        default=15.0,
        help="Max EXIF capture time gap in seconds within one burst group when --group is set (default: 15.0).",
    )
    p_cull.add_argument(
        "--group-sim",
        type=float,
        default=0.72,
        help="Minimum visual similarity (0..1) for grouping shots when --group is set (default: 0.72).",
    )
    p_cull.add_argument("--max-width", type=int, default=2200, help="Max width in pixels for each sheet (default: 2200).")
    p_cull.add_argument("--face-size", type=int, default=360, help="Target tile size for 1:1 face crops (default: 360).")
    p_cull.add_argument("--json", action="store_true", help="Print structured JSON output.")
    p_cull.set_defaults(func=cmd_cull)

    # export-winner
    p_win = sub.add_parser(
        "export-winner",
        help="Export the winning original file untouched (byte-for-byte) or as upright lossless PNG.",
    )
    p_win.add_argument("image", help="Path to winning original portrait image.")
    p_win.add_argument("--out", default=None, help="Output file path or directory (default: /tmp/cull/best_shot_<name>).")
    p_win.add_argument("--png", action="store_true", help="Export as EXIF-upright lossless PNG instead of raw byte copy.")
    p_win.add_argument("--json", action="store_true", help="Print structured JSON output.")
    p_win.set_defaults(func=cmd_export_winner)

    # analyze
    p_ana = sub.add_parser(
        "analyze",
        help="Analyze portrait exposure, backlit face balance, color cast, sharpness & recommended presets.",
    )
    p_ana.add_argument("image", help="Path to portrait image.")
    p_ana.add_argument("--json", action="store_true", help="Print structured JSON output.")
    p_ana.set_defaults(func=cmd_analyze)

    # variants
    p_var = sub.add_parser(
        "variants",
        help="Render 1-6 numbered portrait darkroom style variants into a comparison sheet.",
    )
    p_var.add_argument("image", help="Path to portrait image.")
    p_var.add_argument(
        "--presets",
        default=None,
        help="Comma-separated preset keys (1-6). Defaults to 4 curated presets.",
    )
    p_var.add_argument("--out", default=None, help="Output file path or directory.")
    p_var.add_argument("--include-original", action="store_true", help="Prepend the ungraded Original panel.")
    p_var.add_argument("--format", default="png", choices=["png", "jpeg", "jpg"], help="Sheet format (default: png).")
    p_var.add_argument("--quality", type=int, default=92, help="JPEG quality when --format jpeg (default: 92).")
    p_var.add_argument("--preview-max-side", type=int, default=1024, help="Working preview max side (default: 1024).")
    p_var.add_argument("--cell-side", type=int, default=768, help="Max tile side on contact sheet (default: 768).")
    p_var.add_argument("--json", action="store_true", help="Print structured JSON output.")
    p_var.set_defaults(func=cmd_variants)

    # develop
    p_dev = sub.add_parser(
        "develop",
        help="Develop a single portrait or an entire folder at full resolution.",
    )
    p_dev.add_argument("target", help="Single image file path OR directory for batch development.")
    p_dev.add_argument("--preset", default=None, help="Built-in preset key (e.g. warm_film, natural_clean).")
    p_dev.add_argument("--recipe", default=None, help="Shareable PS1:... code, inline JSON recipe, preset key, or JSON file path.")
    p_dev.add_argument("--override", default=None, help="JSON object (or JSON file path) of parameter overrides to deep-merge on top.")
    p_dev.add_argument("--out", default=None, help="Output file path or directory (directory for batch mode).")
    p_dev.add_argument("--format", default="png", choices=["png", "jpeg", "jpg", "webp"], help="Output format (default: png).")
    p_dev.add_argument("--quality", type=int, default=95, help="Output quality for jpeg/webp (default: 95).")
    p_dev.add_argument("--max-side", type=int, default=None, help="Optional max side downscale (default: full resolution).")
    p_dev.add_argument("--json", action="store_true", help="Print structured JSON output.")
    p_dev.set_defaults(func=cmd_develop)

    # brighten
    p_bri = sub.add_parser(
        "brighten",
        help="Apply standalone edge-aware CIELAB face fill light without altering the background.",
    )
    p_bri.add_argument("image", help="Path to portrait image.")
    p_bri.add_argument("--amount", type=float, default=0.45, help="Face fill-light strength 0.0..1.0 (default: 0.45).")
    p_bri.add_argument("--warmth", type=float, default=0.0, help="Face warmth shift -1.0..1.0 (default: 0.0).")
    p_bri.add_argument("--feather", type=float, default=0.35, help="Guided-filter edge feather 0.05..1.0 (default: 0.35).")
    p_bri.add_argument("--face-selector", default="all", help="Face target: all, largest, or 1-based index (default: all).")
    p_bri.add_argument("--no-protect-features", action="store_true", help="Disable eye/brow/mouth contrast protection.")
    p_bri.add_argument("--out", default=None, help="Output file path or directory.")
    p_bri.add_argument("--format", default="png", choices=["png", "jpeg", "jpg", "webp"], help="Output format (default: png).")
    p_bri.add_argument("--quality", type=int, default=95, help="Output quality for jpeg/webp (default: 95).")
    p_bri.add_argument("--json", action="store_true", help="Print structured JSON output.")
    p_bri.set_defaults(func=cmd_brighten)

    # presets
    p_pre = sub.add_parser(
        "presets",
        help="List all 8 built-in curated portrait presets.",
    )
    p_pre.add_argument("--json", action="store_true", help="Print structured JSON output.")
    p_pre.set_defaults(func=cmd_presets)

    # decode-recipe
    p_dec = sub.add_parser(
        "decode-recipe",
        help="Decode a shareable PS1:... recipe code into readable JSON parameters.",
    )
    p_dec.add_argument("code", help="Shareable PS1:... recipe code (or preset key / JSON).")
    p_dec.add_argument("--json", action="store_true", help="Print structured JSON output.")
    p_dec.set_defaults(func=cmd_decode_recipe)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    missing = check_missing_dependencies()
    if missing:
        info = _format_missing_deps_message(missing)
        if getattr(args, "json", False):
            print(json.dumps(info, ensure_ascii=False, indent=2), file=sys.stderr)
        else:
            print(f"Error: {info['error']}", file=sys.stderr)
            print("Quick fix (zero setup with uv):", file=sys.stderr)
            print(f"  {info['recommended_zero_setup']}", file=sys.stderr)
            print("Or install into your Python environment:", file=sys.stderr)
            print(f"  {info['pip_install']}", file=sys.stderr)
        return 2
    try:
        _load_studio()
        return int(args.func(args))
    except Exception as exc:
        if getattr(args, "json", False):
            print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
