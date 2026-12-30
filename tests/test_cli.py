"""End-to-end subprocess CLI test suite for Portrait Darkroom Skill."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SKILL_ROOT = Path(__file__).resolve().parent.parent
CLI_PATH = SKILL_ROOT / "scripts" / "cli.py"
FIXTURES_DIR = Path(
    os.environ.get(
        "PORTRAIT_DARKROOM_FIXTURES_DIR",
        str(Path(__file__).resolve().parent / "fixtures"),
    )
)

EXPECTED_FIXTURES = [
    "burst_01_sharp.jpg",
    "burst_02_motion_blur.jpg",
    "burst_03_blink.jpg",
    "burst_04_overexposed.jpg",
    "burst_05_exif_rotated.jpg",
    "burst_06_clean_shift.jpg",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(CLI_PATH), *args]
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else str(SKILL_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


class TestPortraitDarkroomCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not CLI_PATH.is_file():
            raise RuntimeError(f"CLI not found: {CLI_PATH}")
        if not FIXTURES_DIR.is_dir():
            raise RuntimeError(f"Fixtures dir not found: {FIXTURES_DIR}")
        for name in EXPECTED_FIXTURES:
            p = FIXTURES_DIR / name
            if not p.is_file():
                raise RuntimeError(f"Missing fixture: {p}")

        cls._tmp_obj = tempfile.TemporaryDirectory(prefix="portrait_darkroom_cli_test_")
        cls.tmp = Path(cls._tmp_obj.name)
        cls.sharp_img = FIXTURES_DIR / "burst_01_sharp.jpg"
        cls.exif_img = FIXTURES_DIR / "burst_05_exif_rotated.jpg"

        # Prepare a scratch copy of the 6-shot burst folder with hidden/output decoys.
        cls.burst_dir = cls.tmp / "burst_folder"
        cls.burst_dir.mkdir(parents=True, exist_ok=True)
        for name in EXPECTED_FIXTURES:
            shutil.copy2(FIXTURES_DIR / name, cls.burst_dir / name)
        # Add hidden & output decoys that MUST be ignored when auto-expanding directories.
        shutil.copy2(cls.sharp_img, cls.burst_dir / ".hidden_portrait.jpg")
        shutil.copy2(cls.sharp_img, cls.burst_dir / "cull_sheet.png")
        shutil.copy2(cls.sharp_img, cls.burst_dir / "best_shot_ignored.jpg")
        shutil.copy2(cls.sharp_img, cls.burst_dir / "variants_ignored.png")
        shutil.copy2(cls.sharp_img, cls.burst_dir / "photo_developed.png")
        (cls.burst_dir / "notes.txt").write_text("not an image", encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_obj.cleanup()

    def test_01_presets_json_and_text(self) -> None:
        res_json = run_cli("presets", "--json")
        self.assertEqual(res_json.returncode, 0, res_json.stderr)
        data = json.loads(res_json.stdout)
        self.assertEqual(len(data["presets"]), 8)
        self.assertEqual(
            data["default_variants"],
            ["natural_clean", "warm_film", "cool_japanese", "fuji_classic_chrome"],
        )
        keys = {p["key"] for p in data["presets"]}
        self.assertIn("soft_korean", keys)
        self.assertIn("kodak_portra", keys)
        self.assertIn("fuji_classic_neg", keys)
        self.assertIn("golden_cinema", keys)
        for p in data["presets"]:
            self.assertTrue(p["recipe_code"].startswith("PS1:"))

        res_txt = run_cli("presets")
        self.assertEqual(res_txt.returncode, 0, res_txt.stderr)
        self.assertIn("natural_clean", res_txt.stdout)
        self.assertIn("golden_cinema", res_txt.stdout)

    def test_02_cull_directory_auto_expand_and_ignore_outputs(self) -> None:
        out_dir = self.tmp / "cull_dir_out"
        res = run_cli("cull", str(self.burst_dir), "--out", str(out_dir), "--json")
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(res.stdout)

        # Must analyze exactly the 6 real burst images, ignoring hidden & output files.
        self.assertEqual(data["total_input"], 6)
        self.assertEqual(data["total_analyzed"], 6)
        self.assertEqual(len(data["skipped"]), 0)
        self.assertEqual(
            [c["filename"] for c in data["candidates"]],
            EXPECTED_FIXTURES,
        )
        # Contact sheet must exist and be a valid wide PNG.
        self.assertEqual(len(data["sheet_paths"]), 1)
        sheet_path = Path(data["sheet_paths"][0])
        self.assertTrue(sheet_path.is_file())
        with Image.open(sheet_path) as im:
            self.assertEqual(im.format, "PNG")
            self.assertGreater(im.width, 1000)
            self.assertGreater(im.height, 400)

        # Top 3 should exclude the severe motion blur (#2) and include sharp shots.
        self.assertEqual(len(data["recommended_top3"]), 3)
        self.assertNotIn(2, data["recommended_top3"])
        self.assertGreater(data["detector_summary"].get("yunet", 0), 0)

    def test_03_cull_explicit_files_and_human_output(self) -> None:
        out_dir = self.tmp / "cull_files_out"
        res = run_cli(
            "cull",
            str(FIXTURES_DIR / "burst_01_sharp.jpg"),
            str(FIXTURES_DIR / "burst_02_motion_blur.jpg"),
            "--out",
            str(out_dir),
            "--max-width",
            "1600",
            "--face-size",
            "280",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("Recommended Top 3", res.stdout)
        self.assertIn("cull_sheet.png", res.stdout)
        sheet_path = out_dir / "cull_sheet.png"
        self.assertTrue(sheet_path.is_file())
        with Image.open(sheet_path) as im:
            self.assertLessEqual(im.width, 1600)

    def test_04_export_winner_byte_copy_and_png(self) -> None:
        out_dir = self.tmp / "winner_out"
        res_raw = run_cli("export-winner", str(self.exif_img), "--out", str(out_dir) + os.sep, "--json")
        self.assertEqual(res_raw.returncode, 0, res_raw.stderr)
        raw_data = json.loads(res_raw.stdout)
        exported_raw = Path(raw_data["path"])
        self.assertTrue(exported_raw.is_file())
        self.assertTrue(raw_data["lossless_copy"])
        self.assertFalse(raw_data["reencoded"])
        # Byte-for-byte identical to original untouched file.
        self.assertEqual(_sha256(exported_raw), _sha256(self.exif_img))

        png_dest = self.tmp / "winner_upright.png"
        res_png = run_cli("export-winner", str(self.exif_img), "--out", str(png_dest), "--png", "--json")
        self.assertEqual(res_png.returncode, 0, res_png.stderr)
        png_data = json.loads(res_png.stdout)
        self.assertTrue(png_dest.is_file())
        self.assertEqual(png_data["format"], "PNG")
        self.assertFalse(png_data["lossless_copy"])
        self.assertTrue(png_data["reencoded"])
        with Image.open(png_dest) as im, Image.open(self.exif_img) as orig:
            upright_orig = ImageOps.exif_transpose(orig)
            self.assertEqual(im.size, upright_orig.size)

    def test_05_analyze_json_and_text(self) -> None:
        res_json = run_cli("analyze", str(self.sharp_img), "--json")
        self.assertEqual(res_json.returncode, 0, res_json.stderr)
        report = json.loads(res_json.stdout)
        self.assertIn("dimensions", report)
        self.assertIn("exposure", report)
        self.assertIn("color", report)
        self.assertGreaterEqual(report["portrait"]["faces"], 1)
        self.assertGreater(len(report["recommended_presets"]), 0)

        res_txt = run_cli("analyze", str(self.sharp_img))
        self.assertEqual(res_txt.returncode, 0, res_txt.stderr)
        self.assertIn("Dimensions:", res_txt.stdout)
        self.assertIn("Recommended:", res_txt.stdout)

    def test_06_variants_default_and_custom_presets(self) -> None:
        sheet_default = self.tmp / "variants_default.png"
        res = run_cli("variants", str(self.sharp_img), "--out", str(sheet_default), "--json")
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(res.stdout)
        self.assertTrue(sheet_default.is_file())
        self.assertEqual(len(data["variants"]), 4)
        self.assertEqual(data["layout"], "4x1")
        for idx, v in enumerate(data["variants"], start=1):
            self.assertEqual(v["index"], idx)
            self.assertTrue(v["recipe_code"].startswith("PS1:"))

        sheet_custom = self.tmp / "variants_custom.png"
        res2 = run_cli(
            "variants",
            str(self.sharp_img),
            "--presets",
            "soft_korean,kodak_portra",
            "--include-original",
            "--out",
            str(sheet_custom),
            "--json",
        )
        self.assertEqual(res2.returncode, 0, res2.stderr)
        data2 = json.loads(res2.stdout)
        self.assertTrue(sheet_custom.is_file())
        self.assertEqual(len(data2["variants"]), 2)
        self.assertEqual(data2["layout"], "3x1")

    def test_07_develop_single_decode_and_recipe_reuse(self) -> None:
        dev_png = self.tmp / "developed_1.png"
        override_json = json.dumps({"face_brighten": 0.55, "background_exposure": -0.15})
        res = run_cli(
            "develop",
            str(self.sharp_img),
            "--preset",
            "warm_film",
            "--override",
            override_json,
            "--out",
            str(dev_png),
            "--format",
            "png",
            "--json",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(res.stdout)
        self.assertTrue(dev_png.is_file())
        self.assertEqual(data["format"], "png")
        recipe_code = data["recipe_code"]
        self.assertTrue(recipe_code.startswith("PS1:"))

        # Verify decode-recipe round-trip.
        dec_res = run_cli("decode-recipe", recipe_code, "--json")
        self.assertEqual(dec_res.returncode, 0, dec_res.stderr)
        dec_data = json.loads(dec_res.stdout)
        self.assertAlmostEqual(dec_data["recipe"]["face_brighten"], 0.55, places=3)
        self.assertAlmostEqual(dec_data["recipe"]["background_exposure"], -0.15, places=3)

        # Re-apply PS1:... recipe code and verify pixel-identical deterministic result.
        dev_png_2 = self.tmp / "developed_2.png"
        res2 = run_cli(
            "develop",
            str(self.sharp_img),
            "--recipe",
            recipe_code,
            "--out",
            str(dev_png_2),
            "--format",
            "png",
            "--json",
        )
        self.assertEqual(res2.returncode, 0, res2.stderr)
        with Image.open(dev_png) as im1, Image.open(dev_png_2) as im2:
            self.assertEqual(im1.size, im2.size)
            diff = np.abs(np.asarray(im1, dtype=np.int16) - np.asarray(im2, dtype=np.int16))
            self.assertEqual(int(diff.max()), 0)

    def test_08_develop_batch_folder_with_recipe(self) -> None:
        # Grab a real PS1 recipe code from presets.
        pre_data = json.loads(run_cli("presets", "--json").stdout)
        fuji_code = next(p["recipe_code"] for p in pre_data["presets"] if p["key"] == "fuji_classic_chrome")

        batch_out = self.tmp / "batch_graded"
        res = run_cli(
            "develop",
            str(self.burst_dir),
            "--recipe",
            fuji_code,
            "--out",
            str(batch_out),
            "--format",
            "jpeg",
            "--quality",
            "92",
            "--json",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(res.stdout)
        self.assertEqual(data["mode"], "batch")
        self.assertEqual(data["count"], 6)
        self.assertEqual(data["failed"], 0)
        self.assertEqual(data["format"], "jpeg")
        self.assertEqual(len(data["results"]), 6)
        for item in data["results"]:
            p = Path(item["out_path"])
            self.assertTrue(p.is_file())
            with Image.open(p) as im:
                self.assertEqual(im.format, "JPEG")
                self.assertEqual(im.size, (item["width"], item["height"]))

    def test_09_brighten_face(self) -> None:
        out_bri = self.tmp / "brightened.png"
        res = run_cli(
            "brighten",
            str(self.sharp_img),
            "--amount",
            "0.5",
            "--warmth",
            "0.02",
            "--out",
            str(out_bri),
            "--format",
            "png",
            "--json",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(res.stdout)
        self.assertTrue(out_bri.is_file())
        self.assertGreaterEqual(data["faces"], 1)
        self.assertTrue(data["recipe_code"].startswith("PS1:"))

        with Image.open(self.sharp_img) as orig, Image.open(out_bri) as bri:
            orig_u = ImageOps.exif_transpose(orig).convert("RGB")
            bri_rgb = bri.convert("RGB")
            self.assertEqual(orig_u.size, bri_rgb.size)
            orig_mean = float(np.asarray(orig_u, dtype=np.float32).mean())
            bri_mean = float(np.asarray(bri_rgb, dtype=np.float32).mean())
            self.assertGreater(bri_mean, orig_mean)

    def test_10_error_handling_clean_exit_codes(self) -> None:
        # Missing file
        r1 = run_cli("analyze", "/nonexistent/does_not_exist.jpg", "--json")
        self.assertNotEqual(r1.returncode, 0)
        self.assertIn("error", r1.stderr.lower())

        # Invalid preset
        r2 = run_cli("develop", str(self.sharp_img), "--preset", "not_a_real_preset")
        self.assertNotEqual(r2.returncode, 0)
        self.assertIn("Unknown preset", r2.stderr)

        # Missing recipe/preset/override on develop
        r3 = run_cli("develop", str(self.sharp_img))
        self.assertNotEqual(r3.returncode, 0)
        self.assertIn("--preset", r3.stderr)

        # Corrupted recipe code
        r4 = run_cli("decode-recipe", "PS1:NOT_VALID_BASE64!!!")
        self.assertNotEqual(r4.returncode, 0)

    def test_11_heic_full_pipeline(self) -> None:
        if not Path("/usr/bin/sips").is_file():
            self.skipTest("macOS sips required to synthesize real HEIC test fixture")

        heic_dir = self.tmp / "heic_burst"
        heic_dir.mkdir(parents=True, exist_ok=True)
        heic_sharp = heic_dir / "shot_01.heic"
        heic_blur = heic_dir / "shot_02.heic"

        for src, dst in [
            (self.sharp_img, heic_sharp),
            (self.burst_dir / "burst_02_motion_blur.jpg", heic_blur),
        ]:
            conv = subprocess.run(
                ["/usr/bin/sips", "-s", "format", "heic", str(src), "--out", str(dst)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(conv.returncode, 0, conv.stderr or conv.stdout)
            self.assertTrue(dst.is_file() and dst.stat().st_size > 0)

        # 1. Cull directory of HEIC photos
        cull_out = self.tmp / "cull_heic"
        r_cull = run_cli("cull", str(heic_dir), "--out", str(cull_out), "--json")
        self.assertEqual(r_cull.returncode, 0, r_cull.stderr)
        cull_data = json.loads(r_cull.stdout)
        self.assertEqual(cull_data["total_analyzed"], 2)
        self.assertEqual(cull_data["recommended_top3"][0], 1)
        self.assertEqual(cull_data["candidates"][0]["metadata"]["format"], "HEIC")
        self.assertTrue(Path(cull_data["sheet_paths"][0]).is_file())

        # 2. Export winner byte-for-byte HEIC AND lossless upright PNG
        raw_out = self.tmp / "winner_heic_raw"
        r_raw = run_cli("export-winner", str(heic_sharp), "--out", str(raw_out), "--json")
        self.assertEqual(r_raw.returncode, 0, r_raw.stderr)
        raw_data = json.loads(r_raw.stdout)
        self.assertTrue(raw_data["lossless_copy"])
        self.assertEqual(raw_data["format"], "HEIC")
        self.assertEqual(
            hashlib.sha256(Path(raw_data["path"]).read_bytes()).hexdigest(),
            hashlib.sha256(heic_sharp.read_bytes()).hexdigest(),
        )

        png_out = self.tmp / "winner_heic.png"
        r_png = run_cli("export-winner", str(heic_sharp), "--out", str(png_out), "--png", "--json")
        self.assertEqual(r_png.returncode, 0, r_png.stderr)
        self.assertTrue(png_out.is_file())

        # 3. Analyze, variants, develop, brighten directly on HEIC
        r_ana = run_cli("analyze", str(heic_sharp), "--json")
        self.assertEqual(r_ana.returncode, 0, r_ana.stderr)
        self.assertGreaterEqual(json.loads(r_ana.stdout)["portrait"]["faces"], 1)

        var_out = self.tmp / "heic_variants.png"
        r_var = run_cli("variants", str(heic_sharp), "--out", str(var_out), "--json")
        self.assertEqual(r_var.returncode, 0, r_var.stderr)
        self.assertTrue(var_out.is_file())

        dev_out = self.tmp / "heic_dev.png"
        r_dev = run_cli("develop", str(heic_sharp), "--preset", "warm_film", "--out", str(dev_out), "--json")
        self.assertEqual(r_dev.returncode, 0, r_dev.stderr)
        self.assertTrue(dev_out.is_file())

        bri_out = self.tmp / "heic_bri.png"
        r_bri = run_cli("brighten", str(heic_sharp), "--out", str(bri_out), "--json")
        self.assertEqual(r_bri.returncode, 0, r_bri.stderr)
        self.assertTrue(bri_out.is_file())

    def test_12_auto_burst_grouping_visual_and_exif(self) -> None:
        # Case A: Visual scene grouping (2 multi-shot scenes + 1 distinct standalone shot, no EXIF timestamps)
        mixed_dir = self.tmp / "mixed_scenes"
        mixed_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.burst_dir / "burst_01_sharp.jpg", mixed_dir / "01_sceneA_1.jpg")
        shutil.copy2(self.burst_dir / "burst_02_motion_blur.jpg", mixed_dir / "02_sceneA_2.jpg")
        shutil.copy2(self.burst_dir / "burst_06_clean_shift.jpg", mixed_dir / "03_sceneA_3.jpg")

        # Synthesize a completely different cool-blue striped scene B (2 shots) and green standalone scene C (1 shot)
        rng = np.random.default_rng(42)
        base_b = np.zeros((320, 240, 3), dtype=np.uint8)
        base_b[:, :, 2] = 210  # bright blue
        base_b[40:280, 60:180, 1] = 185  # cyan vertical block
        base_b[90:210, 90:150, 0] = 220
        Image.fromarray(base_b).save(mixed_dir / "04_sceneB_1.jpg", quality=92)
        b_shifted = np.clip(base_b.astype(np.int16) + rng.integers(-6, 7, size=base_b.shape), 0, 255).astype(np.uint8)
        Image.fromarray(b_shifted).save(mixed_dir / "05_sceneB_2.jpg", quality=92)

        base_c = np.zeros((320, 240, 3), dtype=np.uint8)
        base_c[:160, :, 1] = 140
        base_c[160:, :, 0] = 180
        base_c[160:, :, 1] = 210
        Image.fromarray(base_c).save(mixed_dir / "06_sceneC_single.jpg", quality=92)

        out_vis = self.tmp / "cull_grouped_vis"
        r_vis = run_cli("cull", str(mixed_dir), "--group", "--out", str(out_vis), "--json")
        self.assertEqual(r_vis.returncode, 0, r_vis.stderr)
        vis_data = json.loads(r_vis.stdout)
        self.assertEqual(vis_data["mode"], "grouped")
        self.assertEqual(vis_data["group_count"], 3)
        self.assertEqual(vis_data["multi_shot_groups"], 2)
        self.assertEqual(vis_data["single_shot_groups"], 1)
        self.assertEqual([g["count"] for g in vis_data["groups"]], [3, 2, 1])
        self.assertTrue(vis_data["groups"][2]["single_shot"])
        self.assertEqual(len(vis_data["all_sheet_paths"]), 2)
        for sp in vis_data["all_sheet_paths"]:
            self.assertTrue(Path(sp).is_file())

        # Case B: Same scene split by EXIF DateTimeOriginal gap (2 shots @ 14:00:00-02, 2 shots @ 14:05:00-02)
        exif_dir = self.tmp / "exif_time_split"
        exif_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(self.sharp_img) as base_im:
            upright = ImageOps.exif_transpose(base_im).convert("RGB")
            timestamps = [
                ("t1_a.jpg", "2026:12:29 14:00:00"),
                ("t1_b.jpg", "2026:12:29 14:00:02"),
                ("t2_a.jpg", "2026:12:29 14:05:00"),
                ("t2_b.jpg", "2026:12:29 14:05:03"),
            ]
            for fname, ts in timestamps:
                exif = Image.Exif()
                exif[36867] = ts  # DateTimeOriginal
                exif[306] = ts    # DateTime
                upright.save(exif_dir / fname, format="JPEG", quality=92, exif=exif)

        out_ts = self.tmp / "cull_grouped_ts"
        r_ts = run_cli("cull", str(exif_dir), "--group", "--group-gap", "15", "--out", str(out_ts), "--json")
        self.assertEqual(r_ts.returncode, 0, r_ts.stderr)
        ts_data = json.loads(r_ts.stdout)
        self.assertEqual(ts_data["group_count"], 2)
        self.assertEqual([g["count"] for g in ts_data["groups"]], [2, 2])
        self.assertEqual(ts_data["groups"][0]["time_start"], "2026:12:29 14:00:00")
        self.assertEqual(ts_data["groups"][1]["time_start"], "2026:12:29 14:05:00")

        # Also verify human-readable grouped stdout exits 0
        r_human = run_cli("cull", str(exif_dir), "--group", "--out", str(self.tmp / "cull_grouped_human"))
        self.assertEqual(r_human.returncode, 0, r_human.stderr)
        self.assertIn("Group #1", r_human.stdout)
        self.assertIn("Group #2", r_human.stdout)

    def test_13_pep723_and_friendly_missing_deps(self) -> None:
        cli_text = CLI_PATH.read_text(encoding="utf-8")
        self.assertIn("# /// script", cli_text)
        self.assertIn("opencv-python-headless", cli_text)
        self.assertIn("pillow-heif", cli_text)

        # Verify --help works cleanly and missing dependency message exits with code 2 (no raw traceback)
        probe_script = (
            "import sys; sys.path.insert(0, %r); "
            "import cli; "
            "cli.check_missing_dependencies = lambda: [('cv2', 'opencv-python-headless'), ('PIL', 'Pillow')]; "
            "raise SystemExit(cli.main(['presets', '--json']))"
        ) % str(CLI_PATH.parent)
        proc = subprocess.run([sys.executable, "-c", probe_script], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2)
        self.assertNotIn("Traceback", proc.stderr)
        payload = json.loads(proc.stderr)
        self.assertIn("opencv-python-headless", payload["missing_packages"])
        self.assertIn("uv run", payload["recommended_zero_setup"])
        self.assertIn("pip install -r", payload["pip_install"])

        # Plain-text missing deps check
        probe_text = (
            "import sys; sys.path.insert(0, %r); "
            "import cli; "
            "cli.check_missing_dependencies = lambda: [('cv2', 'opencv-python-headless')]; "
            "raise SystemExit(cli.main(['presets']))"
        ) % str(CLI_PATH.parent)
        proc2 = subprocess.run([sys.executable, "-c", probe_text], capture_output=True, text=True)
        self.assertEqual(proc2.returncode, 2)
        self.assertIn("uv run", proc2.stderr)
        self.assertIn("pip install -r", proc2.stderr)
        self.assertNotIn("Traceback", proc2.stderr)

    def test_14_flushed_skin_no_pink_blotch_regression(self) -> None:
        sys.path.insert(0, str(CLI_PATH.parent))
        import portrait_studio as ps

        # High-luminance slightly flushed pinkish skin (hue ~355 deg, RGB 224,194,192 -> BGR 192,194,224)
        bgr = np.zeros((64, 64, 3), dtype=np.uint8)
        bgr[:, :] = (112, 117, 115)
        bgr[14:48, 16:48] = (192, 194, 224)
        skin_mask = np.zeros((64, 64), dtype=np.float32)
        skin_mask[14:48, 16:48] = 1.0

        rgb_in = bgr[..., ::-1].astype(np.float32) / 255.0
        for preset_key in ("warm_film", "fuji_classic_chrome"):
            cfg = ps.PRESET_RECIPES[preset_key]["recipe"]
            out_hsl = ps._apply_hsl(rgb_in, cfg["hsl"], skin_mask, True)
            out_vib = ps._apply_vibrance_and_saturation(out_hsl, cfg.get("vibrance", 0.0), cfg.get("saturation", 0.0), skin_mask)
            r_in, g_in = float(rgb_in[28, 32, 0]) * 255.0, float(rgb_in[28, 32, 1]) * 255.0
            r_out, g_out = float(out_vib[28, 32, 0]) * 255.0, float(out_vib[28, 32, 1]) * 255.0
            self.assertLessEqual(
                (r_out - g_out) - (r_in - g_in),
                8.0,
                f"{preset_key} spiked R-G on flushed skin: orig={r_in-g_in:.1f}, out={r_out-g_out:.1f}",
            )
        # Soft Korean must preserve natural skin micro-texture (zero blur)
        self.assertEqual(ps.PRESET_RECIPES["soft_korean"]["recipe"].get("clarity", 0), 0)
        self.assertEqual(ps.PRESET_RECIPES["soft_korean"]["recipe"].get("texture", 0), 0)


if __name__ == "__main__":
    unittest.main()
