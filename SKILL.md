---
name: portrait-darkroom
description: Deterministic local portrait burst culling and Lightroom-grade V2.1 float32 darkroom color grading CLI. Use whenever the user asks to cull burst portraits, pick the best or sharpest portrait shot, spot blinks or motion blur, color grade or retouch portraits, brighten backlit faces naturally, apply film/Japanese/Korean/Fuji/Kodak looks, or batch-develop a folder with a PS1 recipe code (连拍选片、人像选片、挑最好看的一张、人像调色、人像修图、暗房调色、提亮人脸、胶片/日系/韩系/富士调色、批量套用配方码).
---

# Portrait Darkroom

Local, deterministic portrait burst culling and Lightroom-grade V2.1 float32 darkroom grading powered by OpenCV YuNet (bundled offline) and guided-filter CIELAB face fill light.

## Non-Negotiable Guardrails

1. **NEVER AI-redraw or regenerate faces.** Do not call image-generation, inpainting, or face-swap models, and do not write ad-hoc PIL/ImageEnhance filters. Every pixel adjustment must go through `scripts/cli.py`.
2. **ALWAYS visually inspect contact sheets before judging.** After running `cull`, `variants`, or `develop`, read/view the generated PNG files with your vision capability before naming a winner or finalizing a look. Never decide from numbers alone — `possible_blink` is only a heuristic hint.
3. **ALWAYS export/develop from untouched originals.** Pass the original photo path on disk to `export-winner` and `develop`. Never re-process contact sheets or compressed previews.
4. **Preserve V2.1 dark-hair & neutral-skin guardrails.** For dark-haired or ash-haired portraits, keep `temperature` restrained (`-18..+18`) and `face_warmth` neutral-to-subtle (`0.0..+0.08`) to avoid cyan/ash casts in hair or overly orange skin.
5. **Communicate like a restrained photographer.** Speak concisely in the user's language (Chinese or English), focusing on visual differences (eyes, expression, skin translucency, contrast, mood) rather than dumping raw parameter jargon.

## Setup & CLI Entrypoint

All commands run via `scripts/cli.py` inside this skill directory (supports JPG, PNG, WebP, TIFF, and iPhone **HEIC/HEIF**; camera RAW files such as `.RAF`/`.ARW`/`.CR3` should be exported to JPG/PNG/HEIC first).

**Prefer zero-setup `uv run`** when `uv` is installed (PEP 723 inline dependencies auto-install `opencv-python-headless`, `Pillow`, `numpy`, and `pillow-heif`); otherwise fall back to `python3`:

```bash
# Preferred (zero virtualenv setup, works out of the box with HEIC):
CLI="uv run <skill_dir>/scripts/cli.py"

# Fallback (if python3 already has requirements.txt installed):
CLI="python3 <skill_dir>/scripts/cli.py"
```

Always pass `--json` when you want structured paths, metrics, and `PS1:...` recipe codes.

## Routing

- **2+ photos from one burst** → **Flow A: Burst Portrait Culling** (`cull`)
- **Mixed shoot folder (multiple poses/locations or >8 photos)** → **Flow A Grouped Mode** (`cull --group`)
- **1 photo** (or continuing with Flow A's winner) → **Flow B: Portrait Darkroom Color Grading**
- **User asks only to brighten the face** → **Flow B Fast Path: `brighten`**
- **User supplies a `PS1:...` recipe code** (single file or entire folder) → **Flow B Fast Path: `develop --recipe`**

---

## Flow A — Burst Portrait Culling

### 1. Run the Culling Engine

Accepts one or more directories (auto-expanded, sorted, skipping hidden & generated output files) and/or explicit file paths (including `.heic`/`.heif`):

```bash
# Single burst (2-10 similar shots):
$CLI cull /path/to/burst_folder --out /tmp/cull --json

# Multi-scene shoot folder (auto-splits into burst groups by EXIF time gap + visual similarity):
$CLI cull /path/to/shoot_folder --group --out /tmp/cull --json
```

Optional tuning flags: `--group-gap 15.0` (max seconds within one burst), `--group-sim 0.72`, `--max-width 2200`, `--face-size 360`.

### 2. Visually Inspect Every Contact Sheet PNG

Open and visually inspect EVERY path in `sheet_paths` (or `all_sheet_paths` when `--group` is used). Each sheet aligns numbered full-frame photos (`#1..#N`) directly above 1:1 high-resolution face & eye crops. In grouped mode, pick the #1 winner for **each** burst group independently.

Combine objective metrics (`eye_sharpness_rel`, `face_luma`, highlight clipping, red flags) with direct visual inspection of:
- Eye sharpness, focus plane, and catchlights
- Genuine open eyes vs. half-blink / squint (do not blindly trust `possible_blink`)
- Relaxed, flattering expression and mouth/jaw naturalness
- Stray hair across eyes, posture, framing, and background distractions

### 3. Name the Clear Winner & Export Losslessly

Declare a single **#1 Winner** (plus optional **#2** if very close) with concise reasons why #1 won and why key alternatives were eliminated. Then copy the untouched original byte-for-byte:

```bash
$CLI export-winner /path/to/winner.jpg --out /path/to/output_dir --json
```

Pass `--png` only if the user explicitly wants an EXIF-upright lossless PNG copy instead of the untouched raw file.

### 4. Natural Next Step

Ask concisely whether the user wants 4 darkroom color-grading options for the winning photo.

---

## Flow B — Portrait Darkroom Color Grading

### Standard Workflow (Analyze → 4-Up Variants → Develop)

1. **Analyze exposure, backlit face balance & color cast:**
   ```bash
   $CLI analyze /path/to/portrait.jpg --json
   ```
2. **Render 4 numbered darkroom variants** (vertical portraits automatically render as a crisp `4x1` horizontal strip with `#1..#4` badges):
   ```bash
   $CLI variants /path/to/portrait.jpg --out /tmp/darkroom/variants.png --json
   ```
   - To list all 8 built-in presets: `$CLI presets --json`
   - Default 4 presets: `natural_clean`, `warm_film`, `cool_japanese`, `fuji_classic_chrome`.
   - Additional 4 presets: `soft_korean`, `kodak_portra`, `fuji_classic_neg`, `golden_cinema`.
   - If the user asks for a specific vibe (e.g. film, Korean, Japanese, cinema) or `analyze` recommends specific presets, pass `--presets p1,p2,p3,p4`. Add `--include-original` only if requested.
3. **Visually inspect `variants.png` & guide user selection:**
   - Describe `#1`–`#4` in 4 crisp one-liners (tone, skin texture, contrast, mood).
   - Invite the user to pick `#1..#4` and optionally add plain-language tweaks (e.g., *"Pick #2, brighten face slightly, darken background a bit"*).
4. **Develop full-resolution lossless output:**
   - Map natural-language tweaks into `--override '{...}'` JSON using safe ranges below:
     - **Face fill light:** `face_brighten` (`0.0..1.0`), `face_warmth` (`-1.0..1.0`; keep `0.0..+0.08` on dark hair)
     - **Tone:** `exposure` (`-2.0..2.0`), `highlights` (`-100..100`), `shadows` (`-100..100`), `whites`, `blacks`, `contrast`, `fade` (`0..100`)
     - **Color:** `temperature` (`-100..100`; keep `-18..+18` on dark hair), `tint`, `vibrance`, `saturation`
     - **Background separation:** `background_exposure` (`-1.5..1.5`, negative darkens background subtly)
     - **8-band HSL:** `hsl.{red,orange,yellow,green,aqua,blue,purple,magenta}.{hue,saturation,luminance}` (`protect_skin_in_hsl` defaults to `true`)
     - **Texture & mood:** `split_tone`, `clarity`, `texture`, `sharpen`, `vignette`, `grain`
   - Render at full resolution (default lossless `png`; use `--format jpeg --quality 95` for smaller sharing files):
     ```bash
     $CLI develop /path/to/portrait.jpg \
       --preset warm_film \
       --override '{"face_brighten": 0.52, "background_exposure": -0.15}' \
       --out /path/to/output/developed.png \
       --format png --json
     ```
5. **Visually verify the final image**, report the saved file path, and print the shareable `PS1:...` `recipe_code` in a code block so the user can reuse the exact look in future sessions or batch-develop an entire folder.

### Fast Path — Brighten Face Only

When the user only wants natural backlit face fill light without changing the rest of the frame:

```bash
$CLI brighten /path/to/portrait.jpg --amount 0.45 --warmth 0.02 --out /path/to/brightened.png --json
```

### Fast Path — Reuse a `PS1:...` Recipe (Single Photo or Batch Folder)

Apply a saved `PS1:...` recipe (or preset) to one photo or an **entire folder** in one command:

```bash
# Single photo with optional override
$CLI develop /path/to/new_photo.jpg --recipe "PS1:..." --override '{"exposure": 0.1}' --out /path/to/out.png --json

# Batch-develop an entire shoot folder with identical color science
$CLI develop /path/to/shoot_folder --recipe "PS1:..." --out /path/to/developed_folder --format jpeg --quality 95 --json
```

### Inspecting a Saved Recipe Code

```bash
$CLI decode-recipe "PS1:..." --json
```
