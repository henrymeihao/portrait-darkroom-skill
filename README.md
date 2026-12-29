# Portrait Darkroom Skill

**100% local, deterministic portrait burst culling and Lightroom-grade V2.1 float32 darkroom color grading** packaged as an open-source Agent Skill for **Claude Code, Codex, Antigravity, Cursor, and OpenClaw**.

- **Zero AI face distortion** — pure float32 optical/color-science math and guided-filter CIELAB face fill light; never redraws or inpaints facial features.
- **Zero cloud uploads & zero virtualenv setup** — runs 100% offline with bundled OpenCV YuNet (`yunet_weights.py`) and PEP 723 inline metadata (`uv run scripts/cli.py ...` works out of the box).
- **iPhone HEIC + Multi-Burst Grouping** — natively decodes `.heic`/`.heif` (via `pillow-heif`, with automatic macOS `sips` zero-install fallback) and splits mixed shoot folders into per-scene bursts with `cull --group`.
- **Vision-first contact sheets** — generates high-contrast aligned Full-Frame + 1:1 Eye/Face Crop sheets so your agent *sees* catchlights, blinks, and micro-expressions before judging.
- **Shareable `PS1:...` recipe codes** — reproduce the exact grade across sessions or batch-develop an entire shoot folder in one command.

---

## Visual Showcase

### 1. Burst Portrait Culling (Full-Frame + 1:1 Aligned Face Strip)
Every burst photo is EXIF-corrected, scored for eye-local sharpness and face exposure, and tiled above its aligned 1:1 face crop so your agent can visually verify eyes and expressions before exporting the untouched original byte-for-byte.

![Burst Culling Contact Sheet](assets/cull_contact_sheet.png)

### 2. 4-Up Portrait Darkroom Variants (`4x1` Vertical-Portrait Strip)
Compare 4 curated portrait looks side-by-side with `#1`–`#4` badges, pick a favorite, and tweak it in plain language (*"Pick #2, lift face slightly, darken background"*).

![4x1 Darkroom Variants](assets/darkroom_variants_4x1.png)

### 3. Full-Resolution Lossless Develop (V2.1 Float32 Pipeline)
Preserves EXIF orientation, ICC color profiles, dark-hair neutral balance, and natural skin micro-texture — plus prints a compact `PS1:...` recipe code for batch reuse.

![Developed Warm Film Portrait](assets/developed_warm_film.png)

---

## Why an Agent Skill Beats an MCP Server for Local Portraits

| Dimension | Agent Skill + Local CLI | MCP Server |
| :--- | :--- | :--- |
| **24–50MP Photo I/O** | Direct zero-copy local file reads & writes | Slow base64 / JSON-RPC transport bloat |
| **Setup & Runtime** | Drop in one folder, zero daemons or ports | Requires server lifecycle, JSON config, restarts |
| **Context Efficiency** | Progressive disclosure — loaded only when triggered | Tool schemas permanently consume context window |
| **Cross-Agent Portability** | Works identically in Claude Code, Codex, Antigravity, Cursor, OpenClaw | Per-client MCP config & capability quirks |
| **Standalone Usability** | Run `scripts/cli.py` directly in shell, Finder scripts, or CI | Coupled to an MCP host |

---

## 1-Command Install

Install directly into Claude Code, Codex, Antigravity, Cursor, OpenClaw, and other compatible agents via [`skills.sh`](https://skills.sh):

```bash
npx skills add henrymeihao/portrait-darkroom-skill
```

Or clone directly into your agent's skills directory:

```bash
# Claude Code (user-global)
git clone https://github.com/henrymeihao/portrait-darkroom-skill.git ~/.claude/skills/portrait-darkroom

# Codex CLI (user-global)
git clone https://github.com/henrymeihao/portrait-darkroom-skill.git ~/.codex/skills/portrait-darkroom

# Antigravity (user-global)
git clone https://github.com/henrymeihao/portrait-darkroom-skill.git ~/.gemini/antigravity/skills/portrait-darkroom

# Cursor (project-local)
git clone https://github.com/henrymeihao/portrait-darkroom-skill.git .cursor/skills/portrait-darkroom

# OpenClaw
git clone https://github.com/henrymeihao/portrait-darkroom-skill.git ~/.openclaw/skills/portrait-darkroom
```

### Runtime Dependencies (Two Options)

- **Option A — Zero setup with [`uv`](https://docs.astral.sh/uv/) (Recommended):** `scripts/cli.py` embeds PEP 723 inline dependencies (`opencv-python-headless`, `Pillow`, `numpy`, `pillow-heif`), so `uv run scripts/cli.py ...` runs immediately with zero manual `pip install`.
- **Option B — Standard Python:**
  ```bash
  pip install -r requirements.txt
  ```
  *(If any package is missing, `cli.py` prints exact `uv run` and `pip install` recovery commands with exit code `2` instead of a raw traceback.)*

## Supported Formats & Boundaries

| Format | Support | Notes |
| :--- | :--- | :--- |
| **JPG / JPEG / PNG / WebP / TIFF / BMP** | Full | Preserves EXIF orientation & ICC color profiles |
| **iPhone HEIC / HEIF** | Full | Native via `pillow-heif` (auto-bundled in `uv run`); zero-install `sips` fallback on macOS |
| **Camera RAW (`.RAF`, `.ARW`, `.CR3`, `.DNG`)** | Not yet | Export camera straight-out-of-camera JPG or convert to PNG/JPG first |

---

## CLI Quickstart

```bash
# Zero-setup with uv (or replace with: CLI="python3 scripts/cli.py")
CLI="uv run scripts/cli.py"

# 1. List all 8 curated portrait presets
$CLI presets

# 2. Flow A: Cull a single burst folder (supports JPG/PNG/WebP/TIFF/HEIC)
$CLI cull ./burst_folder --out ./cull_out --json

# 2b. Multi-scene shoot folder: auto-split into separate burst groups (by EXIF time gap + visual similarity)
$CLI cull ./full_day_shoot --group --group-gap 15 --out ./cull_grouped --json

# 3. Export winning photo untouched byte-for-byte (or add --png for upright lossless PNG)
$CLI export-winner ./burst_folder/IMG_001.heic --out ./winner_out

# 4. Flow B: Analyze exposure, backlit face diff & recommended presets
$CLI analyze ./winner_out/best_shot_IMG_001.heic

# 5. Render 4-up numbered variants sheet (4x1 strip for vertical portraits)
$CLI variants ./winner_out/best_shot_IMG_001.heic --out ./out/variants.png
$CLI variants ./winner_out/best_shot_IMG_001.heic --presets soft_korean,kodak_portra,fuji_classic_neg,golden_cinema --out ./out/film_variants.png

# 6. Develop full-resolution lossless PNG (with optional natural-language overrides)
$CLI develop ./winner_out/best_shot_IMG_001.heic \
  --preset warm_film \
  --override '{"face_brighten": 0.50, "background_exposure": -0.15}' \
  --out ./out/final.png --format png

# 7. Batch-develop an entire folder with the printed PS1:... recipe code
$CLI develop ./burst_folder --recipe "PS1:..." --out ./out/batch_graded --format jpeg --quality 95

# 8. Fast path: natural backlit face fill light only
$CLI brighten ./photo.jpg --amount 0.45 --warmth 0.02 --out ./out/brightened.png

# 9. Inspect any PS1:... recipe code
$CLI decode-recipe "PS1:..."
```

---

## Built-in 8 Curated Portrait Presets

| Key | Label | Style Summary |
| :--- | :--- | :--- |
| `natural_clean` `*` | Clean Natural | Balanced highlights/shadows, natural face lift, true-to-life skin texture |
| `warm_film` `*` | Warm Film | Warm amber highlights, gentle film fade, burgundy red control & fine grain |
| `cool_japanese` `*` | Cool Japanese | Airy bright exposure, soft low contrast, creamy skin & clean cool ambience |
| `fuji_classic_chrome` `*` | Fuji Classic Chrome | Editorial muted greens/blues, grounded shadows, crisp documentary depth |
| `soft_korean` | Soft Korean Skin | Luminous porcelain skin translucency, soft micro-contrast, subtle rosy-clean cast |
| `kodak_portra` | Kodak Portra 400 | Classic peach skin tones, smooth highlight roll-off, warm airy grain |
| `fuji_classic_neg` | Fuji Classic Neg | Retro negative contrast, deep reds, warm highlights against cool-teal shadows |
| `golden_cinema` | Golden Cinema | Golden-hour warmth, subtle background darkening (`-0.14 EV`), cinematic split tone |

`*` Included in the default 4-up `variants` sheet.

---

## Running Tests

```bash
python3 -m unittest -v tests/test_cli.py
```

---

## 中文简介

**Portrait Darkroom Skill** 是一套 100% 本地运行的开源 Agent Skill（兼容 Claude Code、Codex、Antigravity、Cursor、OpenClaw），支持 `uv run` 免配环境直接运行，提供两大核心摄影后期工作流：

1. **连拍人像选片（`cull` / `cull --group` + `export-winner`）**：支持 JPG / PNG / WebP / TIFF 与 iPhone **HEIC/HEIF**，支持整文件夹多场景自动按拍摄时间间隔与画面相似度分组成独立连拍，内置离线 YuNet 人脸/眼部检测与眼部局部锐度评估，输出「编号全图 + 对齐 1:1 高清眼部放大条」对比拼图供 Agent 肉眼复核，再逐字节无损拷贝原图导出冠军照片。
2. **Lightroom 级 V2.1 人像暗房调色（`analyze` + `variants` + `develop` + `brighten`）**：纯 float32 数学调色与导向滤波 CIELAB 面部补光，**绝不 AI 重绘人脸**；支持 8 套精选人像预设、4x1 竖图横条对比、自然语言微调参数，并输出可跨会话复制的 `PS1:...` 配方码，一条命令即可对整目录照片批量套用同款调色。（注：相机 RAW 格式 `.RAF`/`.ARW`/`.CR3` 需先导出为 JPG/PNG/HEIC 再处理。）

---

## License

MIT License — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
