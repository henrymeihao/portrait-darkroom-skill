# Third-Party Notices

This project (`portrait-darkroom-skill`) incorporates or depends on the following third-party software and model weights.

---

## Original Works

All Portrait Darkroom V2.1 float32 color-grading logic (`darkroom.py`), guided-filter CIELAB face brightening (`portrait.py`), burst portrait culling & auto-grouping logic (`cull_core.py`), unified engine packaging (`scripts/portrait_studio.py`), CLI wrapper (`scripts/cli.py`), tests, and skill documentation are original works by **henrymeihao**, licensed under the [MIT License](LICENSE).

---

## Bundled Third-Party Model Weights

### OpenCV YuNet (`face_detection_yunet_2023mar.onnx`)

- **Location in repository:** `scripts/yunet_weights.py` (compressed base64-encoded ONNX weights, 232,589 raw bytes)
- **SHA-256:** `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`
- **Upstream Commit:** `3cc26e7f1014a5ee5d74a42acee58bafc9d0a310`
- **Authors / Upstream:** Shiqi Yu (`libfacedetection`) & OpenCV Model Zoo
- **Source URLs:**
  - https://github.com/ShiqiYu/libfacedetection
  - https://huggingface.co/opencv/face_detection_yunet
- **License:** MIT License

```text
MIT License

Copyright (c) 2018-2023 Shiqi Yu / OpenCV Zoo Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Runtime Dependencies (Not Bundled)

The following Python packages are installed at runtime via `requirements.txt` or PEP 723 inline script metadata (`uv run`):

### OpenCV (`opencv-python-headless`)

- **Homepage:** https://opencv.org/ / https://github.com/opencv/opencv-python
- **License:** Apache License 2.0 (`Apache-2.0`)

### Pillow (`PIL`)

- **Homepage:** https://python-pillow.org/ / https://github.com/python-pillow/Pillow
- **License:** MIT-CMU / Historical Permission Notice and Disclaimer (`MIT-CMU` / `HPND`)

### NumPy (`numpy`)

- **Homepage:** https://numpy.org/ / https://github.com/numpy/numpy
- **License:** BSD 3-Clause License (`BSD-3-Clause`)

### pillow-heif *(Optional / `uv run` HEIC & HEIF codec)*

- **Homepage:** https://github.com/bigcat88/pillow_heif
- **License:** Apache License 2.0 (`Apache-2.0`), dynamically/statically wrapping **libheif** (GNU Lesser General Public License v3.0, `LGPL-3.0`, https://github.com/strukturag/libheif)
