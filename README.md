<div align="center">
  <img src="MKCsPixelBloomStudiosLogo.jpeg" alt="MKC's PixelBloom Studio Logo" width="160" style="border-radius: 20px;" />
  <h1>MKC's PixelBloom Studio</h1>
  <p><strong>GPU-Accelerated Generative &amp; Particle Art Desktop Studio</strong></p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12+" />
    <img src="https://img.shields.io/badge/PySide6-Qt6-41CD52?style=for-the-badge&logo=qt&logoColor=white" alt="PySide6" />
    <img src="https://img.shields.io/badge/ModernGL-OpenGL%203.3%20Core-CC5500?style=for-the-badge&logo=opengl&logoColor=white" alt="ModernGL" />
    <img src="https://img.shields.io/badge/GLSL-330%20Core-F27A2E?style=for-the-badge&logo=opengl&logoColor=white" alt="GLSL 330" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey?style=for-the-badge" alt="CC BY-NC 4.0" /></a>
  </p>

  <p>
    Transform any 2D image into interactive, high-aesthetic 2.5D/3D generative particle art with real-time GLSL shaders, HDR Bloom, audio-reactive FFT motion, and deterministic high-resolution MP4 / GIF / WebP / PNG export.
  </p>
</div>

---

## ✨ Features

### 🎨 14 Real-Time GPU Effects
| Effect | Description |
| :--- | :--- |
| **Particle Wind** | 2.5D depth-mapped particle cloud with organic wind, breathing motion, and cursor repulsion. |
| **Diamond Glow** | Luminous 4-point diamond/star grid layered with fBm smoke & light waves. |
| **Brush & Feather Strokes** | Painterly GPU stroke ribbons and delicate feather-like particle trails. |
| **3D Bouquet Generator** | Samples your flower image into a full 3D procedural bouquet with curved petals, kraft paper cone, tissue wrap, foliage, and satin ribbon. |
| **3D Particle Bouquet & Butterfly** | 130K+ volumetric shaded 3D point-cloud bouquet of Stargazer lilies, spiral roses, folded paper wrap, ribbon bow, 360° turntable, and an animated flapping 3D Morpho butterfly. |
| **3D Blooming Tulip Bouquet** | GPU-morphed volumetric 3D tulips blooming smoothly from closed buds to flared veined cups with glistening dewdrops, inner stamens, and arching foliage. |
| **Luminous Silk Threads & Flowers** | Sculpted 3D ruffled blossoms (or your uploaded image) woven with hundreds of undulating additive HDR silk light-strands and floating sparks. |
| **Glass Shimmer & Silk Smoke** | Frosted glass glow body paired with floating silk-smoke light sparks. |
| **3D ASCII Bloom & Art** | Real-time 3D blooming ASCII flower garden (stems, leaves, 6-tier petals, camera tour, phosphor trails & pollen), Dual-Light Breathing ASCII Photo, and 3D depth-lit ASCII relief. |
| **Swirling ASCII Flow** | Van Gogh / Starry Night style multi-vortex curl flow-field painted with angle-oriented directional ASCII brushstrokes. |
| **Ember Burn ASCII Reveal** | Sealed ASCII parchment burns away with molten fBm fire fronts and rising ember sparks to reveal your artwork (with optional ASCII Heart / Neon Frame mask). |
| **Text Cloud** | 2.5D typography cloud using a proportional GPU font atlas — supports custom text or 100+ language presets. |
| **Pixel Streaks** | 2-layer GPU pixel sorting & anamorphic light filaments driven by luminance thresholds. |
| **Multi-Image Morph** | Smooth particle morphing between 2–5 images with 3D Simplex + Curl Noise and a timeline scrubber. |

### 🎬 Studio Capabilities
- **5 Cinematic Intro Modes:** Switchable entrance animations with instant replay (`R`).
- **Real-Time HDR Bloom:** 2-stage bright-pass + Gaussian Ping-Pong FBO bloom with additive blending.
- **Audio-Reactive Engine:** Load `.mp3` / `.wav` tracks for real-time FFT Bass/Mid/Treble shader reactivity — synchronized in both live preview and AAC-muxed MP4 export.
- **Smart Background Removal & Single-Flower Isolation:** 3 modes — fast **Smart Subject** (auto screenshot-bar trim + GrabCut/adaptive background cleanup), manual luminance threshold, or 1-click AI segmentation (`rembg` in `QThread`), plus automatic single-bloom extraction so multi-flower photos never stamp cluttered duplicates into bouquets.
- **Diamond-Code Mosaic, Velvet Shimmer & God-Ray Engine:** Shared GPU post-pass transforming solid sculpted 3D meshes into micro-code diamond tiles, glittering velvet shimmer, or silky 3D lighting with warm volumetric sunbeams and drifting pixel-petals.
- **Interactive 2.5D Camera:** Smooth mouse orbit, scroll zoom, cursor particle repulsion, and **Auto-Sway** pendulum camera mode.
- **Code / Terminal Overlay:** Optional live-typing GLSL code & terminal frame overlay included directly in exports.
- **Deterministic High-Res Export:** Offscreen FBO rendering for **PNG**, **MP4** (H.264 + AAC), **Optimized 2-Pass GIF** (WhatsApp/social friendly), and **Animated WebP** across `9:16 Reels`, `1:1 Square`, `16:9 Landscape`, or free aspect ratios.
- **JSON Presets:** Save and reload any effect + parameter configuration in one click.

---

## 🚀 Quick Start

### Prerequisites
- Python **3.12+**
- OpenGL **3.3 Core Profile** compatible GPU
- `ffmpeg` installed on your system (for MP4, GIF, WebP export & audio decoding)

### Installation

```bash
git clone https://github.com/Mekace/MKC-PixelBloom-Studio.git
cd MKC-PixelBloom-Studio

python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run

```bash
python main.py
```

You can also pass an image path directly on launch, or simply drag & drop any `.jpg`, `.png`, or `.webp` onto the window:

```bash
python main.py /path/to/image.jpg
```

---

## ⌨️ Controls & Shortcuts

| Action | Input |
| :--- | :--- |
| **Orbit 2.5D Camera** | Left-click + Drag |
| **Zoom In / Out** | Mouse Wheel |
| **Reset Camera** | Double-click canvas (or `Sıfırla` button) |
| **Play / Pause** | `Space` |
| **Replay Intro** | `R` |
| **Load Image** | Drag & drop onto window or `Görsel Yükle` |

---

## 🗂️ Architecture

```text
MKC-PixelBloom-Studio/
├── main.py                     # OpenGL 3.3 Core entry point
├── requirements.txt
├── core/
│   ├── image_processor.py      # Image loading, rembg AI cutout, depth/luminance sampling
│   ├── renderer.py             # ModernGL engine, HDR Ping-Pong Bloom, camera, offscreen FBO
│   ├── exporter.py             # QThread deterministic PNG / MP4 / GIF / WebP exporter
│   ├── audio_analyzer.py       # FFmpeg + SciPy FFT Bass/Mid/Treble analyzer
│   ├── code_overlay.py         # Live GLSL code & terminal frame renderer
│   └── preset_manager.py       # JSON preset persistence
├── effects/                    # Modular GPU effect classes (BaseEffect subclasses)
├── shaders/                    # GLSL 330 Core .vert / .frag shaders & Bloom passes
├── ui/                         # PySide6 dark-themed studio UI (Space Black / Burnt Orange)
└── presets/                    # User-saved .json presets
```

---

## 📄 License

This project is licensed under the **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** license — see the [LICENSE](LICENSE) file for details.

- **Allowed:** Personal, educational, and non-commercial use, modification, and sharing with attribution.
- **Not Allowed:** Commercial use without prior written permission from the author.

---

<div align="center">
  <sub>Built with Python, PySide6 &amp; ModernGL by <strong>MKC</strong>.</sub>
</div>
