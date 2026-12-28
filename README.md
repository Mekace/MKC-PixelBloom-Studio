<div align="center">
  <img src="MKCsPixelBloomStudiosLogo.jpeg" alt="MKC's PixelBloom Studio Logo" width="160" style="border-radius: 20px;" />
  <h1>MKC's PixelBloom Studio</h1>
  <p><strong>GPU-Accelerated Generative Particle Art, 3D Bouquets, Seamless Zoom Tunnel &amp; 12-Mode Typography/SVG Studio</strong></p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12+" />
    <img src="https://img.shields.io/badge/PySide6-Qt6-41CD52?style=for-the-badge&logo=qt&logoColor=white" alt="PySide6" />
    <img src="https://img.shields.io/badge/ModernGL-OpenGL%203.3%20Core-CC5500?style=for-the-badge&logo=opengl&logoColor=white" alt="ModernGL" />
    <img src="https://img.shields.io/badge/GLSL-330%20Core-F27A2E?style=for-the-badge&logo=opengl&logoColor=white" alt="GLSL 330" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey?style=for-the-badge" alt="CC BY-NC 4.0" /></a>
  </p>

  <p>
    Transform any 2D photo, vector <code>.svg</code> logo, or UTF-8 text into interactive 60+ FPS generative art with real-time GLSL shaders, HDR Bloom, live microphone / system audio reactivity, foreground typography layer compositing, and deterministic single or batch PNG / Transparent RGBA PNG / MP4 / GIF / WebP export.
  </p>
</div>

---

## 🎬 Showcase

<div align="center">
  <table>
    <tr>
      <td align="center">
        <img src="assets/demo_3d_bouquet.webp" alt="3D Particle Bouquet &amp; Morpho Butterfly" width="360" /><br />
        <sub><strong>3D Particle Bouquet &amp; Butterfly</strong> — Solid 3D Diamond-Code Mosaic &amp; God-Rays</sub>
      </td>
      <td align="center">
        <img src="assets/demo_typography_scramble.webp" alt="Typography FX Scramble Decode" width="360" /><br />
        <sub><strong>Typography FX</strong> — Terminal Scramble Decode &amp; CRT Phosphor Glow</sub>
      </td>
    </tr>
  </table>
</div>

---

## ✨ Features

### 🎨 16 Real-Time GPU Effects
| Effect | Description |
| :--- | :--- |
| **Particle Wind** | 2.5D depth-mapped particle cloud with organic wind, breathing motion, and cursor repulsion. |
| **Diamond Glow** | Luminous 4-point diamond/star grid layered with fBm smoke & light waves. |
| **Brush & Feather Strokes** | Painterly GPU stroke ribbons and delicate feather-like particle trails. |
| **3D Bouquet Generator** | Isolates single blooms from your photo into a full 3D procedural bouquet with curved petals, kraft paper cone, tissue wrap, foliage, and satin ribbon. |
| **3D Particle Bouquet & Butterfly** | Solid 3D mesh bouquet of Stargazer lilies, spiral roses, folded paper wrap, ribbon bow, 360° turntable, and an animated flapping 3D Morpho butterfly (with Diamond-Code Mosaic, Shimmer, or Silk 3D lighting + God-Rays). |
| **3D Blooming Tulip Bouquet** | GPU-morphed 3D tulips blooming smoothly from closed buds to veined cups with dewdrops, kraft cone, satin bow, and arching foliage. |
| **Luminous Silk Threads & Flowers** | Sculpted 3D ruffled blossoms (or your uploaded image) woven with hundreds of undulating additive HDR silk light-ribbons and floating sparks. |
| **Glass Shimmer & Silk Smoke** | Frosted glass glow body paired with floating silk-smoke light sparks. |
| **3D ASCII Bloom & Art** | Real-time 3D blooming ASCII flower garden (stems, leaves, 6-tier petals, camera tour, phosphor trails & pollen), Dual-Light Breathing ASCII Photo, and 3D depth-lit ASCII relief. |
| **Swirling ASCII Flow** | Van Gogh / Starry Night style multi-vortex curl flow-field painted with angle-oriented directional ASCII brushstrokes. |
| **Ember Burn ASCII Reveal** | Sealed ASCII parchment burns away with molten fBm fire fronts and rising ember sparks to reveal your artwork (with optional ASCII Heart / Neon Frame mask). |
| **Text Cloud** | 2.5D typography cloud using a proportional GPU font atlas — supports custom text or 100+ language presets. |
| **Pixel Streaks** | 2-layer GPU pixel sorting & anamorphic light filaments driven by luminance thresholds. |
| **Multi-Image Morph** | Smooth particle morphing between 2–5 images with 3D Simplex + Curl Noise and a timeline scrubber. |
| **Seamless Zoom Tunnel** | Multi-photo (2–10 images) 3D Z-tunnel with CIELAB Held-Karp **Auto-Sort**, smart CIELAB or click-to-pick **Manual Portal** targeting, exponential zoom (`exp(k·t)`), 14K dispersion particles, 12-tap Radial Motion Blur, Color Bridge Bloom, and seamless infinite loop. |
| **Typography FX (12 GPU Modes + SVG/PNG Logo FX)** | Full UTF-8 / Turkish typography & vector `.svg` / `.png` logo studio powered by dual-channel `RG16F` SDF normal mapping and 40K–100K particle morphing. Includes **Text Morph**, **Image-to-Text Morph**, **Kinetic Streaks & Glitch**, **Liquid & Smoke Reveal**, **Scramble Decode**, **Plasma Neon Aura (`10 ZONE`)**, **Ice Glass & Liquid Chrome (`Stay`)**, **Holographic Iridium Foil (`Shine`)**, **Volumetric Light Rays (`Haze`)**, **Dual-Tone Halftone (`Inky`)**, **Blue-Silver 3D Chrome**, and **Y2K Acid Liquid Melt**. Supports **Transparent RGBA PNG** overlay export. |

### 🎬 Studio Capabilities
- **Vector SVG & PNG Logo FX:** Drop any `.svg` or transparent `.png` logo onto the studio to apply all 12 real-time GPU chrome, plasma aura, volumetric ray, halftone, liquid melt, or particle morph styles (including `Logo ↔ Text` transitions).
- **Live Layer Compositor (`Metin Katmanı`):** Composite any live GPU Typography FX style or SVG logo directly on top of any background effect (e.g., 3D Lily Bouquet + 3D Glass Chrome title) with scale, vertical position, opacity, and Normal/Additive blending — included identically in all exports and presets.
- **Live Microphone & System Audio Reactivity:** Real-time 60 FPS FFT Bass/Mid/Treble analysis from either **loaded audio tracks** (`.mp3`/`.wav`/`.flac`/`.ogg` with synced AAC MP4 muxing) or **live microphone & PipeWire/PulseAudio system audio loopback** (reacts live to music playing on your PC).
- **10 Built-in Studio Presets (`presets/`):** One-click curated presets covering Neon Plasma, 3D Liquid Glass, Holographic Foil, Haze Rays, Halftone Inky, Acid Melt, Starry Night ASCII, 3D Bouquet + Stay Layer Compositor, Seamless Reels Zoom, and Glass Smoke — plus save/delete your own JSON presets.
- **Batch GPU Exporter (`Toplu`):** Export multiple **Presets**, multiple **Images**, or multiple **Text Lines** (including transparent RGBA PNG overlay packs) sequentially through a single high-speed offscreen GPU context.
- **5 Cinematic Intro Modes & Auto-Sway:** Switchable entrance animations (`R` to replay) + pendulum 2.5D camera motion.
- **Smart Background Removal & Single-Flower Isolation:** Fast **Smart Subject** (auto screenshot-bar trim + GrabCut), manual luminance threshold, or 1-click AI cutout (`rembg` in `QThread`), plus automatic single-bloom extraction for multi-flower photos.
- **Code / Terminal Overlay (`Kod Çerçevesi`):** Optional live-typing GLSL shader code & terminal frame overlay included directly in exports.
- **Deterministic High-Res Export:** Offscreen FBO rendering for **PNG** (RGB & Transparent RGBA), **MP4** (H.264 + AAC), **Optimized 2-Pass GIF**, and **Animated WebP** across `9:16 Reels`, `1:1 Square`, `16:9 Landscape`, or free aspect ratios.

---

## 🚀 Quick Start

### Prerequisites
- Python **3.12+**
- OpenGL **3.3 Core Profile** compatible GPU
- `ffmpeg` installed on your system (for MP4, GIF, WebP export & audio decoding)
- *(Optional on Linux for live system audio loopback)* PipeWire / PulseAudio (`pactl`, `parec`)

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

You can also pass an image path directly on launch, or simply drag & drop any `.jpg`, `.png`, `.webp`, `.svg` logo, or `.mp3`/`.wav` audio file onto the window:

```bash
python main.py /path/to/image.jpg
```

---

## ⌨️ Controls & Shortcuts

| Action | Input |
| :--- | :--- |
| **Orbit 2.5D Camera** | Left-click + Drag |
| **Zoom In / Out** | Mouse Wheel |
| **Pick Manual Portal** *(Seamless Zoom)* | Left-click target region on canvas |
| **Reset Camera** | Double-click canvas (or `Sıfırla` button) |
| **Play / Pause** | `Space` |
| **Replay Intro** | `R` |
| **Load Image** | `Ctrl+O` or drag & drop onto window |
| **Open Export** | `Ctrl+E` or `Export` / `Toplu` buttons |

---

## 🗂️ Architecture

```text
MKC-PixelBloom-Studio/
├── main.py                     # OpenGL 3.3 Core entry point
├── requirements.txt
├── core/
│   ├── image_processor.py      # Smart Subject / GrabCut / rembg AI cutout, single-flower isolation, sampling
│   ├── text_processor.py       # UTF-8 font scanner, SVG/PNG logo rasterizer, RG16F dual-channel SDF & particles
│   ├── renderer.py             # ModernGL engine, HDR Ping-Pong Bloom, Layer Compositor, RGB/RGBA offscreen FBO
│   ├── mosaic_pass.py          # Shared Solid-3D -> Diamond-Code Mosaic, Shimmer & God-Ray post-pass
│   ├── exporter.py             # QThread deterministic single & Batch PNG/RGBA/MP4/GIF/WebP exporter
│   ├── audio_analyzer.py       # FFmpeg + SciPy FFT Bass/Mid/Treble analyzer for audio files
│   ├── live_audio.py           # Real-time 60 FPS Microphone (QtAudioSource) & System Loopback (parec) FFT engine
│   ├── code_overlay.py         # Live GLSL code & terminal frame renderer
│   └── preset_manager.py       # JSON preset persistence (with Layer Compositor support)
├── effects/                    # 16 Modular GPU effect classes (BaseEffect subclasses)
├── shaders/                    # 62 GLSL 330 Core .vert / .frag shaders & Bloom passes
├── ui/                         # PySide6 dark-themed studio UI (Space Black / Burnt Orange / Mellow White)
└── presets/                    # 10 built-in curated studio .json presets + user presets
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
