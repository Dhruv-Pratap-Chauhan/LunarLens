# LunarLens — Project Rules

## Project Overview

LunarLens is a Chandrayaan-2 multi-modal lunar image registration system. It
co-registers OHRC, TMC-2, and IIRS imagery onto a common lunar basemap using
SuperPoint + LightGlue feature matching, DINOv2 cross-modal similarity,
multi-scale dense alignment with FFT correlation, and Monte Carlo uncertainty.

## Tech Stack

- **Frontend**: Web app — FastAPI (`server/`) serving plain HTML/CSS/JS + Three.js (`web/`); landing page + 3 workspaces
- **Backend**: Python 3.10+ — PyTorch, OpenCV, kornia, LightGlue, DINOv2, rasterio
- **Deployment**: `deploy.sh` → shared Ubuntu VPS (systemd `lunarlens.service` on 127.0.0.1:8050, nginx + certbot) at https://lunarlens.online
- **Key Entry Points**: `start.sh` / `server/main.py` (web app), `src/pipeline.py` (core pipeline), `benchmark.py` (evaluation), `run_demo.py` (CLI demo)

## Directory Structure

```
server/                 — FastAPI app: JSON API, job queue (SSE progress), static site
web/                    — Landing page (3D story) + workspaces (Quick Demo, Multi-Sensor Fusion, Register Any Pair)
src/
  config.py             — DEVICE auto-detect (CUDA→MPS→CPU), MODEL_SIZE profiles, constants
  pipeline.py           — LunarRegistrationPipeline orchestrator
  matcher.py            — DINOv2 embeddings + SuperPoint + LightGlue matching
  dense_align.py        — FFT sweep + window NCC + sub-pixel refinement fallback
  scale_pyramid.py      — GSD scale-normalizing pyramid matcher
  hierarchical.py       — Coarse-to-fine 256→1024px registration
  geometric_verify.py   — USAC_ACCURATE RANSAC + degeneracy gates + spatial coverage
  uncertainty.py        — MC Dropout descriptor perturbation (10 passes)
  preprocessing.py      — Intensity normalization, CLAHE, Gaussian smoothing
  data_loader.py        — Image I/O, resize, float normalization
  registration.py       — warp_image(), create_blended_overlay()
  visualize.py          — Side-by-side match visualization
  geotiff_io.py         — Rasterio GeoTIFF + PDS4/ISIS windowed reader
  isro_pds4.py          — Dependency-free PDS4 XML parser + np.memmap slicing
  evaluation.py         — RMSE, inlier count, inlier ratio metrics
  fetch_lunar_data.py   — NASA Moon Trek WMTS tile client
  fetch_quickmap.py     — LROC QuickMap south polar stereographic tiles
  build_demo_data.py    — Demo dataset builder
  build_isro_data.py    — ISRO dataset builder
  generate_sample_data.py — Synthetic crater test pairs
data/                   — Input imagery (sample/ and real/)
output/                 — Registration results
assets/                 — Static assets (textures, branding)
docs/                   — Technical reports (BENCHMARKS.md, DATA.md, ROADMAP.md)
```

## Coding Conventions

- **Imports**: `from __future__ import annotations` in backend modules. Grouped: stdlib → third-party → web/viz → local (`from src.xxx import ...`), separated by blank lines
- **Path Resolution**: `sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))` in entry points
- **Docstrings**: Comprehensive module headers explaining physical/mathematical motivation. Function docstrings use Google style with `Args:` and `Returns:` sections
- **Naming**: snake_case functions/variables, PascalCase classes, UPPER_SNAKE constants, `_private` prefix for internal helpers
- **Type hints**: Preferred on all public function signatures
- **Comments**: Explain *why* (citing A/B tests from docs/BENCHMARKS.md), not *what*
- **Exception suppression**: `# noqa: BLE001` used intentionally for broad `except Exception:` blocks where degraded operation is required

## Critical Rules

1. **Never modify `src/config.py` DEVICE detection** without explicit permission — it actively probes CUDA with a real matmul, not just `torch.cuda.is_available()`
2. **Never hardcode device strings** — always use `from src.config import DEVICE`
3. **Always preserve existing docstrings and comments** unless directly relevant to the change
4. **Image format boundaries**: OpenCV uses BGR (H,W,C) uint8. PyTorch uses (B,C,H,W) float32. Convert explicitly at boundaries. Use `_to_unit_range()` for safe float normalization
5. **Resampling discipline**: Downscale with `cv2.INTER_AREA` (anti-aliased), upscale with `cv2.INTER_LINEAR` or `cv2.INTER_CUBIC`
6. **Large planetary products**: Use rasterio windowed reads — OHRC strips are 12,000×101,075 px (1.21 GB). Never load full images into memory
7. **Engine lifetime**: the pipeline loads once per server process (`server/engine.py`, background thread); jobs run one at a time on a single worker
8. **Results**: kept server-side in bounded stores addressed by random ids; clients never send file paths
9. **Error handling**: pipeline exceptions become `failed {message, hint}` job events with `FAILURE_HINT` — never show tracebacks
10. **Dependencies**: Pin versions in `requirements.txt`. LightGlue and DINOv2 are pinned to specific commit hashes
11. **Homography normalization**: Always normalize by H[2,2]: `H = H / H[2, 2]`
12. **Upload validation**: Enforce `MIN_UPLOAD_DIM=200`, `MAX_UPLOAD_DIM=2048`, decompression bomb guard at 60MP
