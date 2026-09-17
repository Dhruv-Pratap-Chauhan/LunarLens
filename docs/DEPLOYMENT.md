# Deployment and operations

How LunarLens is installed, deployed, hardened and operated.

- [1. Local setup](#1-local-setup)
- [2. VPS deployment](#2-vps-deployment)
- [3. Docker](#3-docker)
- [4. Security posture](#4-security-posture)
- [5. Configuration files](#5-configuration-files)
- [6. Operational notes](#6-operational-notes)
- [7. Troubleshooting](#7-troubleshooting)

---

## 1. Local setup

Requires Python 3.10+ and outbound HTTPS on first run (to fetch model weights
and imagery). Everything works offline afterwards.

### Launchers

| Platform | Command | Sets up on first run? |
|---|---|---|
| macOS / Linux | `./start.sh` | **No** — it checks for the venv and prints the setup commands if missing |
| Windows | `start.bat` | **Yes** — creates the venv and installs dependencies when absent |

Both refuse to collide with an instance already on port 8501: they reopen the
browser instead, and `--fresh` stops the running one first.

`start.sh` is deliberately Unix-only (`lsof`, `open`, `venv/bin/`); on Windows
use `start.bat`, which is the equivalent for `netstat`, `start` and
`venv\Scripts\`.

### Manual setup (macOS / Linux)

```bash
git clone <repository-url>
cd LunarLens

python3 -m venv venv
source venv/bin/activate          

pip install torch torchvision     # install first; platform-specific wheels
pip install -r requirements.txt   # pulls the pinned LightGlue commit

streamlit run app.py
```

### Automated Windows Setup

Windows users can simply run `start.bat`. This script handles everything required for a clean clone-and-run experience:
1. **CUDA 12.8 installation**: Installs PyTorch with `cu128` (covering the latest Blackwell architectures and older).
2. **CUDA Verification**: Runs a real matrix multiplication kernel test. If `nvidia-smi` exists but the kernel fails (e.g., driver mismatch), it gracefully uninstalls the GPU build and falls back to a CPU-only PyTorch installation.
3. **Cache Warming**: Downloads the 85 MB DINOv2 weights and builds the sample datasets unconditionally before launching the Streamlit app. This eliminates the long pause on the first button click.

**PyTorch is installed separately and deliberately.** The correct wheel depends
on the GPU, and `requirements.txt` cannot express that. On Unix, the manual command above gives a CPU build, which works everywhere; for an NVIDIA card take the CUDA command for your driver from <https://pytorch.org/get-started/locally/> and run it in the venv instead. Nothing in the code changes — `src/config.py` detects CUDA on its own by launching a test kernel, falling back to MPS or CPU if it fails.

**git must be on PATH.** `requirements.txt` pins LightGlue to an exact commit
and fetches it from GitHub, so a machine without git fails at install with a
misleading error.

Headless entry points:

```bash
python run_demo.py                                    # single pair, CLI
python run_demo.py --source a.png --reference b.png
python benchmark.py --controls                        # full accuracy benchmark
python -m src.fetch_lunar_data --list                 # available products/sites
python -m src.build_demo_data --force                 # rebuild datasets
```

### Device selection

`src/config.py` auto-detects CUDA, then Apple MPS, then CPU. No configuration
needed; only throughput changes. Typical single-pair runtime: ~1.5–3.5 s with
GPU/MPS acceleration, ~15–20 s on CPU.

---

## 2. VPS deployment

`deploy.sh` performs a complete deployment: mirror, dependencies, warm-up,
restart.

```bash
./deploy.sh
```

### What it does

1. **Mirrors the working tree** with `rsync --delete`, so the server matches
   local exactly and deleted files do not linger. Protected by exclusion:
   `venv/` (platform-specific binaries), `output/`, `.git/`, `.claude/`,
   `__pycache__/`, `.pptx`, screenshots.
2. **Installs pinned dependencies** from `requirements.txt`.
3. **Warms the model cache** by constructing the pipeline once, so the first
   visitor does not wait for DINOv2 to download. The step reports success or
   failure explicitly rather than failing silently.
4. **Restarts the systemd service** and prints its status.

### systemd unit

```ini
[Unit]
Description=LunarLens Streamlit App
After=network.target

[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu/lunarlens
ExecStart=/home/ubuntu/lunarlens/venv/bin/python3 -m streamlit run app.py \
          --server.port=8501 --server.address=0.0.0.0 --server.headless=true
Restart=always

[Install]
WantedBy=multi-user.target
```

The warm-up in `deploy.sh` runs as the same user as the service, so the model
cache it populates is the one the service reads. Running it as a different user
would populate the wrong home directory and the warm-up would have no effect.

### Verifying a deployment

```bash
curl -s http://<host>:8501/_stcore/health          # expect: ok
ssh <host> 'systemctl is-active lunarlens.service'
ssh <host> 'sudo journalctl -u lunarlens.service -n 50 --no-pager'
```

Confirm the deployed code matches local by comparing checksums:

```bash
md5 -q app.py                                       # macOS
ssh <host> 'cd /home/ubuntu/lunarlens && md5sum app.py'
```

---

## 3. Docker

A `Dockerfile` is provided as an alternative to the systemd deployment.

```bash
docker build -t lunarlens .
docker run -p 8501:8501 lunarlens
```

Note that the image build installs dependencies but does not pre-download model
weights or imagery; the first container start will fetch them. To bake them in,
add a warm-up `RUN` step after the source copy, and mount `data/real/` as a
volume to persist fetched imagery across container restarts.

---

## 4. Security posture

### Supply chain

Both neural components execute upstream code, so both are pinned to exact
commits:

- **DINOv2** via `torch.hub`, which runs `hubconf.py` from the upstream
  repository at load time. Pinned in `src/config.py`:
  `facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8`.
  `skip_validation=True` is also passed, avoiding a GitHub API round-trip that
  hangs on hosts with restricted outbound access.
- **LightGlue** via `pip install git+...`, pinned in `requirements.txt` to
  commit `eb42fee2d71449efb0aa5c10549752b5d75384d8`.

Tracking a branch for either would mean an upstream push changes what executes
on the server, with no local change and no review.

**rasterio** is a normal PyPI dependency and needs no special handling: its
wheels bundle GDAL, so there is no `brew install gdal`, no system library to
version-match, and no build step on the VPS. If it is ever unavailable on a
target platform, `src/geotiff_io.py` reports a clear message and the rest of the
pipeline runs unchanged — GeoTIFF export is the only feature lost.

### Web application

Configured in `.streamlit/config.toml`:

| Setting | Value | Reason |
|---|---|---|
| `enableXsrfProtection` | `true` | Without it, any site can drive the app in a visitor's browser |
| `enableCORS` | `true` | Restricts cross-origin access |
| `maxUploadSize` | `50` (MB) | Bounds memory from a single upload |
| `maxMessageSize` | `200` | Bounds websocket message size |
| `enableStaticServing` | `false` | Prevents arbitrary file serving from the app root |

### Input validation

Uploads pass through `prep_upload()` in `app.py` before reaching the pipeline:

- `Image.MAX_IMAGE_PIXELS = 60_000_000` — decompression-bomb guard; a crafted
  small file that expands to gigapixels is refused with a clear message rather
  than exhausting memory.
- RGBA alpha stripped, single-channel squeezed, 16-bit downshifted to 8-bit.
- Minimum 200 px on the short side; anything above 2048 px is downscaled with a
  visible notice.
- Warnings (not refusals) for very dark images and mismatched aspect ratios.

### Runtime isolation

No external network requests at runtime. Model weights and imagery are cached
locally on first run; header artwork is embedded as data URIs. After setup the
application functions with no outbound connectivity.

### Failure handling

Every pipeline call is wrapped so an exception becomes a readable message with
recovery suggestions, never a traceback in front of a user. Geometric
acceptance gates ([ARCHITECTURE.md §4](ARCHITECTURE.md#stage-4--geometric-verification))
mean a degenerate result is reported as a refusal with a stated reason rather
than as a success.

### Not yet addressed

**TLS.** The service listens on plain HTTP. XSRF cookies over HTTP on an
untrusted network are weak. A reverse proxy (Caddy or nginx) terminating TLS is
the recommended next deployment change.

---

## 5. Configuration files

| File | Purpose |
|---|---|
| `src/config.py` | Device, model profile, thresholds, paths, hub pin |
| `.streamlit/config.toml` | Server security, upload limits, theme |
| `requirements.txt` | Dependencies with the LightGlue commit pin |
| `deploy.sh` | Mirror, install, warm up, restart |
| `Dockerfile` | Container build |
| `.gitignore` | Excludes `venv/`, caches, generated data, tile cache |

### What is and is not committed

Committed: the stitched demo imagery (~9 MB) and `manifest.json`, so a clone
works immediately and a demonstration is not dependent on NASA Trek being
reachable at that moment.

Not committed: `data/real/.tilecache/` (~30 MB of intermediate WMTS tiles) and
the regenerable synthetic control pair.

---

## 6. Operational notes

**First-run cost.** Model weights ~85 MB, imagery ~9 MB. `deploy.sh` warms both
so visitors never pay this.

**Runtime expectations.** GPU/MPS: 1.5–3.5 s per pair. CPU-only: 15–20 s. The
live six-stage progress display exists so the wait is legible rather than a
blank spinner.

**Memory.** Working resolution is capped at 1024 px, keeping peak usage modest.
Observed peak on a running server: ~1.4 GB including model weights.

**Datasets.** `build()` is cached and verifies that every file listed in
`manifest.json` exists; a partial or interrupted build is detected and repaired
on the next start.

**Offline operation.** If NASA Trek is unreachable at startup and no cached
imagery exists, the app starts anyway, shows a warning, and falls back to the
synthetic control pair. It does not fail to boot.

---

## 7. Troubleshooting

**App starts but Mode 2 reports datasets unavailable.**
Real imagery was not fetched. Run `python -m src.build_demo_data --force` and
check outbound HTTPS to `trek.nasa.gov`.

**First request is very slow.**
Model cache is cold. Run the warm-up as the service user:
`venv/bin/python -c 'from src.pipeline import LunarRegistrationPipeline; LunarRegistrationPipeline()'`

**"Only N inliers — rejecting as unreliable."**
Working as intended: the transform did not meet the acceptance gates. Enable
hierarchical matching, raise CLAHE, or verify the images overlap. If a pair
should register but does not, the scale gap is likely beyond ~3x — see
[ARCHITECTURE.md §12](ARCHITECTURE.md#12-known-limitations).

**Registration succeeds but the overlay looks wrong.**
Should not occur with acceptance gates active. If it does, capture both inputs
and settings — it indicates a degenerate matrix passing validation, and the
checks in `validate_homography` need extending.

**Deployment succeeds but the server serves old code.**
Confirm with checksums (§2). `rsync --delete` mirrors the tree, so a stale file
means the deploy did not complete; re-run and read its output.

**Torch/CUDA mismatch on the server.**
`deploy.sh` deliberately excludes `venv/` so local (macOS) binaries never
overwrite the server's Linux ones. Rebuild the virtualenv on the server rather
than copying it.
