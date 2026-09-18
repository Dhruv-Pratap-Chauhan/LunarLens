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

Both serve the app at http://localhost:8000 and refuse to collide with an
instance already on that port: they reopen the browser instead, and `--fresh`
stops the running one first.

`start.sh` is deliberately Unix-only (`lsof`, `open`/`xdg-open`, `venv/bin/`);
on Windows use `start.bat`, which is the equivalent for `netstat`, `start` and
`venv\Scripts\`.

### Manual setup (macOS / Linux)

```bash
git clone <repository-url>
cd LunarLens

python3 -m venv venv
source venv/bin/activate

pip install torch torchvision     # install first; platform-specific wheels
pip install -r requirements.txt   # pulls the pinned LightGlue commit

./start.sh                        # or: uvicorn server.main:app --host 127.0.0.1 --port 8000
```

### Automated Windows setup

`start.bat` handles a clean clone-and-run:
1. **CUDA 12.8**: installs PyTorch with `cu128` (covering Blackwell and older cards).
2. **CUDA verification**: runs a real matrix-multiplication kernel. If `nvidia-smi` exists but the kernel fails (e.g. driver mismatch), it uninstalls the GPU build and falls back to CPU.
3. **Cache warming**: downloads the 85 MB DINOv2 weights and builds the sample datasets before launching, so the first run is not a long pause.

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

Production runs at **https://lunarlens.online** on a shared Ubuntu VPS
(`15.235.193.186`) that also hosts other services, so the deployment only ever
touches its own directory, systemd unit and nginx site.

```bash
./deploy.sh            # sync, install, restart
./deploy.sh --https    # also request / renew the Let's Encrypt certificate
./deploy.sh --nginx    # re-install the nginx site from deploy/ (then run --https again)
```

### What it does

1. **Mirrors the working tree** to `/home/ubuntu/lunarlens` with
   `rsync --delete`. Protected by exclusion: `venv/`, `output/`, `.git/`,
   `archive/`, local tooling, and `data/real/isro` (PRADAN data may not be
   redistributed; it is also purged on the server every deploy).
2. **Python environment**: creates the venv on first run, installs the **CPU**
   build of PyTorch (the host has no GPU), then `requirements.txt`, then warms
   the model cache and datasets as the service user.
3. **systemd**: installs `deploy/lunarlens.service` and restarts it.
4. **nginx**: installs `deploy/nginx-lunarlens.conf` as the `lunarlens` site
   only when absent — certbot edits the installed copy to add HTTPS, and a
   blind overwrite would drop that — then tests and reloads nginx.
5. Waits for `/api/health` to report `ready`.

### Topology

```
Internet ──443──> nginx (lunarlens site, TLS by certbot)
                    ├─ rate limits: 6 job submissions/min per IP, 20 req/s site-wide
                    ├─ SSE passthrough for /api/jobs/{id}/events (no buffering)
                    ├─ /api/products → [] (local PDS4 features disabled in public)
                    └─ proxy ──> 127.0.0.1:8050  uvicorn server.main:app  (lunarlens.service)
```

### systemd unit

`deploy/lunarlens.service` runs uvicorn on `127.0.0.1:8050` as `ubuntu`, with
`Restart=always`. Because the host is shared it caps the unit: two threads for
PyTorch/OpenCV/BLAS, `CPUQuota=200%`, `MemoryMax=3G`, `Nice=5`. Jobs already
run one at a time (`server/jobs.py`), so a burst of visitors queues rather than
multiplying CPU load.

The warm-up in `deploy.sh` runs as the same user as the service, so the model
cache it populates is the one the service reads.

### Verifying a deployment

```bash
curl -s https://lunarlens.online/api/health | python3 -m json.tool   # "status": "ready"
ssh ubuntu@15.235.193.186 'systemctl is-active lunarlens.service'
ssh ubuntu@15.235.193.186 'sudo journalctl -u lunarlens.service -n 50 --no-pager'
```

### Workspace sign-in

The landing page is public. The workspace (`/app`), the API behind it and
`/api/docs` need a signed-in account or a guest link; `/api/health` stays open.
Accounts live in `/home/ubuntu/.lunarlens/auth.json`, outside the deployed
tree (`deploy.sh` mirrors it with `--delete`). Passwords are stored as scrypt
hashes; sessions are signed, HttpOnly, SameSite=Lax cookies that last 12 hours.
The unit sets `LUNARLENS_REQUIRE_AUTH=1`, so a missing or unreadable file locks
the workspace rather than opening it. Changes to the file apply on the next
request; no restart is needed.

```bash
ssh -t ubuntu@15.235.193.186
cd ~/lunarlens && export LUNARLENS_AUTH_FILE=~/.lunarlens/auth.json
venv/bin/python -m server.auth add-user NAME          # prompts for a password (12+ characters)
venv/bin/python -m server.auth remove-user NAME       # also ends that account's sessions
venv/bin/python -m server.auth list
venv/bin/python -m server.auth guest --hours 48 --label judges   # prints a link to hand out
venv/bin/python -m server.auth revoke-guests          # every guest link and guest session stops working
```

Sign-in is rate-limited twice: nginx allows 5 attempts a minute per address,
and the app refuses an address after 10 failures in 10 minutes. A local
install has no accounts file, so sign-in is off there.

### DNS

`lunarlens.online` has an A record `@ → 15.235.193.186` and a CNAME
`www → lunarlens.online`. HTTPS for both names comes from `./deploy.sh --https`.

---

## 3. Docker

A `Dockerfile` is provided as an alternative to the systemd deployment.

```bash
docker build -t lunarlens .
docker run -p 127.0.0.1:8000:8000 lunarlens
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

- The app binds to `127.0.0.1`; only nginx is reachable from outside.
- Products, windows, basemaps and results are addressed by index or random id;
  the client never sends a file path. The local PDS4 features are disabled on
  the public site at the proxy.
- nginx rate-limits job submission (6/min per IP, burst 3) and the site as a
  whole, and bounds request bodies to 64 MB.
- Responses carry `X-Content-Type-Options: nosniff`,
  `Referrer-Policy: same-origin` and `X-Frame-Options: SAMEORIGIN`.

### Input validation

Uploads pass through `decode_upload()` / `prep_upload()` in `src/service.py`
before reaching the pipeline:

- A 60-megapixel decompression-bomb guard, checked before decoding.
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

**Authentication.** Anyone can run registrations. Rate limits and the
one-at-a-time job queue bound the cost, but a determined visitor can still keep
the queue busy. A login or per-visitor quota is the next step if that happens.

---

## 5. Configuration files

| File | Purpose |
|---|---|
| `src/config.py` | Device, model profile, thresholds, paths, hub pin |
| `requirements.txt` | Dependencies with the LightGlue commit pin |
| `deploy.sh` | Mirror, install, warm up, restart, nginx, certificate |
| `deploy/lunarlens.service` | systemd unit (uvicorn on 127.0.0.1:8050, resource caps) |
| `deploy/nginx-lunarlens.conf` | nginx site: rate limits, SSE passthrough, product APIs disabled |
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

**The fusion workspace reports datasets unavailable.**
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
`rsync --delete` mirrors the tree, so a stale file means the deploy did not
complete; re-run and read its output. Browsers cache static files: hard-refresh.

**Torch/CUDA mismatch on the server.**
`deploy.sh` deliberately excludes `venv/` so local (macOS) binaries never
overwrite the server's Linux ones. Rebuild the virtualenv on the server rather
than copying it.
