"""
Engine state shared by the API: the loaded pipeline, the dataset catalogue,
local products, and bounded stores for results, windows and basemaps.

Loading the models takes seconds to minutes on first launch, so it happens on a
background thread. The server answers immediately and reports "starting" until
the engine is ready, instead of refusing connections while the page is open.
"""

from __future__ import annotations

import os
import threading
import time
import traceback
from typing import Any, Callable

import cv2
import numpy as np

from server.jobs import Job, JobManager, Store
from src import service

MAX_DRAWN_MATCHES = 150


class EngineNotReady(RuntimeError):
    pass


class Engine:
    def __init__(self,
                 pipeline_factory: Callable[[], Any] | None = None,
                 catalogue_loader: Callable[[], dict] | None = None,
                 product_finder: Callable[[], list[dict]] | None = None,
                 device: str | None = None):
        self._pipeline_factory = pipeline_factory or _default_pipeline
        self._catalogue_loader = catalogue_loader or service.load_catalogue
        self._product_finder = product_finder or _default_products
        self._device = device
        self.pipeline = None
        self.catalogue: dict | None = None
        self.error: str | None = None
        self.started = time.time()
        self.ready = threading.Event()

        self.jobs = JobManager()
        self.results = Store(keep=24)
        self.windows = Store(keep=6)
        self.basemaps = Store(keep=6)
        self.fusions = Store(keep=4)
        self._products: list[dict] | None = None
        self._products_at = 0.0

    # ── lifecycle ───────────────────────────────────────────────────────────

    def start(self, background: bool = True) -> None:
        def load():
            try:
                self.catalogue = self._catalogue_loader()
                self.pipeline = self._pipeline_factory()
            except Exception as e:  # noqa: BLE001 — surfaced through /api/health
                traceback.print_exc()
                self.error = f"{type(e).__name__}: {e}"
            finally:
                self.ready.set()
        if background:
            threading.Thread(target=load, name="engine-load", daemon=True).start()
        else:
            load()

    @property
    def device(self) -> str:
        if self._device is not None:
            return self._device
        from src.config import DEVICE
        return str(DEVICE)

    def require_ready(self) -> None:
        if not self.ready.is_set():
            raise EngineNotReady("The engine is still starting — models are loading.")
        if self.error or self.pipeline is None:
            raise EngineNotReady(f"The engine failed to start: {self.error}")

    # ── products ────────────────────────────────────────────────────────────

    def products(self, refresh: bool = False) -> list[dict]:
        if refresh or self._products is None or time.time() - self._products_at > 120:
            self._products = self._product_finder()
            self._products_at = time.time()
        return self._products

    def product(self, index: int) -> dict:
        items = self.products()
        if not 0 <= index < len(items):
            raise KeyError("No such product.")
        return items[index]

    # ── registration ────────────────────────────────────────────────────────

    def run_pair(self, job: Job, src, ref, label: str, settings: dict, *,
                 gt: dict | None = None, grid: dict | None = None,
                 gsd: dict | None = None, warnings: list[str] | None = None,
                 emit_done: bool = True) -> tuple[str, dict]:
        eff, ratio, auto = service.effective_settings(settings, gsd)

        def on_progress(i, n, msg):
            job.emit("progress", step=i, total=n, message=msg)

        results = self.pipeline.run(src, ref, save_visuals=False,
                                    progress_callback=on_progress,
                                    **(gsd or {}), **eff)
        service.attach_ground_truth(results, gt)
        extras = {
            "label": label,
            "settings": settings,
            "effective_settings": eff,
            "bridge_note": (f"This pair declares a {ratio:.1f}x resolution gap, so scale bridging "
                            f"was enabled automatically for this run.") if auto else None,
            "warnings": list(warnings or []),
            "has_geotiff": bool(grid) and results.get("homography") is not None,
            "geotiff": _geotiff_info(grid, results),
            "matches": _drawn_matches(results),
            "sizes": {"source": list(results["source_raw"].shape[:2][::-1]),
                      "reference": list(results["reference_raw"].shape[:2][::-1])},
        }
        rid = self.results.put({"results": results, "grid": grid, "label": label}, "r")
        summary = service.serialise_report(results, self.device, extras={**extras, "result_id": rid})
        self.results.get(rid)["summary"] = summary
        if emit_done:
            job.emit("done", result_id=rid, ok=summary["ok"])
        return rid, summary

    def run_fusion(self, job: Job, settings: dict) -> None:
        from src.data_loader import load_image
        from src.registration import warp_image

        m2 = (self.catalogue or {}).get("mode2")
        if not m2:
            job.emit("failed", message="Datasets unavailable: this workspace needs the NASA Trek imagery.",
                     hint="Check connectivity and restart the server.")
            return
        settings = {**settings, "enable_mc_dropout": False}
        ref_img = load_image(m2["basemap_path"])
        sensors = []
        for s in m2["sensors"]:
            name = s["meta"]["instrument"]
            job.emit("sensor", key=s["key"], state="running", name=name)
            try:
                rid, summary = self.run_pair(job, load_image(s["path"]), ref_img, name, settings,
                                             gt=s["gt"], grid=m2["grid"], emit_done=False)
            except Exception as e:  # noqa: BLE001 — Streamlit stops the run here too
                job.emit("failed", message=f"{name} registration failed: {type(e).__name__}: {e}.",
                         hint=service.FAILURE_HINT)
                return
            results = self.results.get(rid)["results"]
            H = results.get("homography")
            layer = warp_image(load_image(s["path"]), H, ref_img.shape) if H is not None else None
            sensors.append({"key": s["key"], "result_id": rid, "layer": layer})
            m = summary["metrics"]
            job.emit("sensor", key=s["key"], state="done", name=name, ok=summary["ok"],
                     inliers=m.get("inlier_match_count"), rmse=m.get("rmse"),
                     gt_rmse=m.get("gt_rmse"), seconds=m.get("elapsed_time_sec"),
                     reason=summary.get("rejection_reason"))
        fid = self.fusions.put({"sensors": sensors, "basemap": ref_img}, "f")
        job.emit("done", fusion_id=fid,
                 results={s["key"]: s["result_id"] for s in sensors})


def _geotiff_info(grid: dict | None, results: dict) -> dict | None:
    """What the GeoTIFF caption says: the CRS and the resolution actually written."""
    if not grid or results.get("homography") is None:
        return None
    scale = grid["width_px"] / results["reference_raw"].shape[1]
    return {"crs_label": grid.get("crs_label"), "res_m": grid["res_m"] * scale}


def _drawn_matches(results: dict) -> dict:
    """The correspondences Streamlit draws: up to 150, 80% of them inliers."""
    mr = results.get("match_result") or {}
    sk = np.asarray(mr.get("source_keypoints", np.empty((0, 2))), dtype=np.float64).reshape(-1, 2)
    rk = np.asarray(mr.get("reference_keypoints", np.empty((0, 2))), dtype=np.float64).reshape(-1, 2)
    mask = (results.get("verify_result") or {}).get("inlier_mask")
    mask = np.ones(len(sk), bool) if mask is None or len(mask) != len(sk) else np.asarray(mask, bool)
    idx = np.arange(len(sk))
    if len(idx) > MAX_DRAWN_MATCHES:
        rng = np.random.default_rng(0)
        inl, out = idx[mask], idx[~mask]
        n_in = min(len(inl), int(MAX_DRAWN_MATCHES * 0.8))
        n_out = min(len(out), MAX_DRAWN_MATCHES - n_in)
        idx = np.concatenate([rng.choice(inl, n_in, replace=False) if n_in else [],
                              rng.choice(out, n_out, replace=False) if n_out else []]).astype(int)
    return {"source": sk[idx].round(2).tolist(), "reference": rk[idx].round(2).tolist(),
            "inlier": mask[idx].tolist(), "total": int(len(sk))}


def _default_pipeline():
    from src.pipeline import LunarRegistrationPipeline
    return LunarRegistrationPipeline()


def _default_products() -> list[dict]:
    from src.config import PRODUCT_SCAN_MAX_DEPTH, PRODUCT_SEARCH_DIRS
    from src.geotiff_io import HAVE_RASTERIO, discover_products, probe

    if not HAVE_RASTERIO:
        return []
    out = []
    for p in discover_products(PRODUCT_SEARCH_DIRS, PRODUCT_SCAN_MAX_DEPTH):
        try:
            info = probe(p["label"])
        except Exception:  # noqa: BLE001 — an unreadable product is skipped, not fatal
            continue
        out.append({**p, "info": info})
    return out


def resize_preview(img: np.ndarray, longest: int = 1024) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(1.0, longest / max(h, w))
    if s >= 1.0:
        return img
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)


def file_exists(path: Any) -> bool:
    return isinstance(path, str) and os.path.isfile(path)
