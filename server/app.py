"""
FastAPI application: the JSON API under /api and the static site.

Everything here is translation between HTTP and server.engine / src.service.
No registration logic lives in this file.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any
from urllib.parse import quote

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from server.auth import COOKIE, Auth, Session
from server.engine import Engine, EngineNotReady, file_exists, resize_preview
from src import service

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "web")


def _png(img: np.ndarray, cache: dict | None = None, key: str | None = None) -> Response:
    if cache is not None and key in cache:
        data = cache[key]
    else:
        data = service.png_bytes(img)
        if cache is not None:
            cache[key] = data
    return Response(data, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


class WindowRequest(BaseModel):
    line: int
    sample: int
    size: int = 4096
    band: int = 1


class BasemapRequest(BaseModel):
    window_id: str
    margin: float = 3.0
    zoom: int = 12


# Open without signing in: the landing page, its assets, sign-in itself.
_PUBLIC_API = {"/api/health", "/api/login", "/api/logout", "/api/me"}


def _gated(path: str) -> bool:
    return path == "/app" or (path.startswith("/api/") and path not in _PUBLIC_API)


def _safe_next(target: str | None) -> str:
    # Only same-site paths: never "//host" or a scheme, which would redirect off the site.
    if target and target.startswith("/") and not target.startswith("//") and "\\" not in target:
        return target
    return "/app"


def create_app(engine: Engine | None = None, start_engine: bool = True, auth: Auth | None = None) -> FastAPI:
    engine = engine or Engine()
    auth = auth if auth is not None else Auth.from_env()
    app = FastAPI(title="LunarLens", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.engine = engine
    app.state.auth = auth
    if start_engine:
        engine.start(background=True)

    def current(request: Request) -> Session | None:
        auth.refresh()
        return auth.session(request.cookies.get(COOKIE))

    def set_session(response: Response, request: Request, token: str, exp: int) -> None:
        response.set_cookie(COOKIE, token, max_age=max(0, exp - int(time.time())), path="/",
                            httponly=True, samesite="lax", secure=request.url.scheme == "https")

    @app.middleware("http")
    async def headers(request: Request, call_next):
        path = request.url.path
        if auth.enabled and _gated(path) and current(request) is None:
            if path.startswith("/api/") and path != "/api/docs":
                response = JSONResponse({"detail": "Sign in to use the workspace."}, status_code=401)
            else:
                nxt = path + (f"?{request.url.query}" if request.url.query else "")
                response = RedirectResponse(f"/login?next={quote(nxt, safe='/')}", status_code=303)
            response.headers["Cache-Control"] = "no-store"
            return response
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        # Pages and their scripts and styles always revalidate (ETag makes that
        # cheap), so a browser never runs a new page against cached old modules.
        if path in ("/", "/app", "/login") or (path.startswith("/static/") and path.endswith((".js", ".css", ".html"))):
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    @app.exception_handler(EngineNotReady)
    async def not_ready(_request, exc: EngineNotReady):
        return JSONResponse({"detail": str(exc)}, status_code=503)

    # ── engine ──────────────────────────────────────────────────────────────

    @app.get("/api/health")
    def health():
        from src.config import MODEL_SIZE, get_model_config
        cfg = get_model_config()
        device = engine.device
        return {
            "status": ("error" if engine.error else "ready") if engine.ready.is_set() else "starting",
            "error": engine.error,
            "device": device, "model_size": MODEL_SIZE,
            "dinov2_variant": cfg["dinov2_variant"], "max_keypoints": cfg["max_keypoints"],
            "mc_dropout_passes": cfg["mc_dropout_passes"], "max_image_size": cfg["max_image_size"],
            "defaults": service.default_settings(device),
            "ranges": service.SETTING_RANGES,
            "failure_hint": service.FAILURE_HINT,
            "product_options": {"window_sizes": list(service.WINDOW_SIZES),
                                "margins": list(service.BASEMAP_MARGINS),
                                "zooms": list(service.BASEMAP_ZOOMS)},
            "product_search": {**service.product_search(), "help": service.PRODUCT_HELP},
            "uptime_seconds": round(__import__("time").time() - engine.started, 1),
        }

    # ── datasets ────────────────────────────────────────────────────────────

    @app.get("/api/datasets")
    def datasets():
        engine.require_ready()
        cat = engine.catalogue or {}
        m1 = cat.get("mode1") or {}
        m2 = cat.get("mode2")
        return service._clean({
            "real_error": cat.get("real_error"),
            "mode1": {k: v for k, v in m1.items() if k not in ("src", "ref", "gt", "grid")} | {
                "has_gt": bool(m1.get("gt")), "has_geotiff": bool(m1.get("grid")),
                "source_url": "/api/datasets/mode1/source.png",
                "reference_url": "/api/datasets/mode1/reference.png"} if m1 else None,
            "mode2": {
                "site": m2["site"], "site_description": m2["site_description"],
                "basemap": m2["basemap"], "basemap_url": "/api/datasets/fusion/basemap.png",
                "sensors": [{"key": s["key"], "label": s["label"], "analog": s["analog"],
                             "meta": s["meta"], "url": f"/api/datasets/fusion/{s['key']}.png"}
                            for s in m2["sensors"]],
            } if m2 else None,
            "examples": [{"index": i, "name": e["name"], "badge": e["badge"], "desc": e["desc"],
                          "has_gt": bool(e.get("gt")),
                          "source_url": f"/api/datasets/example/{i}/source.png",
                          "reference_url": f"/api/datasets/example/{i}/reference.png"}
                         for i, e in enumerate(cat.get("examples") or [])],
        })

    def _dataset_file(path: Any) -> FileResponse:
        if not file_exists(path):
            raise HTTPException(404, "Image not available.")
        return FileResponse(path, headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/datasets/mode1/{which}.png")
    def mode1_image(which: str):
        engine.require_ready()
        m1 = (engine.catalogue or {}).get("mode1") or {}
        return _dataset_file({"source": m1.get("src"), "reference": m1.get("ref")}.get(which))

    @app.get("/api/datasets/example/{index}/{which}.png")
    def example_image(index: int, which: str):
        engine.require_ready()
        ex = (engine.catalogue or {}).get("examples") or []
        if not 0 <= index < len(ex):
            raise HTTPException(404, "No such example.")
        return _dataset_file({"source": ex[index]["src"], "reference": ex[index]["ref"]}.get(which))

    @app.get("/api/datasets/fusion/{name}.png")
    def fusion_image(name: str):
        engine.require_ready()
        m2 = (engine.catalogue or {}).get("mode2")
        if not m2:
            raise HTTPException(404, "Fusion datasets unavailable.")
        if name == "basemap":
            return _dataset_file(m2["basemap_path"])
        match = [s for s in m2["sensors"] if s["key"] == name]
        return _dataset_file(match[0]["path"] if match else None)

    # ── jobs ────────────────────────────────────────────────────────────────

    @app.post("/api/jobs")
    async def create_job(kind: str = Form(...),
                         settings: str = Form("{}"),
                         example: int | None = Form(None),
                         window_id: str | None = Form(None),
                         basemap_id: str | None = Form(None),
                         source: UploadFile | None = File(None),
                         reference: UploadFile | None = File(None)):
        engine.require_ready()
        try:
            user = service.normalise_settings(json.loads(settings or "{}"), engine.device)
        except (ValueError, json.JSONDecodeError) as e:
            raise HTTPException(422, f"Invalid settings: {e}")
        cat = engine.catalogue or {}
        hint = service.FAILURE_HINT
        warnings: list[str] = []

        if kind == "quick":
            m1 = cat.get("mode1") or {}
            if not m1:
                raise HTTPException(422, "The quick-demo pair is unavailable.")
            job = engine.jobs.submit(kind, m1["label"], lambda j: engine.run_pair(
                j, m1["src"], m1["ref"], m1["label"], user, gt=m1.get("gt"), grid=m1.get("grid")), hint)

        elif kind == "fusion":
            if not cat.get("mode2"):
                raise HTTPException(422, "Datasets unavailable: this workspace needs the NASA Trek imagery.")
            job = engine.jobs.submit(kind, "Multi-sensor fusion", lambda j: engine.run_fusion(j, user), hint)

        elif kind == "example":
            ex = cat.get("examples") or []
            if example is None or not 0 <= example < len(ex):
                raise HTTPException(422, "Choose one of the bundled example pairs.")
            e = ex[example]
            job = engine.jobs.submit(kind, e["name"], lambda j: engine.run_pair(
                j, e["src"], e["ref"], e["name"], user, gt=e.get("gt"), grid=e.get("grid")), hint)

        elif kind in ("upload", "product"):
            grid = None
            if kind == "upload":
                if source is None or reference is None:
                    raise HTTPException(422, "Upload both a moving source image and a fixed reference image.")
                s_img, w1 = service.decode_upload(await source.read(), "Source")
                src_name = source.filename or "source"
            else:
                win = engine.windows.get(window_id or "")
                if not win:
                    raise HTTPException(422, "Read a product window first.")
                s_img, w1 = service.prep_upload(win["array"], label="Source")
                src_name = f"{win['name']} [{win['line0']}:{win['size']}]"
            try:
                if kind == "product" and basemap_id:
                    bm = engine.basemaps.get(basemap_id)
                    if not bm:
                        raise HTTPException(422, "That basemap has expired — fetch it again.")
                    r_img, w2 = service.prep_upload(bm["array"], label="Reference")
                    ref_name, grid = "fetched basemap", bm["info"]["grid"]
                elif reference is not None:
                    r_img, w2 = service.decode_upload(await reference.read(), "Reference")
                    ref_name = reference.filename or "reference"
                else:
                    raise HTTPException(422, "Fetch the basemap, or upload a fixed reference image.")
            except ValueError as e:
                raise HTTPException(422, str(e))
            warnings = w1 + w2
            aspect = service.aspect_warning(s_img, r_img)
            if aspect:
                warnings.append(aspect)
            label = f"{src_name} → {ref_name}"
            job = engine.jobs.submit(kind, label, lambda j: engine.run_pair(
                j, s_img, r_img, label, user, grid=grid, warnings=warnings), hint)
        else:
            raise HTTPException(422, f"Unknown job kind {kind!r}.")

        return {"job_id": job.id, "label": job.label, "warnings": warnings}

    @app.exception_handler(ValueError)
    async def value_error(_request, exc: ValueError):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(job_id: str):
        job = engine.jobs.get(job_id)
        if not job:
            raise HTTPException(404, "No such job.")

        async def stream():
            sent = 0
            while True:
                events = await run_in_threadpool(job.wait, sent, 15.0)
                if not events:
                    yield ": keep-alive\n\n"
                for ev in events:
                    sent += 1
                    yield f"event: {ev['event']}\ndata: {json.dumps(service._clean(ev['data']))}\n\n"
                if job.finished and sent >= len(job.events):
                    return

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ── results ─────────────────────────────────────────────────────────────

    def _result(rid: str) -> dict:
        rec = engine.results.get(rid)
        if not rec:
            raise HTTPException(404, "That result has expired — run the registration again.")
        return rec

    @app.get("/api/results/{rid}")
    def result(rid: str):
        return _result(rid)["summary"]

    @app.get("/api/results/{rid}/image/{kind}.png")
    def result_image(rid: str, kind: str):
        import cv2
        rec = _result(rid)
        r = rec["results"]
        cache = rec.setdefault("png", {})
        if kind == "source":
            return _png(r["source_raw"], cache, kind)
        if kind == "reference":
            return _png(r["reference_raw"], cache, kind)
        if kind == "warped":
            if r.get("homography") is None:
                raise HTTPException(404, "No homography estimated.")
            return _png(r["warped_source"], cache, kind)
        if kind == "source_on_reference":
            rh, rw = r["reference_raw"].shape[:2]
            return _png(cv2.resize(r["source_raw"], (rw, rh), interpolation=cv2.INTER_LINEAR), cache, kind)
        if kind == "similarity":
            sim = (r.get("match_result") or {}).get("dinov2_similarity_map")
            if sim is None:
                raise HTTPException(404, "DINOv2 similarity map not available for this run.")
            return _png(service.similarity_heatmap(np.asarray(sim), r["source_raw"], service.amber_ramp()), cache, kind)
        raise HTTPException(404, "Unknown image.")

    @app.get("/api/results/{rid}/report.json")
    def result_report(rid: str):
        data = json.dumps(service.report_download(_result(rid)["results"]), indent=2)
        return Response(data, media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="lunarlens_report_{rid}.json"'})

    @app.get("/api/results/{rid}/geotiff")
    def result_geotiff(rid: str):
        rec = _result(rid)
        if not rec.get("grid") or rec["results"].get("homography") is None:
            raise HTTPException(404, "No georeferenced grid for this pair — GeoTIFF export needs a reference with known coordinates.")
        from src.geotiff_io import HAVE_RASTERIO, status
        if not HAVE_RASTERIO:
            raise HTTPException(501, status())
        data = service.geotiff_bytes(rec["results"], rec["grid"])
        return Response(data, media_type="image/tiff",
                        headers={"Content-Disposition": f'attachment; filename="lunarlens_registered_{rid}.tif"'})

    @app.get("/api/fusion/{fid}/{layer}.png")
    def fusion_layer(fid: str, layer: str):
        rec = engine.fusions.get(fid)
        if not rec:
            raise HTTPException(404, "That fusion run has expired — run it again.")
        cache = rec.setdefault("png", {})
        if layer == "basemap":
            return _png(rec["basemap"], cache, layer)
        match = [s for s in rec["sensors"] if s["key"] == layer and s["layer"] is not None]
        if not match:
            raise HTTPException(404, "That sensor was not registered.")
        return _png(match[0]["layer"], cache, layer)

    # ── local products ──────────────────────────────────────────────────────

    @app.get("/api/products")
    def products(refresh: bool = False):
        items = engine.products(refresh=refresh)
        return [{"index": i, "name": p["name"], "size_bytes": p["size_bytes"],
                 "has_geometry": bool(p.get("geometry")), **service._clean(p["info"])}
                for i, p in enumerate(items)]

    def _product(n: int) -> dict:
        try:
            return engine.product(n)
        except KeyError:
            raise HTTPException(404, "No such product.") from None

    @app.post("/api/products/{n}/window")
    def product_window(n: int, req: WindowRequest):
        import time
        from src.geotiff_io import read_planetary
        p = _product(n)
        info = p["info"]
        if req.size not in service.WINDOW_SIZES:
            raise HTTPException(422, f"Window size must be one of {list(service.WINDOW_SIZES)}.")
        if not 1 <= req.band <= int(info["count"]):
            raise HTTPException(422, f"Band must be between 1 and {info['count']}.")
        size = min(req.size, int(info["width"]), int(info["height"]))
        half = size // 2
        line0 = int(np.clip(req.line - half, 0, info["height"] - size))
        samp0 = int(np.clip(req.sample - half, 0, info["width"] - size))
        t0 = time.time()
        arr = read_planetary(p["label"], line0=line0, samp0=samp0, height=size, width=size, band=req.band)
        seconds = time.time() - t0
        wid = engine.windows.put({"array": arr, "name": p["name"], "index": n, "line0": line0,
                                  "samp0": samp0, "size": size, "band": req.band}, "w")
        return {"window_id": wid, "line0": line0, "samp0": samp0, "size": size, "band": req.band,
                "read_ms": round(seconds * 1000), "megabytes": round(arr.nbytes / 1e6, 1),
                "product_gigabytes": round(p["size_bytes"] / 1e9, 2),
                "fraction": size * size / (info["width"] * info["height"]),
                "preview_url": f"/api/products/window/{wid}.png"}

    @app.get("/api/products/window/{wid}.png")
    def window_preview(wid: str):
        win = engine.windows.get(wid)
        if not win:
            raise HTTPException(404, "That window has expired — read it again.")
        return _png(resize_preview(win["array"]), win.setdefault("png", {}), "preview")

    @app.get("/api/products/{n}/advisory")
    def product_advisory(n: int, window_id: str, margin: float):
        p = _product(n)
        win = engine.windows.get(window_id)
        if not win:
            raise HTTPException(404, "That window has expired — read it again.")
        if not p.get("geometry"):
            raise HTTPException(422, "This bundle shipped no geometry table.")
        foot = service.product_footprint(p["geometry"], win["line0"], win["samp0"], win["size"])
        return service.margin_advisory(foot, margin)

    @app.post("/api/products/{n}/basemap")
    def product_basemap(n: int, req: BasemapRequest):
        p = _product(n)
        win = engine.windows.get(req.window_id)
        if not win:
            raise HTTPException(404, "That window has expired — read it again.")
        if not p.get("geometry"):
            raise HTTPException(422, "This bundle shipped no geometry table, so the basemap cannot be "
                                     "located automatically — upload a reference instead.")
        if req.margin not in service.BASEMAP_MARGINS or req.zoom not in service.BASEMAP_ZOOMS:
            raise HTTPException(422, "Unsupported margin or zoom.")
        try:
            img, info = service.fetch_basemap_for(p["geometry"], win["line0"], win["samp0"],
                                                  win["size"], req.margin, req.zoom)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(502, f"Could not fetch the basemap: {type(e).__name__}: {e}")
        bid = engine.basemaps.put({"array": img, "info": info}, "b")
        return {"basemap_id": bid, "preview_url": f"/api/products/basemap/{bid}.png",
                **service._clean({k: v for k, v in info.items() if k != "grid"})}

    @app.get("/api/products/basemap/{bid}.png")
    def basemap_preview(bid: str):
        bm = engine.basemaps.get(bid)
        if not bm:
            raise HTTPException(404, "That basemap has expired — fetch it again.")
        return _png(resize_preview(bm["array"]), bm.setdefault("png", {}), "preview")

    # ── site ────────────────────────────────────────────────────────────────

    @app.get("/robots.txt", include_in_schema=False)
    def robots():
        body = ("User-agent: *\n"
                "Allow: /\n"
                "Disallow: /api/\n"
                "Disallow: /app\n"
                "Sitemap: https://lunarlens.online/sitemap.xml\n")
        return Response(body, media_type="text/plain")

    @app.get("/sitemap.xml", include_in_schema=False)
    def sitemap():
        body = ('<?xml version="1.0" encoding="UTF-8"?>\n'
                '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                "  <url><loc>https://lunarlens.online/</loc><changefreq>monthly</changefreq></url>\n"
                "</urlset>\n")
        return Response(body, media_type="application/xml")

    @app.get("/site.webmanifest", include_in_schema=False)
    def manifest():
        return FileResponse(os.path.join(WEB, "site.webmanifest"), media_type="application/manifest+json")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return RedirectResponse("/static/brand/favicon.svg", status_code=308)

    # ── sign-in ─────────────────────────────────────────────────────────────

    @app.get("/login", include_in_schema=False)
    def login_page(request: Request, next: str | None = None):
        if not auth.enabled or current(request):
            return RedirectResponse(_safe_next(next), status_code=303)
        return FileResponse(os.path.join(WEB, "login.html"))

    @app.post("/api/login")
    async def login(request: Request):
        try:
            body = await request.json()
            user = str(body.get("username", "")).strip().lower()[:64]
            password = str(body.get("password", ""))[:256]
        except (ValueError, AttributeError):
            return JSONResponse({"detail": "Enter a name and password."}, status_code=400)
        if not auth.enabled:
            return {"user": "local", "kind": "local", "next": _safe_next(body.get("next"))}
        addr = request.client.host if request.client else "?"
        auth.refresh()
        if not auth.usable:
            return JSONResponse({"detail": "Sign-in is not set up on this server yet."}, status_code=503)
        if auth.throttled(addr):
            return JSONResponse({"detail": "Too many attempts. Wait a few minutes, then try again."}, status_code=429)
        if not user or not password or not auth.check_password(addr, user, password):
            return JSONResponse({"detail": "That name and password do not match."}, status_code=401)
        token, exp = auth.issue_session(user, "user")
        response = JSONResponse({"user": user, "kind": "user", "expires": exp, "next": _safe_next(body.get("next"))})
        set_session(response, request, token, exp)
        return response

    @app.post("/api/logout")
    def logout():
        response = JSONResponse({"ok": True})
        response.delete_cookie(COOKIE, path="/")
        return response

    @app.get("/api/me")
    def me(request: Request):
        if not auth.enabled:
            return {"user": "local", "kind": "local", "expires": None}
        session = current(request)
        # 200 either way: the public landing page asks on every visit.
        body = session.public() if session else {"user": None, "kind": None, "expires": None}
        return JSONResponse(body, headers={"Cache-Control": "no-store"})

    @app.get("/guest/{token}", include_in_schema=False)
    def guest(token: str, request: Request):
        auth.refresh()
        session = auth.redeem_guest(token) if auth.usable else None
        if session is None:
            return RedirectResponse("/login?guest=expired", status_code=303)
        cookie, exp = auth.issue_session(session.user, "guest", expires=session.expires)
        response = RedirectResponse("/app", status_code=303)
        set_session(response, request, cookie, exp)
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(os.path.join(WEB, "index.html"))

    @app.get("/app", include_in_schema=False)
    def workspace():
        return FileResponse(os.path.join(WEB, "app.html"))

    if os.path.isdir(WEB):
        app.mount("/static", StaticFiles(directory=WEB), name="static")

    return app
