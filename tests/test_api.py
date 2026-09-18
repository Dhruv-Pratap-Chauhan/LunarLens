from __future__ import annotations

import io
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from server.app import create_app
from server.engine import Engine


class FakePipeline:
    """Stands in for LunarRegistrationPipeline: same inputs, same result shape."""

    def __init__(self, succeed=True, raise_on_run=False):
        self.succeed, self.raise_on_run = succeed, raise_on_run
        self.calls = []

    def run(self, src, ref, save_visuals=False, progress_callback=None, **kw):
        self.calls.append(kw)
        if self.raise_on_run:
            raise RuntimeError("CUDA out of memory")
        for i in range(1, 7):
            progress_callback and progress_callback(i, 6, f"stage {i}")
        s = np.random.default_rng(0).random((300, 400)).astype(np.float32)
        r = np.random.default_rng(1).random((320, 320)).astype(np.float32)
        H = np.eye(3) if self.succeed else None
        k = np.random.default_rng(2).random((200, 2)) * 200
        mask = np.zeros(200, bool); mask[:170] = True
        return {
            "homography": H, "source_raw": s, "reference_raw": r,
            "warped_source": r * 0.5,
            "report": {"rmse": 0.42, "inlier_match_count": 170 if self.succeed else 0,
                       "total_matches": 200, "inlier_ratio": 0.85, "elapsed_time_sec": 1.5,
                       "distribution_coverage": 0.81, "estimator": "sparse features (SuperPoint + LightGlue)",
                       "dinov2_similarity": 0.66, "max_error": float("inf")},
            "match_result": {"source_keypoints": k, "reference_keypoints": k,
                             "dinov2_similarity_map": np.ones((8, 8))},
            "verify_result": {"inlier_mask": mask, "distribution": {"grid": np.ones((4, 4))},
                              "rejection_reason": None if self.succeed else "only 6 inliers"},
            "uncertainty_result": None,
        }


def _png(shape=(300, 300)) -> bytes:
    buf = io.BytesIO()
    Image.fromarray((np.random.default_rng(3).random(shape) * 255).astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def make_client(tmp_path):
    def make(pipeline=None, products=None, auth=None):
        src = tmp_path / "src.png"; src.write_bytes(_png())
        ref = tmp_path / "ref.png"; ref.write_bytes(_png())
        # Declared at twice the worked resolution, so rebasing is observable.
        grid = {"x0": 0.0, "y1": 0.0, "res_m": 1.0, "width_px": 640, "height_px": 640,
                "crs": "+proj=eqc +a=1737400 +b=1737400 +units=m +no_defs", "crs_label": "test"}
        catalogue = {
            "real_error": None,
            "mode1": {"label": "Tycho", "src": str(src), "ref": str(ref), "synthetic": False,
                      "gt": {"H": np.eye(3), "src_size": (400, 300), "ref_size": (320, 320)},
                      "grid": grid, "site": "Tycho"},
            "mode2": None,
            "examples": [{"name": "Pair A", "badge": "LRO", "desc": "d", "src": str(src),
                          "ref": str(ref), "gt": None, "grid": None}],
        }
        engine = Engine(pipeline_factory=lambda: pipeline or FakePipeline(),
                        catalogue_loader=lambda: catalogue,
                        product_finder=lambda: products or [], device="cpu")
        engine.start(background=False)
        return TestClient(create_app(engine, start_engine=False, auth=auth)), engine
    return make


def _events(client, job_id):
    with client.stream("GET", f"/api/jobs/{job_id}/events") as r:
        body = "".join(r.iter_text())
    out = []
    for block in body.split("\n\n"):
        lines = dict(l.split(": ", 1) for l in block.splitlines() if ": " in l and not l.startswith(":"))
        if "event" in lines:
            out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_health_reports_cpu_defaults_and_ranges(make_client):
    client, _ = make_client()
    h = client.get("/api/health").json()
    assert h["status"] == "ready" and h["device"] == "cpu"
    assert h["defaults"]["enable_mc_dropout"] is False
    assert h["ranges"]["clahe_clip"]["max"] == 6.0
    assert h["product_options"]["margins"] == [2.0, 3.0, 4.0, 5.0]
    # Where the device scan looks, shown without absolute home or project paths.
    assert h["product_search"]["dirs"] == ["data/real/isro/", "~/Downloads/"]
    assert h["product_search"]["max_depth"] == 6


def test_datasets_never_expose_server_paths(make_client, tmp_path):
    client, _ = make_client()
    body = client.get("/api/datasets").text
    assert str(tmp_path) not in body
    d = json.loads(body)
    assert d["mode1"]["has_gt"] and d["mode1"]["has_geotiff"]
    assert client.get(d["mode1"]["source_url"]).status_code == 200
    assert client.get("/api/datasets/example/9/source.png").status_code == 404
    assert client.get("/api/datasets/mode1/..%2F..%2Fetc%2Fpasswd.png").status_code == 404


def test_quick_job_streams_six_steps_then_a_full_result(make_client):
    client, _ = make_client()
    job = client.post("/api/jobs", data={"kind": "quick"}).json()
    events = _events(client, job["job_id"])
    steps = [d["step"] for e, d in events if e == "progress"]
    assert steps == [1, 2, 3, 4, 5, 6]
    done = [d for e, d in events if e == "done"][0]
    res = client.get(f"/api/results/{done['result_id']}").json()
    assert res["ok"] and res["metrics"]["inlier_match_count"] == 170
    assert "gt_rmse" in res["metrics"]                       # ground truth attached
    assert res["has_geotiff"] is True
    # The GeoTIFF caption: grid resolution rebased to the worked reference width.
    assert res["sizes"]["reference"][0] == 320
    assert res["geotiff"]["crs_label"] == "test"
    assert res["geotiff"]["res_m"] == pytest.approx(2.0)
    assert res["metrics"]["max_error"] is None                # inf is JSON-safe
    assert len(res["matches"]["source"]) == 150               # draw cap
    assert sum(res["matches"]["inlier"]) == 120               # 80% inliers
    for kind in ("source", "reference", "warped", "source_on_reference", "similarity"):
        r = client.get(f"/api/results/{done['result_id']}/image/{kind}.png")
        assert r.status_code == 200 and r.content[:4] == b"\x89PNG", kind
    rep = client.get(f"/api/results/{done['result_id']}/report.json")
    assert "attachment" in rep.headers["content-disposition"] and "homography" in rep.json()


def test_settings_are_snapped_and_sent_to_the_pipeline(make_client):
    pipe = FakePipeline()
    client, _ = make_client(pipeline=pipe)
    job = client.post("/api/jobs", data={"kind": "example", "example": 0,
                      "settings": json.dumps({"clahe_clip": 4.2, "enable_hierarchical": True})}).json()
    _events(client, job["job_id"])
    assert pipe.calls[-1]["clahe_clip"] == 4.0 and pipe.calls[-1]["enable_hierarchical"] is True


def test_invalid_settings_and_unknown_kinds_are_422(make_client):
    client, _ = make_client()
    assert client.post("/api/jobs", data={"kind": "quick", "settings": "{\"clahe_clip\": \"x\"}"}).status_code == 422
    assert client.post("/api/jobs", data={"kind": "nope"}).status_code == 422
    assert client.post("/api/jobs", data={"kind": "example", "example": 5}).status_code == 422


def test_upload_validation_messages_reach_the_client(make_client):
    client, _ = make_client()
    r = client.post("/api/jobs", data={"kind": "upload"},
                    files={"source": ("a.png", _png((100, 400)), "image/png"),
                           "reference": ("b.png", _png(), "image/png")})
    assert r.status_code == 422 and "too small" in r.json()["detail"]
    r = client.post("/api/jobs", data={"kind": "upload"},
                    files={"source": ("a.png", _png((300, 900)), "image/png"),
                           "reference": ("b.png", _png((300, 300)), "image/png")})
    assert r.status_code == 200 and any("Aspect ratios" in w for w in r.json()["warnings"])


def test_a_pipeline_exception_becomes_a_readable_failure_with_the_hint(make_client):
    client, _ = make_client(pipeline=FakePipeline(raise_on_run=True))
    job = client.post("/api/jobs", data={"kind": "quick"}).json()
    failed = [d for e, d in _events(client, job["job_id"]) if e == "failed"][0]
    assert "CUDA out of memory" in failed["message"] and "Hierarchical" in failed["hint"]
    assert "Traceback" not in failed["message"]


def test_a_rejected_registration_has_no_geotiff(make_client):
    client, _ = make_client(pipeline=FakePipeline(succeed=False))
    job = client.post("/api/jobs", data={"kind": "quick"}).json()
    done = [d for e, d in _events(client, job["job_id"]) if e == "done"][0]
    res = client.get(f"/api/results/{done['result_id']}").json()
    assert res["ok"] is False and res["rejection_reason"] == "only 6 inliers"
    assert client.get(f"/api/results/{done['result_id']}/geotiff").status_code == 404


def test_expired_ids_give_a_readable_404(make_client):
    client, _ = make_client()
    r = client.get("/api/results/r999-deadbeef")
    assert r.status_code == 404 and "expired" in r.json()["detail"]


def test_not_ready_engine_answers_503_not_a_crash():
    engine = Engine(pipeline_factory=lambda: FakePipeline(), catalogue_loader=lambda: {},
                    product_finder=lambda: [], device="cpu")
    client = TestClient(create_app(engine, start_engine=False))
    assert client.get("/api/health").json()["status"] == "starting"
    assert client.post("/api/jobs", data={"kind": "quick"}).status_code == 503


def test_favicon_redirects_to_the_brand_mark(make_client):
    client, _ = make_client()
    r = client.get("/favicon.ico", follow_redirects=False)
    assert r.status_code == 308 and r.headers["location"] == "/static/brand/favicon.svg"


def test_brand_kit_is_served(make_client):
    import io as _io
    from PIL import Image as _Image
    client, _ = make_client()
    manifest = client.get("/site.webmanifest")
    assert manifest.status_code == 200 and "manifest+json" in manifest.headers["content-type"]
    data = manifest.json()
    assert data["name"] == "LunarLens" and len(data["icons"]) >= 2
    for icon in data["icons"]:
        r = client.get(icon["src"])
        assert r.status_code == 200, icon["src"]
        w, h = _Image.open(_io.BytesIO(r.content)).size
        assert f"{w}x{h}" == icon["sizes"]
    og = client.get("/static/brand/og-image.png")
    assert og.status_code == 200 and _Image.open(_io.BytesIO(og.content)).size == (1200, 630)


def test_landing_has_search_and_share_metadata(make_client):
    import json as _json
    import re
    client, _ = make_client()
    html = client.get("/").text
    title = re.search(r"<title>(.*?)</title>", html).group(1)
    assert "lunar image registration" in title.lower() and 30 <= len(title) <= 60
    desc = re.search(r'<meta name="description" content="([^"]+)"', html).group(1)
    assert 140 <= len(desc) <= 160
    for prop in ('property="og:title"', 'property="og:description"', 'property="og:url"',
                 'name="twitter:card" content="summary_large_image"', 'rel="canonical" href="https://lunarlens.online/"'):
        assert prop in html, prop
    assert re.search(r'property="og:image" content="https://lunarlens.online/static/brand/og-image.png"', html)
    blocks = re.findall(r'<script type="application/ld\+json">(.*?)</script>', html, re.S)
    assert len(blocks) == 1 and _json.loads(blocks[0])["@type"] == "WebApplication"
    app_html = client.get("/app").text
    assert '<meta name="robots" content="noindex' in app_html
    robots = client.get("/robots.txt")
    assert robots.status_code == 200 and "User-agent: *" in robots.text and "Sitemap: https://lunarlens.online/sitemap.xml" in robots.text
    sitemap = client.get("/sitemap.xml")
    assert sitemap.status_code == 200 and "<loc>https://lunarlens.online/</loc>" in sitemap.text


def test_site_pages_are_served(make_client):
    client, _ = make_client()
    assert client.get("/").status_code == 200
    assert client.get("/app").status_code == 200


# ── local PDS4 products ─────────────────────────────────────────────────────

@pytest.fixture
def pds4_product(tmp_path):
    """A real PDS4 label + detached .img written by GDAL, with a geometry table."""
    import os
    import warnings
    import rasterio
    from src.geotiff_io import discover_products, probe

    root = tmp_path / "products"
    d = root / "bundle" / "data" / "calibrated" / "20260101"
    g = root / "bundle" / "geometry" / "calibrated" / "20260101"
    d.mkdir(parents=True); g.mkdir(parents=True)
    arr = (np.random.default_rng(5).random((1500, 1200)) * 255).astype(np.uint8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(d / "test_d_img.xml", "w", driver="PDS4", height=1500, width=1200,
                           count=1, dtype="uint8") as ds:
            ds.write(arr, 1)
    rows = ["Longitude,Latitude,Pixel,Scan"]
    for scan in range(0, 1501, 100):
        for pix in range(0, 1201, 100):
            rows.append(f"{25.86 + (pix - 600) * 3.4e-6:.7f},{-85.07 + (scan - 750) * 8.6e-6:.7f},{pix},{scan}")
    (g / "test_g_grd.csv").write_text("\n".join(rows))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = [{**p, "info": probe(p["label"])} for p in discover_products([str(root)], 6)]
    assert len(found) == 1
    return found, arr


def test_product_window_advisory_basemap_and_job(make_client, pds4_product, monkeypatch):
    from src import service
    products, arr = pds4_product
    grid = {"x0": 0.0, "y1": 0.0, "res_m": 1.8, "width_px": 400, "height_px": 400,
            "crs": "+proj=stere +lat_0=-90 +a=1737400 +b=1737400 +units=m +no_defs",
            "crs_label": "test polar"}
    monkeypatch.setattr(service, "fetch_basemap_for", lambda *a, **k: (
        np.full((400, 400), 90, np.uint8),
        {"lon": 25.86, "lat": -85.07, "footprint_m": 300.0, "res_m": 1.8, "tiles": "4/4",
         "valid": 1.0, "px": 400, "gsd_source": 0.3, "grid": grid}))
    client, _ = make_client(products=products)

    listed = client.get("/api/products").json()
    assert listed[0]["width"] == 1200 and listed[0]["has_geometry"] is True
    assert "label" not in listed[0]                                   # no server paths

    assert client.post("/api/products/0/window", json={"line": 0, "sample": 0, "size": 3000}).status_code == 422
    assert client.post("/api/products/0/window", json={"line": 0, "sample": 0, "size": 1024, "band": 2}).status_code == 422
    assert client.post("/api/products/7/window", json={"line": 0, "sample": 0}).status_code == 404

    w = client.post("/api/products/0/window", json={"line": 750, "sample": 600, "size": 1024}).json()
    assert (w["line0"], w["samp0"], w["size"]) == (238, 88, 1024)    # clipped inside the strip
    assert client.get(w["preview_url"]).content[:4] == b"\x89PNG"

    a2 = client.get("/api/products/0/advisory", params={"window_id": w["window_id"], "margin": 2.0}).json()
    a5 = client.get("/api/products/0/advisory", params={"window_id": w["window_id"], "margin": 5.0}).json()
    assert a2["footprint_m"] == a5["footprint_m"] > 0 and a5["overlap"] >= a2["overlap"]

    assert client.post("/api/products/0/basemap", json={"window_id": w["window_id"], "margin": 2.5, "zoom": 12}).status_code == 422
    b = client.post("/api/products/0/basemap", json={"window_id": w["window_id"], "margin": 3.0, "zoom": 12}).json()
    assert "grid" not in b and client.get(b["preview_url"]).status_code == 200

    assert client.post("/api/jobs", data={"kind": "product"}).status_code == 422
    job = client.post("/api/jobs", data={"kind": "product", "window_id": w["window_id"],
                                         "basemap_id": b["basemap_id"]}).json()
    done = [d for e, d in _events(client, job["job_id"]) if e == "done"][0]
    res = client.get(f"/api/results/{done['result_id']}").json()
    assert res["has_geotiff"] is True and "fetched basemap" in res["label"]


def test_pages_and_modules_revalidate(make_client):
    client, _ = make_client()
    for path in ("/", "/app", "/static/js/intro.js", "/static/css/landing.css"):
        assert client.get(path).headers.get("cache-control") == "no-cache", path


# ── workspace sign-in ───────────────────────────────────────────────────────

def _auth(tmp_path, **users):
    from server.auth import Auth, hash_password
    path = tmp_path / "auth.json"
    path.write_text(json.dumps({"secret": "ab" * 32, "guest_epoch": 1,
                                "users": {u: hash_password(p) for u, p in users.items()}}))
    return Auth(str(path), required=True), path


def test_workspace_and_api_are_locked_but_landing_is_public(make_client, tmp_path):
    auth, _ = _auth(tmp_path, ada="correct horse battery")
    client, _ = make_client(auth=auth)
    assert client.get("/").status_code == 200
    assert client.get("/static/js/landing.js").status_code == 200
    assert client.get("/api/health").status_code == 200
    r = client.get("/app", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/login?next=/app"
    for path in ("/api/datasets", "/api/datasets/mode1/src.png", "/api/openapi.json"):
        assert client.get(path).status_code == 401, path
    assert client.post("/api/jobs", data={"mode": "quick"}).status_code == 401
    assert client.get("/api/me").json()["user"] is None
    assert client.get("/login").status_code == 200


def test_sign_in_opens_the_workspace_and_sign_out_closes_it(make_client, tmp_path):
    auth, _ = _auth(tmp_path, ada="correct horse battery")
    client, _ = make_client(auth=auth)
    bad = client.post("/api/login", json={"username": "ada", "password": "wrong password!"})
    assert bad.status_code == 401 and "ll_session" not in bad.cookies
    assert client.post("/api/login", json={"username": "nobody", "password": "x" * 14}).status_code == 401
    ok = client.post("/api/login", json={"username": "ADA ", "password": "correct horse battery", "next": "//evil.example"})
    assert ok.status_code == 200 and ok.json()["next"] == "/app"
    cookie = ok.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie
    assert client.get("/api/me").json()["user"] == "ada"
    assert client.get("/app").status_code == 200
    assert client.get("/login", follow_redirects=False).status_code == 303
    client.post("/api/logout")
    assert client.get("/api/me").json()["user"] is None


def test_a_tampered_cookie_is_rejected(make_client, tmp_path):
    auth, _ = _auth(tmp_path, ada="correct horse battery")
    client, _ = make_client(auth=auth)
    token, _ = auth.issue_session("ada", "user")
    body, sig = token.split(".")
    import base64
    forged = base64.urlsafe_b64encode(json.dumps({"t": "s", "u": "root", "k": "user", "exp": 9e9}).encode()).decode().rstrip("=")
    client.cookies.set("ll_session", f"{forged}.{sig}")
    assert client.get("/api/me").json()["user"] is None


def test_removing_an_account_ends_its_sessions(make_client, tmp_path):
    auth, path = _auth(tmp_path, ada="correct horse battery")
    client, _ = make_client(auth=auth)
    client.post("/api/login", json={"username": "ada", "password": "correct horse battery"})
    data = json.loads(path.read_text()); data["users"] = {}
    import os, time
    path.write_text(json.dumps(data)); os.utime(path, (time.time() + 5, time.time() + 5))
    assert client.get("/api/me").json()["user"] is None


def test_guest_links_sign_in_expire_and_revoke(make_client, tmp_path):
    auth, path = _auth(tmp_path)
    client, _ = make_client(auth=auth)
    token, _ = auth.guest_token(2, "judges")
    r = client.get(f"/guest/{token}", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/app"
    assert client.get("/api/me").json() | {"expires": 0} == {"user": "guest:judges", "kind": "guest", "expires": 0}
    assert client.get("/guest/not-a-token", follow_redirects=False).headers["location"] == "/login?guest=expired"
    expired, _ = auth.guest_token(-1)
    assert client.get(f"/guest/{expired}", follow_redirects=False).headers["location"] == "/login?guest=expired"
    data = json.loads(path.read_text()); data["guest_epoch"] = 2
    import os, time
    path.write_text(json.dumps(data)); os.utime(path, (time.time() + 5, time.time() + 5))
    assert client.get("/api/me").json()["user"] is None       # sessions from old links end too


def test_repeated_failures_are_throttled(make_client, tmp_path):
    auth, _ = _auth(tmp_path, ada="correct horse battery")
    client, _ = make_client(auth=auth)
    codes = [client.post("/api/login", json={"username": "ada", "password": f"guess {i:08d}"}).status_code for i in range(11)]
    assert codes[:10] == [401] * 10 and codes[10] == 429


def test_a_broken_accounts_file_locks_rather_than_opens(make_client, tmp_path):
    from server.auth import Auth
    client, _ = make_client(auth=Auth(str(tmp_path / "missing.json"), required=True))
    assert client.get("/app", follow_redirects=False).status_code == 303
    assert client.post("/api/login", json={"username": "a", "password": "b" * 12}).status_code == 503
