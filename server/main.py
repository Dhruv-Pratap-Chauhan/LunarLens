"""
Entry point: `uvicorn server.main:app --host 127.0.0.1 --port 8000`.

start_web.sh runs exactly this. The engine loads on a background thread, so the
site is reachable immediately and reports progress while models warm up.
"""

from server.app import create_app

app = create_app()
