#!/bin/bash
# LunarLens — launch the web frontend (macOS / Linux).
#
# Serves the cinematic site and its API from one local process:
#   http://localhost:8000/      landing page
#   http://localhost:8000/app   workspaces (quick demo, fusion, register any pair)
#
# The Streamlit dashboard is unchanged and still starts with ./start.sh.
#
# Usage:
#   ./start_web.sh            launch (or reopen the browser if already running)
#   ./start_web.sh --fresh    stop any running instance first, then launch clean

set -e
cd "$(dirname "${BASH_SOURCE[0]}")"

PORT="${LUNARLENS_WEB_PORT:-8000}"
URL="http://localhost:${PORT}"

echo "LunarLens web — local launch"
echo "============================"

open_browser() {
    if command -v open >/dev/null 2>&1; then
        open "$1" 2>/dev/null || true
    elif command -v xdg-open >/dev/null 2>&1; then
        xdg-open "$1" >/dev/null 2>&1 || true
    fi
}

port_busy() {
    if command -v lsof >/dev/null 2>&1; then
        lsof -ti ":${PORT}" -sTCP:LISTEN >/dev/null 2>&1
    else
        (exec 3<>"/dev/tcp/127.0.0.1/${PORT}") 2>/dev/null
    fi
}

# ── Fresh restart: stop whatever's already on the port ─────────────────────
if [[ "$1" == "--fresh" || "$1" == "-f" ]]; then
    if command -v lsof >/dev/null 2>&1 && port_busy; then
        echo "Stopping the existing instance on port ${PORT}..."
        lsof -ti ":${PORT}" -sTCP:LISTEN | xargs kill 2>/dev/null || true
        sleep 1
    fi
fi

# ── Already running? Reopen instead of failing on the port ─────────────────
if port_busy; then
    echo "Something is already listening on ${URL} — opening it."
    echo "(Run './start_web.sh --fresh' to restart it cleanly instead.)"
    open_browser "${URL}"
    exit 0
fi

# ── Environment checks ───────────────────────────────────────────────────
if [ ! -d "venv" ]; then
    echo ""
    echo "No virtual environment found at ./venv — first-time setup needed:"
    echo "  python3 -m venv venv"
    echo "  source venv/bin/activate"
    echo "  pip install torch torchvision"
    echo "  pip install -r requirements.txt"
    exit 1
fi

if [ ! -f "venv/bin/uvicorn" ]; then
    echo ""
    echo "venv exists but the web server isn't installed in it. Run:"
    echo "  source venv/bin/activate && pip install -r requirements.txt"
    exit 1
fi

if [ ! -f "web/vendor/three.module.min.js" ] || [ ! -f "web/assets/lunar/moon_wac_2048.jpg" ]; then
    echo ""
    echo "Site assets are missing. Rebuild them (needs internet once):"
    echo "  source venv/bin/activate && python tools/build_web_assets.py"
    exit 1
fi

echo ""
echo "Launching on ${URL} — the page opens now and shows 'Engine starting'"
echo "while the models load (~15-30 s on first run). Press Ctrl+C to stop."
echo ""

# Open the browser once the server answers, without blocking the server itself.
(
    for _ in $(seq 1 60); do
        if curl -fs "${URL}/api/health" >/dev/null 2>&1; then
            open_browser "${URL}"
            exit 0
        fi
        sleep 0.5
    done
) &

source venv/bin/activate
exec uvicorn server.main:app --host 127.0.0.1 --port "${PORT}"
