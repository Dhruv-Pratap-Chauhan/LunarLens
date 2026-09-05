#!/bin/bash
# LunarLens — local launch script for macOS.
#
# Runs the app entirely on this machine: your own GPU/MPS acceleration
# (5-10x faster than the CPU-only VPS), and the real Chandrayaan-2 OHRC data
# in data/real/isro/ (never deployed publicly — see docs/DATA.md).
#
# Usage:
#   ./start.sh            launch (or reopen the browser if already running)
#   ./start.sh --fresh     stop any running instance first, then launch clean

set -e
cd "$(dirname "${BASH_SOURCE[0]}")"

PORT=8501
URL="http://localhost:${PORT}"

echo "LunarLens — local launch"
echo "========================="

# ── Fresh restart: stop whatever's already on the port ─────────────────────
if [[ "$1" == "--fresh" || "$1" == "-f" ]]; then
    if lsof -ti ":${PORT}" -sTCP:LISTEN >/dev/null 2>&1; then
        echo "Stopping the existing instance on port ${PORT}..."
        lsof -ti ":${PORT}" -sTCP:LISTEN | xargs kill 2>/dev/null || true
        sleep 1
    fi
fi

# ── Already running? Don't crash into a port conflict mid-demo ─────────────
if lsof -i ":${PORT}" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "LunarLens is already running at ${URL}"
    echo "(Run './start.sh --fresh' to restart it cleanly instead.)"
    open "${URL}" 2>/dev/null || true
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

if [ ! -f "venv/bin/streamlit" ]; then
    echo ""
    echo "venv exists but Streamlit isn't installed in it. Run:"
    echo "  source venv/bin/activate && pip install -r requirements.txt"
    exit 1
fi

echo "Real Chandrayaan-2 data: $([ -d data/real/isro ] && echo 'found' || echo 'none — Mode 1 will use the public NASA/JAXA stand-in')"
echo ""
echo "Launching — first run warms the model cache (~15-30s.) The browser"
echo "opens automatically once ready. Press Ctrl+C here to stop."
echo ""

source venv/bin/activate
exec streamlit run app.py --server.port="${PORT}"
