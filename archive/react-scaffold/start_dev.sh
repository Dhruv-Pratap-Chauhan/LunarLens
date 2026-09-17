#!/bin/bash
# ────────────────────────────────────────────────────────────────
# LunarLens Development Launcher
# Starts both the FastAPI backend (port 8000) and Vite dev server
# (port 5173) with hot-reload.
# ────────────────────────────────────────────────────────────────

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

cleanup() {
    echo ""
    echo "🛑 Shutting down LunarLens..."
    kill $BACKEND_PID 2>/dev/null
    kill $FRONTEND_PID 2>/dev/null
    wait $BACKEND_PID 2>/dev/null
    wait $FRONTEND_PID 2>/dev/null
    echo "✅ All processes stopped."
}
trap cleanup EXIT INT TERM

# ── Check dependencies ──────────────────────────────────────────
if [ ! -d "venv" ]; then
    echo "❌ Python venv not found. Run: python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt"
    exit 1
fi

if [ ! -d "frontend/node_modules" ]; then
    echo "📦 Installing frontend dependencies..."
    cd frontend && npm install && cd ..
fi

# ── Start FastAPI backend ───────────────────────────────────────
echo "🚀 Starting FastAPI backend on http://localhost:8000..."
source venv/bin/activate
uvicorn server.main:app --host 0.0.0.0 --port 8000 --reload &
BACKEND_PID=$!

# ── Start Vite frontend ────────────────────────────────────────
echo "🎨 Starting Vite dev server on http://localhost:5173..."
cd frontend && npm run dev &
FRONTEND_PID=$!
cd ..

echo ""
echo "══════════════════════════════════════════════════════════"
echo "  🛰️  LunarLens is running!"
echo ""
echo "  Frontend:  http://localhost:5173"
echo "  Backend:   http://localhost:8000"
echo "  API Docs:  http://localhost:8000/docs"
echo ""
echo "  Press Ctrl+C to stop both servers."
echo "══════════════════════════════════════════════════════════"
echo ""

wait
