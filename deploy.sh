#!/bin/bash

echo "🚀 Deploying LunarLens to VPS (15.235.193.186)..."

# ⚠️ CRITICAL: We MUST exclude venv/ so we don't overwrite the Linux Python binaries with Mac binaries!
rsync -avz \
    --exclude 'venv' \
    --exclude '.venv' \
    --exclude '__pycache__' \
    --exclude '.git' \
    --exclude '.DS_Store' \
    -e ssh ./ ubuntu@15.235.193.186:/home/ubuntu/lunarlens/

echo "📦 Syncing pinned dependencies and warming the model cache on the VPS..."
# Warm-up downloads the pinned DINOv2 repo + weights and loads SuperPoint/LightGlue
# once, so the first judge doesn't sit through a 20-60 s cold start.
ssh ubuntu@15.235.193.186 "cd /home/ubuntu/lunarlens && \
    venv/bin/pip install -q -r requirements.txt && \
    venv/bin/python -c 'from src.pipeline import LunarRegistrationPipeline; LunarRegistrationPipeline()' >/dev/null 2>&1 && \
    echo '   ✓ models cached' || echo '   ⚠ warm-up failed — first request will be slow; check venv path / network'"

echo "🔄 Restarting the lunarlens systemd service on the VPS..."
ssh ubuntu@15.235.193.186 "sudo systemctl restart lunarlens.service && sudo systemctl status lunarlens.service --no-pager | head -n 10"

echo "✅ Deployment complete! The live app should update in a few seconds."
