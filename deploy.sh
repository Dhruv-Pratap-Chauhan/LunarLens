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

echo "🔄 Restarting the lunarlens systemd service on the VPS..."
ssh ubuntu@15.235.193.186 "sudo systemctl restart lunarlens.service && sudo systemctl status lunarlens.service --no-pager | head -n 10"

echo "✅ Deployment complete! The live app should update in a few seconds."
