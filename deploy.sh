#!/bin/bash

echo "🚀 Deploying LunarLens to VPS (15.235.193.186)..."

# The server MIRRORS this working tree: --delete removes anything on the VPS that
# is no longer here (stale data, removed assets). Excluded paths are protected
# from deletion, so venv/ (Linux binaries) and the server's own output/ survive.
rsync -avz --delete \
    --exclude 'venv' \
    --exclude '.venv' \
    --exclude '__pycache__' \
    --exclude '.git' \
    --exclude '.claude' \
    --exclude '.DS_Store' \
    --exclude 'output' \
    --exclude '*.pptx' \
    --exclude 'Screenshot*.png' \
    --exclude 'data/real/.tilecache' \
    --exclude 'data/real/.quickmap_tiles' \
    --exclude 'data/real/isro' \
    -e ssh ./ ubuntu@15.235.193.186:/home/ubuntu/lunarlens/

# Chandrayaan-2 products come from ISRO PRADAN, whose terms do not permit
# redistribution. They are excluded above, and purged here in case an earlier
# deploy predating that exclusion left a copy behind — .gitignore has no effect
# on rsync, so the exclusion is the only thing keeping them off a public host.
echo "🔒 Ensuring non-redistributable Chandrayaan-2 data is not on the server..."
ssh ubuntu@15.235.193.186 "rm -rf /home/ubuntu/lunarlens/data/real/isro && echo '   ✓ verified absent'"

echo "📦 Syncing pinned dependencies and warming the model cache on the VPS..."
# Warm-up downloads the pinned DINOv2 repo + weights and loads SuperPoint/LightGlue
# once, so the first visitor does not sit through a 20-60 s cold start.
ssh ubuntu@15.235.193.186 "cd /home/ubuntu/lunarlens && \
    venv/bin/pip install -q -r requirements.txt && \
    venv/bin/python -c 'from src.pipeline import LunarRegistrationPipeline; LunarRegistrationPipeline()' >/dev/null 2>&1 && \
    echo '   ✓ models cached' || echo '   ⚠ warm-up failed — first request will be slow; check venv path / network'"

echo "🔄 Restarting the lunarlens systemd service on the VPS..."
ssh ubuntu@15.235.193.186 "sudo systemctl restart lunarlens.service && sudo systemctl status lunarlens.service --no-pager | head -n 10"

echo "✅ Deployment complete! The live app should update in a few seconds."
