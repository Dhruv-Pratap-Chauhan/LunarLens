#!/bin/bash
# Deploy LunarLens to the VPS and serve it at lunarlens.online.
#
#   ./deploy.sh            sync code, install dependencies, restart the service
#   ./deploy.sh --nginx    also (re)install the nginx site from deploy/ (drops HTTPS edits)
#   ./deploy.sh --https    also request the Let's Encrypt certificate (DNS must point here)
#
# The VPS is shared with other services, so this only ever touches its own
# directory, its own systemd unit (lunarlens.service, port 8050) and its own
# nginx site (lunarlens).

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

HOST="ubuntu@15.235.193.186"
DIR="/home/ubuntu/lunarlens"
DOMAIN="lunarlens.online"
PORT=8050

for arg in "$@"; do
    case "$arg" in
        --nginx) REINSTALL_NGINX=1 ;;
        --https) WANT_HTTPS=1 ;;
        *) echo "unknown option: $arg"; exit 2 ;;
    esac
done

echo "==> Syncing code to $HOST:$DIR"
# The server MIRRORS this working tree: --delete removes anything on the VPS that
# is no longer here. Excluded paths are protected from deletion, so venv/ (Linux
# binaries) and the server's own output/ survive.
ssh "$HOST" "mkdir -p $DIR"
rsync -az --delete \
    --exclude 'venv' \
    --exclude '.venv' \
    --exclude '__pycache__' \
    --exclude '.pytest_cache' \
    --exclude '.git' \
    --exclude '.claude' \
    --exclude '.superpowers' \
    --exclude '.DS_Store' \
    --exclude 'output' \
    --exclude 'archive' \
    --exclude '*.pptx' \
    --exclude 'Screenshot*.png' \
    --exclude 'start_streamlit.sh' \
    --exclude 'data/real/.tilecache' \
    --exclude 'data/real/.quickmap_tiles' \
    --exclude 'data/real/isro' \
    -e ssh ./ "$HOST:$DIR/"

# Chandrayaan-2 products come from ISRO PRADAN, whose terms do not permit
# redistribution. They are excluded above and purged here in case an earlier
# sync left a copy behind -- .gitignore has no effect on rsync.
echo "==> Ensuring non-redistributable Chandrayaan-2 data is not on the server"
ssh "$HOST" "rm -rf $DIR/data/real/isro && echo '    verified absent'"

echo "==> Python environment"
# The host has no GPU: install the CPU build of PyTorch first (much smaller),
# then everything else. Warm-up downloads the model weights once so the first
# visitor does not wait for them.
ssh "$HOST" "cd $DIR && \
    if [ ! -x venv/bin/python ]; then python3 -m venv venv && venv/bin/pip install -q --upgrade pip; fi && \
    if ! venv/bin/python -c 'import torch' 2>/dev/null; then \
        venv/bin/pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu; fi && \
    venv/bin/pip install -q -r requirements.txt && \
    OMP_NUM_THREADS=2 venv/bin/python -c 'from src.pipeline import LunarRegistrationPipeline; LunarRegistrationPipeline(); from src.build_demo_data import build; build(force=False)' >/dev/null && \
    echo '    dependencies installed, models and datasets cached'"

echo "==> systemd unit (lunarlens.service on 127.0.0.1:$PORT)"
ssh "$HOST" "sudo install -m 644 $DIR/deploy/lunarlens.service /etc/systemd/system/lunarlens.service && \
    sudo systemctl daemon-reload && sudo systemctl enable -q lunarlens.service && \
    sudo systemctl restart lunarlens.service"

echo "==> nginx site"
ssh "$HOST" "if [ ! -f /etc/nginx/sites-available/lunarlens ] || [ '${REINSTALL_NGINX:-}' = 1 ]; then \
        sudo install -m 644 $DIR/deploy/nginx-lunarlens.conf /etc/nginx/sites-available/lunarlens && echo '    installed'; \
    else echo '    already installed (use --nginx to replace it)'; fi && \
    sudo ln -sf /etc/nginx/sites-available/lunarlens /etc/nginx/sites-enabled/lunarlens && \
    sudo nginx -t -q && sudo systemctl reload nginx"

if [ "${WANT_HTTPS:-}" = 1 ]; then
    echo "==> HTTPS certificate for $DOMAIN"
    ssh "$HOST" "sudo certbot --nginx --non-interactive --redirect -d $DOMAIN -d www.$DOMAIN"
fi

echo "==> Waiting for the engine"
for _ in $(seq 1 60); do
    status=$(ssh "$HOST" "curl -s http://127.0.0.1:$PORT/api/health | python3 -c 'import sys,json; print(json.load(sys.stdin)[\"status\"])' 2>/dev/null" || true)
    if [ "$status" = "ready" ]; then echo "    ready"; break; fi
    sleep 5
done
[ "$status" = "ready" ] || { echo "    engine not ready: check 'sudo journalctl -u lunarlens -n 50' on the server"; exit 1; }

echo "Done: http://$DOMAIN (https://$DOMAIN once the certificate is issued)"
