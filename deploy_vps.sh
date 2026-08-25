#!/bin/bash
# 🚀 Chandrayaan-2 LunarLens VPS Automated Deployment Script
set -e

echo "========================================================"
echo "🛰️ Deploying LunarLens Image Registration Engine on VPS"
echo "========================================================"

# Update system & install Python & Git
sudo apt-get update -y
sudo apt-get install -y python3-pip python3-venv git

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Upgrade pip & install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Run sample test to ensure everything works
python3 run_demo.py

echo "========================================================"
echo "✅ Setup Complete!"
echo "To start Streamlit on your VPS IP:"
echo "  source venv/bin/activate"
echo "  nohup streamlit run app.py --server.port=8501 --server.address=0.0.0.0 > app.log 2>&1 &"
echo ""
echo "Then access via browser at: http://YOUR_VPS_IP:8501"
echo "========================================================"
