#!/bin/bash
echo "Killing all existing instances..."
pkill -f "src.deploy.app" 2>/dev/null
pkill -f "flask" 2>/dev/null
sudo fuser -k 5000/tcp 2>/dev/null
sleep 2

echo "Starting Hyperlocal Dashboard..."
cd ~/HYPER/hyperlocal-food-platform
source venv/bin/activate
python3 -m src.deploy.app
