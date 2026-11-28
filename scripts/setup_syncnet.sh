#!/bin/bash
# One-time download of the pretrained SyncNet (Oxford VGG, MIT-licensed code) into ~/syncnet. Needs the internet: run on the login node.
#   bash setup_syncnet.sh
export RES_OPTIONS="timeout:2 attempts:5"
source ~/miniforge3/bin/activate /home/puppala/lipguard_env
mkdir -p ~/syncnet
cd ~/syncnet
curl -L -s -o syncnet_v2.model "https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model"
for f in SyncNetModel.py LICENSE.md; do curl -L -s -o $f "https://raw.githubusercontent.com/joonson/syncnet_python/master/$f"; done
pip install -q python_speech_features
echo "model file size (must be 54573114): $(stat -c %s syncnet_v2.model)"
ls -la ~/syncnet
python -c "import python_speech_features; print('python_speech_features OK')"
