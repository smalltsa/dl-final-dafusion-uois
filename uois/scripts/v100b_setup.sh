#!/bin/bash
# V100b (PAIRLab instance) setup for UOIS main experiments. Persistent: /root (cephfs 256 GB).
# Fast local scratch: /opt/uoisl (overlay, may vanish on reboot -> re-extract from /root zips).
set -x
U=/root/uois; L=/opt/uoisl
mkdir -p $U/{data,ckpt,logs,cache/pip,tmp} $L
export PIP_CACHE_DIR=$U/cache/pip TMPDIR=$U/tmp
# 1) venv: clean (no system site-packages: NGC torch 2.13 needs a newer driver)
python3 -m venv $U/venv
source $U/venv/bin/activate
pip install -q --upgrade pip
pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -q "numpy<2.2" scipy opencv-python-headless==4.10.0.84 easydict pyyaml matplotlib transforms3d \
    scikit-image pillow tqdm gdown open3d==0.19.0 tensorboard pandas
python -c "import torch;print('TORCH', torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0));x=torch.randn(2000,2000,device='cuda');print((x@x).sum().item())"
echo SETUP_VENV_DONE
