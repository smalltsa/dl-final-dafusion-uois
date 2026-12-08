#!/bin/bash
# Download the Tabletop Object Dataset (TOD, UOIS-Net / UCN training data, ~34 GB) to persistent /root.
# Source: UCN README Google Drive id 1Du309Ye8J7v2c4fFGuyPGjf-C3-623vw
U=/root/uois; mkdir -p $U/data/tod_zip; cd $U/data/tod_zip
source $U/venv/bin/activate 2>/dev/null || pip install -q gdown
export TMPDIR=$U/tmp
until [ -x $U/venv/bin/gdown ]; do sleep 30; source $U/venv/bin/activate 2>/dev/null; done
gdown --continue "https://drive.google.com/uc?id=1Du309Ye8J7v2c4fFGuyPGjf-C3-623vw" 2>&1 | tail -5
ls -la $U/data/tod_zip
echo TOD_DL_EXIT $?
