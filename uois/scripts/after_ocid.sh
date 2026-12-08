#!/bin/bash
until grep -q OCID_DONE /root/uois/logs/dl_ocid.log; do sleep 30; done
source /root/uois/venv/bin/activate
export OCID_ROOT=/opt/uoisl/OCID-dataset TMPDIR=/root/uois/tmp
cd /root/uois/heads && python eval_dev.py --tag orig > /root/uois/logs/eval_dev_orig.log 2>&1
echo "EVAL_ORIG rc=$?" >> /root/uois/logs/eval_dev_orig.log
