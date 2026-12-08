#!/bin/bash
# r10 deploy + dry run: build eval_daf_sealed.py from the LIVE eval_daf.py, check data paths, then run sealed_batch.sh
# in SEALED_TEST mode on the 30-iter smoke checkpoints (3 images per data set) in a throwaway folder.
M=$1
if [ "$M" = v100b ]; then
  PY=/root/uois/venv/bin/python; H=/root/uois/heads; SC=/root/uois/scripts; T=/root/uois/tmp/sealed_test
  NPZ=/root/uois/results/ocid_sealed_labels.npz; OR=/opt/uoisl/OCID-dataset; SR=/root/uois/runs/daf_smoke_r9; P="LDsmoke BLOCALsmoke"
else
  PY=/workspace/uois/venv_daf/bin/python; H=/root/uois-contact/scripts; SC=/root/uois-contact/scripts; T=/workspace/uois/tmp_sealed_test
  NPZ=/root/uois-contact/queue/ocid_sealed_labels.npz; OR=/workspace/uois/data/OCID-dataset; SR=/workspace/uois/daf/runs_smoke_r9; P="LDsmoke"
fi
cd $H || exit 1
$PY $SC/make_sealed_eval.py eval_daf.py eval_daf_sealed.py || exit 1
echo "diff lines vs live eval_daf.py: $(diff eval_daf.py eval_daf_sealed.py | grep -c '^[<>]')"
$PY -c "import sys; compile(open(sys.argv[1]).read(), sys.argv[1], 'exec'); print('eval_daf_sealed.py compiles')" eval_daf_sealed.py || exit 1
md5sum eval_daf.py eval_daf_sealed.py merge_metric.py
$PY -c "
import numpy as np, os, sys
z = np.load(sys.argv[1]); r = sys.argv[2]
miss = [n for n in map(str, z['names']) if not (os.path.isfile(f'{r}/{n}') and os.path.isfile(f'{r}/' + n.replace('/rgb/', '/depth/')))]
print('OCID sealed images', len(z['names']), 'missing rgb/depth', len(miss))" $NPZ $OR
rm -rf $T; mkdir -p $T/R
for r in $P; do ls $SR/$r/model_final.pth >/dev/null && echo "model_final.pth smoke-test" > $T/R/${r}__SELECTED.txt; done
SEALED_TEST=1 TEST_PANEL="$P" TEST_RUNS=$SR TEST_R=$T/R TEST_S=$T/S TEST_LIMIT=3 bash $SC/sealed_batch.sh $M
echo "---- log"; cat $T/S/sealed_$M.log; echo "---- manifest"; cat $T/S/MANIFEST_$M.txt; echo "---- files"; ls $T/S/results $T/S/merge; cat $T/S/SEALED_* 2>/dev/null
grep -l Traceback $T/S/logs/*.log 2>/dev/null && tail -n 5 $(grep -l Traceback $T/S/logs/*.log | head -1)
