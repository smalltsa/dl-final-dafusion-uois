"""DL-final r10 (Codex r10, 12/05): make dafusion.train_net refuse to START or RESUME training after the card's
latest-start time. daf_worker.sh runs `python -m dafusion.train_net` for every start and every retry, and Python reads
the module at each launch, so a running training is untouched and the running worker needs no edit.
usage: python apply_cutoff.py TRAIN_NET_PY DEFAULT_CUTOFF_FILE      (backup: TRAIN_NET_PY.before_cutoff)
"""
import shutil, sys

path, cutoff_file = sys.argv[1], sys.argv[2]
t = open(path, encoding="utf-8").read()
if "REFUSED_AFTER_CUTOFF" in t:
    sys.exit("already patched")
anchor = 'if __name__ == "__main__":\n'
if t.count(anchor) != 1:
    sys.exit(f"anchor hit {t.count(anchor)}x")
block = anchor + f'''    # DL-final r10 (12/05): no training may START or RESUME after this card's latest-start time (Taipei wall clock in
    # the cutoff file, "YYYY-mm-dd HH:MM"). Missing file = no cutoff; a malformed file raises (= refuses).
    import sys as _sys, datetime as _dt
    _cf = os.environ.get("DAF_CUTOFF_FILE", "{cutoff_file}")
    if os.path.exists(_cf):
        _s = open(_cf).read().split("#")[0].strip()
        if _s:
            _lim = _dt.datetime.strptime(_s, "%Y-%m-%d %H:%M")
            _now = _dt.datetime.now(_dt.timezone.utc).replace(tzinfo=None) + _dt.timedelta(hours=8)
            if _now >= _lim:
                print(f"REFUSED_AFTER_CUTOFF now={{_now:%Y-%m-%d %H:%M}} latest_start={{_s}} file={{_cf}}", file=_sys.stderr, flush=True)
                _sys.exit(3)
'''
shutil.copy2(path, path + ".before_cutoff")
import os
new = t.replace(anchor, block)
compile(new, path, "exec")                     # never swap in a file that does not compile (syntax check, no .pyc)
tmp = path + ".cutoff_tmp"
open(tmp, "w", encoding="utf-8", newline="\n").write(new)
shutil.copymode(path, tmp)
os.replace(tmp, path)                          # atomic: a launch reads either the old or the new file
print("patched", path)
