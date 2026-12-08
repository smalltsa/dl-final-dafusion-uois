"""Make eval_daf_sealed.py from the card's live eval_daf.py (the dev protocol stays byte-identical except the lines below).

Adds data = ocid_sealed | todtest, and sends predictions / result json to separate roots so the decider (which pulls
results/daf_eval) never sees sealed numbers. Every replace must hit exactly once, otherwise nothing is written.
usage: python make_sealed_eval.py SRC_eval_daf.py DST_eval_daf_sealed.py
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
t = open(src, encoding="utf-8").read()

R = [
    # 1 data choices
    ('choices=["todval", "ocid_dev", "osd"]',
     'choices=["todval", "ocid_dev", "osd", "ocid_sealed", "todtest"]'),
    # 2 extra paths (after --out_root)
    ('ap.add_argument("--out_root", default="/root/uois")\n',
     'ap.add_argument("--out_root", default="/root/uois")\n'
     'ap.add_argument("--ocid_sealed_labels", required=True)\n'
     'ap.add_argument("--todtest_root", required=True)\n'
     'ap.add_argument("--pred_root", required=True)   # sealed predictions (npz)\n'
     'ap.add_argument("--res_root", required=True)    # sealed result json, NOT results/daf_eval\n'),
    # 3 todval branch also serves todtest (same TOD layout + GT convention)
    ('    if a.data == "todval":\n        root = a.todval_root\n',
     '    if a.data in ("todval", "todtest"):\n        root = a.todval_root if a.data == "todval" else a.todtest_root\n'),
    # 4 OCID branch also serves the sealed split (same UCN-loader label npz format)
    ('    elif a.data == "ocid_dev":\n        z, root = np.load(a.ocid_labels), a.ocid_root',
     '    elif a.data in ("ocid_dev", "ocid_sealed"):\n'
     '        z, root = np.load(a.ocid_labels if a.data == "ocid_dev" else a.ocid_sealed_labels), a.ocid_root'),
    # 5 intrinsics name
    ('{"todval": "tabletop", "ocid_dev": "ocid", "osd": "osd"}[a.data]',
     '{"todval": "tabletop", "ocid_dev": "ocid", "osd": "osd", "ocid_sealed": "ocid", "todtest": "tabletop"}[a.data]'),
    # 6 prediction dir
    ('out_dir = f"{U}/preds/daf/{tag}/{a.data}"', 'out_dir = f"{a.pred_root}/{tag}/{a.data}"'),
    # 7 result json dir
    ('os.makedirs(f"{U}/results/daf_eval", exist_ok=True)\n'
     'json.dump(res, open(f"{U}/results/daf_eval/{tag}__{a.data}.json", "w"), indent=1)',
     'os.makedirs(a.res_root, exist_ok=True)\n'
     '_dst = f"{a.res_root}/{tag}__{a.data}.json"\n'
     'with open(_dst + ".tmp", "w") as _fh:\n'
     '    json.dump(res, _fh, indent=1)\n'
     'os.replace(_dst + ".tmp", _dst)   # atomic publish: a json exists only when complete'),
    # 8 protocol label
    ('protocol="codex_r3_locked: score>0.50, no plane_reject, no TTA"',
     'protocol="codex_r3_locked: score>0.50, no plane_reject, no TTA; SEALED panel (Codex r9), one pass"'),
]
for old, new in R:
    n = t.count(old)
    if n != 1:
        sys.exit(f"anchor hit {n}x (need 1): {old[:70]!r}")
    t = t.replace(old, new)
t = t.replace('"""Evaluate a trained DA-Fusion checkpoint',
              '"""[SEALED copy made by make_sealed_eval.py; dev runs keep using eval_daf.py]\nEvaluate a trained DA-Fusion checkpoint', 1)
open(dst, "w", encoding="utf-8").write(t)
print("wrote", dst)
