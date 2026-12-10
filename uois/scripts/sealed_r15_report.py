"""R15 sealed panel report. Fixed BEFORE the panel ran (12/10): same table and same pairs whatever the direction.

Reads only <root>/MANIFEST_r15.txt, CELLS_VALID.txt, results/*.json and merge/*/summary.json. Refuses to print unless SEALED_DONE or
SEALED_PARTIAL exists; a cell the runner did not validate is printed as MISSING.
usage: python sealed_r15_report.py ROOT > REPORT.md
"""
import json, os, sys

root = sys.argv[1]
state = [f for f in ("SEALED_DONE", "SEALED_PARTIAL") if os.path.exists(f"{root}/{f}")]
if not state:
    sys.exit("panel not finished: nothing is printed")
valid = set(open(f"{root}/CELLS_VALID.txt").read().split())
seats = [l.rstrip("\n").split("|") for l in open(f"{root}/MANIFEST_r15.txt") if l.strip() and not l.startswith("#")]
DEV = any(v.endswith("__ocid_dev") for v in valid)      # dry run on dev images
SETS = [("ocid_dev", "DRY RUN ocid_dev"), ("todval", "DRY RUN todval")] if DEV else [("ocid_sealed", "OCID sealed (headline)"), ("osd", "OSD"), ("todtest", "TOD-test-300")]
# candidate - reference; what the pair isolates
PAIRS = [("LDResCP", "LDRes", "copy-paste"), ("LDResCP", "LDCP", "depth-anchored fusion"), ("LDResCP", "LDepthResCP", "boundary head"),
         ("LDResCP", "LD", "winner vs late reference"), ("LDCP", "LD", "copy-paste on LD (late reference)"),
         ("LDRes", "LD", "depth-anchored fusion on LD (late reference)"), ("LDepthResCP", "LD", "vs late reference")]
COLS = ["OF", "BF", "P75", "merge", "missed", "overseg"]


def cell(tag, data):
    if f"{tag}__{data}" not in valid:
        return None
    r = json.load(open(f"{root}/results/{tag}__{data}.json"))
    m = json.load(open(f"{root}/merge/{tag}__{data}/summary.json"))[f"{data}|stage0|d2"]
    assert (r["tag"], r["data"], r["n_images"], r["n_gt_objects"]) == (tag, data, m["images"], m["gt_objects"]), (tag, data)
    v = [r["Objects F-measure"], r["Boundary F-measure"], r["obj_detected_075_percentage"], m["merged_pair_rate"], m["missed_rate"], m["overseg_rate"]]
    return dict(zip(COLS, [100 * x for x in v])) | {"pairs": f"{m['merged_pairs']}/{m['adj_pairs']}", "n": r["n_images"]}


print(f"# R15 sealed panel ({', '.join(state)}: {open(f'{root}/{state[0]}').read().strip()})\n")
print("Seed 44 only (one training seed). Lower merge / missed / overseg is better. LD is a late reference outside the pre-registered panel.\n")
for data, title in SETS:
    c = {s[0].rsplit("_s", 1)[0]: cell(f"{s[0]}__{s[2][:-4]}", data) for s in seats}
    print(f"## {title}\n\n| run | ckpt | images | " + " | ".join(COLS) + " | merged / adjacent pairs |\n|" + "---|" * (len(COLS) + 4))
    for s in seats:
        v = c[s[0].rsplit("_s", 1)[0]]
        print(f"| {s[0]} | {s[2][:-4]} | " + ("MISSING |" if v is None else f"{v['n']} | " + " | ".join(f"{v[x]:.2f}" for x in COLS) + f" | {v['pairs']} |"))
    print("\n| pair (same seed) | isolates | " + " | ".join("d" + x for x in COLS) + " |\n|" + "---|" * (len(COLS) + 2))
    for a, b, why in PAIRS:
        if c.get(a) and c.get(b):
            print(f"| {a} - {b} | {why} | " + " | ".join(f"{c[a][x] - c[b][x]:+.2f}" for x in COLS) + " |")
        else:
            print(f"| {a} - {b} | {why} | not available |")
    print()
