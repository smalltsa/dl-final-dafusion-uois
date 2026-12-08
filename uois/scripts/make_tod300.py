"""Codex r10 (12/05): freeze TOD-test-300 for the sealed panel, before any panel result exists.
Rule: the 4,000 unique scene_* basenames under test_set; key = SHA256(UTF8("DAFusion-r10-TOD300/" + basename));
sort by (hex digest, basename); first 300; all seven views 00000-00006 (empty tables included).
Stages copies under OUT/<scene>, checks 2,100 rgb/depth/segmentation triplets, writes the scene list (selection order)
and an md5 list of every staged file (relative paths).
usage: python make_tod300.py TEST_SET_DIR OUT_DIR RECORD_DIR
"""
import hashlib, os, shutil, sys

src, out, rec = sys.argv[1:4]
scenes = sorted({d for d in os.listdir(src) if d.startswith("scene_") and os.path.isdir(os.path.join(src, d))})
assert len(scenes) == 4000, f"expected 4000 scenes, found {len(scenes)}"
key = {s: hashlib.sha256(("DAFusion-r10-TOD300/" + s).encode("utf-8")).hexdigest() for s in scenes}
pick = sorted(scenes, key=lambda s: (key[s], s))[:300]
os.makedirs(rec, exist_ok=True)
assert not os.path.exists(out), f"{out} exists: refuse to overwrite a frozen subset"
os.makedirs(out)
lines = []
for s in pick:
    for v in range(7):
        for kind, ext in (("rgb", "jpeg"), ("depth", "png"), ("segmentation", "png")):
            p = os.path.join(src, s, f"{kind}_{v:05d}.{ext}")
            assert os.path.isfile(p), f"missing {p}"
    shutil.copytree(os.path.join(src, s), os.path.join(out, s))
for s in pick:
    for f in sorted(os.listdir(os.path.join(out, s))):
        h = hashlib.md5(open(os.path.join(out, s, f), "rb").read()).hexdigest()
        lines.append(f"{h}  {s}/{f}")
n_rgb = sum(1 for l in lines if "/rgb_" in l)
assert n_rgb == 2100, n_rgb
with open(os.path.join(rec, "tod_test300_scenes.txt"), "w", newline="\n") as fh:
    fh.write("# Codex r10 TOD-test-300: key = sha256('DAFusion-r10-TOD300/' + scene); sorted by (key, scene); first 300\n")
    fh.writelines(f"{s} {key[s]}\n" for s in pick)
with open(os.path.join(rec, "tod_test300_files.md5"), "w", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
print("scenes", len(pick), "files", len(lines), "rgb", n_rgb, "first", pick[:3])
