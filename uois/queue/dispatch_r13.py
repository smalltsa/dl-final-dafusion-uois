#!/usr/bin/env python3
"""DL-final r13 dispatcher (Codex r13 section 2), runs ON v100b while the student is away (Tue-Wed 12/08-09).

Every 10 min: read locked OCID-dev results (selected checkpoint) of the r13 screens and their same-seed parents, then
  stage A: when all four LOCAL screens (s22) are decided (evaluated or quarantined), replicate the two best ELIGIBLE ones
           on s11 (insert lines just above '# R13_FALLBACKS');
  stage B: when the replications are decided, run the best two-seed winner on s33 (one line, same place);
  stage C: LCPRGB_s22 (combination) is inserted at the end of the fallbacks only if LCP and LRGB30 are both eligible.
Rules (candidate - same-seed direct parent, unrounded pp, OCID-dev d=2):
  guards (every seed): dRecall >= -1, dMissed <= +0.5, dOverseg <= +1
  s22 merge route : dMerge <= -3.0, dOF >= -1, dBF >= -1, parent-merged pairs truly split > lost an object
  s22 quality route: dOF >= +1.5, dBF >= +2.0, dMerge <= 0
  s33 merge route : both seeds guarded, s11 dMerge <= -1.0, two-seed mean dMerge <= -2.5
  s33 quality route: both seeds dOF > 0 and dBF > 0, means >= +1.5 / +2.0, neither seed dMerge > 0
Thresholds are planning choices (Codex r13), not significance tests. Exploratory: cannot award an R5 seat.
usage: setsid nohup python3 dispatch_r13.py > /dev/null 2>&1 < /dev/null &      test: dispatch_r13.py --once --dry
"""
import csv, json, os, sys, time, glob

Q = "/root/uois/queue"
LIST = f"{Q}/runs_v100b.txt"
WLS = [f"{Q}/worker_v100b.log", f"{Q}/worker_v100b_w2.log"]   # both v100b training streams
LOG, STATE = f"{Q}/dispatch_r13.log", f"{Q}/dispatch_r13_state.json"
RES = ["/root/uois/results/daf_eval", "/root/uois/results/daf_eval_parents"]
MARK = "# R13_FALLBACKS"
ASSIGNED = f"{Q}/r14_old_assigned.txt"   # r14 12/07: "RUN YYYY-mm-ddTHH:MM" = trained on the old card, give-up time
L = "MODEL.DAFUSION.DC_MODE local"
CP = "INPUT.COPY_PASTE True INPUT.COPY_PASTE_PROB 0.5 INPUT.COPY_PASTE_N 3"
SCREENS = {   # name -> (group, extra, parent prefix)
    "LCP": ("A", f"{L} {CP}", "LOCAL"),
    "LRGB30": ("A", f"{L} INPUT.MODALITY_DROPOUT_RGB 0.3 INPUT.MODALITY_DROPOUT_DEPTH 0.0", "LOCAL"),
    "LDepthRes": ("A", "MODEL.DAFUSION.DC_MODE local_depth", "LOCAL"),
    "LSupport": ("A", f"{L} INPUT.SUPPORT_AUG True", "LOCAL"),
}
DEPTH = ("A", "INPUT.INPUT_TYPE depth MODEL.DAFUSION.INPUT_TYPE depth", "A")   # DEPTH_s22 = replication of DEPTH_s11
COMBO = ("LCPRGB", "A", f"{L} {CP} INPUT.MODALITY_DROPOUT_RGB 0.3")
DRY = "--dry" in sys.argv


def log(msg):
    line = f"{time.strftime('%m/%d_%H:%M')} {msg}"
    if DRY:
        print(line)
    else:
        open(LOG, "a").write(line + "\n")


def line(name, s):
    g, extra, _ = SCREENS[name] if name in SCREENS else DEPTH
    return f"{name}_s{s} {g} {s} 20000 {extra}"


def worker_state(run):
    txt = []
    for wl in WLS:
        try:
            txt += open(wl).read().splitlines()
        except OSError:
            pass
    st = None
    for l in txt:
        p = l.split()
        if len(p) > 1 and p[1] == run and p[0] in ("START", "DONE", "QUARANTINE", "FAIL"):
            st = p[0]
    return st


def pairs(path):
    out = {}
    for r in csv.DictReader(open(path)):
        if r["stage"] != "0":
            continue
        k = (r["scene_group"], r["seq"], r["frame"], r["gt_a"], r["gt_b"], r["raw_a"], r["raw_b"])
        out[k] = (r["merged"] == "1", float(r["cov_a"]) > 0.5 and float(r["cov_b"]) > 0.5)
    return out


def metrics(run):
    for d in RES:
        f = f"{d}/{run}__SELECTED.txt"
        if not os.path.exists(f):
            continue
        sel = open(f).read().split()[0].replace(".pth", "")
        try:
            t = json.load(open(f"{d}/{run}__{sel}__ocid_dev.json"))
            s = json.load(open(f"{d}/{run}__{sel}__merge_ocid_dev/summary.json"))
            pc = f"{d}/{run}__{sel}__merge_ocid_dev/ocid_dev_d2_pairs.csv"
            v = s[[k for k in s if k.endswith("stage0|d2")][0]]
            if t.get("n_images") != 748 or v.get("adj_pairs") != 5251 or "codex_r3_locked" not in str(t.get("protocol")):
                log(f"WARN {run}: count/protocol mismatch, ignored")
                return None
            return dict(OF=100 * t["Objects F-measure"], BF=100 * t["Boundary F-measure"], REC=100 * t["Objects Recall"],
                        MERGE=100 * v["merged_pair_rate"], MISSED=100 * v["missed_rate"], OVERSEG=100 * v["overseg_rate"],
                        pairs=pc, ckpt=sel)
        except (OSError, KeyError, IndexError, ValueError):
            return None
    return None


def compare(cand, parent):
    c, p = metrics(cand), metrics(parent)
    if not c or not p:
        return None
    d = {k: c[k] - p[k] for k in ("OF", "BF", "REC", "MERGE", "MISSED", "OVERSEG")}
    try:
        A, B = pairs(p["pairs"]), pairs(c["pairs"])
        if set(A) != set(B):
            raise ValueError
        d["split"] = sum(1 for k in A if A[k][0] and not B[k][0] and B[k][1])
        d["lost"] = sum(1 for k in A if A[k][0] and not B[k][0] and not B[k][1])
    except Exception:
        d["split"] = d["lost"] = None
    d["guard"] = d["REC"] >= -1 and d["MISSED"] <= 0.5 and d["OVERSEG"] <= 1
    d["merge_route"] = (d["guard"] and d["MERGE"] <= -3.0 and d["OF"] >= -1 and d["BF"] >= -1
                        and d["split"] is not None and d["split"] > d["lost"])
    d["quality_route"] = d["guard"] and d["OF"] >= 1.5 and d["BF"] >= 2.0 and d["MERGE"] <= 0
    return d


def fmt(d):
    return (f"dOF {d['OF']:+.2f} dBF {d['BF']:+.2f} dMerge {d['MERGE']:+.2f} dRec {d['REC']:+.2f} dMissed "
            f"{d['MISSED']:+.2f} dOverseg {d['OVERSEG']:+.2f} split/lost {d['split']}/{d['lost']} guard {d['guard']} "
            f"M {d['merge_route']} Q {d['quality_route']}")


def assigned_elsewhere(run):
    """r14: True while another card owns this run and its give-up time has not passed (Claude copies the results here)."""
    try:
        for l in open(ASSIGNED):
            p = l.split()
            if len(p) >= 2 and not l.startswith("#") and p[0] == run:
                return time.time() < time.mktime(time.strptime(p[1], "%Y-%m-%dT%H:%M"))
    except OSError:
        pass
    return False


def decided(run):
    """True once the run is evaluated or quarantined (a dead screen does not block the ranking)."""
    return metrics(run) is not None or worker_state(run) == "QUARANTINE"


def insert(lines, where="mark"):
    txt = open(LIST).read().splitlines()
    have = {l.split()[0] for l in txt if l.strip() and not l.startswith("#")}
    new = [l for l in lines if l.split()[0] not in have and not assigned_elsewhere(l.split()[0])
           and metrics(l.split()[0]) is None]   # r14: never re-queue a run owned by / already evaluated on another card
    skipped = [l.split()[0] for l in lines if l.split()[0] not in have and l not in new]
    if skipped:
        log(f"R14_SKIP_INSERT {skipped} (assigned to another card or already evaluated)")
    if not new:
        return []
    if where == "mark" and MARK in txt:
        i = txt.index(MARK)
        txt = txt[:i] + new + txt[i:]
    else:
        txt = txt + new
    if DRY:
        log(f"DRY would insert {new} ({where})")
        return new
    tmp = LIST + ".dispatch.tmp"
    open(tmp, "w").write("\n".join(txt) + "\n")
    os.replace(tmp, LIST)
    return new


def rank(cands):
    """cands: {name: [deltas per seed]} -> merge route first (lowest dMerge, then highest dBF), then quality route."""
    m = sorted([n for n, d in cands.items() if d["merge_route"]], key=lambda n: (cands[n]["MERGE"], -cands[n]["BF"]))
    q = sorted([n for n, d in cands.items() if not d["merge_route"] and d["quality_route"]],
               key=lambda n: (-cands[n]["BF"], -cands[n]["OF"]))
    return m + q


def step(st):
    # ---- stage A: s11 replications of the two best eligible s22 screens
    if "A" not in st:
        if all(decided(f"{n}_s22") for n in SCREENS):
            res = {}
            for n in SCREENS:
                d = compare(f"{n}_s22", "LOCAL_s22")
                log(f"A {n}_s22 vs LOCAL_s22: " + (fmt(d) if d else "no result (quarantined or incomplete)"))
                if d:
                    res[n] = d
            win = rank(res)[:2]
            ins = insert([line(n, 11) for n in win])
            st["A"] = dict(time=time.strftime("%m/%d %H:%M"), eligible=rank(res), replicate=win, inserted=ins)
            log(f"STAGE_A eligible={rank(res)} replicate={win} inserted={ins}")
            if "LCP" in rank(res) and "LRGB30" in rank(res):
                c = insert([f"{COMBO[0]}_s22 {COMBO[1]} 22 20000 {COMBO[2]}"], where="end")
                log(f"STAGE_C LCP and LRGB30 both eligible -> appended {c}")
            else:
                log("STAGE_C combination not queued (needs LCP and LRGB30 both eligible)")
        return
    # ---- stage B: one s33 for the best two-seed winner (screens replicated in A, plus DEPTH s11+s22 vs A)
    if "B" not in st:
        # r14: a stage-A replication owned by another card that was not delivered by its give-up time is queued here
        late = insert([line(n, 11) for n in st["A"]["replicate"]
                       if not decided(f"{n}_s11") and not assigned_elsewhere(f"{n}_s11")])
        if late:
            log(f"R14_FALLBACK inserted {late} (other card did not deliver)")
        names = list(st["A"]["replicate"]) + ["DEPTH"]
        if not all(decided(f"{n}_s11") and decided(f"{n}_s22") for n in names):
            return
        ok = {}
        for n in names:
            par = "LOCAL" if n in SCREENS else "A"
            d11, d22 = compare(f"{n}_s11", f"{par}_s11"), compare(f"{n}_s22", f"{par}_s22")
            log(f"B {n}: s11 " + (fmt(d11) if d11 else "none") + " | s22 " + (fmt(d22) if d22 else "none"))
            if not (d11 and d22):
                continue
            mm = (d11["MERGE"] + d22["MERGE"]) / 2
            mo, mb = (d11["OF"] + d22["OF"]) / 2, (d11["BF"] + d22["BF"]) / 2
            mroute = d11["guard"] and d22["guard"] and d11["MERGE"] <= -1.0 and mm <= -2.5
            qroute = (d11["guard"] and d22["guard"] and min(d11["OF"], d22["OF"]) > 0 and min(d11["BF"], d22["BF"]) > 0
                      and mo >= 1.5 and mb >= 2.0 and max(d11["MERGE"], d22["MERGE"]) <= 0)
            if mroute or qroute:
                ok[n] = dict(MERGE=mm, OF=mo, BF=mb, merge_route=mroute, quality_route=qroute and not mroute)
        win = rank(ok)[:1]
        ins = insert([line(n, 33) for n in win])
        st["B"] = dict(time=time.strftime("%m/%d %H:%M"), passed=rank(ok), s33=win, inserted=ins)
        log(f"STAGE_B two-seed passes={rank(ok)} s33={win} inserted={ins}")


def main():
    st = json.load(open(STATE)) if os.path.exists(STATE) else {}
    log(f"DISPATCH_START pid {os.getpid()} state={list(st)} dry={DRY}")
    while True:
        try:
            step(st)
            if not DRY:
                json.dump(st, open(STATE + ".tmp", "w"), indent=1)
                os.replace(STATE + ".tmp", STATE)
        except Exception as e:  # keep running; the static queue carries on regardless
            log(f"ERROR {type(e).__name__}: {e}")
        if "--once" in sys.argv or "B" in st:
            log(f"DISPATCH_EXIT state={list(st)}")
            return
        time.sleep(600)


if __name__ == "__main__":
    main()
