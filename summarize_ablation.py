import glob, json, os, sys
import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "abl"
groups = {}
for f in sorted(glob.glob(f"{root}/*_s*/results.json")):
    name = os.path.basename(os.path.dirname(f)).rsplit("_s", 1)[0]
    groups.setdefault(name, []).append(json.load(open(f)))
rows = []
print(f"{'config':14s} {'seeds':>5s} {'int test acc %':>16s} {'worst digit %':>14s} {'zeros conv':>11s} {'zeros fc':>9s} {'float~int':>10s}")
for name, rs in groups.items():
    acc = np.array([r["int_test_acc"] for r in rs]) * 100
    worst = np.array([min(r["per_digit_int"]) for r in rs]) * 100
    zc = np.mean([r["zero_conv"] for r in rs]); zl = np.mean([r["zero_fc"] for r in rs])
    dis = np.mean([r["disagreements"] for r in rs])
    print(f"{name:14s} {len(rs):5d} {acc.mean():8.2f} ± {acc.std():4.2f}   {worst.mean():10.2f}    {zc:9.3f}  {zl:8.3f}  {dis:6.1f} /10k")
