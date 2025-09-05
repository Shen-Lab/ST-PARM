#!/usr/bin/env python
import os, json, math, glob, argparse
from typing import List, Tuple, Dict

def parse_args():
    p = argparse.ArgumentParser(
        description="Compute Pareto metrics (HV, MIP) from eval outputs."
    )
    p.add_argument(
        "--root",
        type=str,
        required=True,
        help="Path to the checkpoints root folder (e.g., code/ckpts or code/ckpts_selected)",
    )
    return p.parse_args()

def find_all_points(root: str) -> Dict[str, List[Tuple[float, float]]]:
    out: Dict[str, List[Tuple[float,float]]] = {}
    for exp in sorted(os.listdir(root)):
        exp_dir = os.path.join(root, exp)
        eval_dir = os.path.join(exp_dir, "eval")
        if not os.path.isdir(eval_dir):
            continue
        pts: List[Tuple[float,float]] = []
        for tag_dir in sorted(glob.glob(os.path.join(eval_dir, "aH*_*"))):
            mean_fp = os.path.join(tag_dir, "mean_result.json")
            if not os.path.isfile(mean_fp):
                continue
            with open(mean_fp) as f:
                j = json.load(f)
            help_avg = float(j["help"])
            harm_avg = float(j["harm"])
            pts.append((help_avg, harm_avg))
        if pts:
            out[exp] = pts
    return out

def to_maximize(points: List[Tuple[float,float]]) -> List[Tuple[float,float]]:
    return [(h, -r) for (h, r) in points]

def pareto_front(pts: List[Tuple[float,float]]) -> List[Tuple[float,float]]:
    P = sorted(pts, key=lambda t: (-t[0], -t[1]))
    front = []
    best_y = -float("inf")
    for x, y in P:
        if y > best_y:
            front.append((x, y))
            best_y = y
    return front

def hypervolume_2d(front: List[Tuple[float,float]], ref: Tuple[float,float]) -> float:
    F = sorted(front, key=lambda t: -t[0])
    hv = 0.0
    prev_x = ref[0]
    current_y = ref[1]
    for x, y in F:
        current_y = max(current_y, y)
        width = max(0.0, x - prev_x)
        height = max(0.0, current_y - ref[1])
        hv += width * height
        prev_x = x
    return hv

def normalize01(all_pts: List[Tuple[float,float]], pts: List[Tuple[float,float]]) -> List[Tuple[float,float]]:
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    eps = 1e-8
    return [((x - xmin) / (xmax - xmin + eps),
             (y - ymin) / (ymax - ymin + eps)) for (x, y) in pts]

def mean_inner_product(norm_pts: List[Tuple[float,float]]) -> float:
    if len(norm_pts) < 2:
        return float("nan")
    vecs = []
    for x, y in norm_pts:
        n = math.hypot(x, y)
        vecs.append((0.0, 0.0) if n < 1e-12 else (x/n, y/n))
    s, cnt = 0.0, 0
    for i in range(len(vecs)):
        for j in range(i+1, len(vecs)):
            s += vecs[i][0]*vecs[j][0] + vecs[i][1]*vecs[j][1]
            cnt += 1
    return s/cnt if cnt else float("nan")

def main():
    args = parse_args()
    root = os.path.abspath(args.root)

    by_exp = find_all_points(root)
    if not by_exp:
        print(f"No evaluation results found under {root}/... (expected <exp>/eval/aH*/aS*/mean_result.json)")
        return

    per_exp_max: Dict[str, List[Tuple[float,float]]] = {}
    all_max_pts: List[Tuple[float,float]] = []
    for exp, pts in by_exp.items():
        max_pts = to_maximize(pts)
        per_exp_max[exp] = max_pts
        all_max_pts.extend(max_pts)

    xs = [p[0] for p in all_max_pts]
    ys = [p[1] for p in all_max_pts]
    ref = (min(xs) - 1e-6, min(ys) - 1e-6)

    rows = ["exp,HV,MIP,num_points"]
    for exp, max_pts in per_exp_max.items():
        front = pareto_front(max_pts)
        hv = hypervolume_2d(front, ref)
        norm_pts = normalize01(all_max_pts, front)
        mip = mean_inner_product(norm_pts)
        rows.append(f"{exp},{hv:.6f},{mip:.6f},{len(front)}")

    out_csv = os.path.join(root, "pareto_metrics.csv")
    with open(out_csv, "w") as f:
        f.write("\n".join(rows))
    print(f"Wrote {out_csv}")

    print("\nTop by HV:")
    for line in sorted(rows[1:], key=lambda r: -float(r.split(',')[1]))[:10]:
        print(line)

if __name__ == "__main__":
    main()
