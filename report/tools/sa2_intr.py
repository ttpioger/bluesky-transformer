"""hail-mary-sa: intrusion-first paired summary of SA evaluations in tpioger/hm/res/results (2026-11-26).
Usage: python sa2_intr.py REF_TAG TAG [TAG ...] --seeds 13 17 [--eps 600] [--pool] [--seeds2 101 103 107 109 --eps2 1000]
Columns per tag (one row per seed, or one pooled row with --pool):
  intr   = intrusion events per flight (all);            later = events that are not start events (count);
  l.fl   = flights with a later event;                   rep   = later events in a flight that had an event before
           (after a start LoS, or the 2nd+ later event);  l.time = later intrusion time (s, sum);
  d later = paired difference of later events vs REF_TAG (count) with the 95 % CI; won/lost = flights with fewer / more;
  then clean %, paired clean diff, goal %, area events (count), sector events (count), mean flight time (s)."""
import json, math, os, argparse
p = argparse.ArgumentParser(); p.add_argument("ref"); p.add_argument("tags", nargs="*")
p.add_argument("--seeds", type=int, nargs="+", default=[13, 17]); p.add_argument("--eps", type=int, default=600)
p.add_argument("--seeds2", type=int, nargs="*", default=[]); p.add_argument("--eps2", type=int, default=1000)
p.add_argument("--pool", action="store_true"); p.add_argument("--model", default="sa_route_ft_final")
p.add_argument("--dir", default="/tudelft.net/staff-umbrella/rlml/tpioger/hm/res/results/")
a = p.parse_args()
SE = [(s, a.eps) for s in a.seeds] + [(s, a.eps2) for s in a.seeds2]


def clean(x):
    return x["waypoint_reached"] >= 1 and x["intrusion_events"] == 0 and x["restricted_area_events"] == 0 and x["sector_exit_events"] == 0


def load(s, e, tag):
    f = f"{a.dir}s{s}ke{e}_{a.model}_{tag}_competition_sa.json"
    if not os.path.exists(f):
        return None
    return {(s, r["episode_index"]): r for r in json.load(open(f))["rows"]}


def ci(d):
    n = len(d); mu = sum(d) / n; sd = math.sqrt(sum((x - mu) ** 2 for x in d) / max(n - 1, 1))
    return n * mu, 1.96 * sd * math.sqrt(n)            # sum and half width of the sum


def row(name, A, B):
    ks = sorted(set(A) & set(B)); n = len(ks); r = [B[k] for k in ks]
    L = [x.get("intrusion_events_no_start", 0) for x in r]; S = [x.get("start_intrusions", 0) for x in r]
    rep = sum(l if s > 0 else max(l - 1, 0) for l, s in zip(L, S))
    dl = [B[k].get("intrusion_events_no_start", 0) - A[k].get("intrusion_events_no_start", 0) for k in ks]
    dc = [clean(B[k]) - clean(A[k]) for k in ks]
    sl, hl = ci(dl); sc, hc = ci(dc)
    print(f"{name:18s} | {sum(x['intrusion_events'] for x in r) / n:.4f} | {sum(L):5.0f} | {sum(l > 0 for l in L):4d} | {rep:3.0f} | "
          f"{sum(x.get('intrusion_time_no_start', 0) for x in r):6.0f} | {sl:+4.0f} [{sl - hl:+5.1f}, {sl + hl:+5.1f}] "
          f"-{sum(x < 0 for x in dl)}/+{sum(x > 0 for x in dl)} | {100 * sum(map(clean, r)) / n:6.2f} | "
          f"{100 * sc / n:+.2f} [{100 * (sc - hc) / n:+.2f}, {100 * (sc + hc) / n:+.2f}] | "
          f"{100 * sum(x['waypoint_reached'] >= 1 for x in r) / n:6.2f} | {sum(x['restricted_area_events'] for x in r):4.0f} | "
          f"{sum(x['sector_exit_events'] for x in r):3.0f} | {sum(x['flight_time'] for x in r) / n:5.0f} | {n}")


print(f"SA {a.model}, paired vs '{a.ref}', seeds {SE}")
print(f"{'tag / seed':18s} |  intr  | later | l.fl | rep | l.time | d later [95 % CI] fewer/more | clean% | d clean [95 % CI]      | goal % | area | sec | time | flights")
for tag in [a.ref] + a.tags:
    PA, PB, miss = {}, {}, []
    for s, e in SE:
        A, B = load(s, e, a.ref), load(s, e, tag)
        if A is None or B is None:
            miss.append(s); continue
        if a.pool:
            PA.update(A); PB.update(B)
        else:
            row(f"{tag} s{s}", A, B)
    if a.pool and PB:
        row(tag, PA, PB)
    if miss:
        print(f"{tag:18s} | missing seeds {miss}")
