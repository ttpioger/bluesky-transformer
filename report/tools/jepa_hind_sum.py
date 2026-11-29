"""JEPA / MA session (2026-11-26): classes of the remaining MA events from the files of jepa_hind.py.
Usage: python jepa_hind_sum.py [--list] FILE.pkl [FILE.pkl ...]        (all files of one tag; --list prints each event)

A child REMOVES the event when the aircraft of the event (intr: both aircraft of the pair) have no new event of that
kind in its window (branch decision .. `after` decisions after the event).
  clean escape = the event is removed, the pair has no more events of the other kinds than in the real flight, and the
                 other aircraft have no more events than in the real flight (same window);
  trade        = the event is removed, but another event comes (area entry, sector exit, or an event of another aircraft).
Class of an event (first that applies, over both aircraft and all leads):
  free     a clean escape through a heading that the shield saw as free, with the speed action of the policy;
  speed    a clean escape only with a speed action (-1 / +1): speed alone, or a free heading with it;
  blocked  a clean escape only through headings that the shield blocks at the branch decision;
  trade    only trades;
  none     no child removes the event (not avoidable by ONE aircraft within the largest lead);
  none, start  the same, and the event was counted in the first 6 decisions (start geometry).
Lead: the event was counted L + 1 decisions after the branch decision. "late" = the smallest lead with a clean escape.
Tags of an intrusion (why the tracks changed in the 12 decisions before it; either aircraft): trap = trap fallback,
shield = shield correction, ref = the reference bearing moved more than 10 deg (route corner or route change),
policy = other change of the commanded heading above 15 deg, speed = ground speed changed more than 10 m/s,
start = counted in the first 6 decisions."""
import sys, pickle
import numpy as np

args = [a for a in sys.argv[1:] if a != "--list"]
LIST = "--list" in sys.argv
files = [pickle.load(open(f, "rb")) for f in args]
cand = files[0]["cand"]
after = int(files[0]["params"]["after"])
off = np.array([np.nan if c[0] is None else c[0] for c in cand])
spd = np.array([c[1] for c in cand])
wrap = lambda x: (x + 180.0) % 360.0 - 180.0
tot, rows, goals, n_ep, mism, done = np.zeros(5), [], [], 0, 0, []
for F in files:
    done.append(F["episodes_done"])
    for r in F["episodes"]:
        if r.get("failed"):
            continue
        n_ep += 1
        fin = r["final"]
        tot += [len(r["acs"]), (r["reached"] >= 1).sum(), (fin[:, 0] > 0).sum(), (fin[:, 1] > 0).sum(), (fin[:, 2] > 0).sum()]
        mism += r.get("mismatch", 0)
        if not r["events"]:
            continue
        sc, acs = r["scout"], r["acs"]
        ix = {a: i for i, a in enumerate(acs)}
        for e_i, e in enumerate(r["events"]):
            if e["kind"] == "goal":
                continue
            if e["kind"] == "intr" and (e.get("d_nm") or 0.0) > 5.5:   # wrong partner: the real partner left at its goal in
                continue                                               # this step; its own event has the right pair
            k = ("intr", "area", "sector").index(e["kind"])
            pair = [ix[e["ac"]]] + ([ix[e["partner"]]] if e.get("partner") else [])
            oth = [i for i in range(len(acs)) if i not in pair]
            best, leads_clean, n_children, any_gone = {}, set(), 0, False
            for b in r["branches"]:
                if b["event"] != e_i:
                    continue
                hi = min(e["s"] + after + 1, sc["n"])
                base = sc["cum"][hi] - sc["cum"][b["d_b"]]
                ev = b["ev"]
                okc = b["ok"]
                gone = okc & (ev[:, pair, k].sum(axis=1) == 0)
                kk = [j for j in range(3) if j != k]
                clean = gone & (ev[:, pair][:, :, kk].sum(axis=(1, 2)) <= base[pair][:, kk].sum()) & \
                    (ev[:, oth].sum(axis=(1, 2)) <= base[oth].sum())
                n_children += int(okc.sum())
                any_gone |= bool(gone.any())
                free = clean & ~b["blocked"] & np.isfinite(off)
                cls = [("free", free & (spd == 0)), ("speed", clean & ((spd != 0) & (~b["blocked"]))), ("blocked", clean)]
                for name, m_ in cls:
                    if m_.any():
                        best.setdefault(name, []).append((b["lead"], acs.index(b["X"]) == pair[0], int(m_.sum())))
                if clean.any():
                    leads_clean.add(b["lead"])
            c = next((n_ for n_ in ("free", "speed", "blocked") if n_ in best), "trade" if any_gone else "none")
            if c == "none" and e["s"] < 6:
                c = "none, start"
            if e.get("skipped") or n_children == 0:
                c = "not tested"
            tags = []
            if e["kind"] == "intr":
                lo = max(e["s"] - 12, 0)
                for i in pair:
                    cmd, ref, fb, pj, gs = (sc[q][lo:e["s"] + 2, i] for q in ("cmd", "ref", "fb", "proj", "gs"))
                    for t in range(len(cmd) - 1):
                        if not (np.isfinite(cmd[t]) and np.isfinite(cmd[t + 1])) or abs(wrap(cmd[t + 1] - cmd[t])) <= 15.0:
                            continue
                        tags.append("trap" if fb[t + 1] > fb[t] else "shield" if pj[t + 1] > pj[t] else
                                    "ref" if (np.isfinite(ref[t]) and np.isfinite(ref[t + 1]) and abs(wrap(ref[t + 1] - ref[t])) > 10.0)
                                    else "policy")
                    g_ = gs[np.isfinite(gs)]
                    if len(g_) > 1 and abs(g_[-1] - g_[0]) > 10.0:
                        tags.append("speed")
                if e["s"] < 6:      # (the MA infos have no start counter; e["start"] is not valid)
                    tags.append("start")
            i0, s1 = pair[0], min(e["s"] + 1, sc["n"])               # 2026-11-27: trap state of the own aircraft before the event
            fbk = lambda k_: float(sc["fb"][s1, i0] - sc["fb"][max(s1 - k_, 0), i0])
            pjk = lambda k_: float(sc["proj"][s1, i0] - sc["proj"][max(s1 - k_, 0), i0])
            def near_nm(t_):
                t_ = max(t_, 0)
                al = [j for j in range(len(acs)) if j != i0 and sc["alive"][t_, j]]
                if not al:
                    return np.inf
                dy = (sc["pos"][t_, al, 0] - sc["pos"][t_, i0, 0]) * 60.0
                dx = (sc["pos"][t_, al, 1] - sc["pos"][t_, i0, 1]) * 60.0 * np.cos(np.deg2rad(sc["pos"][t_, i0, 0]))
                return float(np.hypot(dx, dy).min())
            trap = dict(fb3=fbk(3), fb16=fbk(16), fb32=fbk(32), pj3=pjk(3), pj16=pjk(16), near=near_nm(e["s"]),
                        near8=near_nm(e["s"] - 8), near16=near_nm(e["s"] - 16), gd=float(sc["gd"][max(e["s"], 0), i0]))
            rows.append(dict(seed=F["seed"], ep=r["ep"], kind=e["kind"], ac=e["ac"], s=e["s"], n=sc["n"], cls=c, trap=trap,
                             late=min(leads_clean) if leads_clean else None, early=max(leads_clean) if leads_clean else None,
                             tags=sorted(set(tags)), best=best, d_nm=e.get("d_nm"),
                             d0=None if len(pair) < 2 else float(np.hypot((sc["pos"][0, pair[0], 0] - sc["pos"][0, pair[1], 0]) * 60.0,
                                                                         (sc["pos"][0, pair[0], 1] - sc["pos"][0, pair[1], 1]) * 60.0
                                                                         * np.cos(np.deg2rad(sc["pos"][0, pair[0], 0])))),
                             roff=bool(sc["roff"][min(e["s"], sc["n"]), pair[0]])))
        for gq in r.get("goal", []):
            e = r["events"][gq["event"]]
            i = ix[gq["ac"]]
            base_ev = float(r["final"].sum())
            fix = {n_: (a_ is not None and a_[i, 0] >= 1, None if a_ is None else float(a_[:, 1:].sum()) - base_ev,
                        None if a_ is None else int((a_[:, 0] >= 1).sum() - (r["reached"] >= 1).sum()))
                   for n_, a_ in gq["alts"].items()}
            goals.append(dict(seed=F["seed"], ep=r["ep"], ac=gq["ac"], test=bool(e.get("test")), geom=gq["geom"], fix=fix,
                              ftime=float(r["ftime"][i]), n=sc["n"], roff=bool(sc["roff"][-1, i]),
                              other=[x["kind"] for x in r["events"] if x["ac"] == gq["ac"] and x["kind"] != "goal"]))

print(f"files {len(files)}, seeds {sorted(set(F['seed'] for F in files))}, episodes {n_ep}, flights {tot[0]:.0f}: goal misses "
      f"{tot[0] - tot[1]:.0f}, intr flights {tot[2]:.0f}, area flights {tot[3]:.0f}, sector flights {tot[4]:.0f} | fork mismatch "
      f"steps {mism} | candidate set = final set + {({k: v for k, v in files[0]['mask'].items() if k not in ('heading_mask',)})}"[:900])
names = ("free", "speed", "blocked", "trade", "none", "none, start", "not tested")
print("\nclass      | " + " | ".join(f"{k:>6s}" for k in ("intr", "area", "sector")) + "    (events: intr = pairs)")
for c in names:
    print(f"{c:11s}| " + " | ".join(f"{sum(r['cls'] == c and r['kind'] == k for r in rows):6d}" for k in ("intr", "area", "sector")))
print("total      | " + " | ".join(f"{sum(r['kind'] == k for r in rows):6d}" for k in ("intr", "area", "sector")))
for k in ("intr", "area", "sector"):
    rk = [r for r in rows if r["kind"] == k and r["late"] is not None]
    if rk:
        ls = sorted(set(files[0]["leads"]) | set(files[0]["area_leads"]))
        print(f"{k}: smallest lead with a clean escape: " + ", ".join(f"L<={L}: {sum(r['late'] <= L for r in rk)}" for L in ls)
              + f" of {sum(r['kind'] == k for r in rows)} events")
ri = [r for r in rows if r["kind"] == "intr"]
if ri:
    print("intr tags (events with the tag; an event can have several): " +
          ", ".join(f"{t} {sum(t in r['tags'] for r in ri)}" for t in ("trap", "shield", "ref", "policy", "speed", "start"))
          + f", no tag {sum(not r['tags'] for r in ri)} of {len(ri)}")
    print("intr class x tag: " + "; ".join(f"{c}: " + ", ".join(f"{t} {sum(t in r['tags'] for r in ri if r['cls'] == c)}"
                                                              for t in ("trap", "shield", "ref", "policy", "speed", "start"))
                                           for c in names if any(r["cls"] == c for r in ri)))
for k in ("area", "sector"):                              # 2026-11-27: was the own aircraft in trap fallback before the event?
    rk = [r for r in rows if r["kind"] == k and r["cls"] != "none, start"]
    if not rk:
        continue
    print(f"\n{k} events (not start) {len(rk)}: trap fallback in the last 3 decisions {sum(r['trap']['fb3'] > 0 for r in rk)}, "
          f"in the last 16 {sum(r['trap']['fb16'] > 0 for r in rk)}, in the last 32 {sum(r['trap']['fb32'] > 0 for r in rk)}; "
          f"shield correction in the last 3 {sum(r['trap']['pj3'] > 0 for r in rk)}; other aircraft within 10 NM at the event "
          f"{sum(r['trap']['near'] < 10 for r in rk)}, within 8 NM {sum(r['trap']['near'] < 8 for r in rk)}; route off {sum(r['roff'] for r in rk)}; "
          f"goal within 15 km {sum(r['trap']['gd'] < 15 for r in rk)}")
    for c in names:
        rc = [r for r in rk if r["cls"] == c]
        if rc:
            print(f"  {c:8s} {len(rc):3d}: trap in last 3 {sum(r['trap']['fb3'] > 0 for r in rc):3d}, no trap in last 32 "
                  f"{sum(r['trap']['fb32'] == 0 for r in rc):3d}, aircraft within 10 NM {sum(r['trap']['near'] < 10 for r in rc):3d}, "
                  f"route off {sum(r['roff'] for r in rc):3d}, goal within 15 km {sum(r['trap']['gd'] < 15 for r in rc):3d}, "
                  f"median trap decisions in last 16: {np.median([r['trap']['fb16'] for r in rc]):.0f}")
gl = [g for g in goals if not g["test"]]
if goals:
    alts = list(files[0]["goal_alts"])
    print(f"\ngoal misses {len(gl)} (route off at the end: {sum(g['roff'] for g in gl)}; goal inside an area: "
          f"{sum(g['geom']['goal_inside'] for g in gl)}; with another event of the same flight: {sum(bool(g['other']) for g in gl)})")
    for n_ in alts:
        fx = [g["fix"].get(n_) for g in gl]
        fx = [f for f in fx if f is not None]
        print(f"  option set {n_:9s}: goal reached in {sum(f[0] for f in fx)} of {len(fx)}; of these with no more events in the episode "
              f"{sum(f[0] and f[1] is not None and f[1] <= 0 for f in fx)}; other flights of the episode that lose the goal "
              f"{sum(-min(f[2] - int(f[0]), 0) for f in fx if f[2] is not None)}")
    print(f"  goal reached by at least one option set: {sum(any(f is not None and f[0] for f in g['fix'].values()) for g in gl)} of {len(gl)}")
if LIST:
    print("\nevents: seed ep kind aircraft step/decisions class late..early lead | tags | pair distance at start NM | route off | best")
    for r in sorted(rows, key=lambda r: (r["kind"], r["seed"], r["ep"])):
        print(f"  {r['seed']} {r['ep']:4d} {r['kind']:6s} {r['ac']:>5s} {r['s']:3d}/{r['n']:3d} {r['cls']:10s} "
              f"{str(r['late']):>4s}..{str(r['early']):>4s} | {','.join(r['tags']) or '-':24s} | "
              f"{'' if r['d0'] is None else format(r['d0'], '.1f'):>6s} | {int(r['roff'])} | "
              + "; ".join(f"{n_}: " + ",".join(f"L{l}{'a' if own else 'b'}x{c_}" for l, own, c_ in v[:6]) for n_, v in r["best"].items())[:150])
    print("goal misses: seed ep aircraft | flight time s | route off | direct km | plan km for margins 5 / 1.25 / 0.31 / 0.08 | inside | fixed by")
    for g in goals:
        pl = g["geom"]["plans"]
        print(f"  {g['seed']} {g['ep']:4d} {g['ac']:>5s}{' (test)' if g['test'] else ''} | {g['ftime']:.0f} | {int(g['roff'])} | "
              f"{g['geom']['direct_km']:.0f} | " + " / ".join(f"{pl[m][0]:.0f} {pl[m][1]}" for m in sorted(pl, reverse=True))
              + f" | {int(g['geom']['goal_inside'])} | " + ",".join(n_ for n_, f in g["fix"].items() if f is not None and f[0]))
