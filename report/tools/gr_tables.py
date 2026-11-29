import sys, csv
sys.path.insert(0, "/tudelft.net/staff-umbrella/rlml/bluesky_mask/bluesky_rl_transformer")
from analysis.leaderboard_compare import ours_from_eval
J="/tudelft.net/staff-umbrella/rlml/tpioger/jepa/res/results/"
runs=[(13,2000,211909,["L5OB_N52_T52","GRA_s10p6","GRA_s09p6","GRB_k15","GRB_k20","GRAB_s10p6_k20"]),
      (17,2000,211910,["L5OB_N52_T52","GRA_s10p6","GRA_s09p6","GRB_k15","GRB_k20","GRAB_s10p6_k20"]),
      (7,2000,213947,["L5OB_N52_T52","GRA_s10p6","GRAB_s10p6_k15","GRAB_s10p6_k20"]),
      (11,2000,213948,["L5OB_N52_T52","GRA_s10p6","GRAB_s10p6_k15","GRAB_s10p6_k20"]),
      (42,1000,214336,["L5OB_N52_T52","GRA_s10p6","GRAB_s10p6_k15"])]
out=csv.writer(open(sys.argv[1],"w")); out.writerow(["seed","episodes","job","set","flights","clean","goal","goal_misses","intr","area","sector","ftime"])
for s,e,j,L in runs:
    print(f"\n#### Seed {s}, {e} episodes x 10 aircraft, job {j} (paired, one node)\n| Set | Clean % | Goal % | Goal misses | Intr | Area | Sector | Time s |\n|---|---|---|---|---|---|---|---|")
    for t in L:
        _,r=ours_from_eval(f"{J}s{s}mae{e}_{t}_n{j}_competition_ma.json"); miss=round((100-r['goal'])/100*r['n'])
        print(f"| {t} | {r['clean']:.2f} | {r['goal']:.2f} | {miss} | {r['intr']:.4f} | {r['area']:.4f} | {r['sector']:.4f} | {r['ftime']:.0f} |")
        out.writerow([s,e,j,t,r['n'],r['clean'],r['goal'],miss,r['intr'],r['area'],r['sector'],round(r['ftime'],1)])
