import json, os, sys, math
sys.path.insert(0, "/tudelft.net/staff-umbrella/rlml/bluesky_mask/bluesky_rl_transformer")
from analysis.leaderboard_compare import ours_from_eval
H="/tudelft.net/staff-umbrella/rlml/tpioger/hm/res/results/"; J="/tudelft.net/staff-umbrella/rlml/tpioger/jepa/res/results/"
SA={"Policy alone (no shield)":{s:H+f"s{s}ke1000_sa_route_ft_final_NOSH_competition_sa.json" for s in (7,11,42)},
    "Core shield (REFsafull)":{7:H+"s7ke1000_sa_route_ft_final_REFsafull_competition_sa.json",11:H+"s11ke1000_sa_route_ft_final_REFsafull_competition_sa.json"},
    "Core + look-ahead (LK30k25)":{s:H+f"s{s}ke1000_sa_route_ft_final_LK30k25_competition_sa.json" for s in (7,11,42)},
    "Previous SA final (SNga4sgx)":{s:H+f"s{s}ke1000_sa_route_ft_final_SNga4sgx_competition_sa.json" for s in (7,11,42)},
    "FINAL SA shield (SNga4sgx + I1)":{7:H+"s7ke1000_sa_route_ft_final_T3G1x_competition_sa.json",11:H+"s11ke1000_sa_route_ft_final_T3G1x_competition_sa.json",42:H+"s42ke1000_sa_route_ft_final_S42G1x_competition_sa.json"}}
MA={"Policy alone (no shield)":{7:J+"s7mae1000_A_SAref_n185760_competition_ma.json",11:J+"s11mae1000_A_SAref_n185762_competition_ma.json",42:J+"s42mae1000_D42A_SAref_n185919_competition_ma.json"},
    "JEPA shtfcf 1M, no shield":{7:J+"s7mae1000_A_shtfcf1M_n185760_competition_ma.json",11:J+"s11mae1000_A_shtfcf1M_n185762_competition_ma.json",42:J+"s42mae1000_D42A_shtfcf1M_n185919_competition_ma.json"},
    "JEPA shtfcf 1M + final shield":{7:J+"s7mae1000_C_shtfcf1M_TR2l4_n185759_competition_ma.json",11:J+"s11mae1000_C_shtfcf1M_TR2l4_n185761_competition_ma.json",42:J+"s42mae1000_D42C_shtfcf1M_TR2l4_n185919_competition_ma.json"},
    "Previous MA final (g15 + trap rule 2)":{7:J+"s7mae1000_C_SA_TR2l4_n185759_competition_ma.json",11:J+"s11mae1000_C_SA_TR2l4_n185761_competition_ma.json",42:J+"s42mae1000_D42C_SA_TR2l4_n185919_competition_ma.json"},
    "Previous MA final (L5OB_N52_T52)":{7:J+"s7mae1000_L5OB_N52_T52_n211666_competition_ma.json",11:J+"s11mae1000_L5OB_N52_T52_n211667_competition_ma.json",42:J+"s42mae1000_L5OB_N52_T52_n193942_competition_ma.json"},
    "FINAL MA shield (GRAB_s10p6_k15; seeds 7/11: 2000 episodes)":{7:J+"s7mae2000_GRAB_s10p6_k15_n213947_competition_ma.json",11:J+"s11mae2000_GRAB_s10p6_k15_n213948_competition_ma.json",42:J+"s42mae1000_GRAB_s10p6_k15_n214336_competition_ma.json"}}
def tab(name,D,dec):
    print(f"\n### {name}\n| Set | Seed | Clean % | Goal % | Intr | Area | Sector | Time s |\n|---|---|---|---|---|---|---|---|")
    for k,v in D.items():
        rows=[]
        for s in (7,11,42):
            p=v.get(s)
            if not p or not os.path.exists(p): print(f"| {k} | {s} | missing |||||| "); continue
            _,r=ours_from_eval(p); rows.append(r)
            print(f"| {k} | {s} | {r['clean']:.{dec}f} | {r['goal']:.{dec}f} | {r['intr']:.4f} | {r['area']:.4f} | {r['sector']:.4f} | {r['ftime']:.0f} |")
        if len(rows)>1:
            m=lambda c: sum(r[c] for r in rows)/len(rows)
            sd=math.sqrt(sum((r['clean']-m('clean'))**2 for r in rows)/(len(rows)-1))
            print(f"| **{k}** | mean of {len(rows)} | **{m('clean'):.{dec}f} ± {sd:.{dec}f}** | {m('goal'):.{dec}f} | {m('intr'):.4f} | {m('area'):.4f} | {m('sector'):.4f} | {m('ftime'):.0f} |")
tab("Single agent (1000 episodes per seed)",SA,1); tab("Multi agent (1000 episodes x 10 aircraft per seed)",MA,2)
