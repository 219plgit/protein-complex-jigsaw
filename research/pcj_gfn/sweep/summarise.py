"""Mean tree KL (nats) of every method in every cell of the sweep -> sweep_summary.json"""
import json,os,re,collections,numpy as np
R={f[:-5]:json.load(open("results/"+f)) for f in os.listdir("results")}
T=collections.defaultdict(lambda: collections.defaultdict(list)); E=collections.defaultdict(lambda: collections.defaultdict(list)); St=collections.defaultdict(lambda: collections.defaultdict(list))
for k,d in R.items():
    n=int(re.search(r"_n(\d+)_d",k).group(1)); cell=(d["beta"],d["dens"],n)
    if d["kind"]=="base":
        T[cell]["uni"].append(d["uniform"]["tree_kl"]); T[cell]["count"].append(d["count_only"]["tree_kl"])
    elif d["kind"]=="distilled":
        for m,v in d["distilled"].items(): T[cell]["D"+m].append(np.mean([x["tree_kl"] for x in v]))
    else:
        T[cell]["F"+d["kind"]].append(d["flow"]["tree_kl"]); E[cell]["F"+d["kind"]].append(d["flow"]["ess_exact"]); St[cell]["F"+d["kind"]].append(d["steps"])
ms=["uni","count","Dgfn","Dgfn_noenc","Dpooled","Dflat","Fgfn","Fgfn_noenc","Ftb"]
print("beta dens n | "+" ".join(f"{m:>10s}" for m in ms)+" | best")
out={}
for c in sorted(T):
    v={m:float(np.mean(T[c][m])) for m in ms if m in T[c]}; out[str(c)]=v
    b=min((m for m in v if m!="uni"), key=lambda m:v[m])
    print(f"{c[0]:.0f} {c[1]:4.2f} {c[2]:2d} | "+" ".join(f"{v[m]:10.3f}" if m in v else " "*10 for m in ms)+f" | {b}"+ ("  steps "+",".join(f"{m[1:]}:{int(np.mean(St[c][m]))}" for m in St[c]) + " ESS "+",".join(f"{m[1:]}:{np.mean(E[c][m]):.2f}" for m in E[c]) if c in St else ""))
json.dump(out,open("sweep_summary.json","w"),indent=1)
