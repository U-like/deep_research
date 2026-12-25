"""Paired estimates. Average initializations before bootstrapping whole streams."""
from commands import MODES, np
from common import read, writerows
import sys


def summarize(names):
    scores, pairs = [], []
    for part in names:
        rows = read(part+".csv")
        groups = sorted({(r["kind"],r["order"]) for r in rows})
        for kind,order in groups:
            subset = [r for r in rows if (r["kind"],r["order"])==(kind,order)]
            by_model = {}
            for mode in MODES:
                sub = [r for r in subset if r["model"]==mode]
                assert len(sub)==120 and len({(r["seed"],r["start"]) for r in sub})==120
                assert all(int(r["old"])+int(r["new"])==int(r["total"]) for r in sub)
                assert all(int(r["before"])-int(r["lost"])+int(r["recovered"])==int(r["old"]) for r in sub)
                seeds = sorted({r["seed"] for r in sub})
                totals = np.array([[int(r["total"]) for r in sub if r["seed"]==s] for s in seeds])
                assert totals.shape==(40,3)
                by_model[mode] = totals.mean(axis=1)
                summary = dict(kind=kind,order=order,model=mode,runs=len(sub))
                for key in ("n","bytes","accepted","split","before","old","lost","recovered","new",
                            "total","strict","rmse","initial","final","pairs"):
                    summary[key] = round(float(np.mean([float(r[key]) for r in sub])),7)
                summary.update(minimum=totals.min(),maximum=totals.max())
                scores.append(summary)
                print(kind,order,mode,*[round(summary[k],3) for k in
                        ("old","new","lost","total","strict","final")])
            for a,b in [("bits","K"),("address","K"),("bits","address"),
                        ("bits","int8"),("address","fixed"),("address","int8")]:
                gains = by_model[a]-by_model[b]
                draws = np.random.default_rng(606).choice(gains,(10000,40))
                lo,hi = np.percentile(draws.mean(axis=1),[2.5,97.5])
                pairs.append(dict(kind=kind,order=order,model=a,vs=b,gain=round(gains.mean(),5),
                                  low=round(lo,5),high=round(hi,5),wins=sum(gains>0),
                                  ties=sum(gains==0),losses=sum(gains<0)))
    writerows("summary.csv",scores)
    writerows("paired.csv",pairs)


if __name__=="__main__":
    summarize(sys.argv[1:] or ["mixed","overflow","repeat","full"])
