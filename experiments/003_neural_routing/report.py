"""Paired comparisons, resampling the 40 independent streams, not 120 rows."""
from models import REFERENCE, NEW, np
from common import read, writerows
from experiment import check_reference
import sys


def summarize(names):
    means,paired = [],[]
    for part in names:
        rows = read(part+'.csv')
        check_reference(part,rows)
        for kind,order in sorted({(r["kind"],r["order"]) for r in rows}):
            sub = [r for r in rows if (r["kind"],r["order"])==(kind,order)]
            seeds = sorted({r["seed"] for r in sub})
            assert len(seeds)==40
            totals = {}
            for mode in REFERENCE+NEW:
                group = [r for r in sub if r["model"]==mode]
                assert len(group)==len(set((r["seed"],r["start"]) for r in group))==120
                assert all(int(r['before'])-int(r['lost'])+int(r['recovered'])==int(r['old'])
                           and int(r['old'])+int(r['new'])==int(r['total']) for r in group)
                data = np.array([[int(r["total"]) for r in group if r["seed"]==s] for s in seeds])
                assert data.shape==(40,3)
                totals[mode] = data.mean(axis=1)
                row = dict(kind=kind,order=order,model=mode,runs=len(group))
                for k in ("n","bytes","accepted","split","before","old","lost","recovered","changed",
                          "new","total","strict","rmse","initial","final","pairs"):
                    row[k] = round(float(np.mean([float(r[k]) for r in group])),7)
                row.update(minimum=int(data.min()),maximum=int(data.max()))
                means.append(row)
                print(kind,order,mode,*[round(row[k],3) for k in ("total","new","lost","strict")])
            for a,b in (("N1","address"),("N1","int8"),("N2","bits"),("N2","int8"),
                        ("N3","K"),("N3","int8"),("N3","direct8"),("N3","wide11"),("N3","N1")):
                gain = totals[a]-totals[b]
                sample = np.random.default_rng(606).choice(gain,(10000,len(seeds)))
                lo,hi = np.percentile(sample.mean(axis=1),[2.5,97.5])
                paired.append(dict(kind=kind,order=order,model=a,vs=b,gain=round(gain.mean(),5),
                                   low=round(lo,5),high=round(hi,5),wins=sum(gain>0),
                                   ties=sum(gain==0),losses=sum(gain<0)))
    writerows("summary.csv",means)
    writerows("paired.csv",paired)


if __name__=="__main__":
    summarize(sys.argv[1:] or ["mixed","overflow","repeat","full"])
