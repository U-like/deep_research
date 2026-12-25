"""Aggregate all runs. Resample whole streams, keeping paired starts together."""
from common import read, writerows, rng, np, P
import sys

def stats(names):
    out, comparisons = [], []
    for name in names:
        rows = read(name+'.csv')
        for kind,order in sorted(set((r['kind'],r['order']) for r in rows)):
            subset = [r for r in rows if (r['kind'],r['order'])==(kind,order)]
            runs = {}
            for model in ('I2','first','L2','K'):
                group = [r for r in subset if r['model']==model]
                if not group:
                    continue
                assert len(group)==120
                assert all(int(r['total'])==int(r['new'])+int(r['old']) for r in group)
                assert all(int(r['before'])-int(r['lost'])+int(r['recovered'])==int(r['old']) for r in group)
                runs[model] = {(r['seed'],r['start']):int(r['total']) for r in group}
                assert len(runs[model])==120
                row = dict(kind=kind,order=order,model=model,runs=len(group))
                for key in ('bytes','split','initial','final','pairs','before','old','lost','recovered',
                            'changed','new','total','strict','raw_pass','rmse'):
                    row[key]=round(float(np.mean([float(r[key]) for r in group])),6)
                row.update(min_total=min(runs[model].values()),max_total=max(runs[model].values()))
                out.append(row)
                print(kind,order,model,*[round(row[k],3) for k in ('initial','final','before','old','lost','new','total','raw_pass')])
            seeds = sorted({k[0] for k in runs['K']})
            for model in runs:
                if model=='K':
                    continue
                gains = np.array([np.mean([v-runs[model][k] for k,v in runs['K'].items()
                                            if k[0]==seed]) for seed in seeds])
                low,high = np.percentile(rng(606).choice(gains,(10000,len(seeds))).mean(1),[2.5,97.5])
                comparisons.append(dict(kind=kind,order=order,vs=model,gain=gains.mean(),low=low,
                                        high=high,wins=sum(gains>0),ties=sum(gains==0),losses=sum(gains<0)))
    writerows('summary.csv',out)
    writerows('paired.csv',comparisons)

if __name__=='__main__':
    stats(sys.argv[1:] or ['mixed','overflow','repeat'])
