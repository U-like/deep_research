"""Audit and summarize comparisons, keeping initialization replicates paired."""
from states import read, writerows, np, ROOT, MODES, LIMIT, BASE
from formats import NAMES


def avg(rows,key):
    return round(float(np.mean([float(r[key]) for r in rows])),6)


def summarize():
    ref=read(ROOT/'003_neural_routing/results/full.csv')
    old={(r['seed'],r['start'],r['model']):r for r in ref}
    controls=read('controls.csv')
    summaries=[]
    for case,mode in [('repeat','N3')]+[('full',m) for m in MODES]:
        rows=read('repeat.csv' if case=='repeat' else 'full_'+mode+'.csv')
        assert len(rows)==120*len(NAMES)
        native={(r["seed"],r["start"]):r for r in rows if r["method"]=="raw"}
        if case=="full":
            for (seed,start),r in native.items():
                for key in ("accepted","new","total","lost","before","old"):
                    assert int(old[seed,start,mode][key])==int(r[key])
        for r in rows:
            assert int(r['size_final'])<=LIMIT and int(r['size5000'])<=LIMIT
            assert int(r['old'])+int(r['new'])==int(r['total'])
            assert int(r['old'])==int(r['before'])-int(r['lost'])+int(r['recovered'])
            assert int(r['before'])==int(native[r['seed'],r['start']]['before'])
        for method in NAMES:
            group=[r for r in rows if r['method']==method]
            record=dict(case=case,model=mode,method=method,runs=len(group))
            for k in ('size5000','projection','codec','index','lo','hi','size_final','accepted',
                      'before','old','lost','recovered','new','total','strict'):
                record[k]=avg(group,k)
            record["checks"]=sum(int(r["checks"]) for r in group)
            summarize_gain(record,group,native)
            summaries.append(record)
        if mode!="N3": continue
        for method in ("net","trained","projection","records","pack39"):
            group=[r for r in controls if r["case"]==case and r["method"]==method]
            record=dict(case=case,model=mode,method=method,runs=len(group))
            for k in ("size5000","size_final","accepted","old","new","total"):
                record[k]=avg(group,k)
            summarize_gain(record,group,native)
            summaries.append(record)
    writerows("summary.csv",summaries)
    isolated=[]
    for case in ("full","repeat"):
        weights=read('weights_'+case+'.csv')
        for section in ('net','trained','projection'):
            for method in NAMES:
                sub=[r for r in weights if r['section']==section and r['method']==method]
                assert len(sub)==120
                isolated.append(dict(case=case,section=section,method=method,
                           **{k:avg(sub,k) for k in ('original','payload','framed','net_gain')}))
    writerows("weights_summary.csv",isolated)
    return summaries


def summarize_gain(record,rows,native):
    assert len(rows)==len(native)==120
    data={(r["seed"],r["start"]):r for r in rows}
    assert data.keys()==native.keys()
    ids=sorted(native)
    rec=np.array([int(data[k]['accepted'])-int(native[k]['accepted']) for k in ids])
    gain=np.array([int(data[k]['total'])-int(native[k]['total']) for k in ids])
    paired=gain.reshape(40,3).mean(1)
    lo,hi=np.percentile(np.random.default_rng(987).choice(paired,(10000,40)).mean(1),[2.5,97.5])
    record.update(extra_records=round(rec.mean(),6),extra_success=round(gain.mean(),6),
                  low95=round(lo,4),high95=round(hi,4),min_gain=gain.min(),max_gain=gain.max(),
                  wins=int((paired>0).sum()))


if __name__=='__main__':
    rows=summarize()
    for r in rows:
        if r["model"]=="N3" or r["method"]=="adaptive":
            print(r["case"],r["model"],r["method"],*[r[k] for k in
                  ("size5000","accepted","total","extra_success","low95","high95")])
    print('checked',sum(r.get("checks",0) for r in rows if r["method"]!="raw"))
