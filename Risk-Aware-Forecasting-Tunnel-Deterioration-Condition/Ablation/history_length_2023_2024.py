import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import TemporalTransformer_processed4_2025_clean as clean

c=clean.experiment.core
root=(Path.cwd() / "tt_original_outputs" / "history_length_2025")
root.mkdir(parents=True, exist_ok=True)
data_all,_,_=clean.load_without_ambiguous_tunnels()
cfg=next(x for x in c.CANDIDATES if x.name=='TT-ordinal')
device=torch.device('cpu');torch.set_num_threads(8)
seeds=[20260923,20260924,20260925,20260926,20260927]
weight_function=c.class_weights
for target in [2023,2024]:
    end=target-1; anchor_start=target-4
    ids=[key for key,g in data_all[data_all['Data Year'].between(2018,end)].groupby('Tunnel Key') if set(range(2018,target)).issubset(set(g['Data Year']))]
    data=data_all[data_all['Tunnel Key'].isin(ids)&(data_all['Data Year']<=target)].copy()
    test_ids=sorted(set(ids)&set(data.loc[data['Data Year']==target,'Tunnel Key']))
    processor=c.make_preprocessor(data[data['Data Year'].between(anchor_start,end)])
    anchor=c.build_training_samples(data,anchor_start,end,7,processor)
    fixed_weights=weight_function(anchor[2],device)
    c.class_weights=lambda y,dev:fixed_weights.to(dev)
    summary=[];details=[];seed_rows=[]
    for start in range(anchor_start,2017,-1):
        window=f'{start}-{end}';years=tuple(range(start,target))
        x,m,y,groups,audit=c.build_training_samples(data,start,end,7,processor)
        xt,mt,records,last=c.build_forecast_samples(data,years,target,7,processor)
        assert records['Tunnel Key'].tolist()==test_ids
        runs=[]
        for seed in seeds:
            model=c.fit_full(x,m,y,7,cfg,10,device,seed)
            probs=c.predict_probs(model,xt,mt,device,64);runs.append(probs)
            met=c.metrics(records['Actual Condition'].to_numpy(),probs.argmax(1)+1)
            seed_rows.append({'Window':window,'Seed':seed,**met})
            print(f'target={target} window={window} seed={seed} accuracy={met["Accuracy"]:.5f}',flush=True)
        avg=np.mean(runs,axis=0);pred=avg.argmax(1)+1
        met=c.metrics(records['Actual Condition'].to_numpy(),pred)
        acc=[r['Accuracy'] for r in seed_rows if r['Window']==window]
        summary.append({'Window':window,'History Years':len(years),'Training Tunnels':len(ids),'Training Samples':len(y),'Test Samples':len(records),'Features':x.shape[-1],'Epochs':10,'Seeds':5,**met,'Seed Mean Accuracy':float(np.mean(acc)),'Seed SD Accuracy':float(np.std(acc,ddof=1))})
        for i,row in records.iterrows():
            details.append({'Window':window,'Tunnel Key':str(row['Tunnel Key']),'Actual':int(row['Actual Condition']),'Transformer':int(pred[i]),'Persistence':int(last[i]),**{f'P{k+1}':float(avg[i,k]) for k in range(4)}})
        print('ENSEMBLE',target,window,met,flush=True)
    for i,row in enumerate(summary):
        row['Accuracy Gain vs 4 Years']=row['Accuracy']-summary[0]['Accuracy']
        row['Accuracy Gain vs Previous']=row['Accuracy']-summary[max(0,i-1)]['Accuracy']
    result={'target':target,'summary':summary,'details':details,'seeds':seed_rows,'protocol':{'anchor':f'{anchor_start}-{end}','training_tunnels':len(ids),'test_tunnels':len(test_ids),'features':x.shape[-1],'note':'Same 2025 fixed configuration. Retrospective sensitivity study; configuration selected in prior work involving 2023-2024, not independent held-out evidence. No target-year features/labels in fitting.'}}
    (root/f'results_{target}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
