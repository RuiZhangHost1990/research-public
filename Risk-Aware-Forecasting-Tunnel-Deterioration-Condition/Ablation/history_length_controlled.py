import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import TemporalTransformer_processed4_2025_clean as clean

c=clean.experiment.core
OUT=(Path.cwd() / "tt_original_outputs" / "history_length_2025")
OUT.mkdir(parents=True,exist_ok=True)
data,_,_=clean.load_without_ambiguous_tunnels()
train_ids=[key for key,g in data[data['Data Year'].between(2018,2024)].groupby('Tunnel Key') if set(range(2018,2025)).issubset(set(g['Data Year']))]
data=data[data['Tunnel Key'].isin(train_ids)].copy()
test_ids=sorted(set(train_ids)&set(data.loc[data['Data Year']==2025,'Tunnel Key']))
processor=c.make_preprocessor(data[data['Data Year'].between(2021,2024)])
cfg=next(x for x in c.CANDIDATES if x.name=='TT-ordinal')
device=torch.device('cpu')
torch.set_num_threads(8)
seeds=[20260923,20260924,20260925,20260926,20260927]
anchor=c.build_training_samples(data,2021,2024,7,processor)
fixed_weights=c.class_weights(anchor[2],device)
c.class_weights=lambda y,dev:fixed_weights.to(dev)
records_all=[]; metrics_all=[]; seed_rows=[]; probs_all={}
for start in [2021,2020,2019,2018]:
    years=tuple(range(start,2025))
    x,m,y,groups,audit=c.build_training_samples(data,start,2024,7,processor)
    xt,mt,records,last=c.build_forecast_samples(data,years,2025,7,processor)
    assert records['Tunnel Key'].tolist()==test_ids
    runs=[]
    for seed in seeds:
        model=c.fit_full(x,m,y,7,cfg,10,device,seed)
        prob=c.predict_probs(model,xt,mt,device,64)
        runs.append(prob)
        met=c.metrics(records['Actual Condition'].to_numpy(),prob.argmax(1)+1)
        seed_rows.append({'Window':f'{start}-2024','Seed':seed,**met})
        print(f'window={start}-2024 seed={seed} train={len(y)} accuracy={met["Accuracy"]:.5f}',flush=True)
    avg=np.mean(runs,axis=0); pred=avg.argmax(1)+1
    probs_all[str(start)]=avg.tolist()
    met=c.metrics(records['Actual Condition'].to_numpy(),pred)
    accuracies=[z['Accuracy'] for z in seed_rows if z['Window']==f'{start}-2024']
    metrics_all.append({'Window':f'{start}-2024','History Years':len(years),'Training Tunnels':len(train_ids),'Training Samples':len(y),'Test Samples':len(records),'Features':x.shape[-1],'Epochs':10,'Seeds':len(seeds),**met,'Seed Mean Accuracy':float(np.mean(accuracies)),'Seed SD Accuracy':float(np.std(accuracies,ddof=1))})
    for i,row in records.iterrows():
        records_all.append({'Window':f'{start}-2024','Tunnel Key':str(row['Tunnel Key']),'Actual':int(row['Actual Condition']),'Transformer':int(pred[i]),'Persistence':int(last[i]),**{f'P{k+1}':float(avg[i,k]) for k in range(4)}})
    print('ENSEMBLE',start,met,flush=True)
details=pd.DataFrame(records_all)
details.to_csv(OUT/'predictions.csv',index=False,encoding='utf-8-sig')
summary=pd.DataFrame(metrics_all)
summary['Accuracy Gain vs 4 Years']=summary['Accuracy']-summary.iloc[0]['Accuracy']
summary['Accuracy Gain vs Previous']=summary['Accuracy'].diff().fillna(0)
summary.to_csv(OUT/'summary.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(seed_rows).to_csv(OUT/'seeds.csv',index=False,encoding='utf-8-sig')
protocol={
 'source':'Four FinalWorking workbooks; exclude contradictory identifiers 1 and 3000630000000',
 'training_cohort':'Same tunnels with complete 2018-2024 records in all arms',
 'test_cohort':'Same training-cohort tunnels with an observed 2025 label; no target-year features used',
 'preprocessing':'One shared preprocessor fitted to 2021-2024 training-cohort rows; same encoded columns and scaling across arms',
 'architecture':'TT-ordinal: d_model=48, heads=4, layers=2, dropout=0.15, ordinal loss weight=0.25, fixed maximum length=7',
 'training':'AdamW lr=0.0008, weight_decay=0.0001, batch=64, fixed 10 epochs, 5 identical seeds per arm; no retuning',
 'class_weights':'Fixed from 2021-2024 training samples in every arm',
 'evaluation':'Mean probability ensemble plus individual-seed accuracy; primary result is Transformer only',
 'interpretation':'Retrospective 2025 experiment; changes jointly add older training transitions and lengthen inference history. Same epochs, more samples imply more optimizer updates.'
}
(OUT/'results.json').write_text(json.dumps({'summary':summary.to_dict('records'),'details':records_all,'seeds':seed_rows,'protocol':protocol},ensure_ascii=False,indent=2),encoding='utf-8')
print(summary.to_string(index=False),flush=True)
