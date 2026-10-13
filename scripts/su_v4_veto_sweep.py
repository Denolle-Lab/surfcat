import os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.expanduser('~/surfcat/scripts'))
from su_eq_like import clip_pe
from su_threshold_sweep import score
from surfcat.pick import augment as A
from surfcat.pick.eq_bank import load_bank
from surfcat.pick.evaluate import RUNS, SR, other_arrivals
from surfcat.pick.model import SuSpecPicker
from surfcat.pick.training_set import REPO, load_dataset
dev='cuda'
RUN=sys.argv[1] if len(sys.argv)>1 else 'v4_eqclass_gaussian'
model=SuSpecPicker.load(os.path.join(RUNS,RUN,'best')).to(dev).eval()
data=load_dataset(cache='full'); meta=data.metadata
idx=meta.index[meta.split=='dev'].to_numpy()
aug=A.load_config(os.path.join(REPO,'config','su_picker_augment.yaml'))
bank=load_bank(os.path.join(REPO,aug['augment']['earthquake']['bank']),cache='full')
eq_idx=bank.metadata.index[bank.metadata.split=='dev'].to_numpy()
su=[];eq=[]
for i in idx:
    x,m=data.get_sample(int(i)); f=float(m['trace_first_arrival_sample'])
    su.append((clip_pe(model,x,dev),f,np.concatenate([[f],other_arrivals(m['trace_other_arrival_samples'])])))
for i in eq_idx:
    x,m=bank.get_sample(int(i)); eq.append((clip_pe(model,x,dev),float(m['trace_p_arrival_sample'])))
# veto: P prob zeroed where E (max-filtered over +-3 s) >= v
from scipy.ndimage import maximum_filter1d
def vet(pe,v):
    if v is None: return pe[0]
    e=maximum_filter1d(pe[1],size=6*SR+1)
    return np.where(e>=v,0.0,pe[0])
cfg=A.load_config(os.path.join(REPO,'config','su_picker_model.yaml'))['eval']
rows=[]
ths=[0.01,0.02,0.03,0.05,0.07]+[round(t,2) for t in np.arange(0.1,0.951,0.05)]
for v in [None,0.7,0.5,0.3,0.2,0.1]:
    r=score(f'v4_veto{v}' if RUN=='v4_eqclass_gaussian' else f'{RUN}_veto{v}', 'best', [(vet(p,v),f,a) for p,f,a in su], [(vet(p,v),pp) for p,pp in eq], ths, cfg['tolerance_s']*SR, 5*SR)
    rows+=r
pd.DataFrame(rows).to_csv(os.path.expanduser('~/surfcat/data/qc/threshold_sweep/dev_sweep_v4_veto.csv' if RUN=='v4_eqclass_gaussian' else f'~/surfcat/data/qc/threshold_sweep/dev_sweep_{RUN}_veto.csv'),index=False)
