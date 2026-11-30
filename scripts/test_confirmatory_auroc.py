"""Synthetic checks only; no study outcomes or power claims."""
import json
import numpy as np
from confirmatory_auroc import component_statistics,analyse_families,prepare_rows,component_frame
pairs=[[.45,.9],[.55,.9],[.48,.9],[.52,.9]]
a=component_statistics(.5,.9,pairs)
assert a['H1_upper_95_below_0_70'] and a['H1_component_p']<.05
assert a['H3_component_p']<.05
assert component_statistics(.8,.6,pairs)['H3_component_p']>.5
assert component_statistics(.5,.5,[[.4,.4],[.6,.6]])['H3_component_p'] is None
assert component_statistics(None,.8,[])['status']=='unavailable'
rng=np.random.default_rng(71);rows=[]
for ds in ['bioasq','pubmedqa']:
 for i in range(160):
  miss=i%2==1;f=float(rng.uniform(.1,.9));cr=float(.2+.6*miss+rng.uniform(-.08,.08))
  for arm in ['c1','c2','c3']:
   rows.append(dict(dataset=ds,question_id=str(i),task=('yesno' if i%4<2 else 'factoid') if ds=='bioasq' else 'pubmedqa',arm=arm,pilot_stratum='bioasq' if ds=='bioasq' else 'pqa_l',BEC=0 if miss else 1,parsed_status='answer',faithfulness=1-f,context_recall=1-cr,faithfulness_status='completed',context_recall_status='completed'))
r=analyse_families(rows,['bioasq','pubmedqa'],replicates=2000,h2_omnibus_p=.001,h2_pairwise_p={'c1-c2':.01,'c1-c3':.02,'c2-c3':.8})
assert all(r['family_support_at_0_05_candidate'].values()),r['family_gate']
assert r['H2_pairwise']['supported']=={'c1-c2':True,'c1-c3':True,'c2-c3':False}
missing={**rows[0],'context_recall':None,'context_recall_status':'missing'}
prepared,_=prepare_rows([missing],['bioasq']);assert component_frame(prepared,'bioasq','c1')['eligible_count']==0
try:prepare_rows(rows+[rows[0]],['bioasq','pubmedqa'])
except ValueError:pass
else:raise AssertionError('Duplicate accepted')
r['validation_scope']='Synthetic data only. Not empirical results, type-I calibration, coverage validation or sample-size power.'
print(json.dumps(r,indent=2))
