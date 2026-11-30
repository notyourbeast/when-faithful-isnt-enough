"""Synthetic verification of clustering, standardisation, multiplicity and fail-closed fitting."""
import json,random
from h2_gee import fit_h2,study_weights,holm,intersection_union,confirmatory_gate,shared_failure_rows
rng=random.Random(13);rows=[]
for i in range(600):
 dataset='bioasq' if i<400 else 'pubmedqa';task=('factoid' if i%2 else 'yesno') if dataset=='bioasq' else 'pubmedqa';shared=rng.uniform(-.08,.08)
 for arm,prob in [('c1',.35),('c2',.5),('c3',.65)]:
  event=rng.random()<prob+shared
  rows.append({'dataset':dataset,'task':task,'question_id':str(i),'arm':arm,'pilot_stratum':'bioasq' if dataset=='bioasq' else 'pqa_l','BEC':0,'parsed_status':'answer','faithfulness':1. if event else 0.,'faithfulness_status':'completed'})
assert len(shared_failure_rows(rows))==len(rows)
changed=[{**r,'BEC':.1} if r['question_id']=='0' and r['arm']=='c2' else r for r in rows]
assert len(shared_failure_rows(changed))==len(rows)-3
weights=study_weights(rows);report=fit_h2(rows,weights);assert report['status']=='gee_fitted',report
assert report['question_clusters']==600 and report['eligible_rows']==1800
filtered=[{**r,'BEC':.2} if i==0 else {**r,'parsed_status':'malformed'} if i==1 else {**r,'faithfulness':None} if i==2 else r for i,r in enumerate(rows)]
fr=fit_h2(filtered,weights);assert fr['status']=='gee_fitted' and fr['eligible_rows']==1797
assert fr['excluded_counts']=={'not_evidence_miss':1,'not_answered':1,'faithfulness_missing':1}
assert report['standardised_rates']['c1']<report['standardised_rates']['c2']<report['standardised_rates']['c3']
assert report['pairwise']['c1-c2']['risk_difference']<0
assert all(0<=v<=1 for v in report['standardised_rates'].values())
assert holm({'a':.01,'b':.04,'c':.03})=={'a':.03,'c':.06,'b':.06}
assert intersection_union({'a':.01,'b':.2})==.2
assert not confirmatory_gate(None,.001,.01)['pairwise_testing_permitted']
assert confirmatory_gate(.01,.001,.02)['pairwise_testing_permitted']
separated=[{**r,'faithfulness':1. if r['arm']=='c3' else 0.} for r in rows]
assert fit_h2(separated,weights)['status']=='firth_fallback_required'
missing_arm=[r for r in rows if r['arm']!='c3'];assert fit_h2(missing_arm,weights)['status']=='not_estimable'
try:fit_h2([{**r,'faithfulness_status':'not_yet_judged'} for r in rows],weights)
except ValueError:pass
else:raise AssertionError('Incomplete real scoring admitted')
print(json.dumps({'status':'synthetic_GEE_checks_passed','standardised_rates':report['standardised_rates'],'omnibus':report['omnibus'],'separation_fails_closed':True}))
if __name__=='__main__':
 import argparse
 from pathlib import Path
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path);a=p.parse_args()
 if a.output:
  if a.output.exists():raise ValueError('Preserve prior fixture')
  a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps({'scope':'Entirely synthetic; not pilot/main results','report':report},indent=2)+'\n')
