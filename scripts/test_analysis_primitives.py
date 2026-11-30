"""Check direction, ties, paired eligibility and clustered bootstrap edge cases."""
from analysis_primitives import auc,paired_frame,paired_auc,diagnostic_bootstrap,percentile
assert auc([False,False,True,True],[0,1,1,2])['value']==.875
assert auc([False,True],[1,0])['value']==0
assert auc([False,True],[.5,.5])['value']==.5
assert auc([True,True],[.1,.9])['value'] is None
assert percentile([0,10],.25)==2.5
rows=[]
for i in range(12):
 for arm in ['c1','c2','c3']:
  label=i%2==1
  rows.append({'dataset':'synthetic','question_id':str(i),'task':'synthetic','arm':arm,'parsed_status':'answer','event':label,'f':1 if label else 0,'r':.5})
rows.append({'dataset':'synthetic','question_id':'missing','task':'synthetic','arm':'c1','parsed_status':'answer','event':True,'f':.5,'r':None})
frame=paired_frame(rows,'event',['f','r'],'higher_predicts_event');assert frame['eligible_count']==36
assert frame['exclusion_counts_nonexclusive']=={'score_unavailable:r':1}
p=paired_auc(frame);assert p['scores']['f']['value']==1 and p['scores']['r']['value']==.5 and p['first_minus_second']==.5
opposite=paired_auc(paired_frame(rows,'event',['f','r'],'lower_predicts_event'));assert opposite['scores']['f']['value']==0
b=diagnostic_bootstrap(frame,200,13);assert b['question_clusters']==12 and b['valid_replicates']+b['invalid_replicates']==200
assert b==diagnostic_bootstrap(frame,200,13)
empty=paired_frame([],'event',['f','r'],'higher_predicts_event');assert diagnostic_bootstrap(empty,5)['invalid_replicates']==5
try:paired_frame(rows+[rows[0]],'event',['f','r'],'higher_predicts_event')
except ValueError:pass
else:raise AssertionError('Duplicate observations accepted')
try:paired_frame(rows+[{**rows[0],'dataset':'different'}],'event',['f','r'],'higher_predicts_event')
except ValueError:pass
else:raise AssertionError('Datasets pooled into one AUROC')
print('AUROC direction/ties, paired eligibility, cluster-preserving resampling and undefined-outcome checks passed')
