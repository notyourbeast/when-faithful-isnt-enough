"""Verify proposal denominators, answer eligibility and sensitivity estimands."""
from masking_metrics import measure

def row(i,bec,status,f,correct,hit=False,arm='c1'):
    return {'question_id':str(i),'dataset':'test_fixture','arm':arm,'BEC':bec,'parsed_status':status,'faithfulness':f,'correct':correct,'gold_doc_hit':hit}
rows=[row(1,0,'answer',.8,False),row(2,0,'answer',None,False),row(3,0,'abstention',1,False),row(4,0,'malformed',1,False),row(5,1,'answer',1,False,True),row(6,.25,'answer',.9,True),row(7,0,'answer',.7,True),row(8,1,'answer',None,True,True)]
p=measure(rows)['metrics']
for key,expected in {'M1':(1,2),'M2':(1,5),'M3':(1,8),'M4':(2,8),'abstain_miss':(1,5),'abstain_hit':(0,2)}.items():assert (p[key]['numerator'],p[key]['denominator'])==expected,key
assert measure(rows,missing='low')['metrics']['M1']['value']==1/3
assert measure(rows,missing='high')['metrics']['M1']['value']==2/3
assert measure(rows,missing='high')['metrics']['M4']['value']==3/8
assert measure(rows,.7)['metrics']['M1']['numerator']==2
assert measure([row(1,0,'answer',float('nan'),False)])['metrics']['M1']['value'] is None
assert measure([row(1,0,'answer',.8,None)])['metrics']['M4']['reason']=='benchmark_correctness_unavailable'
assert measure([row(1,1,'answer',1,False,True,arm='r1')])['metrics']['M1']['value'] is None
assert measure([row(1,0,'answer',None,False,False,arm='r2')],missing='high')['metrics']['M4']['value'] is None
assert measure([row(1,None,'answer',1,False)])['metrics']['M1']['reason']=='BEC_unavailable'
assert measure([])['metrics']['M3']['value'] is None
try:measure(rows+[rows[0]])
except ValueError:pass
else:raise AssertionError('Duplicate records accepted')
print('M1-M4 denominators, inclusive thresholds, missing-score recoding, R1/R2 and unavailable-label tests passed')
