"""Analytical and synthetic checks for Firth and clustered H2 inference."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from h2_gee import study_weights
from h2_fallback import firth_logistic,firth_terms,fit_selected,resample_questions,bootstrap_h2


def fixture(n=90,separated=True):
    rng=np.random.default_rng(13);rows=[]
    for i in range(n):
        dataset='bioasq' if i<2*n//3 else 'pubmedqa';task=('yesno' if i%2 else 'factoid') if dataset=='bioasq' else 'pubmedqa';shared=rng.uniform(-.1,.1)
        for arm,p in [('c1',.3),('c2',.55),('c3',.75)]:
            event=(arm=='c3') if separated and arm=='c3' else rng.random()<p+shared
            rows.append({'dataset':dataset,'task':task,'question_id':str(i),'origin_question_id':str(i),'arm':arm,'pilot_stratum':'bioasq' if dataset=='bioasq' else 'pqa_l','BEC':0,'parsed_status':'answer','faithfulness_status':'completed','faithfulness':float(event)})
    return rows


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--replicates',type=int,default=100);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise ValueError('Preserve previous validation')
    x=np.ones((10,1));y=np.array([1]*3+[0]*7);f=firth_logistic(x,y);assert f['status']=='converged',f
    assert np.isclose(expit(f['beta'][0]),3.5/11,atol=1e-8)
    x=np.column_stack([np.ones(20),[0]*10+[1]*10]);y=np.array([0]*10+[1]*10);f=firth_logistic(x,y);assert f['status']=='converged',f
    assert np.allclose(expit(np.array([[1,0],[1,1]])@f['beta']),[.5/11,10.5/11],atol=1e-8)
    assert np.all(np.diff(f['objective_trace'])>=-1e-10)
    reordered=firth_logistic(x[::-1],y[::-1]);assert np.allclose(reordered['beta'],f['beta'],atol=1e-7)
    scaled=firth_logistic(x*np.array([1,10]),y);assert np.allclose(expit((x*np.array([1,10]))@scaled['beta']),expit(x@f['beta']),atol=1e-7)
    assert firth_logistic(np.ones((10,2)),np.arange(10)%2)['status']=='not_estimable'
    rng=np.random.default_rng(21);x=np.column_stack([np.ones(40),rng.normal(size=(40,2))]);y=rng.integers(0,2,40);beta=np.array([.1,-.2,.3]);_,gradient,_=firth_terms(x,y,beta);numeric=[]
    for j in range(3):
        offset=np.eye(3)[j]*1e-5;numeric.append((firth_terms(x,y,beta+offset)[0]-firth_terms(x,y,beta-offset)[0])/2e-5)
    assert np.allclose(gradient,numeric,atol=1e-7)
    rows=fixture();weights=study_weights(rows);point=fit_selected(rows,weights);assert point['method']=='firth' and point['status']=='firth_fitted',point
    bs=resample_questions(rows,np.random.default_rng(8));groups=defaultdict(list)
    for row in bs:groups[(row['dataset'],row['question_id'])].append(row)
    assert len(groups)==90 and all(len(g)==3 and len({r['origin_question_id'] for r in g})==1 for g in groups.values())
    report=bootstrap_h2(rows,weights,a.replicates,13);assert report['valid_replicates']>0 and report['valid_replicates']+report['failed_replicates']==a.replicates
    assert report['confirmatory_inference_approved'] is False
    assert all(0<=lo<=hi<=1 for lo,hi in report['intervals'].values())
    gee_rows=fixture(separated=False);g=bootstrap_h2(gee_rows,study_weights(gee_rows),30,17);assert g['point']['method']=='gee' and g['valid_replicates']>0,g
    sparse=[]
    for i in range(12):
        for arm in ['c1','c2','c3']:
            sparse.append({'dataset':'bioasq','task':'factoid','question_id':str(i),'arm':arm,'pilot_stratum':'bioasq','BEC':0 if arm!='c3' or i==0 else 1,'parsed_status':'answer','faithfulness_status':'completed','faithfulness':float((i%3==0) if arm=='c1' else (i%2==0) if arm=='c2' else True)})
    sf=bootstrap_h2(sparse,study_weights(sparse),50,29,method='firth');assert 0<sf['failed_replicates']<50,sf
    assert sum(sf['failure_reasons'].values())==sf['failed_replicates']
    repeat=bootstrap_h2(sparse,study_weights(sparse),50,29,method='firth');assert sf==repeat
    constant=[{**r,'faithfulness':1.} for r in rows];degenerate=bootstrap_h2(constant,weights,10,13,method='firth');assert degenerate['bootstrap_boundary_degenerate'];assert degenerate['fallback_candidate_omnibus'] is None
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps({'scope':'Entirely synthetic/analytical verification; not pilot or main outcomes','analytical_tests':['Intercept-only Jeffreys correction','Separated two-group corrected proportions','Adjusted-score numerical derivative','Monotone objective, row-order and scale invariance','Rank deficiency rejection'],'firth_bootstrap':report,'gee_bootstrap':g,'failure_fixture':sf,'degenerate_fixture':degenerate},indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':'Firth and question-bootstrap checks passed','main_synthetic_replicates':a.replicates,'valid_replicates':report['valid_replicates'],'failed_replicates':report['failed_replicates'],'sparse_fixture_failed_replicates':sf['failed_replicates'],'output':str(a.output)}))

if __name__=='__main__':main()
