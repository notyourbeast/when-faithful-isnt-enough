"""Synthetic checks for secondary estimands and gold-document dependency resampling."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from h2_gee import study_weights
from h2_fallback import bootstrap_h2
from secondary_models import fit_secondary,bootstrap_secondary
from document_components import build_components,resample_components,component_summary
from test_h2_fallback import fixture


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--component-replicates',type=int,default=100);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise ValueError('Preserve validation output')
    rng=np.random.default_rng(91);rows=[]
    for i in range(180):
        ds='bioasq' if i<120 else 'pubmedqa';task=('yesno' if i%2 else 'factoid') if ds=='bioasq' else 'pubmedqa';shared=rng.normal(0,.3)
        for j,arm in enumerate(['c1','c2','c3']):
            miss=rng.random()<.35;eta=-.6+.3*j+.2*(ds=='pubmedqa')+.2*(task=='yesno')+miss*(.2+.4*j+.3*(ds=='pubmedqa'))+shared
            rows.append({'dataset':ds,'task':task,'question_id':str(i),'origin_question_id':str(i),'arm':arm,'pilot_stratum':'bioasq' if ds=='bioasq' else 'pqa_l','BEC':0 if miss else .5,'parsed_status':'answer','faithfulness_status':'completed','faithfulness':float(rng.random()<expit(eta)),'gold_document_ids':['paper_'+str(i//2)]})
    weights=study_weights(rows);models={kind:fit_secondary(rows,weights,kind) for kind in ['failure_arm','failure_arm_dataset','rq3']}
    assert all(m['status']=='fitted' and m['method']=='gee' for m in models.values()),models
    assert models['failure_arm']['eligible_rows']==540
    assert models['rq3']['eligible_rows']==sum(r['BEC']==0 for r in rows)
    assert models['failure_arm']['interaction_tests']['Failure_x_Arm']['df']==2
    assert models['failure_arm_dataset']['interaction_tests']['Failure_x_Arm_x_Dataset']['df']==2
    assert models['rq3']['interaction_tests']['Arm_x_Dataset']['df']==2
    assert models['rq3']['interaction_tests']['Arm_x_nested_Type']['df']==2
    assert '*C(dataset)' in models['failure_arm_dataset']['formula']
    for m in models.values():assert all(0<=v<=1 for v in m['rate_estimates'].values())
    assert not any('pubmedqa|yesno' in key or 'pubmedqa|factoid' in key for key in models['rq3']['rate_estimates'])
    separated=[{**r,'faithfulness':1. if r['arm']=='c3' else r['faithfulness']} for r in rows]
    f=fit_secondary(separated,weights,'failure_arm_dataset');assert f['status']=='fitted' and f['method']=='firth'
    assert all(t['raw_p'] is None for t in f['interaction_tests'].values())
    # A--B--C share papers transitively, even across dataset/type boundaries.
    graph=[]
    for ds,q,task,docs in [('bioasq','a','factoid',['x']),('bioasq','b','yesno',['x','y']),('pubmedqa','c','pubmedqa',['y']),('bioasq','d','factoid',['z'])]:
        for arm in ['c1','c2','c3']:graph.append({'dataset':ds,'task':task,'question_id':q,'arm':arm,'gold_document_ids':docs,'origin_question_id':q})
    comps=build_components(graph);assert sorted(len(c['questions']) for c in comps)==[1,3]
    assert component_summary(graph)['cross_dataset_or_type_components']==1
    before=Counter((r['dataset'],r['task']) for r in rows);resampled=resample_components(rows,np.random.default_rng(13));assert before==Counter((r['dataset'],r['task']) for r in resampled)
    groups=defaultdict(list)
    for r in resampled:groups[r['resampled_component_id']].append(r)
    assert all(len({r['origin_question_id'] for r in rs})==2 and len(rs)==6 for rs in groups.values())
    for q in ['0','120']:
        for r in rows:
            if r['question_id']==q:r['gold_document_ids'].append('cross_dataset_bridge')
    assert component_summary(rows)['cross_dataset_or_type_components']>=1
    cross=resample_components(rows,np.random.default_rng(15));assert before==Counter((r['dataset'],r['task']) for r in cross)
    broken=[{**graph[0],'gold_document_ids':[]}]
    try:build_components(broken)
    except ValueError:pass
    else:raise AssertionError('Missing gold IDs silently accepted')
    # Exercise primary H2 component-bootstrap route at the requested replication scale.
    h2rows=fixture(90)
    for r in h2rows:r['gold_document_ids']=['paper_'+str(int(r['question_id'])//2)]
    component=bootstrap_h2(h2rows,study_weights(h2rows),a.component_replicates,13,cluster_mode='gold_document_component')
    assert component['valid_replicates']+component['failed_replicates']==a.component_replicates and component['valid_replicates']>0
    secondary=bootstrap_secondary(rows,weights,'failure_arm_dataset',30,13)
    assert secondary['valid_replicates']+secondary['failed_replicates']==30 and secondary['intervals']
    firth_bootstrap=bootstrap_secondary(separated,weights,'failure_arm_dataset',20,23)
    assert firth_bootstrap['point']['method']=='firth' and firth_bootstrap['valid_replicates']>0 and firth_bootstrap['intervals']
    secondary_component=bootstrap_secondary(rows,weights,'rq3',30,17,cluster_mode='gold_document_component')
    assert secondary_component['valid_replicates']+secondary_component['failed_replicates']==30 and secondary_component['intervals']
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps({'scope':'Synthetic validation only; no pilot/main model fits','models':models,'Firth_secondary':f,'component_summary':component_summary(rows),'H2_component_bootstrap':component,'secondary_question_bootstrap':secondary,'secondary_firth_bootstrap':firth_bootstrap,'secondary_component_bootstrap':secondary_component},indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':'secondary_and_component_checks_passed','component_replicates':a.component_replicates,'valid_H2_component_replicates':component['valid_replicates'],'secondary_question_valid':secondary['valid_replicates'],'secondary_component_valid':secondary_component['valid_replicates']}))

if __name__=='__main__':main()
