"""Candidate H1/H3 component tests and H1-H3 family gate from supplied hypotheses."""
from collections import Counter,defaultdict
import math
import numpy as np
from scipy.stats import norm
from analysis_primitives import paired_frame,paired_auc
from h2_gee import ARMS,intersection_union,confirmatory_gate,holm
from h2_fallback import resample_questions


def prepare_rows(rows,datasets):
    selected=[];excluded=Counter()
    if len(set(datasets))!=len(datasets) or not datasets:raise ValueError('Declare unique required datasets')
    for row in rows:
        if row['arm'] not in ARMS:excluded['nonconfirmatory_arm']+=1;continue
        if row.get('pilot_stratum')=='pqa_u':excluded['auxiliary_pqa_u']+=1;continue
        if row['dataset'] not in datasets:excluded['nonrequired_dataset']+=1;continue
        r=dict(row);bec=r.get('BEC')
        if bec is not None and (type(bec) not in [int,float] or not math.isfinite(bec) or not 0<=bec<=1):raise ValueError('Invalid BEC')
        r['evidence_miss']=None if bec is None else bec==0
        for score,status in [('faithfulness','faithfulness_status'),('context_recall','context_recall_status')]:
            if r.get(status)=='not_yet_judged':raise ValueError('Finish planned scoring before empirical hypothesis tests')
            if r.get(status) in ['failed','missing','inapplicable'] and r.get(score) is not None:raise ValueError('Unavailable score has a value')
        selected.append(r)
    keys=[(r['dataset'],r['question_id'],r['arm']) for r in selected]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate question-arm records')
    return selected,dict(excluded)


def component_frame(rows,dataset,arm):
    rs=[r for r in rows if r['dataset']==dataset and r['arm']==arm]
    return paired_frame(rs,'evidence_miss',['faithfulness','context_recall'],'lower_predicts_event')


def component_statistics(auc_f,auc_cr,bootstrap_pairs):
    result={'AUROC_1_minus_F':auc_f,'AUROC_1_minus_CR':auc_cr,'CR_minus_F':auc_cr-auc_f if auc_f is not None and auc_cr is not None else None,'valid_bootstrap_pairs':len(bootstrap_pairs),'H1_component_p':None,'H3_component_p':None,'H1_upper_95_below_0_70':None,'reverse_discrimination_flag':auc_f<.5 if auc_f is not None else None}
    if auc_f is None or auc_cr is None:return {**result,'status':'unavailable','reason':'outcome_class_absent_or_no_paired_scores'}
    if len(bootstrap_pairs)<2:return {**result,'status':'unavailable','reason':'insufficient_successful_bootstrap_pairs'}
    b=np.asarray(bootstrap_pairs,dtype=float)
    if b.ndim!=2 or b.shape[1]!=2 or not np.isfinite(b).all() or np.any((b<0)|(b>1)):raise ValueError('Invalid paired bootstrap AUROCs')
    se_f=float(np.std(b[:,0],ddof=1));d=b[:,1]-b[:,0];se_delta=float(np.std(d,ddof=1));z=norm.ppf(.975);delta=auc_cr-auc_f
    result.update(bootstrap_SE_F=se_f,bootstrap_SE_paired_difference=se_delta,bootstrap_percentile_F_CI95_diagnostic=[float(x) for x in np.quantile(b[:,0],[.025,.975])],bootstrap_percentile_difference_CI95_diagnostic=[float(x) for x in np.quantile(d,[.025,.975])])
    if se_f>1e-12:
        ci=[float(auc_f-z*se_f),float(auc_f+z*se_f)];p=min(1.,float(2*norm.cdf((auc_f-.70)/se_f)))
        result.update(H1_F_normal_CI95=ci,H1_upper_95_below_0_70=ci[1]<.70,H1_component_p=p,H1_test='Conservative doubled lower-tail normal p, using cluster-bootstrap SE; matches the two-sided 95% upper-CI rule')
    else:result['H1_unavailable_reason']='zero_bootstrap_variance_not_population_certainty'
    if se_delta>1e-12:
        result.update(H3_difference_normal_CI95=[float(delta-z*se_delta),float(delta+z*se_delta)],H3_component_p=float(norm.sf(delta/se_delta)),H3_test='Directional CR-minus-F > 0, paired cluster-bootstrap SE; no post-hoc reversal')
    else:result['H3_unavailable_reason']='zero_paired_difference_variance'
    result['status']='available' if result['H1_component_p'] is not None and result['H3_component_p'] is not None else 'partly_or_fully_unavailable'
    return result


def analyse_families(rows,datasets,replicates=2000,seed=13,h2_omnibus_p=None,h2_pairwise_p=None):
    if type(replicates) is not int or replicates<2:raise ValueError('At least two bootstrap replicates required')
    source,excluded=prepare_rows(rows,datasets);keys=[(ds,arm) for ds in datasets for arm in ARMS];frames={k:component_frame(source,*k) for k in keys};points={k:paired_auc(f) for k,f in frames.items()};samples={k:[] for k in keys};failed=Counter();rng=np.random.default_rng(seed)
    for _ in range(replicates):
        resampled=resample_questions(source,rng)
        for key in keys:
            point=paired_auc(component_frame(resampled,*key));f=point['scores']['faithfulness']['value'];cr=point['scores']['context_recall']['value']
            if f is None or cr is None:failed[key]+=1
            else:samples[key].append([f,cr])
    components={}
    for ds,arm in keys:
        key=(ds,arm);point=points[key];frame=frames[key];comp=component_statistics(point['scores']['faithfulness']['value'],point['scores']['context_recall']['value'],samples[key]);comp.update(dataset=ds,arm=arm,input_rows=frame['input_count'],eligible_rows=frame['eligible_count'],exclusion_counts_nonexclusive=frame['exclusion_counts_nonexclusive'],positive_evidence_misses=point['scores']['faithfulness']['positive'],negative_evidence_hits=point['scores']['faithfulness']['negative'],failed_bootstrap_replicates=failed[key]);components[ds+'|'+arm]=comp
    h1=intersection_union({k:v['H1_component_p'] for k,v in components.items()});h3=intersection_union({k:v['H3_component_p'] for k,v in components.items()});gate=confirmatory_gate(h1,h2_omnibus_p,h3);support={name:None for name in ['H1','H2','H3']}
    if gate['status']=='family_adjustment_complete':
        support={name:gate['family_holm_p'][name]<.05 for name in support};support['H1']=support['H1'] and all(c['H1_upper_95_below_0_70'] for c in components.values())
    pairwise=None
    if h2_pairwise_p is not None:
        if set(h2_pairwise_p)!=set(['c1-c2','c1-c3','c2-c3']):raise ValueError('All three H2 pairwise p values required')
        adjusted=holm(h2_pairwise_p);pairwise={'holm_p':adjusted,'test_gate_open':gate['pairwise_testing_permitted'],'supported':{k:(v<.05 if gate['pairwise_testing_permitted'] else False) for k,v in adjusted.items()},'direction':'H2 omnibus/pairwise tests are two-sided; expected C2/C3 direction is not a one-sided test.'}
    return {'status':'candidate_confirmatory_implementation_not_preregistered','source':'User-supplied H1/H2/H3 and Sections 5.9/5.10','score_direction':'1-F and 1-CR detect BEC=0; do not flip direction using observed AUROC','required_datasets':list(datasets),'required_arms':list(ARMS),'excluded_scope':excluded,'components':components,'replicates':replicates,'seed':seed,'resampling':'Questions stratified by dataset/type, with all arm records and both scores kept together; eligibility applied after resampling','H1_family_raw_IUT_p':h1,'H2_family_raw_omnibus_p':h2_omnibus_p,'H3_family_raw_IUT_p':h3,'family_gate':gate,'family_support_at_0_05_candidate':support,'H2_pairwise':pairwise,'limits':['CI type is an explicit implementation choice: normal-approximation 95% intervals with cluster-bootstrap SE, not the percentile diagnostic intervals','H1 treats 95% CI as two-sided; doubled lower-tail p is conservative and CI-consistent, not an ordinary one-sided 5% test','H3 is a directional paired comparison; its reported two-sided CI is descriptive, not an added hypothesis criterion','Bootstrap degeneracy or absent classes remains unavailable, never zero p','Intervals/tests condition on successful bootstrap replicates; failures reported per component','Synthetic tests are not type-I-error/coverage or power calibration','C1-C3 are the confirmatory chunking configurations; oracle/no-context/top-k/overlap settings remain controls or sensitivities']}
