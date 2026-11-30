"""Synthetic-tested analysis primitives; hypothesis direction must be supplied explicitly."""
from collections import Counter,defaultdict
import math
import random


def auc(labels,scores):
    if len(labels)!=len(scores):raise ValueError('Unpaired labels and scores')
    if any(type(v) is not bool for v in labels):raise ValueError('Explicit Boolean event labels required')
    if any(type(s) not in [int,float] or not math.isfinite(s) for s in scores):raise ValueError('Finite numeric scores required')
    positives=sum(labels);negatives=len(labels)-positives
    if not positives or not negatives:return {'value':None,'reason':'one_or_both_outcome_classes_absent','positive':positives,'negative':negatives}
    ordered=sorted(zip(scores,labels));ranks=0.;start=0
    while start<len(ordered):
        end=start+1
        while end<len(ordered) and ordered[end][0]==ordered[start][0]:end+=1
        meanrank=(start+1+end)/2
        ranks+=meanrank*sum(v for _,v in ordered[start:end]);start=end
    return {'value':(ranks-positives*(positives+1)/2)/(positives*negatives),'reason':None,'positive':positives,'negative':negatives}


def paired_frame(rows,event_field,score_fields,direction):
    if direction not in ['higher_predicts_event','lower_predicts_event']:raise ValueError('Choose score direction before analysing outcomes')
    if len({r['dataset'] for r in rows})>1:raise ValueError('Compute AUROC within each dataset; do not pool datasets')
    keys=[(r['dataset'],r['question_id'],r['arm']) for r in rows]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate input question-arm record')
    retained=[];excluded=[];counts=Counter()
    for r in rows:
        reasons=[]
        if r.get('parsed_status')!='answer':reasons.append('not_parsed_answer')
        if r['arm']=='r2':reasons.append('context_metric_inapplicable')
        label=r.get(event_field)
        if label is None:reasons.append('event_label_unavailable')
        elif type(label) is not bool:raise ValueError('Event label must be Boolean or null')
        values=[]
        for field in score_fields:
            v=r.get(field)
            if v is None or (type(v) is float and math.isnan(v)):reasons.append('score_unavailable:'+field)
            elif type(v) not in [int,float] or not math.isfinite(v) or not 0<=v<=1:raise ValueError('Invalid score: '+field)
            values.append(v)
        if reasons:
            counts.update(reasons);excluded.append({'dataset':r['dataset'],'question_id':r['question_id'],'arm':r['arm'],'reasons':reasons});continue
        retained.append({'dataset':r['dataset'],'question_id':r['question_id'],'task':r['task'],'arm':r['arm'],'event':label,'scores':[v if direction=='higher_predicts_event' else 1-v for v in values]})
    return {'rows':retained,'input_count':len(rows),'eligible_count':len(retained),'exclusion_counts_nonexclusive':dict(counts),'exclusions':excluded,'score_fields':list(score_fields),'direction':direction}


def paired_auc(frame):
    rows=frame['rows'];labels=[r['event'] for r in rows]
    values=[auc(labels,[r['scores'][j] for r in rows]) for j in range(len(frame['score_fields']))]
    difference=values[0]['value']-values[1]['value'] if len(values)==2 and all(v['value'] is not None for v in values) else None
    return {'eligible_count':len(rows),'scores':dict(zip(frame['score_fields'],values)),'first_minus_second':difference,'direction':frame['direction']}


def percentile(values,q):
    if not values:return None
    vs=sorted(values);position=(len(vs)-1)*q;lo=math.floor(position);hi=math.ceil(position)
    return vs[lo]+(vs[hi]-vs[lo])*(position-lo)


def diagnostic_bootstrap(frame,replicates=2000,seed=13):
    if type(replicates) is not int or replicates<1:raise ValueError('Positive replicate count required')
    if len(frame['score_fields'])!=2:raise ValueError('Two paired scores required')
    clusters=defaultdict(list);strata=defaultdict(list)
    for r in frame['rows']:clusters[(r['dataset'],r['question_id'])].append(r)
    for key,rows in clusters.items():
        if len({r['task'] for r in rows})!=1:raise ValueError('Question has inconsistent tasks')
        strata[(key[0],rows[0]['task'])].append(key)
    if not clusters:return {'status':'no_eligible_clusters','replicates':replicates,'valid_replicates':0,'invalid_replicates':replicates,'difference_interval':None}
    rng=random.Random(seed);differences=[];invalid=0
    for _ in range(replicates):
        selected=[key for _,keys in sorted(strata.items()) for key in rng.choices(sorted(keys),k=len(keys))]
        sample=[r for key in selected for r in clusters[key]];result=paired_auc({**frame,'rows':sample})
        if result['first_minus_second'] is None:invalid+=1
        else:differences.append(result['first_minus_second'])
    return {'status':'diagnostic_only_not_registered_inference','replicates':replicates,'seed':seed,'question_clusters':len(clusters),'strata':['dataset','task'],'cluster_policy':'Retain all eligible arms and both score columns within each resampled question','valid_replicates':len(differences),'invalid_replicates':invalid,'difference_interval':[percentile(differences,.025),percentile(differences,.975)] if differences else None,'boundary_degenerate':bool(differences) and max(differences)-min(differences)<1e-12,'limits':'Method remains provisional until exact Section 5.9 is mapped. Report failed replicates; a collapsed interval is not proof of population certainty.'}
