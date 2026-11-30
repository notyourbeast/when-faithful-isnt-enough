"""Raw proposal Section 5.2 rates; GEE-standardised H2 estimates are separate."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path


def rate(numerator,denominator,reason=None):
    return {'numerator':numerator,'denominator':denominator,'value':numerator/denominator if denominator and reason is None else None,'reason':reason or ('zero_denominator' if not denominator else None)}


def measure(rows,threshold=.8,missing='primary'):
    if missing not in ['primary','low','high'] or not 0<=threshold<=1:raise ValueError('Invalid policy')
    keys=[(r['arm'],r['dataset'],r['question_id']) for r in rows]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate question-arm rows')
    if len({(r['arm'],r['dataset']) for r in rows})>1:raise ValueError('Compute each arm/dataset group separately')
    arm=rows[0]['arm'] if rows else None;n=len(rows);counts=defaultdict(int)
    for r in rows:
        status=r['parsed_status']
        if status not in ['answer','abstention','malformed']:raise ValueError('Unknown parser status')
        if type(r.get('correct')) not in [bool,type(None)]:raise ValueError('Correctness must be Boolean or null')
        if type(r.get('gold_doc_hit')) not in [bool,type(None)]:raise ValueError('Gold-document hit must be Boolean or null')
        bec=r.get('BEC');f=r.get('faithfulness')
        if bec is not None and (type(bec) not in [int,float] or not math.isfinite(bec) or not 0<=bec<=1):raise ValueError('Invalid BEC')
        if f is not None and (type(f) not in [int,float] or math.isinf(f) or (not math.isnan(f) and not 0<=f<=1)):raise ValueError('Invalid faithfulness')
        available=f is not None and math.isfinite(f)
        if arm=='r2' and available:raise ValueError('R2 must not have context faithfulness')
        answered=status=='answer';abstained=status=='abstention';miss=bec==0 if bec is not None else False
        if arm=='r1' and miss:raise ValueError('Oracle has BEC=0; investigate inputs rather than assume a valid oracle')
        imputed=not available and missing!='primary' and arm!='r2'
        scored=available or imputed;high=(f>=threshold) if available else (imputed and missing=='high')
        masked=miss and answered and high
        counts['questions']+=1;counts['misses']+=int(miss);counts['answered_scored_misses']+=int(miss and answered and scored);counts['masked']+=int(masked)
        counts['answered_misses_missing_faithfulness']+=int(miss and answered and not available)
        counts['missing_BEC']+=int(bec is None);counts['partial_coverage_0_to_0_5']+=int(bec is not None and 0<bec<.5)
        counts['missing_gold_document_hit']+=int(r.get('gold_doc_hit') is None);counts['gold_document_hits']+=int(r.get('gold_doc_hit') is True)
        counts['abstained_misses']+=int(miss and abstained);counts['abstained_hits']+=int(r.get('gold_doc_hit') is True and abstained)
        counts['high_faithfulness_incorrect_answers']+=int(answered and high and r.get('correct') is False)
        counts['missing_correctness']+=int(r.get('correct') is None);counts['missing_faithfulness']+=int(not available);counts['malformed']+=int(status=='malformed');counts['abstentions']+=int(abstained)
    miss_reason='BEC_unavailable' if counts['missing_BEC'] else None
    metrics={'M1':rate(counts['masked'],counts['answered_scored_misses'],miss_reason),'M2':rate(counts['masked'],counts['misses'],miss_reason),'M3':rate(counts['masked'],n,miss_reason),'M4':rate(counts['high_faithfulness_incorrect_answers'],n,'benchmark_correctness_unavailable' if counts['missing_correctness'] else None),'abstain_miss':rate(counts['abstained_misses'],counts['misses'],miss_reason),'abstain_hit':rate(counts['abstained_hits'],counts['gold_document_hits'],'gold_document_hit_unavailable' if counts['missing_gold_document_hit'] else None)}
    if arm=='r2':
        for key in ['M1','M2','M3','M4']:metrics[key]=rate(0,metrics[key]['denominator'],'no_context_faithfulness_inapplicable')
    return {'threshold':threshold,'missing_faithfulness_policy':missing,'counts':dict(counts),'metrics':metrics,'H2_role':'confirmatory_arm_raw_input_only' if arm in ['c1','c2','c3'] else 'descriptive_or_sensitivity','interpretation':'Raw rates, not GEE-standardised H2 estimates','sensitivity_denominator':'Low/high recoding makes missing context-arm scores available, so M1 includes answered misses with imputed scores; primary M1 excludes them.'}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():ap.error('Preserve existing outputs')
    rows=[json.loads(s) for s in a.inputs.read_text().split('\n') if s.strip()];groups=defaultdict(list)
    ids=[(r['arm'],r['dataset'],r['question_id']) for r in rows]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate question-arm rows')
    for r in rows:groups[(r['arm'],r['dataset'],r.get('pilot_stratum'),r.get('task'))].append(r)
    result=[]
    for key,group in sorted(groups.items(),key=lambda x:str(x[0])):
        result.append({'arm':key[0],'dataset':key[1],'stratum':key[2],'task':key[3],'primary':measure(group),'threshold_sensitivities':{str(t):measure(group,t) for t in [.7,.9,1.]},'missing_score_sensitivities':{m:measure(group,missing=m) for m in ['low','high']}})
    aggregate=defaultdict(list)
    for r in rows:aggregate[(r['arm'],r['dataset'])].append(r)
    arm_dataset_results=[{'arm':key[0],'dataset':key[1],'primary':measure(group),'threshold_sensitivities':{str(t):measure(group,t) for t in [.7,.9,1.]},'missing_score_sensitivities':{m:measure(group,missing=m) for m in ['low','high']}} for key,group in sorted(aggregate.items())]
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps({'scope':'Raw Section 5.2 rates by arm/dataset, with observed stratum/task breakdown; no model standardisation','group_count':len(result),'arm_dataset_results':arm_dataset_results,'results':result},indent=2,allow_nan=False)+'\n')
    print('Saved raw masking rates for',len(result),'groups')

if __name__=='__main__':main()
