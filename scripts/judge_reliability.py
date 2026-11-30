"""Prepare outcome-independent pilot reliability sampling and analyse repeated scores."""
import argparse
from collections import Counter,defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')


def icc21(matrix):
    n=len(matrix);k=len(matrix[0]) if n else 0
    if n<2 or k<2:return {'value':None,'reason':'fewer_than_two_complete_targets_or_occasions'}
    if any(len(r)!=k or any(not math.isfinite(x) for x in r) for r in matrix):raise ValueError('Invalid ICC matrix')
    mean=sum(map(sum,matrix))/(n*k);rm=[sum(r)/k for r in matrix];cm=[sum(r[j] for r in matrix)/n for j in range(k)]
    msr=k*sum((x-mean)**2 for x in rm)/(n-1)
    msc=n*sum((x-mean)**2 for x in cm)/(k-1)
    mse=sum((matrix[i][j]-rm[i]-cm[j]+mean)**2 for i in range(n) for j in range(k))/((n-1)*(k-1))
    denominator=msr+(k-1)*mse+k*(msc-mse)/n
    return {'value':(msr-mse)/denominator if abs(denominator)>1e-15 else None,'reason':None if abs(denominator)>1e-15 else 'zero_variance_denominator','targets':n,'occasions':k,'MS_target':msr,'MS_occasion':msc,'MS_error':mse,'definition':'Two-way random-effects absolute-agreement single-measure ICC(2,1); negative values retained'}


def binary_agreement(x,y):
    if len(x)!=len(y):raise ValueError('Unpaired labels')
    if not x:return {'pairs':0,'agreement':None,'kappa':None,'reason':'no_available_pairs'}
    n=len(x);po=sum(a==b for a,b in zip(x,y))/n;px=sum(x)/n;py=sum(y)/n;pe=px*py+(1-px)*(1-py)
    return {'pairs':n,'agreement':po,'kappa':(po-pe)/(1-pe) if abs(1-pe)>1e-15 else None,'reason':None if abs(1-pe)>1e-15 else 'constant_labels_expected_agreement_one'}


def prepare(a):
    raw=a.inputs/'inputs.jsonl';manifest=load(a.inputs/'manifest.json')
    if sha(raw)!=manifest['inputs_sha256']:raise ValueError('Input hash mismatch')
    rows=[json.loads(s) for s in raw.read_text().split('\n') if s.strip()];groups=defaultdict(list)
    if len(rows)!=2700 or any(r['arm']=='r2' for r in rows):raise ValueError('Expected 2700 context-bearing pilot records')
    for r in rows:groups[(r['pilot_stratum'],r['task'],r['arm'])].append(r)
    selected=[];allocation=[]
    quotas={key:len(group)//10 for key,group in groups.items()}
    remainder=len(rows)//10-sum(quotas.values())
    priority=sorted(groups,key=lambda key:(-(len(groups[key])%10),hashlib.sha256(('13|quota|'+repr(key)).encode()).hexdigest()))
    for key in priority[:remainder]:quotas[key]+=1
    for key,group in sorted(groups.items()):
        n=quotas[key]
        ranked=sorted(group,key=lambda r:hashlib.sha256(f"13|reliability-v1|{r['arm']}|{r['dataset']}|{r['question_id']}".encode()).hexdigest())
        selected.extend(ranked[:n]);allocation.append({'stratum':list(key),'population':len(group),'selected':n})
    base=[]
    for i,r in enumerate(selected,1):base.append({'fixture_case':f'reliability_{i:03d}','arm':r['arm'],'dataset':r['dataset'],'question_id':r['question_id'],'pilot_stratum':r['pilot_stratum'],'task':r['task'],'repeat_of':None,'repeat_number':0})
    evaluations=list(base)
    for repeat in [1,2]:
        for r in base:evaluations.append({**r,'fixture_case':r['fixture_case']+f'_repeat_{repeat}','repeat_of':r['fixture_case'],'repeat_number':repeat})
    if len({(r['arm'],r['dataset'],r['question_id']) for r in base})!=270:raise ValueError('Unexpected sample size or duplicate inputs')
    result={'scope':'Provisional pilot reliability plan; not the main-study reliability sample','status':'Selection frozen before new repeat scores; execution requires final scoring configuration','inputs_sha256':sha(raw),'script_sha256':sha(Path(__file__)),'seed':13,'fraction':0.1,'selection_unit':'question-by-arm response record; shared questions remain clustered across arms','strata':['pilot_stratum','task','arm'],'selection_policy':'Largest-remainder proportional allocation to 10 percent of the full frame, deterministic hash tie breaks, then lowest SHA256 ranks within strata; no scores, correctness or parsing status used','allocation':allocation,'population_records':2700,'base_records':270,'additional_repeats':540,'total_evaluations':810,'max_model_calls':4050,'prompt_revision':None,'baseline_reuse':'Reuse baseline only after exact inputs, prompts, model digest, packages and settings match; otherwise score a fresh baseline','limitations':['No final scoring configuration selected','This is a pilot frame; select 10 percent again from the frozen main-study frame','Do not treat arm records sharing a question as independent for uncertainty estimation','Point estimates alone are insufficient for the final reliability report; prespecify question-cluster uncertainty intervals'],'evaluations':evaluations}
    a.output.mkdir(parents=True);save(a.output/'plan.json',result)
    print(json.dumps({k:result[k] for k in ['base_records','additional_repeats','total_evaluations','max_model_calls']}))


def analyse(a):
    plan=load(a.plan);summary=load(a.summary);expected={r['fixture_case']:r for r in plan['evaluations']};rs=summary['results'];by={r['case']:r for r in rs}
    if len(by)!=len(rs) or set(by)!=set(expected):raise ValueError('Run cases differ from plan')
    for name,row in by.items():
        for key in ['arm','dataset','question_id']:
            if row[key]!=expected[name][key]:raise ValueError('Metadata mismatch')
    repeat_groups=defaultdict(dict)
    for name,item in expected.items():
        target=item.get('repeat_of') or name;occasion=item.get('repeat_number',0)
        if occasion in repeat_groups[target]:raise ValueError('Duplicate repeat number')
        repeat_groups[target][occasion]=name
    groups={key:g for key,g in repeat_groups.items() if len(g)>1}
    report={}
    for metric in ['faithfulness','context_recall','decisive_support']:
        complete=[];pairs={str(pair):[] for pair in itertools.combinations([0,1,2],2)};statuses=Counter();missing=[]
        for target,g in sorted(groups.items()):
            vals={}
            for occasion in [0,1,2]:
                if occasion not in g:missing.append({'target':target,'occasion':occasion,'reason':'occasion_absent'});continue
                m=by[g[occasion]]['metrics'][metric];statuses[m['status']]+=1;v=m['value']
                if m['status']!='completed':missing.append({'target':target,'occasion':occasion,'reason':m['status']});continue
                if metric=='decisive_support':
                    if type(v.get('supported')) is not bool:raise ValueError('Nonboolean support')
                    v=int(v['supported'])
                if not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1:raise ValueError('Invalid score')
                vals[occasion]=v
            if set(vals)=={0,1,2}:complete.append([vals[i] for i in range(3)])
            for pair in itertools.combinations([0,1,2],2):
                if all(i in vals for i in pair):pairs[str(pair)].append([vals[i] for i in pair])
        pair_report={}
        for pair,values in pairs.items():
            x=[r[0] for r in values];y=[r[1] for r in values];entry={'pairs':len(values),'mean_absolute_difference':sum(abs(a-b) for a,b in values)/len(values) if values else None,'exact_agreement':sum(abs(a-b)<1e-12 for a,b in values)/len(values) if values else None}
            if metric=='faithfulness':entry['threshold_agreement']=binary_agreement([v>=a.faithfulness_threshold for v in x],[v>=a.faithfulness_threshold for v in y])
            elif metric=='decisive_support':entry['binary_agreement']=binary_agreement(x,y)
            pair_report[pair]=entry
        report[metric]={'targets_with_three_available_scores':len(complete),'statuses':dict(statuses),'missing_or_inapplicable':missing,'ICC_2_1':icc21(complete) if metric!='decisive_support' else None,'pairwise_occasions':pair_report}
    result={'scope':'Repeated-score point estimates on the supplied plan; repeatability does not establish validity','plan_sha256':sha(a.plan),'summary_sha256':sha(a.summary),'script_sha256':sha(Path(__file__)),'repeated_targets':len(groups),'faithfulness_threshold':a.faithfulness_threshold,'threshold_status':'Explicit diagnostic argument; not a new protocol freeze','continuous_metrics':['faithfulness','context_recall'],'support_policy':'Binary agreement and kappa; unavailable/inapplicable support excluded with counts','metrics':report,'limitations':['Small diagnostic samples cannot establish population reliability','Confidence intervals and final main-study sampling remain pending','Undefined ICC/kappa retained as null with reasons, not replaced by perfect agreement']}
    a.output.mkdir(parents=True);save(a.output/'report.json',result);print(json.dumps(result))


def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('analyse');p.add_argument('--plan',type=Path,required=True);p.add_argument('--summary',type=Path,required=True);p.add_argument('--faithfulness-threshold',type=float,required=True);p.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists():ap.error('Preserve existing outputs; choose a new directory')
    if a.command=='prepare':prepare(a)
    else:
        if not 0<=a.faithfulness_threshold<=1:ap.error('Threshold outside [0,1]')
        analyse(a)

if __name__=='__main__':main()
