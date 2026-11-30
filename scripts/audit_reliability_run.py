"""Audit fresh repeat calls, score provenance and clustered bootstrap behaviour."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
from judge_reliability import icc21,binary_agreement


def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fingerprint(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path,required=True);ap.add_argument('--plan',type=Path,required=True);ap.add_argument('--config',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise ValueError('Preserve previous audit')
    r=a.run/'scoring';plan=load(a.plan);config=load(a.config);summary=load(r/'summary.json');manifest=load(r/'manifest.json');analysis=load(a.run/'analysis/report.json')
    if plan['scoring_config_sha256']!=sha(a.config) or manifest['runner_sha256']!=config['runner_sha256'] or analysis['summary_sha256']!=sha(r/'summary.json') or analysis['plan_sha256']!=sha(a.plan):raise ValueError('Provenance mismatch')
    runtime_hash=fingerprint(manifest)
    # Runner uses default ensure_ascii=True in its configuration hash.
    runtime_hash=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    selected={x['fixture_case']:x for x in load(r/'selected_inputs.json')};result={x['case']:x for x in summary['results']};expected={x['fixture_case'] for x in plan['evaluations']}
    if len(result)!=810 or set(result)!=expected or set(selected)!=expected:raise ValueError('Evaluation IDs mismatch')
    calls={int(p.stem):load(p) for p in sorted((r/'calls').glob('*.json'))};used=[];ids=[];checks=Counter();groups=defaultdict(dict);missing=[];timestamps=[];alignment=[]
    raw_call_hashes={p.name:sha(p) for p in sorted((r/'calls').glob('*.json'))}
    for item in plan['evaluations']:
        case=item['fixture_case'];target=item.get('repeat_of') or case;occasion=item.get('repeat_number',0);row=result[case];source=selected[case];groups[target][occasion]=case
        for key in ['arm','dataset','question_id','parsed']:
            if row[key]!=source[key]:raise ValueError('Row metadata mismatch')
        for metric,m in row['metrics'].items():
            checks['stage_'+m['status']]+=1
            if m['status']=='missing':missing.append({'case':case,'metric':metric,'reason':m.get('reason')})
            if m['status']!='completed':continue
            if m['configuration_sha256']!=runtime_hash:raise ValueError('Stage config mismatch')
            callids=m['call_ids'];used.extend(callids);cs=[calls[i] for i in callids]
            if not cs:raise ValueError('Completed measurement has no fresh call')
            for c in cs:
                if c['fixture_case']!=case or c['stage']!=metric or c['configuration_sha256']!=runtime_hash or c.get('http_status')!=200:raise ValueError('Call provenance/status mismatch')
                if c['response']['model']!=config['primary_judge']['model']:raise ValueError('Response model mismatch')
                if any(x['finish_reason']!='stop' for x in c['response']['choices']):raise ValueError('Truncated response')
                ids.append(c['response']['id']);timestamps.append(datetime.fromisoformat(c['started_utc']));checks['fresh_call_records']+=1
            if metric in ['faithfulness','context_recall']:
                parsed=[c['parsed'] for c in cs]
                if metric=='faithfulness':
                    if len(parsed)!=2:raise ValueError('Faithfulness call count')
                    before=parsed[0]['statements'];after=[x['statement'] for x in parsed[1]['statements']]
                    if before!=after:alignment.append({'case':case,'extracted':before,'verified':after})
                    votes=[x['verdict'] for x in parsed[1]['statements']]
                else:
                    if len(parsed)!=1:raise ValueError('Recall call count')
                    votes=[x['attributed'] for x in parsed[0]['classifications']]
                if not votes or any(type(v) is not int or v not in [0,1] for v in votes) or abs(sum(votes)/len(votes)-m['value'])>1e-12:raise ValueError('Score recomputation mismatch')
                checks['continuous_scores_recomputed']+=1
            elif metric in ['claim','decisive_support']:
                if json.loads(cs[-1]['response']['choices'][0]['message']['content'])!=m['value']:raise ValueError('Structured result mismatch')
    if len(used)!=len(set(used)) or set(used)!=set(calls):raise ValueError('Reused or unreferenced call IDs')
    repeated=[];request_comparisons=0;identical_response_texts=0
    for target,g in groups.items():
        if set(g)!={0,1,2}:raise ValueError('Missing scoring occasion')
        sources=[]
        for i in range(3):sources.append({k:v for k,v in selected[g[i]].items() if k not in ['fixture_case','repeat_of','repeat_number']})
        if not sources[0]==sources[1]==sources[2]:raise ValueError('Repeat input drift')
        for metric in result[g[0]]['metrics']:
            ms=[result[g[i]]['metrics'][metric] for i in range(3)]
            if len({m['status'] for m in ms})!=1:raise ValueError('Status changed across repeats')
            if ms[0]['status']!='completed':continue
            csets=[[calls[j] for j in m['call_ids']] for m in ms]
            if not len(csets[0])==len(csets[1])==len(csets[2]):raise ValueError('Call count changed')
            for pos in range(len(csets[0])):
                cs=[x[pos] for x in csets]
                if not cs[0]['request']==cs[1]['request']==cs[2]['request']:raise ValueError('Repeat request drift')
                if not datetime.fromisoformat(cs[0]['started_utc'])<datetime.fromisoformat(cs[1]['started_utc'])<datetime.fromisoformat(cs[2]['started_utc']):raise ValueError('Nonsequential repeat timestamps')
                request_comparisons+=1
                if len({c['response']['choices'][0]['message']['content'] for c in cs})==1:identical_response_texts+=1
        repeated.append(target)
    # Resample question clusters, retaining arm records and all three occasions together.
    clusters=defaultdict(list);strata=defaultdict(list)
    for target,g in groups.items():
        src=selected[g[0]];key=(src['dataset'],src['question_id']);clusters[key].append(target)
    for key,targets in clusters.items():
        src=selected[groups[targets[0]][0]];strata[(src['pilot_stratum'],src['task'])].append(key)
    rng=random.Random(13);bootstrap=defaultdict(list);undefined=Counter()
    for _ in range(2000):
        sampled=[key for _,keys in sorted(strata.items()) for key in rng.choices(sorted(keys),k=len(keys))];targets=[t for key in sampled for t in clusters[key]]
        for metric in ['faithfulness','context_recall','decisive_support']:
            matrix=[]
            for t in targets:
                ms=[result[groups[t][i]]['metrics'][metric] for i in range(3)]
                if all(m['status']=='completed' for m in ms):matrix.append([int(m['value']['supported']) if metric=='decisive_support' else m['value'] for m in ms])
            value=binary_agreement([x[0] for x in matrix],[x[1] for x in matrix])['kappa'] if metric=='decisive_support' else icc21(matrix)['value']
            if value is None:undefined[metric]+=1
            else:bootstrap[metric].append(value)
    intervals={}
    for metric in ['faithfulness','context_recall','decisive_support']:
        vs=sorted(bootstrap[metric]);intervals[metric]={'valid_replicates':len(vs),'undefined_replicates':undefined[metric],'percentile_2_5':vs[int(.025*(len(vs)-1))] if vs else None,'percentile_97_5':vs[int(.975*(len(vs)-1))] if vs else None,'boundary_degenerate':bool(vs) and max(vs)-min(vs)<1e-12,'interpretation':'Diagnostic bootstrap only. Identical observed repeats yield a boundary-degenerate interval, not evidence that unseen disagreement probability is zero.'}
    out={'scope':'Audit of fixed-seed local pilot repeatability, not semantic validity or main-study reliability','checks':dict(checks),'evaluations':len(result),'repeated_targets':len(groups),'unique_question_clusters':len(clusters),'unique_call_ids':len(set(used)),'unique_response_ids':len(set(ids)),'request_triplets_compared':request_comparisons,'identical_response_text_triplets':identical_response_texts,'fresh_call_evidence':'Separate recorded HTTP request/response pairs, disjoint call IDs and increasing timestamps. Does not establish independence from unobserved server-side caching.','statement_alignment_flags':alignment,'missing_measurements':missing,'missing_support_explanation':'reliability_013 and both repeats: claim conversion declined because the final answer describes fermentation production rather than the question about elevated itaconic-acid levels; preserved as missing.','bootstrap':{'replicates':2000,'seed':13,'unit':'dataset-question cluster retaining all sampled arms and scoring occasions','strata':['pilot_stratum','task'],'status':'Exploratory diagnostic method added after point estimates; no confirmatory coverage claim','metrics':intervals},'provenance':{'plan_sha256':sha(a.plan),'config_sha256':sha(a.config),'summary_sha256':sha(r/'summary.json'),'analysis_sha256':sha(a.run/'analysis/report.json'),'script_sha256':sha(Path(__file__))},'remaining':['Final main-study scoring and missingness decisions','Reliability inference plan that acknowledges deterministic boundary behaviour','Main-study protocol/power simulation and preregistration'],'raw_call_file_hashes':raw_call_hashes}
    a.output.mkdir(parents=True);(a.output/'audit.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ['raw_call_file_hashes','statement_alignment_flags']}));print('Statement alignment flags:',len(alignment))

if __name__=='__main__':main()
