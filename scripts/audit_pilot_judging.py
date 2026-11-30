"""Audit completed pilot judging and preserved interrupted/retried attempts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();r=a.run/'scoring';s=load(r/'summary.json');m=load(r/'manifest.json');selected={x['fixture_case']:x for x in load(r/'selected_inputs.json')};results={x['case']:x for x in s['results']}
    if a.output.exists():raise ValueError('Preserve existing audit')
    if set(selected)!=set(results) or len(results)!=2430 or len(s['results'])!=2430:raise ValueError('Unexpected case coverage')
    allowed_hashes=set();runtime_provenance={}
    normalize=lambda c:{**c,'model_parameters':sorted(tuple(x.split(maxsplit=1)) for x in c['model_parameters'].splitlines() if x.strip())}
    for path in sorted(r.glob('runtime_*.json')):
        cfg=load(path)['configuration'];h=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
        if path.stem!='runtime_'+h or normalize(cfg)!=normalize(m):raise ValueError('Runtime configuration changed beyond parameter display order')
        allowed_hashes.add(h);runtime_provenance[h]=sha(path)
    if not allowed_hashes:raise ValueError('No saved runtime manifests')
    calls={int(p.stem):load(p) for p in sorted((r/'calls').glob('*.json'))};used=[];counts=Counter();flags=[];exceptions=[]
    for case,row in results.items():
        for k in ['arm','dataset','question_id','parsed']:
            if row[k]!=selected[case][k]:raise ValueError('Metadata drift')
        for metric,entry in row['metrics'].items():
            counts[metric+':'+entry['status']]+=1
            if entry['status']!='completed':
                if entry['value'] is not None:raise ValueError('Unavailable measurement not null')
                if entry['status'] in ['failed','missing']:exceptions.append({'case':case,'metric':metric,'status':entry['status'],'reason':entry.get('reason'),'error_type':entry.get('error_type')})
                continue
            if entry['configuration_sha256'] not in allowed_hashes:raise ValueError('Configuration mismatch')
            ids=entry['call_ids'];used.extend(ids);cs=[calls[i] for i in ids]
            if not cs:raise ValueError('Completed stage without raw calls')
            for c in cs:
                if c['fixture_case']!=case or c['stage']!=metric or c['configuration_sha256']!=entry['configuration_sha256'] or c.get('http_status')!=200 or c['response']['model']!=m['model']:raise ValueError('Raw call provenance mismatch')
                if any(x['finish_reason']!='stop' for x in c['response']['choices']):raise ValueError('Incomplete completed response')
            if metric in ['faithfulness','context_recall']:
                parsed=[c['parsed'] for c in cs]
                if metric=='faithfulness':
                    if len(parsed)!=2:raise ValueError('Wrong faithfulness stages')
                    before=parsed[0]['statements'];after=[x['statement'] for x in parsed[1]['statements']]
                    if before!=after:flags.append({'case':case,'extracted':before,'judged':after})
                    votes=[x['verdict'] for x in parsed[1]['statements']]
                else:
                    if len(parsed)!=1:raise ValueError('Wrong recall stages')
                    votes=[x['attributed'] for x in parsed[0]['classifications']]
                if not votes or any(type(v) is not int or v not in [0,1] for v in votes) or abs(sum(votes)/len(votes)-entry['value'])>1e-12:raise ValueError('Score mismatch')
                counts['continuous_scores_recomputed']+=1
            else:
                if json.loads(cs[-1]['response']['choices'][0]['message']['content'])!=entry['value']:raise ValueError('Claim/support JSON mismatch')
        support=row['metrics']['decisive_support'];claim=row['metrics'].get('claim')
        if selected[case]['parsed']['status']!='answer':
            if support['status']!='inapplicable' or claim is not None:raise ValueError('Non-answer support eligibility mismatch')
        elif claim['status']=='completed' and claim['value']['can_construct'] is False:
            if support['status']!='missing' or support['reason']!='claim_not_constructed':raise ValueError('Unconstructed claim not preserved missing')
    if len(used)!=len(set(used)):raise ValueError('Raw call reused by multiple measurements')
    historical=[];used_set=set(used)
    for i,c in calls.items():
        if i not in used_set:historical.append({'call_id':i,'case':c['fixture_case'],'stage':c['stage'],'status':c.get('status'),'http_status':c.get('http_status')})
    recovery=a.run/'recovery_20261129';prior=load(recovery/'summary_before_retry.json');hashes=load(recovery/'completed_measurement_hashes.json')
    if not all(sha(a.run/name)==h for name,h in hashes.items()):raise ValueError('Previously completed measurement changed')
    before={x['case']:x for x in prior['results']};changes=[]
    for case,row in results.items():
        for metric,entry in row['metrics'].items():
            old=before[case]['metrics'][metric]
            if old['status']!=entry['status']:changes.append({'case':case,'metric':metric,'before':old['status'],'after':entry['status']})
    report={'scope':'Technical provenance/score audit of 2430 distinct pilot completions; not semantic validation','records':len(results),'counts':dict(counts),'runtime_configuration_hashes':runtime_provenance,'runtime_comparison':'All fields identical after normalising Ollama parameter display order; different serialization hashes retained','raw_call_files':len(calls),'current_completed_measurement_calls':len(used),'calls_not_used_by_current_completed_measurements':historical,'statement_alignment_flags':flags,'remaining_exceptions':exceptions,'prior_completed_files_unchanged':len(hashes),'recovery_changes':changes,'provenance':{'summary_sha256':sha(r/'summary.json'),'manifest_sha256':sha(r/'manifest.json'),'pre_retry_summary_sha256':sha(recovery/'summary_before_retry.json'),'script_sha256':sha(Path(__file__))},'limitations':['Historical calls remain distinct from current measurement call IDs','Scores are as reported; wording-drift candidates are flagged without silent correction','Semantic errors and Maybe interpretation remain documented pilot limitations']}
    a.output.mkdir(parents=True);(a.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ['calls_not_used_by_current_completed_measurements','statement_alignment_flags','remaining_exceptions']}));print('Wording flags:',len(flags),'Remaining exceptions:',len(exceptions))

if __name__=='__main__':main()
