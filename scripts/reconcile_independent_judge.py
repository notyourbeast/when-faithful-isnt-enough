"""Validate the paired independent judge Batch and report descriptive agreement."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def load(p):
    return json.loads(p.read_text())


def rows(p):
    return [json.loads(s) for s in p.read_text().splitlines()]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prepared',type=Path,required=True)
    ap.add_argument('--holdout',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();p=a.prepared;e=p/'execution'
    if a.output.exists():raise ValueError('Preserve existing report; choose a new output')
    for name,h in load(p/'manifest.json')['files_sha256'].items():
        if sha(p/name)!=h:raise ValueError('Prepared input hash mismatch')
    selected=load(p/'selected_inputs.json');values={};issues=[];checks=Counter();provenance={}
    for stage,requestpath in [('stage1',p/'stage1_requests.jsonl'),('stage2',e/'stage2_prepared/stage2_requests.jsonl')]:
        requests={r['custom_id']:r for r in rows(requestpath)}
        resultpath=e/stage/'results.jsonl';returned=rows(resultpath)
        ids=[r['custom_id'] for r in returned]
        if len(ids)!=len(set(ids)) or set(ids)!=set(requests):raise ValueError('Result IDs differ from submitted requests')
        provenance[stage]={'requests_sha256':sha(requestpath),'results_sha256':sha(resultpath)}
        for r in returned:
            identifier=r['custom_id'];response=r.get('response') or {};b=response.get('body') or {};checks['responses']+=1
            try:
                if response.get('status_code')!=200 or b.get('model')!='gpt-4.1-mini-2025-04-14':raise ValueError('HTTP or model mismatch')
                ch=b['choices'][0]
                if ch['finish_reason']!='stop' or ch['message'].get('refusal'):raise ValueError('Incomplete or refused')
                v=json.loads(ch['message']['content']);kind=identifier.split(':')[-1]
                if not isinstance(v,dict):raise ValueError('Object expected')
                if kind=='statement_generation':
                    if not isinstance(v.get('statements'),list) or any(not isinstance(s,str) or not s.strip() for s in v['statements']):raise ValueError('Invalid statements')
                elif kind in ['context_recall','faithfulness_nli']:
                    field,key=('classifications','attributed') if kind=='context_recall' else ('statements','verdict')
                    if not isinstance(v.get(field),list) or not v[field]:raise ValueError('Empty or invalid verdict list')
                    for item in v[field]:
                        if not isinstance(item,dict) or type(item.get(key)) is not int or item[key] not in [0,1] or not isinstance(item.get('statement'),str) or not isinstance(item.get('reason'),str):raise ValueError('Invalid verdict item')
                    checks[kind+'_binary_judgments']+=len(v[field])
                elif kind=='claim':
                    if type(v.get('can_construct')) is not bool or not isinstance(v.get('reason'),str):raise ValueError('Invalid claim metadata')
                    if v['can_construct'] and (not isinstance(v.get('claim'),str) or not v['claim'].strip()):raise ValueError('Empty claim')
                elif kind=='decisive_support':
                    if type(v.get('supported')) is not bool or not isinstance(v.get('reason'),str):raise ValueError('Invalid support')
                else:raise ValueError('Unknown stage')
                values[identifier]=v;checks['valid_responses']+=1
            except (ValueError,KeyError,TypeError,IndexError) as ex:issues.append({'id':identifier,'reason':str(ex)})
    results={};alignment=[];dependencies=load(e/'stage2_prepared/dependencies.json')
    req2={r['custom_id']:r for r in rows(e/'stage2_prepared/stage2_requests.jsonl')}
    for target,source in dependencies.items():
        if source not in values or target not in values:continue
        variant,case,kind=target.split(':');user=[m['content'] for m in req2[target]['body']['messages'] if m['role']=='user']
        if len(user)!=1:raise ValueError('Unexpected messages')
        if kind=='decisive_support' and json.loads(user[0])!={'claim':values[source]['claim'],'context':selected[case]['context']}:raise ValueError('Support dependency mismatch')
        if kind=='faithfulness_nli':
            before=values[source]['statements'];after=[r['statement'] for r in values[target]['statements']]
            if before!=after:alignment.append({'id':target,'extracted':before,'verified':after})
        checks['dependencies_checked']+=1
    agreement={}
    for variant in ['original','grounding_v2']:
        if sha(a.holdout/variant/'summary.json') != load(p/'manifest.json')['source_summary_sha256'][variant]:raise ValueError('Qwen source summary changed')
        qinputs={r['fixture_case']:r for r in load(a.holdout/variant/'selected_inputs.json')}
        if qinputs != selected:raise ValueError('Qwen and independent judge inputs differ')
        q={r['case']:r for r in load(a.holdout/variant/'summary.json')['results']};report=[]
        if set(q)!=set(selected):raise ValueError('Holdout case mismatch')
        for case,source in sorted(selected.items()):
            prefix=f'{variant}:{case}:';metrics={}
            for metric,kind,field,key in [('faithfulness','faithfulness_nli','statements','verdict'),('context_recall','context_recall','classifications','attributed')]:
                v=values.get(prefix+kind)
                metrics[metric]={'status':'completed' if v else 'missing','value':sum(r[key] for r in v[field])/len(v[field]) if v else None}
            support=values.get(prefix+'decisive_support');claim=values.get(prefix+'claim')
            metrics['decisive_support']={'status':'inapplicable' if source['parsed']['status']!='answer' else 'completed' if support else 'missing','value':support}
            metrics['claim']={'status':'completed','value':claim} if claim else None
            results[prefix[:-1]]={'case':case,'variant':variant,'metrics':metrics}
            for metric in ['faithfulness','context_recall','decisive_support']:
                old=q[case]['metrics'][metric];new=metrics[metric]
                ov=old['value'];nv=new['value']
                if metric=='decisive_support':ov=ov['supported'] if ov else None;nv=nv['supported'] if nv else None
                report.append({'case':case,'metric':metric,'qwen_status':old['status'],'openai_status':new['status'],'qwen':ov,'openai':nv})
        agreement[variant]={}
        for metric in ['faithfulness','context_recall','decisive_support']:
            allrows=[r for r in report if r['metric']==metric];paired=[r for r in allrows if r['qwen_status']==r['openai_status']=='completed'];diff=[r for r in paired if abs(r['qwen']-r['openai'])>1e-12]
            agreement[variant][metric]={'paired_available':len(paired),'equal':len(paired)-len(diff),'different':len(diff),'mean_absolute_difference':sum(abs(r['qwen']-r['openai']) for r in paired)/len(paired) if paired else None,'status_differences':[r for r in allrows if r['qwen_status']!=r['openai_status']],'disagreements':diff}
    a.output.mkdir(parents=True)
    result={'scope':'Descriptive agreement on 30 frozen pilot records under both prompts; independent model scores are not ground truth','checks':dict(checks),'validation_issues':issues,'statement_alignment_flags':alignment,'agreement':agreement,'provenance':provenance,'script_sha256':sha(Path(__file__)),'remaining':['Source-bound semantic review of disagreements','Final reliability sample','Scoring configuration and protocol decision']}
    (a.output/'report.json').write_text(json.dumps(result,indent=2)+'\n');(a.output/'scores.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({'checks':dict(checks),'validation_issues':len(issues),'statement_alignment_flags':len(alignment),'agreement':{v:{m:{k:x for k,x in z.items() if k not in ['disagreements','status_differences']} for m,z in d.items()} for v,d in agreement.items()}}))


if __name__=='__main__':main()
