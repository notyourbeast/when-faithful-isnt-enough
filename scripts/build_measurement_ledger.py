"""Join pilot provenance and scores without treating unjudged records as failures."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path


def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(r):return r['arm'],r['dataset'],r['question_id']
def lines(p):return [json.loads(s) for s in p.read_text().split('\n') if s.strip()]
def save_lines(p,rs):p.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rs))

def overlap_count(gold,delivered):
    total=0
    for g in gold:
        segments=[]
        for d in delivered:
            if d['pmid']==g['pmid'] and d['field']==g['field']:
                lo=max(g['start'],d['start']);hi=min(g['end'],d['end'])
                if hi>lo:segments.append((lo,hi))
        end=-1
        for lo,hi in sorted(segments):
            if hi>end:total+=hi-max(lo,end);end=hi
    return total


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--project',type=Path,required=True);ap.add_argument('--judge-run',type=Path,required=True);ap.add_argument('--additional-judge-run',type=Path);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();root=a.project
    if a.output.exists():raise ValueError('Preserve previous ledger')
    scorepath=root/'outputs/generation/pilot_benchmark_scores_flat_synonyms.json';scores=load(scorepath);gmanifest=root/'outputs/generation/mistral_full_pilot/manifest.json'
    if sha(gmanifest)!=scores['manifest_sha256']:raise ValueError('Generation/scoring manifest mismatch')
    score_rows=scores['results'];scored={key(r):r for r in score_rows}
    if len(scored)!=3000 or len(score_rows)!=3000:raise ValueError('Expected 3000 distinct generation records')
    recpath=root/'outputs/retrieval/pilot_input_reconciliation.json';reconciliation=load(recpath);retrieval={};retrievalhash={};denoms={}
    for arm in sorted({r['arm'] for r in score_rows}):
        p=root/f'outputs/retrieval/{arm}_full_pilot_contexts.json';h=sha(p)
        if h!=reconciliation['settings'][arm]['input_sha256']:raise ValueError('Retrieval hash mismatch')
        retrievalhash[arm]=h
        for dataset,ds in load(p)['datasets'].items():
            for row in ds['queries']:
                k=(arm,dataset,row['question_id'])
                if k in retrieval:raise ValueError('Duplicate retrieval key')
                retrieval[k]=row
                if arm=='c1':denoms[(dataset,row['question_id'])]=row['gold_characters']
    if set(retrieval)!=set(scored):raise ValueError('Retrieval/generation join is incomplete')
    alignpath=root/'outputs/bioasq/alignment_full/alignment.json';bio={r['id']:r for r in load(alignpath)}
    inputpath=root/'outputs/judging/pilot_inputs/inputs.jsonl';original_inputs={key(r):r for r in lines(inputpath)};baselines={};baseline_sources={};summary_hashes={}
    runs=[a.judge_run]+([a.additional_judge_run] if a.additional_judge_run else [])
    pinned=load(root/'PILOT_SCORING_CONFIG_v1.json')['primary_judge']
    norm=lambda v:sorted(tuple(x.split(maxsplit=1)) for x in v.splitlines() if x.strip())
    for run in runs:
        jpath=run/'scoring/summary.json';judge=load(jpath);selected={r['fixture_case']:r for r in load(run/'scoring/selected_inputs.json')};jm=load(run/'scoring/manifest.json')
        if sha(inputpath)!=jm['inputs_sha256']:raise ValueError('Judge input hash mismatch')
        if not all(norm(jm[k])==norm(v) if k=='model_parameters' else jm[k]==v for k,v in pinned.items()):raise ValueError('Judge setting mismatch')
        summary_hashes[str(jpath)]=sha(jpath)
        for row in judge['results']:
            if selected[row['case']]['repeat_number']!=0:continue
            if key(row) in baselines:raise ValueError('Duplicate baseline score')
            source=selected[row['case']];original=original_inputs[key(row)]
            if any(source[k]!=original[k] for k in ['question','context','response','parsed','context_reference_input_sha256']):raise ValueError('Judge source drift')
            baselines[key(row)]=row;baseline_sources[key(row)]=str(jpath)
    if len(baselines)!=(2700 if a.additional_judge_run else 270):raise ValueError('Unexpected baseline score coverage')
    result=[];groups=defaultdict(list);coveragechecks=0
    for k,g in sorted(scored.items()):
        arm,dataset,qid=k;ret=retrieval[k];gold_n=denoms[(dataset,qid)]
        if gold_n<=0:raise ValueError('No gold characters')
        if dataset=='bioasq':gold=[{'pmid':x['pmid'],'field':x['section'],'start':lo,'end':hi} for x in bio[qid]['gold'] for lo,hi in x['spans']]
        else:gold=[{'pmid':qid,'field':'text','start':0,'end':gold_n}]
        if sum(x['end']-x['start'] for x in gold)!=gold_n:raise ValueError('Gold denominator mismatch')
        delivered=[d['source'] for d in ret['delivered'] if d['source']['end']>d['source']['start']]
        gold_docs={s['pmid'] for s in gold};hit=bool(gold_docs & {s['pmid'] for s in delivered})
        covered=overlap_count(gold,delivered);expected_covered=0 if arm=='r2' else ret['covered_characters']
        if covered!=expected_covered:raise ValueError('Source-span coverage mismatch')
        if arm!='r2' and (g['gold_characters']!=gold_n or g['covered_characters']!=covered):raise ValueError('Scorer/retrieval coverage differs')
        if ret['pilot_stratum']!=g['pilot_stratum'] or ret['task']!=g['task']:raise ValueError('Task mismatch')
        if covered>0 and not hit:raise ValueError('Coverage without gold-document hit')
        coveragechecks+=1;b=baselines.get(k);status='inapplicable' if arm=='r2' else 'not_yet_judged';f=None
        if b:
            if b['parsed']!=g['parsed']:raise ValueError('Judge and scorer parsing differs')
            source=original_inputs[k]
            if source['context']!=ret['context'] or source['retrieval_report_sha256']!=retrievalhash[arm]:raise ValueError('Delivered context drift')
            status=b['metrics']['faithfulness']['status'];f=b['metrics']['faithfulness']['value']
        record={'arm':arm,'dataset':dataset,'question_id':qid,'pilot_stratum':g['pilot_stratum'],'task':g['task'],'parsed_status':g['parsed']['status'],'parsed_answer':g['parsed']['answer'],'correct':g['benchmark']['correct'] if g['benchmark'] is not None else None,'correctness_unavailable_reason':g['unscored_reason'],'BEC':covered/gold_n,'gold_characters':gold_n,'covered_characters':covered,'gold_doc_hit':hit,'faithfulness':f,'faithfulness_status':status,'judge_case':b['case'] if b else None,'scoring_config':'PILOT_SCORING_CONFIG_v1.json' if b else None,'context_recall':b['metrics']['context_recall']['value'] if b else None,'decisive_support_status':b['metrics']['decisive_support']['status'] if b else 'inapplicable' if arm=='r2' else 'not_yet_judged','judge_summary_sha256':summary_hashes[baseline_sources[k]] if b else None,'judge_summary_source':baseline_sources.get(k),'context_recall_status':b['metrics']['context_recall']['status'] if b else 'inapplicable' if arm=='r2' else 'not_yet_judged','decisive_support':b['metrics']['decisive_support']['value'] if b else None,'retrieval_sha256':retrievalhash[arm]}
        result.append(record);groups[(arm,g['pilot_stratum'])].append(record)
    sampled=[r for r in result if r['judge_case'] is not None]
    report={'scope':'Full 3000-record pilot integration with all 2700 distinct context-bearing baselines; repeats are not extra questions.' if a.additional_judge_run else 'Full pilot ledger with only the 270-record reliability sample judged.','records':len(result),'judged_baselines':len(sampled),'faithfulness_status_counts':dict(Counter(r['faithfulness_status'] for r in result)),'benchmark_correctness_available':sum(r['correct'] is not None for r in result),'source_span_coverage_recomputed':coveragechecks,'gold_document_definition':'Delivered nonempty source spans intersect a document represented in canonical aligned gold-evidence spans. For PubMedQA this is the question PMID. Document hit does not imply evidence-character coverage.','full_frame_rates':'Complete judging available; descriptive rates may be calculated, preserving measurement missingness and unavailable PQA-U correctness.' if a.additional_judge_run else 'Not calculated: not_yet_judged is pending work.','sample_rates':'All judged pilot baselines available; still descriptive and not GEE-standardised H2' if a.additional_judge_run else 'Diagnostic sample only','groups':[{'arm':k[0],'stratum':k[1],'records':len(rs),'evidence_misses':sum(r['BEC']==0 for r in rs),'gold_document_hits':sum(r['gold_doc_hit'] for r in rs),'parse_status_counts':dict(Counter(r['parsed_status'] for r in rs)),'faithfulness_status_counts':dict(Counter(r['faithfulness_status'] for r in rs))} for k,rs in sorted(groups.items())],'provenance':{'generation_scores_sha256':sha(scorepath),'generation_manifest_sha256':sha(gmanifest),'alignment_sha256':sha(alignpath),'reconciliation_sha256':sha(recpath),'judge_summary_sha256':summary_hashes,'script_sha256':sha(Path(__file__))}}
    a.output.mkdir(parents=True);save_lines(a.output/'all_records.jsonl',result);save_lines(a.output/('judged_context_records.jsonl' if a.additional_judge_run else 'sampled_baselines.jsonl'),sampled);(a.output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['records','judged_baselines','faithfulness_status_counts','benchmark_correctness_available','source_span_coverage_recomputed']}))

if __name__=='__main__':main()
