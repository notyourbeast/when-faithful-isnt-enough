"""Preserve source-bound assistant diagnostic notes and raw judge evidence."""
import argparse
import hashlib
import json
from pathlib import Path


def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prepared',type=Path,required=True)
    ap.add_argument('--holdout',type=Path,required=True)
    ap.add_argument('--notes',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();p=a.prepared;report=load(p/'reconciled_v2/report.json');selected=load(p/'selected_inputs.json');notes=load(a.notes)
    affected={r['case'] for v in report['agreement'].values() for m in v.values() for r in m['disagreements']+m['status_differences']}
    if set(notes)!=affected:raise ValueError('Notes must cover exactly the cases with disagreement or missingness')
    raw={r['custom_id']:r for st in ['stage1','stage2'] for r in map(json.loads,(p/'execution'/st/'results.jsonl').read_text().splitlines())}
    records=[]
    for case in sorted(affected):
        item={'case':case,'source_input':selected[case],'source_input_sha256':hashlib.sha256(json.dumps(selected[case],sort_keys=True).encode()).hexdigest(),'diagnostic_category':notes[case][0],'assistant_observation':notes[case][1],'independent_expert_label':None,'judges':{}}
        for variant in ['original','grounding_v2']:
            root=a.holdout/variant;q=next(r for r in load(root/'summary.json')['results'] if r['case']==case)
            calls={i for m in q['metrics'].values() if isinstance(m,dict) for i in m.get('call_ids',[])}
            item['judges'][variant]={'qwen_summary':q,'qwen_calls':[load(root/'calls'/f'{i:04d}.json') for i in sorted(calls)],'openai_calls':[r for key,r in raw.items() if key.startswith(f'{variant}:{case}:')]}
        records.append(item)
    if a.output.exists():raise ValueError('Preserve existing review')
    a.output.mkdir(parents=True)
    result={'scope':'Assistant source-bound diagnostic triage of every case with cross-judge score/status disagreement; includes shared errors noticed during review. Not independent expert annotation, exhaustive per-statement adjudication or an error-rate estimate.','records_reviewed':len(records),'comparison_report_sha256':sha(p/'reconciled_v2/report.json'),'notes_sha256':sha(a.notes),'script_sha256':sha(Path(__file__)),'raw_scores_modified':False,'independent_labels_filled':False,'decision':'No overall prompt/model winner established. Retain raw outputs and missingness. Resolve claim construction, Maybe semantics, reference granularity, source attribution and scope before freeze.','remaining':['Detailed adjudication of disputed statements and unresolved interpretation cases','Planned repeated-scoring reliability assessment','Explicit scoring configuration and main-study comparison budget','Protocol freeze after pilot analysis and power simulation'],'records':records}
    (a.output/'review.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'reviewed_cases':len(records),'independent_labels_filled':False,'raw_scores_modified':False}))

if __name__=='__main__':main()
