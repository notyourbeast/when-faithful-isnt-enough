"""Descriptive full-pilot rates with labelled and auxiliary strata kept separate."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
from masking_metrics import measure


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--ledger',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise ValueError('Preserve prior rate report')
    rows=[json.loads(s) for s in a.ledger.read_text().split('\n') if s.strip()]
    if len(rows)!=3000 or len({(r['arm'],r['dataset'],r['question_id']) for r in rows})!=3000:raise ValueError('Incomplete or duplicated pilot ledger')
    if any(r['faithfulness_status']=='not_yet_judged' for r in rows):raise ValueError('Judging remains unfinished')
    groups=defaultdict(list)
    for r in rows:groups[(r['arm'],r['pilot_stratum'])].append(r)
    result=[]
    for (arm,stratum),group in sorted(groups.items()):
        if len(group)!=100:raise ValueError('Expected 100 reserved questions per pilot stratum and arm')
        result.append({'arm':arm,'stratum':stratum,'scope':'auxiliary exploratory only; excluded from main power composition' if stratum=='pqa_u' else 'labelled pilot diagnostics; not main-study outcomes','primary':measure(group),'threshold_sensitivities':{str(t):measure(group,t) for t in [.7,.9,1.]},'missing_score_sensitivities':{mode:measure(group,missing=mode) for mode in ['low','high']},'faithfulness_statuses':dict(Counter(r['faithfulness_status'] for r in group)),'context_recall_statuses':dict(Counter(r['context_recall_status'] for r in group)),'support_statuses':dict(Counter(r['decisive_support_status'] for r in group))})
    report={'scope':'Full reserved pilot descriptive rates only; no GEE-standardised estimates, confirmatory tests or chunker ranking','records':len(rows),'distinct_questions':len({(r['dataset'],r['question_id']) for r in rows}),'groups':result,'main_primary_H2_effective_counts':[{ 'arm':arm,'answered_scored_misses':sum(g['primary']['counts']['answered_scored_misses'] for g in result if g['arm']==arm and g['stratum'] in ['bioasq','pqa_l']),'masking_events':sum(g['primary']['counts']['masked'] for g in result if g['arm']==arm and g['stratum'] in ['bioasq','pqa_l'])} for arm in ['c1','c2','c3']],'ledger_sha256':hashlib.sha256(a.ledger.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'calculator_sha256':hashlib.sha256(Path(__file__).with_name('masking_metrics.py').read_bytes()).hexdigest(),'limits':['As-reported original-prompt scores preserve known semantic/wording limitations','PQA-U correctness and M4 are unavailable; auxiliary measurements do not calibrate main-study effects','Exact denominators accompany every rate; zero-denominator estimates are null','Raw M1 is selected on each pipeline own misses and answers; no isolated causal chunking interpretation']}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({'records':len(rows),'H2_effective_counts':report['main_primary_H2_effective_counts']}))

if __name__=='__main__':main()
