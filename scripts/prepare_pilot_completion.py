"""Freeze the remaining context-bearing pilot judging workload."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--project',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();root=a.project
    if a.output.exists():raise ValueError('Preserve previous plan')
    configpath=root/'PILOT_SCORING_CONFIG_v1.json';c=load(configpath);inputs=root/'outputs/judging/pilot_inputs/inputs.jsonl';payload=inputs.read_text();rows=[json.loads(s) for s in payload.split('\n') if s.strip()]
    if sha(inputs)!=c['inputs_sha256']:raise ValueError('Input drift')
    existingpath=root/'outputs/analysis/pilot_measurement_ledger_v1/all_records.jsonl';ledger=[json.loads(s) for s in existingpath.read_text().split('\n') if s.strip()];key=lambda r:(r['arm'],r['dataset'],r['question_id']);completed={key(r) for r in ledger if r['faithfulness_status']=='completed'};pending={key(r) for r in ledger if r['faithfulness_status']=='not_yet_judged'};source={key(r):r for r in rows}
    if len(source)!=2700 or len(completed)!=270 or len(pending)!=2430 or completed&pending or completed|pending!=set(source):raise ValueError('Pilot partition mismatch')
    evaluations=[]
    for i,k in enumerate(sorted(pending),1):
        r=source[k];evaluations.append({'fixture_case':f'pilot_remaining_{i:04d}','arm':r['arm'],'dataset':r['dataset'],'question_id':r['question_id'],'pilot_stratum':r['pilot_stratum'],'task':r['task'],'repeat_of':None,'repeat_number':0})
    a.output.mkdir(parents=True)
    result={'scope':'Complete original-prompt pilot judging only; main-study judging not started','inputs_sha256':sha(inputs),'scoring_config_sha256':sha(configpath),'runner_sha256':c['runner_sha256'],'prior_ledger_sha256':sha(existingpath),'selection':'Every context-bearing pilot record not in the authoritative 270-record reliability baseline ledger. No score-based selection.','prior_baselines':270,'evaluations_to_run':2430,'max_calls':12150,'prompt_revision':'original','exclusion_keys':[list(k) for k in sorted(completed)],'by_arm':dict(Counter(r['arm'] for r in evaluations)),'baseline_role':'Measurement-completion baseline; known semantic limitations preserved and no prompt-superiority claim','preparation_script_sha256':sha(Path(__file__)),'evaluations':evaluations}
    (a.output/'plan.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ['prior_baselines','evaluations_to_run','max_calls','by_arm']}))

if __name__=='__main__':main()
