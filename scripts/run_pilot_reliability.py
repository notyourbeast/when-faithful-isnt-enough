"""Run the configuration-bound local pilot reliability assessment with durable logs."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from urllib.request import Request,urlopen


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def save(p,obj):
    temp=p.with_suffix('.tmp');temp.write_text(json.dumps(obj,indent=2)+'\n');temp.replace(p)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,required=True);ap.add_argument('--runtime',type=Path,required=True);ap.add_argument('--check-only',action='store_true');a=ap.parse_args()
    source=a.runtime/'source_snapshots/reliability_original_v1';config_path=source/'PILOT_SCORING_CONFIG_v1.json';c=load(config_path);judge=c['primary_judge'];plan_path=a.runtime/'plans/reliability_original_v1.json';plan=load(plan_path);run=a.runtime/'runs/reliability_original_v1';run.mkdir(parents=True,exist_ok=True)
    def status(phase,**kwargs):
        obj={'phase':phase,'time_utc':datetime.now(timezone.utc).isoformat(),'planned_evaluations':len(plan['evaluations']),**kwargs};save(run/'execution_status.json',obj);print(json.dumps(obj),flush=True)
    try:
        if plan['scoring_config_sha256']!=sha(config_path) or c['runner_sha256']!=sha(source/'run_qwen_judge_fixture.py'):raise ValueError('Frozen source/config hash mismatch')
        if sha(a.runtime/'judge-inputs/inputs.jsonl')!=plan['inputs_sha256']:raise ValueError('Runtime input mismatch')
        if plan['prompt_revision']!=c['prompt_revision'] or len(plan['evaluations'])!=810:raise ValueError('Plan mismatch')
        base='http://127.0.0.1:11436'
        with urlopen(base+'/api/tags',timeout=20) as r:model=next(m for m in json.load(r)['models'] if m['name']==judge['model'])
        with urlopen(base+'/api/version',timeout=20) as r:engine=json.load(r)['version']
        with urlopen(Request(base+'/api/show',data=json.dumps({'model':judge['model']}).encode(),headers={'Content-Type':'application/json'}),timeout=20) as r:info=json.load(r)
        norm=lambda s:sorted(tuple(x.split(maxsplit=1)) for x in s.splitlines() if x.strip())
        if model['digest']!=judge['model_digest'] or engine!=judge['ollama_version'] or info['template']!=judge['model_template'] or norm(info['parameters'])!=norm(judge['model_parameters']) or info['details']!=judge['model_details']:raise ValueError('Live model mismatch')
        from importlib.metadata import version
        for name,v in judge['packages'].items():
            if version(name)!=v:raise ValueError('Package mismatch: '+name)
        status('preflight_verified',model_digest=model['digest'],ollama_version=engine)
        if a.check_only:return
        python=str(a.runtime/'judge-runtime/bin/python');env=os.environ.copy();env['TIKTOKEN_CACHE_DIR']=str(a.runtime/'tiktoken');env['RAGAS_DO_NOT_TRACK']='true'
        status('running',prompt_revision=c['prompt_revision'],api_fee_usd=0)
        subprocess.run([python,'-u',str(source/'run_qwen_judge_fixture.py'),'--inputs',str(a.runtime/'judge-inputs'),'--output',str(run/'scoring'),'--selection',str(plan_path),'--max-calls',str(c['reliability']['max_calls']),'--request-timeout',str(judge['request_timeout_seconds']),'--prompt-revision',c['prompt_revision']],env=env,check=True)
        summary=load(run/'scoring/summary.json')
        if len(summary['results'])!=810:raise ValueError('Incomplete scoring summary')
        status('scoring_complete',stage_status_counts=summary['stage_status_counts'])
        if not (run/'analysis/report.json').exists():
            subprocess.run([python,str(source/'judge_reliability.py'),'analyse','--plan',str(plan_path),'--summary',str(run/'scoring/summary.json'),'--faithfulness-threshold',str(c['reliability']['diagnostic_faithfulness_threshold']),'--output',str(run/'analysis')],env=env,check=True)
        status('complete_pending_review',stage_status_counts=summary['stage_status_counts'])
    except Exception as error:
        status('execution_error',error_type=type(error).__name__,error=str(error));raise
    finally:
        if not a.check_only:
            dest=a.project/'outputs/judging/reliability_original_v1_execution'
            for file in run.rglob('*'):
                if file.is_file() and file.name!='.lock':
                    target=dest/file.relative_to(run);target.parent.mkdir(parents=True,exist_ok=True);temp=target.with_name(target.name+'.sync-tmp');shutil.copyfile(file,temp);temp.replace(target)

if __name__=='__main__':main()
