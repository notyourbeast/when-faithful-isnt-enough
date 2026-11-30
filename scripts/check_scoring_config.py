"""Check pilot scoring configuration against runner, sample and installed packages."""
import os
os.environ.setdefault('RAGAS_DO_NOT_TRACK','true')
import argparse
import hashlib
from importlib.metadata import version
import inspect
import json
from pathlib import Path


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,required=True)
    ap.add_argument('--config',type=Path,required=True)
    ap.add_argument('--plan',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True)
    a=ap.parse_args();c=json.loads(a.config.read_text());p=json.loads(a.plan.read_text());checks={}
    checks['sample_config_binding']=p['scoring_config_sha256']==sha(a.config)
    checks['runner_hash']=c['runner_sha256']==sha(a.project/'scripts/run_qwen_judge_fixture.py')
    checks['original_prompt_baseline']=c['prompt_revision']==p['prompt_revision']=='original'
    checks['input_binding']=c['inputs_sha256']==p['inputs_sha256']
    checks['evaluation_count']=len(p['evaluations'])==c['reliability']['total_evaluations_with_fresh_baseline']
    checks['source_manifest']=c['source_manifest_sha256']==sha(a.project/'outputs/judging/qwen_holdout_v1/original/manifest.json')
    checks['sample_selection']=c['sample_plan_sha256']==sha(a.project/'outputs/judging/reliability_pilot_v1/plan.json')
    for name,expected in c['primary_judge']['packages'].items():checks['package_'+name]=version(name)==expected
    from ragas.metrics.collections import Faithfulness,ContextRecall
    for name,metric in [('faithfulness',Faithfulness),('context_recall',ContextRecall)]:
        module=Path(inspect.getfile(metric))
        checks[name+'_module']=sha(module)==c['primary_judge'][name+'_module_sha256']
        checks[name+'_prompts']=sha(module.parent/'util.py')==c['primary_judge'][name+'_prompts_sha256']
    report={'checks':checks,'passed':all(checks.values()),'runtime_checks_pending':['Live Ollama version, alias digest, template and parameters must match before inference'],'inference_started':False}
    if a.report.exists():raise ValueError('Preserve existing validation report')
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    if not report['passed']:raise SystemExit(1)

if __name__=='__main__':main()
