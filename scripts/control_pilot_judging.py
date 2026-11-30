"""Pause, resume or inspect the checkpointed local pilot judging job."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import plistlib
import subprocess
import time
from urllib.request import urlopen


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['pause','resume','status']);ap.add_argument('--runtime',type=Path,default=Path.home()/'Library/Application Support/faithful-rag');a=ap.parse_args();runtime=a.runtime;domain=f'gui/{os.getuid()}';label='org.faithful-rag.pilot-completion-original-v1';run=runtime/'runs/pilot_completion_original_v1'
    def inspect_job(name):
        p=subprocess.run(['/bin/launchctl','print',domain+'/'+name],capture_output=True,text=True)
        pid=next((x.strip().split('=',1)[1].strip() for x in p.stdout.splitlines() if x.strip().startswith('pid =')),None)
        return p.returncode==0,pid
    def event(phase,**data):
        obj={'time_utc':datetime.now(timezone.utc).isoformat(),'action':a.action,'phase':phase,**data};run.mkdir(parents=True,exist_ok=True)
        with (run/'control_events.jsonl').open('a') as f:f.write(json.dumps(obj)+'\n')
        print(json.dumps(obj),flush=True)
    registered,pid=inspect_job(label)
    if a.action=='status':
        print(json.dumps({'registered':registered,'pid':pid,'last_execution_status':json.loads((run/'execution_status.json').read_text())}));return
    if a.action=='pause':
        if registered:subprocess.run(['/bin/launchctl','bootout',domain+'/'+label],check=True)
        event('paused',already_stopped=not registered,note='Completed measurement files retained. An interrupted call may need recomputation on resume.');return
    if pid:event('already_running',pid=pid);return
    summary_path=run/'scoring/summary.json'
    if (run/'execution_status.json').exists() and json.loads((run/'execution_status.json').read_text()).get('phase')=='complete_pending_review' and summary_path.exists():
        summary=json.loads(summary_path.read_text())
        if len(summary.get('results',[]))==2430:
            event('already_complete',records=2430,stage_status_counts=summary.get('stage_status_counts'),note='Review failed/missing measurements separately; no redundant full-job launch.');return
    server=plistlib.loads((runtime/'ollama-server.plist').read_bytes())['Label'];loaded,serverpid=inspect_job(server)
    if not loaded:subprocess.run(['/bin/launchctl','bootstrap',domain,str(runtime/'ollama-server.plist')],check=True)
    elif not serverpid:subprocess.run(['/bin/launchctl','kickstart',domain+'/'+server],check=True)
    ready=False
    for _ in range(15):
        try:
            with urlopen('http://127.0.0.1:11436/api/version',timeout=2) as r:json.load(r)
            ready=True;break
        except OSError:time.sleep(1)
    if not ready:raise RuntimeError('Local Ollama server did not become ready; judging not launched')
    metrics={str(p.relative_to(run)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (run/'scoring').glob('pilot_remaining_*/*.json')}
    sent=[]
    for p in sorted((run/'scoring/calls').glob('*.json')):
        c=json.loads(p.read_text())
        if c.get('status')=='sent':sent.append({'file':str(p.relative_to(run)),'case':c['fixture_case'],'stage':c['stage']})
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');checkpoint=run/f'resume_checkpoint_{stamp}.json';checkpoint.write_text(json.dumps({'saved_metric_hashes':metrics,'interrupted_calls':sent},indent=2)+'\n')
    if registered:subprocess.run(['/bin/launchctl','kickstart',domain+'/'+label],check=True)
    else:subprocess.run(['/bin/launchctl','bootstrap',domain,str(runtime/'pilot-completion-original-v1.plist')],check=True)
    event('resume_requested',checkpoint=str(checkpoint),saved_measurements=len(metrics),interrupted_calls=sent)

if __name__=='__main__':main()
