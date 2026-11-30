"""Submit or inspect a prepared judge Batch, preserving receipts against retries."""
import argparse
import hashlib
import json
from pathlib import Path


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    from openai import OpenAI
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['submit', 'status'])
    parser.add_argument('--stage', choices=['1', '2'], default='1')
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.prepared / 'manifest.json').read_text())
    for name, expected in manifest['files_sha256'].items():
        if hashlib.sha256((args.prepared / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Prepared file changed: {name}')
    args.run.mkdir(parents=True, exist_ok=True)
    receipt = args.run / 'receipt.json'
    state = json.loads(receipt.read_text()) if receipt.exists() else {}
    request_name = f'stage{args.stage}_requests.jsonl'
    fingerprint = hashlib.sha256((args.prepared / request_name).read_bytes()).hexdigest()
    if state and state['input_sha256'] != fingerprint:
        raise ValueError('Receipt belongs to different inputs')
    client = OpenAI(base_url='https://api.openai.com/v1', max_retries=0, timeout=60)
    if args.action == 'submit':
        if state.get('submission_attempted'):
            raise ValueError('Submission already attempted. Inspect status or reconcile account batches before any retry.')
        if not state.get('input_file_id'):
            with (args.prepared / request_name).open('rb') as stream:
                uploaded = client.files.create(file=stream, purpose='batch')
            state = {'input_sha256': fingerprint, 'input_file_id': uploaded.id, 'submission_attempted': False}
            save(receipt, state)
        state['submission_attempted'] = True
        save(receipt, state)
        try:
            batch = client.batches.create(input_file_id=state['input_file_id'], endpoint='/v1/chat/completions', completion_window='24h', metadata={'study':'faithful-rag', 'scope':f'pilot-holdout-stage{args.stage}'})
        except Exception as error:
            state['submission_error_type'] = type(error).__name__
            state['submission_error_status'] = getattr(error, 'status_code', None)
            body = getattr(error, 'body', None)
            if isinstance(body, dict):
                detail = body.get('error', body)
                if isinstance(detail, dict):
                    state['submission_error_code'] = detail.get('code')
            save(receipt, state)
            print(json.dumps(state))
            return
        state['batch_id'] = batch.id
        save(receipt, state)
    elif not state.get('batch_id'):
        raise ValueError('No batch ID recorded')
    batch = client.batches.retrieve(state['batch_id'])
    snapshot = batch.model_dump(mode='json')
    save(args.run / 'status.json', snapshot)
    for field, name in [('output_file_id','results.jsonl'), ('error_file_id','errors.jsonl')]:
        identifier = snapshot.get(field)
        target = args.run / name
        if identifier and not target.exists():
            target.write_bytes(client.files.content(identifier).content)
    print(json.dumps({'batch_id': batch.id, 'status': batch.status, 'request_counts': snapshot.get('request_counts'), 'downloaded_results': (args.run / 'results.jsonl').exists()}))


if __name__ == '__main__':
    main()
