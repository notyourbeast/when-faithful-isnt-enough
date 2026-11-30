"""Attach annotation-based gold document IDs without changing pilot measurements."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse
import zipfile
from document_components import build_components,component_summary


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())

def pmid(value):
    if not isinstance(value,str):raise ValueError('Document ID must be a string')
    if value.isdigit():return value
    u=urlparse(value)
    if u.hostname not in ['www.ncbi.nlm.nih.gov','ncbi.nlm.nih.gov','pubmed.ncbi.nlm.nih.gov']:raise ValueError('Unsupported gold document host')
    result=u.path.rstrip('/').rsplit('/',1)[-1]
    if not result.isdigit():raise ValueError('Gold document has no PMID')
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--project',type=Path,required=True);ap.add_argument('--ledger',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise ValueError('Preserve previous dependency ledger')
    ledger_manifest=load(a.ledger.parent/'manifest.json');scorespath=a.project/'outputs/generation/pilot_benchmark_scores_flat_synonyms.json';scores=load(scorespath)
    if sha(scorespath)!=ledger_manifest['provenance']['generation_scores_sha256']:raise ValueError('Benchmark scorer provenance changed')
    archive=a.project/'data/raw/bioasq/BioASQ-training13b.zip'
    if sha(archive)!=scores['reference_sha256']['bioasq_archive']:raise ValueError('BioASQ source changed')
    with zipfile.ZipFile(archive) as z:bio={r['id']:r for r in json.load(z.open('BioASQ-training13b/training13b.json'))['questions']}
    rows=[json.loads(s) for s in a.ledger.read_text().split('\n') if s.strip()];extras={}
    for r in rows:
        if r['dataset']=='bioasq':
            source=bio[r['question_id']];documents={pmid(x) for x in source['documents']};snippet_documents={pmid(x['document']) for x in source['snippets']};gold=documents|snippet_documents;extras[r['question_id']]=sorted(snippet_documents-documents)
        elif r['dataset']=='pubmedqa':gold={pmid(r['question_id'])}
        else:raise ValueError('Unknown dataset')
        if not gold:raise ValueError('Empty gold document set')
        r['gold_document_ids']=sorted(gold)
    components=build_components(rows);summary=component_summary(rows)
    report={'scope':'Annotation dependency inventory; no fitted study outcomes','source_policy':'All original BioASQ annotated documents union annotated snippet source documents, including records without aligned spans. PubMedQA uses its source PMID. These define dependency links, not BEC or delivered-document-hit values.','ledger_sha256':sha(a.ledger),'bioasq_archive_sha256':sha(archive),'snippet_only_additions':{qid:docs for qid,docs in extras.items() if docs},'main_primary_pilot_structure':summary,'script_sha256':sha(Path(__file__))}
    a.output.mkdir(parents=True);(a.output/'ledger_with_gold_documents.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));(a.output/'components.json').write_text(json.dumps(components,indent=2)+'\n');(a.output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summary))

if __name__=='__main__':main()
