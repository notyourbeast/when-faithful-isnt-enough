"""Gold-document dependency components and composition-preserving resampling."""
from collections import Counter,defaultdict


def build_components(rows):
    questions={};docs={}
    for r in rows:
        if r['arm'] not in ['c1','c2','c3'] or r.get('pilot_stratum')=='pqa_u':continue
        key=(r['dataset'],r['question_id']);gold=r.get('gold_document_ids')
        if not isinstance(gold,list) or not gold or any(not isinstance(x,str) or not x for x in gold):raise ValueError('Canonical gold document IDs required for every question')
        info=(r['task'],frozenset(gold))
        if key in questions and questions[key]!=info:raise ValueError('Inconsistent gold IDs/type across arms')
        questions[key]=info
    parent={k:k for k in questions}
    def find(k):
        while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
        return k
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    for key,(_,gold) in sorted(questions.items()):
        for doc in sorted(gold):
            if doc in docs:union(key,docs[doc])
            else:docs[doc]=key
    groups=defaultdict(list)
    for key in sorted(questions):groups[find(key)].append(key)
    result=[]
    for number,keys in enumerate(sorted(groups.values()),1):
        composition=Counter((key[0],questions[key][0]) for key in keys)
        signature=tuple(sorted((ds,task,count) for (ds,task),count in composition.items()))
        result.append({'component_id':f'component_{number:05d}','questions':keys,'composition_signature':signature})
    return result


def resample_components(rows,rng):
    components=build_components(rows);blocks=defaultdict(list);by_question=defaultdict(list)
    for r in rows:
        if r['arm'] in ['c1','c2','c3'] and r.get('pilot_stratum')!='pqa_u':by_question[(r['dataset'],r['question_id'])].append(r)
    for c in components:blocks[c['composition_signature']].append(c)
    result=[];draw=0
    for _,cs in sorted(blocks.items()):
        for index in rng.integers(0,len(cs),size=len(cs)):
            component=cs[int(index)]
            for question_number,key in enumerate(component['questions']):
                alias=f'component_draw_{draw}_question_{question_number}'
                result.extend({**r,'question_id':alias,'resampled_component_id':f'component_draw_{draw}'} for r in by_question[key])
            draw+=1
    return result


def component_summary(rows):
    components=build_components(rows);blocks=Counter(c['composition_signature'] for c in components)
    return {'questions':sum(len(c['questions']) for c in components),'components':len(components),'largest_component_questions':max((len(c['questions']) for c in components),default=0),'cross_dataset_or_type_components':sum(len(c['composition_signature'])>1 for c in components),'composition_blocks':len(blocks),'singleton_resampling_blocks':sum(n==1 for n in blocks.values()),'policy':'Resample whole components within identical dataset/type-count composition signatures. This preserves exact stratum counts but conditions on component size/composition.','limits':'Singleton blocks cannot vary under resampling; few/large connected components limit effective uncertainty information. This blocking rule is a documented candidate implementation choice.'}
