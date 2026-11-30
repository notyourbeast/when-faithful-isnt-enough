"""Secondary Section 5.9 models, separate from primary H2 and its family tests."""
from collections import Counter,defaultdict
import math
import warnings
import numpy as np
import pandas as pd
from patsy import build_design_matrices
from scipy.special import expit
from scipy.stats import chi2
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Binomial
from h2_gee import ARMS,h2_data,separation_present,stratum
from h2_fallback import firth_logistic,resample_questions
from document_components import resample_components,component_summary

ARM='C(arm, Treatment(reference="c1"))'
KINDS=('failure_arm','failure_arm_dataset','rq3')


def prepare(rows,kind,weights,threshold):
    if kind not in KINDS:raise ValueError('Unknown secondary model')
    if not 0<=threshold<=1:raise ValueError('Threshold outside range')
    if not weights or any(not math.isfinite(v) or v<=0 for v in weights.values()) or not math.isclose(sum(weights.values()),1,abs_tol=1e-10):raise ValueError('Invalid target weights')
    if kind=='rq3':data,excluded=h2_data(rows,threshold)
    else:
        if len({(r['dataset'],r['question_id'],r['arm']) for r in rows})!=len(rows):raise ValueError('Duplicate question-arm rows')
        data=[];excluded=Counter()
        for r in rows:
            if r['arm'] not in ARMS:excluded['nonprimary_arm']+=1;continue
            if r.get('pilot_stratum')=='pqa_u':excluded['auxiliary_pqa_u']+=1;continue
            if r.get('faithfulness_status')=='not_yet_judged':raise ValueError('Scoring incomplete')
            b=r.get('BEC');f=r.get('faithfulness')
            if b is not None and (type(b) not in [int,float] or not math.isfinite(b) or not 0<=b<=1):raise ValueError('Invalid BEC')
            if f is not None and (type(f) not in [int,float] or math.isinf(f) or (math.isfinite(f) and not 0<=f<=1)):raise ValueError('Invalid faithfulness')
            if r['parsed_status']!='answer':excluded['not_answered']+=1;continue
            if b is None:excluded['BEC_unavailable']+=1;continue
            if f is None or not math.isfinite(f):excluded['faithfulness_missing']+=1;continue
            data.append({'arm':r['arm'],'observed_stratum':stratum(r),'cluster':r['dataset']+'|'+r['question_id'],'failure':int(b==0),'high_faithfulness':int(f>=threshold)})
    types=defaultdict(list)
    for s in sorted(weights):
        ds,task=s.split('|',1);types[ds].append(task)
    nested={}
    for ds,tasks in sorted(types.items()):
        for task in sorted(tasks)[1:]:nested['nested_type_'+str(len(nested))]=(ds,task)
    def enrich(row):
        ds,task=row['observed_stratum'].split('|',1);return {**row,'dataset':ds,'task':task,**{name:int((ds,task)==pair) for name,pair in nested.items()}}
    data=[enrich(r) for r in data];extra=' + '.join(nested)
    if kind=='rq3':rhs=ARM+'*C(dataset)'+(' + '+extra if extra else '')+''.join(' + '+ARM+':'+name for name in nested)
    else:rhs='failure*'+ARM+('*C(dataset)' if kind=='failure_arm_dataset' else ' + C(dataset)')+(' + '+extra if extra else '')
    return data,dict(excluded),'high_faithfulness ~ '+rhs,nested,enrich


def blocks(names,kind):
    groups={}
    if kind=='rq3':
        groups['Arm_x_Dataset']=[i for i,n in enumerate(names) if ':' in n and 'C(arm' in n and 'C(dataset)' in n]
        groups['Arm_x_nested_Type']=[i for i,n in enumerate(names) if ':' in n and 'C(arm' in n and 'nested_type_' in n]
    else:
        groups['Failure_x_Arm']=[i for i,n in enumerate(names) if ':' in n and 'failure' in n and 'C(arm' in n and 'C(dataset)' not in n]
        if kind=='failure_arm_dataset':groups['Failure_x_Arm_x_Dataset']=[i for i,n in enumerate(names) if 'failure' in n and 'C(arm' in n and 'C(dataset)' in n]
    return groups


def wald_block(beta,cov,indices):
    if not indices:return {'raw_p':None,'reason':'term_not_estimable'}
    sub=cov[np.ix_(indices,indices)];b=beta[indices]
    if np.linalg.matrix_rank(sub)!=len(indices) or np.min(np.linalg.eigvalsh(sub))<=1e-15:return {'raw_p':None,'reason':'singular_covariance'}
    stat=float(b@np.linalg.solve(sub,b));return {'wald_chi2':stat,'df':len(indices),'raw_p':float(chi2.sf(stat,len(indices))),'multiplicity':'Secondary, separate from H1-H3 confirmatory families'}


def fit_secondary(rows,weights,kind,threshold=.8,method='auto'):
    if method not in ['auto','gee','firth']:raise ValueError('Invalid method')
    data,excluded,formula,nested,enrich=prepare(rows,kind,weights,threshold);base={'model_kind':kind,'scope':'Secondary analysis only','eligible_rows':len(data),'excluded':excluded,'formula':formula,'nested_type_columns':nested,'outcome':'F >= threshold; binary extension of primary H2','threshold':threshold,'arms':list(ARMS)}
    if not data or set(r['arm'] for r in data)!=set(ARMS) or set(r['observed_stratum'] for r in data)!=set(weights):return {**base,'status':'not_estimable','reason':'missing_arm_or_target_stratum'}
    df=pd.DataFrame(data);model=GEE.from_formula(formula,groups='cluster',data=df,cov_struct=Exchangeable(),family=Binomial());x=model.exog;y=model.endog;di=model.data.design_info;names=model.exog_names
    if np.linalg.matrix_rank(x)<x.shape[1]:return {**base,'status':'not_estimable','reason':'rank_deficient_observed_design'}
    beta=None;cov=None;trigger=None
    if method!='firth':
        if separation_present(x,y):trigger='separation'
        else:
            with warnings.catch_warnings(record=True):
                warnings.simplefilter('always')
                try:
                    fit=model.fit(maxiter=200,ctol=1e-8,cov_type='robust')
                    if fit.converged and np.isfinite(np.asarray(fit.params)).all() and np.isfinite(np.asarray(fit.cov_params())).all():beta=np.asarray(fit.params);cov=np.asarray(fit.cov_params())
                    else:trigger='nonconvergence_or_covariance'
                except (ValueError,np.linalg.LinAlgError,FloatingPointError) as error:trigger='GEE_fit_error:'+type(error).__name__+': '+str(error)
    if beta is None:
        if method=='gee':return {**base,'status':'not_estimable','reason':trigger}
        fitted=firth_logistic(x,y)
        if fitted['status']!='converged':return {**base,**fitted}
        beta=fitted['beta'];chosen='firth'
    else:chosen='gee'
    tests={name:wald_block(beta,cov,index) if cov is not None else {'raw_p':None,'reason':'Firth_requires_cluster_bootstrap'} for name,index in blocks(names,kind).items()}
    estimates={};failures=[None] if kind=='rq3' else [0,1]
    for failure in failures:
        prefix='' if failure is None else f'failure={failure};'
        per_arm={}
        for arm in ARMS:
            target=[enrich({'arm':arm,'observed_stratum':s,**({'failure':failure} if failure is not None else {})}) for s in weights];design=np.asarray(build_design_matrices([di],pd.DataFrame(target))[0]);pred=expit(design@beta);per_arm[arm]=dict(zip(weights,pred))
            for s,value in per_arm[arm].items():estimates[prefix+'stratum='+s+';arm='+arm]=float(value)
            estimates[prefix+'overall;arm='+arm]=float(sum(weights[s]*per_arm[arm][s] for s in weights))
            for category in ['dataset','task']:
                labels=sorted({s.split('|',1)[0 if category=='dataset' else 1] for s in weights})
                for label in labels:
                    ss=[s for s in weights if s.split('|',1)[0 if category=='dataset' else 1]==label];total=sum(weights[s] for s in ss);estimates[prefix+category+'='+label+';arm='+arm]=float(sum(weights[s]*per_arm[arm][s] for s in ss)/total)
    contrasts={}
    if kind=='rq3':
        groups=sorted({name.rsplit(';arm=',1)[0] for name in estimates})
        for group in groups:
            for a,b in [('c1','c2'),('c1','c3'),('c2','c3')]:contrasts[group+';'+a+'-'+b]=estimates[group+';arm='+a]-estimates[group+';arm='+b]
    else:
        for arm in ARMS:contrasts['miss_minus_hit;arm='+arm]=estimates['failure=1;overall;arm='+arm]-estimates['failure=0;overall;arm='+arm]
        for a,b in [('c1','c2'),('c1','c3'),('c2','c3')]:contrasts['failure_risk_difference_interaction;'+a+'-'+b]=contrasts['miss_minus_hit;arm='+a]-contrasts['miss_minus_hit;arm='+b]
    return {**base,'status':'fitted','method':chosen,'fallback_trigger':trigger,'question_clusters':df['cluster'].nunique(),'coefficients':dict(zip(names,[float(v) for v in beta])),'interaction_tests':tests,'rate_estimates':estimates,'contrasts':contrasts,'limits':'No phantom dataset/type cells. GEE term tests use robust question covariance; Firth intervals/tests require cluster bootstrap. Secondary outputs do not enter confirmatory family testing.'}


def bootstrap_secondary(rows,weights,kind,replicates=2000,seed=13,threshold=.8,cluster_mode='question',method='auto'):
    if cluster_mode not in ['question','gold_document_component'] or type(replicates) is not int or replicates<2:raise ValueError('Invalid bootstrap settings')
    point=fit_secondary(rows,weights,kind,threshold,method)
    if point['status']!='fitted':return {'status':'point_fit_unavailable','point':point}
    rng=np.random.default_rng(seed);keys=list(point['rate_estimates'])+list(point['contrasts']);coef_names=list(point['coefficients']);samples=[];coefs=[];failed=Counter()
    for _ in range(replicates):
        rs=resample_questions(rows,rng) if cluster_mode=='question' else resample_components(rows,rng)
        try:fit=fit_secondary(rs,weights,kind,threshold,point['method'])
        except (ValueError,np.linalg.LinAlgError,FloatingPointError) as error:failed[type(error).__name__]+=1;continue
        if fit['status']!='fitted':failed[fit.get('reason',fit['status'])]+=1;continue
        if list(fit['coefficients'])!=coef_names:failed['parameterisation_changed']+=1;continue
        values={**fit['rate_estimates'],**fit['contrasts']};samples.append([values[k] for k in keys]);coefs.append([fit['coefficients'][k] for k in coef_names])
    result={'status':'candidate_secondary_inference','point':point,'cluster_mode':cluster_mode,'replicates':replicates,'valid_replicates':len(samples),'failed_replicates':sum(failed.values()),'failure_reasons':dict(failed),'fixed_estimator':point['method'],'target_weights':weights,'confirmatory':False,'CI_method':'Candidate percentile 95 percent; conditional on successful fits','limits':'Bootstrap choice, failure reporting and secondary testing plan require documentation before preregistration.'}
    if cluster_mode=='gold_document_component':result['component_structure']=component_summary(rows)
    if len(samples)<2:return {**result,'intervals':None}
    matrix=np.asarray(samples);result['intervals']={key:[float(v) for v in np.quantile(matrix[:,i],[.025,.975])] for i,key in enumerate(keys)}
    covariance=np.cov(np.asarray(coefs),rowvar=False,ddof=1);beta=np.asarray(list(point['coefficients'].values()));result['bootstrap_covariance_interaction_tests']={name:wald_block(beta,covariance,index) for name,index in blocks(coef_names,kind).items()}
    return result
