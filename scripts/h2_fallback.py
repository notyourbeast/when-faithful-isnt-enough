"""Firth fallback and stratified question-cluster bootstrap for H2.

CI and fallback-test details are candidate implementation choices pending preregistration.
"""
from collections import Counter,defaultdict
import math
import numpy as np
import pandas as pd
from patsy import dmatrix,build_design_matrices
from scipy.special import expit
from scipy.stats import chi2,norm
from h2_gee import ARMS,h2_data,fit_h2,holm,stratum

FORMULA='C(arm, Treatment(reference="c1")) + C(observed_stratum)'


def firth_terms(x,y,beta):
    eta=x@beta;p=expit(eta);w=p*(1-p);info=x.T@(w[:,None]*x)
    sign,logdet=np.linalg.slogdet(info)
    if sign<=0 or not np.isfinite(logdet):raise np.linalg.LinAlgError('Singular expected information')
    leverages=w*np.sum(x*np.linalg.solve(info,x.T).T,axis=1)
    adjusted=x.T@(y-p+leverages*(.5-p))
    objective=float(np.sum(y*eta-np.logaddexp(0,eta))+.5*logdet)
    return objective,adjusted,info


def firth_logistic(x,y,maxiter=300,tolerance=1e-8):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    if x.ndim!=2 or y.ndim!=1 or len(x)!=len(y) or not len(y) or not np.isfinite(x).all() or not np.isin(y,[0.,1.]).all():raise ValueError('Invalid design/outcome')
    if np.linalg.matrix_rank(x)<x.shape[1]:return {'status':'not_estimable','reason':'rank_deficient_design'}
    beta=np.zeros(x.shape[1]);trace=[]
    for iteration in range(maxiter):
        try:objective,score,info=firth_terms(x,y,beta)
        except np.linalg.LinAlgError:return {'status':'not_estimable','reason':'singular_information'}
        trace.append(objective)
        if np.max(np.abs(score))<tolerance:return {'status':'converged','beta':beta,'iterations':iteration,'penalised_log_likelihood':objective,'score_norm':float(np.max(np.abs(score))),'objective_trace':trace}
        step=np.linalg.solve(info,score);step/=max(1.,np.max(np.abs(step))/5.)
        accepted=False
        for halving in range(40):
            candidate=beta+step/(2**halving)
            try:new_objective,_,_=firth_terms(x,y,candidate)
            except np.linalg.LinAlgError:continue
            if math.isfinite(new_objective) and new_objective>=objective-1e-12:beta=candidate;accepted=True;break
        if not accepted:return {'status':'not_converged','reason':'step_halving_exhausted'}
    return {'status':'not_converged','reason':'iteration_limit'}


def fit_firth_h2(rows,weights,threshold=.8):
    if not weights or any(not math.isfinite(v) or v<=0 for v in weights.values()) or not math.isclose(sum(weights.values()),1,abs_tol=1e-10):raise ValueError('Invalid target weights')
    data,excluded=h2_data(rows,threshold);base={'method':'firth','eligible_rows':len(data),'excluded_counts':excluded,'target_weights':weights}
    if not data or set(r['arm'] for r in data)!=set(ARMS) or set(r['observed_stratum'] for r in data)!=set(weights):return {**base,'status':'not_estimable','reason':'missing_primary_arm_or_target_stratum'}
    df=pd.DataFrame(data);design=dmatrix(FORMULA,df,return_type='dataframe');fit=firth_logistic(np.asarray(design),df['high_faithfulness'].to_numpy())
    if fit['status']!='converged':return {**base,**fit}
    rates={}
    for arm in ARMS:
        target=pd.DataFrame([{'arm':arm,'observed_stratum':s} for s in weights]);x=np.asarray(build_design_matrices([design.design_info],target)[0]);rates[arm]=float(np.asarray(list(weights.values()))@expit(x@fit['beta']))
    return {**base,'status':'firth_fitted','converged':True,'question_clusters':df['cluster'].nunique(),'coefficients':dict(zip(design.columns,[float(x) for x in fit['beta']])),'standardised_rates':rates,'iterations':fit['iterations'],'adjusted_score_norm':fit['score_norm'],'penalised_log_likelihood':fit['penalised_log_likelihood'],'uncertainty':'No independent-observation Wald intervals. Use question-cluster bootstrap.','firth_prediction_correction':'Original Firth estimator, not FLIC or FLAC'}


def fit_selected(rows,weights,threshold=.8,method='auto'):
    if method=='firth':return fit_firth_h2(rows,weights,threshold)
    if method not in ['auto','gee']:raise ValueError('Unknown estimator')
    point=fit_h2(rows,weights,threshold)
    if point['status']=='gee_fitted':return {**point,'method':'gee'}
    if method=='auto' and point.get('fallback_required'):
        fallback=fit_firth_h2(rows,weights,threshold);return {**fallback,'fallback_trigger':point['reason']}
    return {**point,'method':'gee'}


def resample_questions(rows,rng):
    clusters=defaultdict(list);strata=defaultdict(list)
    for r in rows:
        if r['arm'] in ARMS and r.get('pilot_stratum')!='pqa_u':clusters[(r['dataset'],r['question_id'])].append(r)
    for key,rs in clusters.items():
        if len({r['task'] for r in rs})!=1:raise ValueError('Question task inconsistency')
        strata[(key[0],rs[0]['task'])].append(key)
    sampled=[];draw=0
    for _,keys in sorted(strata.items()):
        keys=sorted(keys)
        for index in rng.integers(0,len(keys),size=len(keys)):
            key=keys[int(index)];alias=f'bootstrap_draw_{draw}';draw+=1
            sampled.extend({**r,'question_id':alias} for r in clusters[key])
    return sampled


def bootstrap_h2(rows,weights,replicates=2000,seed=13,threshold=.8,method='auto',cluster_mode='question'):
    if cluster_mode not in ['question','gold_document_component']:raise ValueError('Unknown cluster mode')
    if type(replicates) is not int or replicates<2:raise ValueError('At least two replicates required')
    point=fit_selected(rows,weights,threshold,method)
    if point['status'] not in ['gee_fitted','firth_fitted']:return {'status':'point_fit_unavailable','point':point}
    selected=point['method'];rng=np.random.default_rng(seed);samples=[];failures=Counter()
    for _ in range(replicates):
        if cluster_mode=='question':rs=resample_questions(rows,rng)
        else:
            from document_components import resample_components
            rs=resample_components(rows,rng)
        try:fit=fit_selected(rs,weights,threshold,selected)
        except (ValueError,np.linalg.LinAlgError,FloatingPointError) as error:failures[type(error).__name__]+=1;continue
        if fit['status'] not in ['gee_fitted','firth_fitted']:failures[fit.get('reason',fit['status'])]+=1;continue
        samples.append([fit['standardised_rates'][arm] for arm in ARMS])
    result={'status':'candidate_inference_not_preregistered','point':point,'replicates':replicates,'valid_replicates':len(samples),'failed_replicates':replicates-len(samples),'failure_reasons':dict(failures),'seed':seed,'cluster_mode':cluster_mode,'resampling':'Question clusters stratified by dataset/type' if cluster_mode=='question' else 'Gold-document components within identical dataset/type-count composition signatures','estimator_policy':'Choose estimator on original data; keep it fixed in bootstrap. Failed GEE replicates are counted, not silently changed to Firth.','composition_policy':'Original target-population weights held fixed, not recomputed from resampled misses','CI_method':'Percentile 95%, linear quantiles; implementation choice to freeze before preregistration','failure_acceptance_rule':'Report all failures and intervals conditional on successful fits. No numeric failure cutoff is specified by the proposal; final reporting policy remains to be recorded before confirmatory use.','confirmatory_inference_approved':False}
    if cluster_mode=='gold_document_component':
        from document_components import component_summary
        result['component_structure']=component_summary(rows)
    if len(samples)<2:return {**result,'intervals':None,'reason':'insufficient_successful_replicates'}
    matrix=np.asarray(samples);rates=np.asarray([point['standardised_rates'][arm] for arm in ARMS]);intervals={arm:[float(x) for x in np.quantile(matrix[:,i],[.025,.975])] for i,arm in enumerate(ARMS)};pairwise={};pvalues={}
    for i,j in [(0,1),(0,2),(1,2)]:
        name=ARMS[i]+'-'+ARMS[j];rep=matrix[:,i]-matrix[:,j];ci=[float(x) for x in np.quantile(rep,[.025,.975])];variance=float(np.var(rep,ddof=1));rd=float(rates[i]-rates[j]);p=float(2*norm.sf(abs(rd)/math.sqrt(variance))) if variance>1e-15 else None
        pairwise[name]={'risk_difference':rd,'percentile_ci95':ci,'bootstrap_variance':variance,'candidate_bootstrap_covariance_Wald_p':p,'boundary_degenerate':float(np.ptp(rep))<1e-12,'within_plus_minus_10_points':ci[0]>=-.1 and ci[1]<=.1}
        if p is not None:pvalues[name]=p
    contrast=np.array([[1,-1,0],[1,0,-1]]);cov=contrast@np.cov(matrix,rowvar=False,ddof=1)@contrast.T;difference=contrast@rates;omnibus=None
    if np.linalg.matrix_rank(cov)==2 and np.min(np.linalg.eigvalsh(cov))>1e-15:
        statistic=float(difference@np.linalg.solve(cov,difference));omnibus={'wald_chi2':statistic,'df':2,'raw_p':float(chi2.sf(statistic,2)),'method':'Candidate fallback Wald test using question-bootstrap covariance of standardised rates; requires prespecification'}
    adjusted=holm(pvalues) if len(pvalues)==3 else {}
    for name in pairwise:pairwise[name]['candidate_holm_p']=adjusted.get(name)
    result.update(intervals=intervals,pairwise=pairwise,all_pairwise_CIs_within_margin=all(x['within_plus_minus_10_points'] for x in pairwise.values()),fallback_candidate_omnibus=omnibus if selected=='firth' else None,bootstrap_covariance_reason=None if omnibus else 'singular_or_near_degenerate_covariance',equivalence_conclusion='Not a confirmatory conclusion: bootstrap details and protocol not frozen',bootstrap_covariance_omnibus_diagnostic=omnibus,bootstrap_boundary_degenerate=bool(np.all(np.ptp(matrix,axis=0)<1e-12)))
    return result
