"""Question-random-intercept binomial GLMM sensitivity with marginal predictions.

Uses nonadaptive normal Gauss-Hermite integration, checked at doubled resolution.
No empirical study fitting has been validated by this module's synthetic tests alone.
"""
from collections import Counter
import math
import numpy as np
import pandas as pd
from patsy import dmatrix,build_design_matrices
from scipy.optimize import minimize
from scipy.special import expit,logsumexp,roots_hermitenorm
from h2_gee import ARMS,h2_data,separation_present
from h2_fallback import resample_questions

FORMULA='C(arm, Treatment(reference="c1")) + C(observed_stratum)'


def normal_rule(nodes):
    if type(nodes) is not int or nodes<2:raise ValueError('At least two quadrature nodes required')
    z,w=roots_hermitenorm(nodes);keep=w>0
    return z[keep],w[keep]/np.sqrt(2*np.pi)


def marginal_probability(eta,sd,nodes=80):
    if not math.isfinite(sd) or sd<0:raise ValueError('Invalid random-intercept SD')
    eta=np.asarray(eta,dtype=float)
    if not np.isfinite(eta).all():raise ValueError('Nonfinite linear predictor')
    z,w=normal_rule(nodes);return expit(eta[...,None]+sd*z)@w


def likelihood_and_gradient(theta,x,y,group_index,nodes=40):
    beta=theta[:-1];sd=np.exp(theta[-1]);z,w=normal_rule(nodes);eta=(x@beta)[:,None]+sd*z;terms=y[:,None]*eta-np.logaddexp(0,eta);ng=int(group_index.max())+1
    summed=np.zeros((ng,len(z)));np.add.at(summed,group_index,terms);weighted=summed+np.log(w);normalizer=logsumexp(weighted,axis=1);posterior=np.exp(weighted-normalizer[:,None]);residual=(y[:,None]-expit(eta))*posterior[group_index]
    score_beta=x.T@residual.sum(axis=1);score_logsd=float(np.sum(residual*(sd*z)))
    return -float(normalizer.sum()),-np.r_[score_beta,score_logsd]


def zero_variance_logistic(x,y):
    def objective(beta):
        eta=x@beta;return float(np.sum(np.logaddexp(0,eta)-y*eta)),x.T@(expit(eta)-y)
    fit=minimize(objective,np.zeros(x.shape[1]),method='BFGS',jac=True,options={'gtol':1e-8,'maxiter':500})
    gradient=float(np.max(np.abs(objective(fit.x)[1])))
    if not np.isfinite(fit.x).all() or gradient>1e-5:return None
    return {'beta':fit.x,'sd':0.,'log_likelihood':-float(fit.fun),'gradient_norm':gradient,'boundary':True}


def optimize_at_nodes(x,y,groups,nodes,sd_upper=10.,warm=None):
    boundary=zero_variance_logistic(x,y)
    if boundary is None:return {'status':'not_converged','reason':'zero_variance_reference_fit_failed'}
    candidates=[boundary];starts=[np.r_[boundary['beta'],math.log(sd)] for sd in [.25,1.,2.]]
    if warm is not None and warm['sd']>0:starts.insert(0,np.r_[warm['beta'],math.log(warm['sd'])])
    attempts=[]
    for start in starts:
        fit=minimize(likelihood_and_gradient,start,args=(x,y,groups,nodes),jac=True,method='L-BFGS-B',bounds=[(None,None)]*x.shape[1]+[(math.log(1e-4),math.log(sd_upper))],options={'maxiter':500,'gtol':1e-7,'ftol':1e-12,'maxls':40})
        value,gradient=likelihood_and_gradient(fit.x,x,y,groups,nodes);norm=float(np.max(np.abs(gradient)))
        converged=bool(fit.success and np.isfinite(fit.x).all() and math.isfinite(value) and norm<1e-5)
        attempts.append({'success':bool(fit.success),'accepted':converged,'gradient_norm':norm,'message':str(fit.message),'iterations':int(fit.nit),'starting_SD':float(np.exp(start[-1])),'log_likelihood':-float(value) if math.isfinite(value) else None})
        if converged:candidates.append({'beta':fit.x[:-1],'sd':float(np.exp(fit.x[-1])),'log_likelihood':-value,'gradient_norm':norm,'boundary':False})
    best=max(candidates,key=lambda q:q['log_likelihood'])
    if best['log_likelihood']-boundary['log_likelihood']<=1e-6:best=boundary
    if not best['boundary'] and best['sd']>=sd_upper*(1-1e-5):return {'status':'not_converged','reason':'random_SD_upper_bound_reached','attempts':attempts}
    if best['boundary'] and not any(a['accepted'] for a in attempts):return {'status':'not_converged','reason':'no_converged_positive_variance_start','attempts':attempts}
    return {'status':'fitted',**best,'attempts':attempts,'nodes':nodes}


def fit_glmm_core(x,y,groups,nodes=40,max_nodes=160):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float);groups=np.asarray(groups)
    if x.ndim!=2 or y.ndim!=1 or groups.ndim!=1 or len(x)!=len(y) or len(y)!=len(groups) or not len(y) or not np.isfinite(x).all() or not np.isin(y,[0,1]).all():raise ValueError('Invalid design/outcome/groups')
    if type(nodes) is not int or type(max_nodes) is not int or nodes<2 or max_nodes<2*nodes:raise ValueError('Need initial and doubled quadrature resolution')
    if np.linalg.matrix_rank(x)<x.shape[1]:return {'status':'not_estimable','reason':'rank_deficient_design'}
    if separation_present(x,y):return {'status':'not_estimable','reason':'fixed_effect_separation_no_finite_unpenalised_GLMM_fit'}
    _,index=np.unique(groups,return_inverse=True);sizes=np.bincount(index)
    if sizes.max()==1:return {'status':'not_estimable','reason':'no_within_question_repeats_for_planned_sensitivity'}
    diagnostics=[];warm=None
    while 2*nodes<=max_nodes:
        fit=optimize_at_nodes(x,y,index,nodes,warm=warm)
        if fit['status']!='fitted':return fit
        if fit['sd']==0:coarse=-float(np.sum(np.logaddexp(0,x@fit['beta'])-y*(x@fit['beta'])));fine=coarse;gradient_gap=0.
        else:
            theta=np.r_[fit['beta'],math.log(fit['sd'])];coarse_value,coarse_gradient=likelihood_and_gradient(theta,x,y,index,nodes);fine_value,fine_gradient=likelihood_and_gradient(theta,x,y,index,2*nodes);coarse=-coarse_value;fine=-fine_value;gradient_gap=float(np.max(np.abs(fine_gradient-coarse_gradient)))/len(sizes)
        per_cluster=abs(fine-coarse)/len(sizes);probe=x@fit['beta'];pred_diff=float(np.max(np.abs(marginal_probability(probe,fit['sd'],nodes)-marginal_probability(probe,fit['sd'],2*nodes))))
        diagnostics.append({'fit_nodes':nodes,'check_nodes':2*nodes,'loglik_difference_per_cluster':per_cluster,'maximum_marginal_prediction_difference':pred_diff,'gradient_difference_per_cluster':gradient_gap})
        if per_cluster<=1e-7 and pred_diff<=1e-6 and gradient_gap<=1e-7:return {**fit,'quadrature_check_nodes':2*nodes,'quadrature_diagnostics':diagnostics,'clusters':len(sizes),'clusters_with_multiple_eligible_observations':int(sum(sizes>1)),'maximum_cluster_size':int(sizes.max())}
        warm=fit;nodes*=2
    return {'status':'not_converged','reason':'quadrature_resolution_check_failed','quadrature_diagnostics':diagnostics}


def fit_glmm_h2(rows,weights,threshold=.8,nodes=40,max_nodes=160):
    if not weights or any(not math.isfinite(v) or v<=0 for v in weights.values()) or not math.isclose(sum(weights.values()),1,abs_tol=1e-10):raise ValueError('Invalid target composition')
    data,excluded=h2_data(rows,threshold);base={'scope':'GLMM sensitivity only; primary GEE/Firth unchanged','eligible_rows':len(data),'excluded':excluded,'target_weights':weights,'random_effect':'Normally distributed question random intercept, mean zero','threshold':threshold}
    if not data or set(r['arm'] for r in data)!=set(ARMS) or set(r['observed_stratum'] for r in data)!=set(weights):return {**base,'status':'not_estimable','reason':'missing_arm_or_target_stratum'}
    df=pd.DataFrame(data);design=dmatrix(FORMULA,df,return_type='dataframe');fit=fit_glmm_core(np.asarray(design),df['high_faithfulness'].to_numpy(),df['cluster'].to_numpy(),nodes,max_nodes)
    if fit['status']!='fitted':return {**base,**fit}
    rates={};conditional={};k=fit['quadrature_check_nodes']
    for arm in ARMS:
        target=pd.DataFrame([{'arm':arm,'observed_stratum':s} for s in weights]);x=np.asarray(build_design_matrices([design.design_info],target)[0]);eta=x@fit['beta'];w=np.asarray(list(weights.values()));rates[arm]=float(w@marginal_probability(eta,fit['sd'],k));conditional[arm]=float(w@expit(eta))
    contrasts={a+'-'+b:rates[a]-rates[b] for a,b in [('c1','c2'),('c1','c3'),('c2','c3')]}
    return {**base,'status':'glmm_fitted','method':'Marginal maximum likelihood by checked nonadaptive normal Gauss-Hermite quadrature','coefficients':dict(zip(design.columns,[float(x) for x in fit['beta']])),'random_intercept_SD':fit['sd'],'variance_boundary':fit['boundary'],'log_likelihood':fit['log_likelihood'],'gradient_norm':fit['gradient_norm'],'standardised_marginal_rates':rates,'pairwise_risk_differences':contrasts,'conditional_zero_intercept_rates_diagnostic':conditional,'quadrature_diagnostics':fit['quadrature_diagnostics'],'fit_nodes':fit['nodes'],'prediction_nodes':k,'question_clusters':fit['clusters'],'clusters_with_multiple_eligible_observations':fit['clusters_with_multiple_eligible_observations'],'maximum_cluster_size':fit['maximum_cluster_size'],'optimizer_attempts':fit['attempts'],'limits':'Sensitivity estimates, not primary H2. Boundary estimates, weak repeat information and numerical failures remain explicit. No naive Wald inference for variance components.'}


def bootstrap_glmm(rows,weights,replicates=2000,seed=13,threshold=.8,nodes=40,max_nodes=160):
    if type(replicates) is not int or replicates<2:raise ValueError('At least two replicates required')
    point=fit_glmm_h2(rows,weights,threshold,nodes,max_nodes)
    if point['status']!='glmm_fitted':return {'status':'point_fit_unavailable','point':point}
    rng=np.random.default_rng(seed);samples=[];failures=Counter();boundaries=0
    for _ in range(replicates):
        sampled=resample_questions(rows,rng)
        try:fit=fit_glmm_h2(sampled,weights,threshold,nodes,max_nodes)
        except (ValueError,np.linalg.LinAlgError,FloatingPointError) as error:failures[type(error).__name__]+=1;continue
        if fit['status']!='glmm_fitted':failures[fit.get('reason',fit['status'])]+=1;continue
        boundaries+=int(fit['variance_boundary']);samples.append([*[fit['standardised_marginal_rates'][arm] for arm in ARMS],*[fit['pairwise_risk_differences'][pair] for pair in ['c1-c2','c1-c3','c2-c3']],fit['random_intercept_SD']])
    report={'status':'candidate_GLMM_sensitivity','point':point,'replicates':replicates,'valid_replicates':len(samples),'failed_replicates':sum(failures.values()),'failure_reasons':dict(failures),'variance_boundary_replicates':boundaries,'seed':seed,'resampling':'Whole questions within dataset/type strata before eligibility filtering; fixed target composition','CI_method':'Candidate percentile 95 percent, conditional on successful checked fits','confirmatory':False}
    if len(samples)<2:return {**report,'intervals':None}
    matrix=np.asarray(samples);names=[*ARMS,'c1-c2','c1-c3','c2-c3','random_intercept_SD'];report['intervals']={name:[float(x) for x in np.quantile(matrix[:,i],[.025,.975])] for i,name in enumerate(names)};report['bootstrap_boundary_degenerate']=bool(np.all(np.ptp(matrix,axis=0)<1e-12))
    return report
