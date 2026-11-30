"""Primary H2 GEE mechanics from Section 5.9; synthetic validation only so far."""
from collections import Counter
import math
import warnings
import numpy as np
import pandas as pd
from patsy import build_design_matrices
from scipy.optimize import linprog
from scipy.special import expit
from scipy.stats import chi2,norm
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Binomial

ARMS=('c1','c2','c3')


def holm(pvalues):
    if any(not isinstance(p,(int,float)) or not math.isfinite(p) or not 0<=p<=1 for p in pvalues.values()):raise ValueError('Invalid p value')
    ordered=sorted(pvalues,key=lambda k:pvalues[k]);m=len(ordered);previous=0.;out={}
    for i,key in enumerate(ordered):previous=max(previous,min(1.,(m-i)*pvalues[key]));out[key]=previous
    return out


def intersection_union(components):
    if not components or any(v is None for v in components.values()):return None
    holm(components) # Validate only; IUT uses the largest raw component p value.
    return max(components.values())


def confirmatory_gate(h1,h2,h3,alpha=.05):
    if any(p is None for p in [h1,h2,h3]):return {'status':'incomplete_families','pairwise_testing_permitted':False}
    adjusted=holm({'H1':h1,'H2':h2,'H3':h3})
    return {'status':'family_adjustment_complete','family_holm_p':adjusted,'pairwise_testing_permitted':adjusted['H2']<alpha,'rule':'Gate H2 pairwise conclusions on the family-adjusted omnibus; apply separate Holm adjustment across the three pairwise p values.'}


def stratum(row):return str(row['dataset'])+'|'+str(row['task'])


def study_weights(rows):
    unique={}
    for r in rows:
        if r['arm'] not in ARMS:continue
        if r.get('pilot_stratum')=='pqa_u':raise ValueError('PQA-U is not in the confirmatory study composition')
        key=(r['dataset'],r['question_id']);s=stratum(r)
        if key in unique and unique[key]!=s:raise ValueError('Question type changed across arms')
        unique[key]=s
    if not unique:raise ValueError('Empty target population')
    counts=Counter(unique.values());return {k:v/len(unique) for k,v in counts.items()}


def separation_present(x,y):
    # A bounded separating direction has nonnegative signed margins and at least one positive margin.
    z=x*(2*y-1)[:,None]
    result=linprog(-z.sum(axis=0),A_ub=-z,b_ub=np.zeros(len(y)),bounds=[(-1,1)]*x.shape[1],method='highs')
    if not result.success:raise ValueError('Separation diagnostic failed')
    return float(-result.fun)>1e-7


def shared_failure_rows(rows):
    primary=[r for r in rows if r['arm'] in ARMS and r.get('pilot_stratum')!='pqa_u']
    grouped={}
    for r in primary:
        key=(r['dataset'],r['question_id']);arms=grouped.setdefault(key,{})
        if r['arm'] in arms:raise ValueError('Duplicate question-arm row')
        arms[r['arm']]=r
    chosen={key for key,arms in grouped.items() if set(arms)==set(ARMS) and all(r.get('BEC')==0 for r in arms.values())}
    return [r for r in primary if (r['dataset'],r['question_id']) in chosen]


def h2_data(rows,threshold=.8):
    if not 0<=threshold<=1:raise ValueError("Threshold outside range")
    keys=[(r['dataset'],r['question_id'],r['arm']) for r in rows]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate question-arm record')
    data=[];exclusions=Counter()
    for r in rows:
        if r['arm'] not in ARMS:exclusions['nonprimary_arm']+=1;continue
        if r.get('pilot_stratum')=='pqa_u':exclusions['auxiliary_pqa_u']+=1;continue
        if r.get('faithfulness_status')=='not_yet_judged':raise ValueError('Complete planned scoring before empirical model fitting')
        f=r.get('faithfulness');bec=r.get('BEC')
        if bec is not None and (type(bec) not in [int,float] or not math.isfinite(bec) or not 0<=bec<=1):raise ValueError('Invalid BEC')
        if f is not None and (type(f) not in [int,float] or math.isinf(f) or (math.isfinite(f) and not 0<=f<=1)):raise ValueError('Invalid faithfulness')
        if bec is None:exclusions['BEC_unavailable']+=1;continue
        if bec!=0:exclusions['not_evidence_miss']+=1;continue
        if r['parsed_status']!='answer':exclusions['not_answered']+=1;continue
        if f is None or not math.isfinite(f):exclusions['faithfulness_missing']+=1;continue
        data.append({'arm':r['arm'],'observed_stratum':stratum(r),'cluster':r['dataset']+'|'+r['question_id'],'high_faithfulness':int(f>=threshold)})
    return data,dict(exclusions)


def fit_h2(rows,weights,threshold=.8):
    if not 0<=threshold<=1:raise ValueError('Threshold outside range')
    if not weights or any(not math.isfinite(v) or v<=0 for v in weights.values()) or not math.isclose(sum(weights.values()),1,abs_tol=1e-10):raise ValueError('Supply positive study-composition weights summing to one')
    data,exclusions=h2_data(rows,threshold)
    base={'scope':'Primary H2 model mechanics; family-level confirmatory decision requires H1/H3 p values','eligible_rows':len(data),'excluded_counts':dict(exclusions),'target_weights':weights,'threshold':threshold,'formula':'high_faithfulness ~ C(arm, Treatment(reference="c1")) + C(observed_stratum)','coding':'Observed dataset-by-question-type strata avoid collinearity from nonexistent dataset/type combinations; this coding choice must be recorded before preregistration.'}
    if not data or set(r['arm'] for r in data)!=set(ARMS) or set(r['observed_stratum'] for r in data)!=set(weights):return {**base,'status':'not_estimable','reason':'missing_primary_arm_or_target_stratum','fallback_required':False}
    df=pd.DataFrame(data);model=GEE.from_formula(base['formula'],groups='cluster',data=df,cov_struct=Exchangeable(),family=Binomial());x=model.exog;y=model.endog
    if np.linalg.matrix_rank(x)<x.shape[1]:return {**base,'status':'not_estimable','reason':'rank_deficient_design','fallback_required':False}
    if separation_present(x,y):return {**base,'status':'firth_fallback_required','reason':'complete_or_quasi_separation','fallback_required':True,'fallback_handler':'h2_fallback.fit_selected'}
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter('always')
        try:fit=model.fit(maxiter=200,ctol=1e-8,cov_type='robust')
        except (ValueError,np.linalg.LinAlgError,FloatingPointError) as error:return {**base,'status':'firth_fallback_required','reason':type(error).__name__,'fallback_required':True,'fallback_handler':'h2_fallback.fit_selected'}
    beta=np.asarray(fit.params);cov=np.asarray(fit.cov_params())
    if not fit.converged or not np.isfinite(beta).all() or not np.isfinite(cov).all():return {**base,'status':'firth_fallback_required','reason':'nonconvergence_or_nonfinite_covariance','fallback_required':True,'fallback_handler':'h2_fallback.fit_selected'}
    rates=[];gradients=[];z=norm.ppf(.975);di=model.data.design_info
    for arm in ARMS:
        targets=pd.DataFrame([{'arm':arm,'observed_stratum':s} for s in weights]);design=np.asarray(build_design_matrices([di],targets)[0]);w=np.asarray(list(weights.values()));pred=expit(design@beta);rates.append(float(w@pred));gradients.append((w*pred*(1-pred))@design)
    gradients=np.asarray(gradients);rate_cov=gradients@cov@gradients.T;contrast=np.array([[1,-1,0],[1,0,-1]]);diff=contrast@np.asarray(rates);diffcov=contrast@rate_cov@contrast.T
    if np.linalg.matrix_rank(diffcov)<2:return {**base,'status':'not_estimable','reason':'singular_standardised_contrast_covariance','fallback_required':False}
    statistic=float(diff@np.linalg.solve(diffcov,diff));omnibus=float(chi2.sf(statistic,2));pairwise={};rawp={}
    for i,j in [(0,1),(0,2),(1,2)]:
        name=ARMS[i]+'-'+ARMS[j];rd=rates[i]-rates[j];variance=rate_cov[i,i]+rate_cov[j,j]-2*rate_cov[i,j]
        if variance<=0:raise ValueError('Nonpositive risk-difference variance')
        se=float(np.sqrt(variance));p=float(2*norm.sf(abs(rd/se)));ci=[float(rd-z*se),float(rd+z*se)];rawp[name]=p;pairwise[name]={'risk_difference':rd,'standard_error':se,'ci95':ci,'raw_p':p,'ci_method':'Delta method with robust GEE covariance; question bootstrap still required by proposal','within_equivalence_margin':ci[0]>=-.1 and ci[1]<=.1}
    adjusted=holm(rawp)
    for name,value in adjusted.items():pairwise[name]['holm_p']=value
    return {**base,'status':'gee_fitted','fallback_required':False,'converged':True,'question_clusters':df['cluster'].nunique(),'working_correlation':'exchangeable','estimated_working_correlation':float(fit.cov_struct.dep_params),'covariance':'robust','coefficients':{str(k):float(v) for k,v in fit.params.items()},'standardised_rates':dict(zip(ARMS,rates)),'omnibus':{'wald_chi2':statistic,'df':2,'raw_p':omnibus,'family_adjusted_p':None},'pairwise':pairwise,'equivalence_diagnostic_delta_CIs':all(p['within_equivalence_margin'] for p in pairwise.values()),'confirmatory_decision':'Pending all three family p values, validated Firth fallback, question-bootstrap intervals and protocol freeze','warnings':[type(w.message).__name__+': '+str(w.message) for w in messages]}
