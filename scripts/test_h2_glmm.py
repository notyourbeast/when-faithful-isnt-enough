"""Numerical and synthetic checks for marginal random-intercept GLMM sensitivity."""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.special import expit
from h2_gee import study_weights
from h2_glmm import marginal_probability,likelihood_and_gradient,fit_glmm_core,fit_glmm_h2,bootstrap_glmm


def fixture(n=180,seed=31):
    rng=np.random.default_rng(seed);rows=[]
    for i in range(n):
        ds='bioasq' if i<2*n//3 else 'pubmedqa';task=('yesno' if i%2 else 'factoid') if ds=='bioasq' else 'pubmedqa';b=rng.normal(0,1.1)
        for j,arm in enumerate(['c1','c2','c3']):
            eta=-.7+.45*j+.2*(ds=='pubmedqa')+.15*(task=='yesno')+b
            rows.append({'dataset':ds,'task':task,'question_id':str(i),'arm':arm,'pilot_stratum':'bioasq' if ds=='bioasq' else 'pqa_l','BEC':0,'parsed_status':'answer','faithfulness_status':'completed','faithfulness':float(rng.random()<expit(eta))})
    return rows


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--bootstrap-replicates',type=int,default=20);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise ValueError('Preserve validation output')
    assert np.allclose(marginal_probability(np.array([-2.,0.,1.5]),0),expit(np.array([-2.,0.,1.5])),atol=1e-12)
    assert abs(float(marginal_probability(0,2))-.5)<1e-12
    reference=quad(lambda z:expit(1.5+1.1*z)*np.exp(-z*z/2)/np.sqrt(2*np.pi),-np.inf,np.inf,epsabs=1e-12)[0]
    assert abs(float(marginal_probability(1.5,1.1,80))-reference)<1e-10
    assert abs(reference-expit(1.5))>.01
    x=np.array([[1.,-1.],[1.,.2],[1.,1.1]]);y=np.array([1.,0.,1.]);theta=np.array([.2,.3,math.log(1.1)]);group=np.zeros(3,dtype=int)
    objective,gradient=likelihood_and_gradient(theta,x,y,group,80)
    direct=quad(lambda z:np.exp(np.sum(y*(x@theta[:-1]+1.1*z)-np.logaddexp(0,x@theta[:-1]+1.1*z)))*np.exp(-z*z/2)/np.sqrt(2*np.pi),-np.inf,np.inf,epsabs=1e-12)[0]
    assert abs(objective+np.log(direct))<1e-9
    numerical=[]
    for j in range(3):
        offset=np.eye(3)[j]*1e-5;numerical.append((likelihood_and_gradient(theta+offset,x,y,group,80)[0]-likelihood_and_gradient(theta-offset,x,y,group,80)[0])/2e-5)
    assert np.allclose(gradient,numerical,atol=1e-7)
    assert abs(objective-likelihood_and_gradient(theta,x,y,np.arange(3),80)[0])>1e-4
    boundary=fit_glmm_core(np.ones((90,1)),np.tile([0,1,1],30),np.repeat(np.arange(30),3));assert boundary['status']=='fitted' and boundary['boundary'] and boundary['sd']==0,boundary
    assert abs(boundary['beta'][0]-math.log(2))<1e-6
    assert fit_glmm_core(np.ones((10,1)),np.arange(10)%2,np.arange(10))['status']=='not_estimable'
    assert fit_glmm_core(np.ones((12,2)),np.arange(12)%2,np.repeat(np.arange(4),3))['reason']=='rank_deficient_design'
    assert fit_glmm_core(np.ones((12,1)),np.ones(12),np.repeat(np.arange(4),3))['reason'].startswith('fixed_effect_separation')
    rows=fixture(240);weights=study_weights(rows);fitted=fit_glmm_h2(rows,weights);assert fitted['status']=='glmm_fitted',fitted
    assert fitted['question_clusters']==240 and fitted['clusters_with_multiple_eligible_observations']==240
    assert fitted['random_intercept_SD']>.2 and not fitted['variance_boundary']
    refined=fit_glmm_h2(rows,weights,nodes=80,max_nodes=160);assert refined['status']=='glmm_fitted',refined
    assert max(abs(fitted['standardised_marginal_rates'][arm]-refined['standardised_marginal_rates'][arm]) for arm in ['c1','c2','c3'])<1e-5
    assert abs(fitted['random_intercept_SD']-refined['random_intercept_SD'])<.005
    coarse=fit_glmm_h2(rows,weights,nodes=2,max_nodes=4)
    assert coarse['status']!='glmm_fitted',coarse
    assert fitted['standardised_marginal_rates']['c1']<fitted['standardised_marginal_rates']['c2']<fitted['standardised_marginal_rates']['c3']
    assert all(0<=v<=1 for v in fitted['standardised_marginal_rates'].values())
    assert max(abs(fitted['standardised_marginal_rates'][k]-fitted['conditional_zero_intercept_rates_diagnostic'][k]) for k in ['c1','c2','c3'])>.001
    small=fixture(90,17);bootstrap=bootstrap_glmm(small,study_weights(small),a.bootstrap_replicates,13)
    assert bootstrap['status']=='candidate_GLMM_sensitivity' and bootstrap['valid_replicates']>0,bootstrap
    assert bootstrap['valid_replicates']+bootstrap['failed_replicates']==a.bootstrap_replicates
    assert all(0<=v<=1 for arm in ['c1','c2','c3'] for v in bootstrap['intervals'][arm])
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps({'scope':'Synthetic/numerical checks only; no pilot or main outcome fits','tests':['Independent direct-integration agreement','Joint cluster likelihood vs independent observations','Analytic gradient vs finite differences','Zero-variance logistic limit','Variance-boundary fit','Rank, separation and absent-repeat-information handling','Marginal vs conditional prediction','Synthetic correlated-question fitting','End-to-end clustered bootstrap'],'marginal_probability_reference':reference,'boundary_fit':{'SD':boundary['sd'],'intercept':float(boundary['beta'][0])},'synthetic_fit':fitted,'higher_resolution_refit':refined,'insufficient_resolution_test':coarse,'bootstrap':bootstrap},indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':'GLMM numerical and synthetic checks passed','synthetic_random_SD':fitted['random_intercept_SD'],'fit_nodes':fitted['fit_nodes'],'checked_nodes':fitted['prediction_nodes'],'bootstrap_valid':bootstrap['valid_replicates'],'bootstrap_failed':bootstrap['failed_replicates']}))

if __name__=='__main__':main()
