"""Exercise distinctions that affect study eligibility and missingness."""
from scoring_policy import answer_eligibility,statement_alignment,fixed_denominator_bounds,observed_score
p=answer_eligibility({'status':'answer','answer':'Maybe'},'c1')
assert p['maybe_label'] and not p['explicit_abstention'] and p['decisive_support_eligible']
p=answer_eligibility({'status':'malformed','answer':None},'c1')
assert p['substantive_answering'] is None and p['substantive_review_needed'] and not p['decisive_support_eligible']
assert not answer_eligibility({'status':'answer','answer':'yes'},'r2')['context_judging_applicable']
assert statement_alignment(['Mowat-Wilson syndrome'],['Mowil-Wilson syndrome'])['candidate_primary_score_eligible'] is False
assert statement_alignment(['A  B'],['A B'])['candidate_primary_score_eligible'] is True
assert statement_alignment(['A and B'],['A','B'])['candidate_primary_score_eligible'] is False
b=fixed_denominator_bounds(2,3,5);assert b['observed_rate']==.4 and b['lower_bound']==.2 and b['upper_bound']==.7
assert fixed_denominator_bounds(0,0,0)['observed_rate'] is None
assert fixed_denominator_bounds(0,0,4)['lower_bound']==0 and fixed_denominator_bounds(0,0,4)['upper_bound']==1
assert observed_score(None,'missing')['value'] is None
for args in [(float('nan'),'completed'),(0,'missing')]:
 try:observed_score(*args)
 except ValueError:pass
 else:raise AssertionError('Invalid score accepted')
print('Maybe/abstention, malformed eligibility, R2, wording drift and missingness-bound checks passed')
