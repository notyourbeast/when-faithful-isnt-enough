"""Check absolute-agreement calculations and undefined-value handling."""
import math
from judge_reliability import icc21,binary_agreement

assert icc21([[0,0,0],[.5,.5,.5],[1,1,1]])['value']==1
# A shared occasion bias preserves ordering but reduces absolute agreement.
assert math.isclose(icc21([[0,.1,.2],[.4,.5,.6],[.8,.9,1]])['value'],16/17,rel_tol=1e-12)
assert icc21([[1,1,1],[1,1,1]])['value'] is None
assert icc21([[.5,.5,.5]])['value'] is None
assert icc21([[0,1,0],[1,0,1]])['value']<0
assert binary_agreement([0,0,1,1],[0,1,0,1])['kappa']==0
assert binary_agreement([1,1],[1,1])['kappa'] is None
assert binary_agreement([],[])['agreement'] is None
try:icc21([[0,float('nan')],[1,1]])
except ValueError:pass
else:raise AssertionError('Nonfinite scores accepted')
print('ICC bias/degeneracy/negative-value and kappa edge-case checks passed')
