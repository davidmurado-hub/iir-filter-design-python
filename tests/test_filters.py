import numpy as np
import pytest
from scipy import signal
from src.filter_design import design_filters
from src.realtime_filter import IIRFilter

@pytest.mark.parametrize('name', list(design_filters()))
def test_reference_and_stability(name):
    b,a = design_filters()[name]
    x = np.random.default_rng(42).normal(size=1000)
    f = IIRFilter(b,a)
    actual = np.r_[f.process(x[:400]),f.process(x[400:])]
    np.testing.assert_allclose(actual,signal.lfilter(b,a,x),rtol=1e-9,atol=1e-10)
    assert np.all(np.abs(np.roots(a)) < 1)

def test_nonunit_a0():
    x = np.arange(10.)
    np.testing.assert_allclose(IIRFilter([2],[2,-.5]).process(x),signal.lfilter([2],[2,-.5],x))
