import importlib.util
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('triage_thresholds',Path(__file__).resolve().parents[2]/'scripts/triage_thresholds.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
select_threshold=module.select_threshold


def test_highest_threshold_meets_target_not_minimum_positive():
    y=[1]*10+[0]*3
    p=[.1,.2,.3,.4,.5,.6,.7,.8,.9,1.,.15,.18,.05]
    assert select_threshold(y,p,.9)==.2
    assert select_threshold(y,p,1.)==.1


def test_ties_are_kept_without_exceeding_miss_budget():
    assert select_threshold([1,1,1,1,0],[.2,.2,.8,.9,.1],.75)==.2

@pytest.mark.parametrize('y,p,target',[([0],[.5],.9),([1],[.5],.9),([0,1],[.2,float('nan')],.9),([0,1],[.2,.8],0)])
def test_invalid_validation_inputs_fail(y,p,target):
    with pytest.raises(ValueError):select_threshold(y,p,target)
