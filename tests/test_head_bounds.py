import json
import pytest
from stillstage.presets import choose_preset

@pytest.mark.parametrize('head',[
 [0,0,'bad',10], [float('nan'),0,10,10], [0,0,10,float('inf')],
 [0,0,1e308,1e308], [1e308,0,10,10],
 [0,0,10,-10], [0,0,0,10], [0,0,10,0], [True,0,10,10],
 ['bad',0,10,10], [0,None,10,10], [0,0,10],
])
def test_invalid_head_falls_back_to_validated_actor(head):
    actor={'bbox':[400,100,800,600],'prop':False}
    expected=choose_preset(1600,900,[actor])
    result=choose_preset(1600,900,[dict(actor,heads=[head])])
    assert result==expected
    json.dumps(result,allow_nan=False)

def test_valid_head_weighting_unchanged_and_invalid_ignored():
    actor={'bbox':[400,100,800,600],'prop':False,'heads':[[1000,100,100,100]]}
    result=choose_preset(1600,900,[actor])
    assert result['preset']=='pushR' and result['subject_x']==.656
    mixed=choose_preset(1600,900,[dict(actor,heads=actor['heads']+[[0,0,10,-1]])])
    assert mixed==result
    json.dumps(mixed,allow_nan=False)

def test_finite_contributions_that_overflow_in_sum_use_body():
    actor={'bbox':[400,100,800,600],'prop':False}
    heads=[[1e100,0,1e102,1e103]]*40
    # Each weighted centre is finite, their sum overflows.
    result=choose_preset(1600,900,[dict(actor,heads=heads)])
    assert result==choose_preset(1600,900,[actor])
    json.dumps(result,allow_nan=False)
