import pytest
from app.recommendation.engine import build_recommendation
from app.prediction.schemas import ImagePredictionResponse, TriageOut, default_triage

@pytest.mark.parametrize('confidence',[0.,.499,.6,.9,.999,1.])
@pytest.mark.parametrize('risk',['low','medium','high'])
def test_unvalidated_model_never_assigns_an_urgency_tier(confidence,risk):
    result=build_recommendation('Acne and Rosacea Photos',confidence,{'risk':risk,'group':'SECRET_GROUP','primary_layer':'SECRET_LAYER','cause_features':['SECRET_CAUSE'],'treatment_category':['SECRET_DRUG']})
    assert result['risk']=='uncertain'
    assert result['possible_triggers']==[]
    assert 'Acne' not in str(result) and 'SECRET' not in str(result)
    assert 'cannot reliably determine' in result['summary']
    assert any('dermatologist' in x for x in result['care_steps'])


def test_policy_cannot_claim_validation():
    data=default_triage().model_dump()
    assert data['status']=='review_required'
    assert data['model_validated'] is False
    data['model_validated']=True
    with pytest.raises(ValueError): TriageOut(**data)
