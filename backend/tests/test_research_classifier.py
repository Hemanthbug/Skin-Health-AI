"""Candidate checkpoint format: v1 linear probes and v2 fine-tunes both load correctly."""
import pytest
import torch

from app.ml.research_classifier import ResearchClassifier, load_candidate

BACKBONE = 'mobilenetv3_small_050'   # tiny timm model, no download (pretrained=False)


def _save(tmp_path, fmt, scale=None):
    model = ResearchClassifier(BACKBONE, 3, scale=scale or 1.0)
    state = {'format': fmt, 'backbone': BACKBONE, 'classes': ['a', 'b', 'c'],
             'state_dict': model.state_dict()}
    if scale is not None:
        state['scale'] = scale
    path = tmp_path / f'{fmt}.pt'
    torch.save(state, path)
    return model, path


def test_v1_candidate_loads_with_unit_scale(tmp_path):
    _, path = _save(tmp_path, 'research-classifier-v1')
    model, classes = load_candidate(path)
    assert model.scale == 1.0 and classes == ['a', 'b', 'c']


def test_v2_candidate_keeps_saved_scale_and_logits(tmp_path):
    original, path = _save(tmp_path, 'research-classifier-v2', scale=16.0)
    loaded, _ = load_candidate(path)
    original.eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        assert loaded.scale == 16.0
        assert torch.allclose(loaded(x), original(x), atol=1e-5)
        assert torch.allclose(loaded(x), loaded.head(loaded.features(x)) * 16.0, atol=1e-5)


def test_unknown_format_is_rejected(tmp_path):
    _, path = _save(tmp_path, 'something-else')
    with pytest.raises(ValueError):
        load_candidate(path)
