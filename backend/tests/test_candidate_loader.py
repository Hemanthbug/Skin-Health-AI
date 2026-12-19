"""The app can load a research-classifier checkpoint behind MODEL_PATH."""
import torch
from PIL import Image

from app.ml import model_loader
from app.ml.research_classifier import ResearchClassifier

CLASSES = ['Acne and Rosacea Photos', 'Eczema Photos', 'Psoriasis pictures Lichen Planus and related diseases']


def _candidate(tmp_path, seed=0):
    torch.manual_seed(seed)
    model = ResearchClassifier('convnext_atto', len(CLASSES), scale=16.0)   # tiny ConvNeXt, no download
    path = tmp_path / f'best{seed}.pt'
    torch.save({'format': 'research-classifier-v2', 'backbone': 'convnext_atto', 'classes': CLASSES,
                'scale': 16.0, 'state_dict': model.state_dict()}, path)
    return path


def test_candidate_loads_with_embedded_classes_and_padding(tmp_path, monkeypatch):
    monkeypatch.setattr(model_loader, '_device', torch.device('cpu'))
    assert model_loader.load_image_model(str(_candidate(tmp_path)), str(tmp_path / 'missing.json'))
    try:
        assert model_loader.get_class_mapping() == dict(enumerate(CLASSES))
        info = model_loader.get_model_info()
        assert info['preprocessing'] == 'full-image-pad-224' and info['classes'] == 3

        # Padding keeps the whole wide image instead of center-cropping it away.
        tensor = model_loader.get_inference_transform()(Image.new('RGB', (400, 100), (200, 40, 40)))
        assert tuple(tensor.shape) == (3, 224, 224)

        logits, features = model_loader.get_image_model()(tensor.unsqueeze(0))
        assert logits.shape == (1, 3) and features.shape[0] == 1
    finally:
        model_loader._model, model_loader._preprocessing = None, 'center-crop-224'


def test_gradcam_runs_on_candidate(tmp_path, monkeypatch):
    from app.explainability.gradcam import generate_gradcam
    monkeypatch.setattr(model_loader, '_device', torch.device('cpu'))
    assert model_loader.load_image_model(str(_candidate(tmp_path)), str(tmp_path / 'missing.json'))
    try:
        image_path = tmp_path / 'skin.jpg'
        Image.new('RGB', (300, 200), (180, 90, 90)).save(image_path)
        tensor = model_loader.get_inference_transform()(Image.open(image_path)).unsqueeze(0)
        result = generate_gradcam(model_loader.get_image_model(), tensor, 0, torch.device('cpu'),
                                  str(image_path), output_dir=str(tmp_path / 'cam'))
        assert result['success'], result.get('error')
    finally:
        model_loader._model, model_loader._preprocessing = None, 'center-crop-224'


def test_missing_checkpoint_still_reports_not_loaded(tmp_path):
    assert not model_loader.load_image_model(str(tmp_path / 'nope.pt'), str(tmp_path / 'nope.json'))
    assert model_loader.get_inference_transform() is not None


def _ensemble(tmp_path):
    import json
    a, b = _candidate(tmp_path, 0), _candidate(tmp_path, 1)
    (tmp_path / 'ens').mkdir()
    manifest = tmp_path / 'ens' / 'ensemble.json'
    manifest.write_text(json.dumps({'format': 'research-ensemble-v1', 'members': [f'../{a.name}', f'../{b.name}']}))
    return manifest, a, b


def test_ensemble_averages_member_probabilities(tmp_path, monkeypatch):
    from app.ml.research_classifier import load_candidate
    monkeypatch.setattr(model_loader, '_device', torch.device('cpu'))
    manifest, a, b = _ensemble(tmp_path)
    assert model_loader.load_image_model(str(manifest), '')
    try:
        assert model_loader.get_model_info()['name'].startswith('Ensemble: ') and model_loader.get_model_info()['name'].count(' + ') == 1
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            got = torch.softmax(model_loader.get_image_model()(x)[0], 1)
            want = sum(torch.softmax(load_candidate(p)[0](x), 1) for p in (a, b)) / 2
        assert torch.allclose(got, want, atol=1e-5)
    finally:
        model_loader._model, model_loader._preprocessing = None, 'center-crop-224'


def test_gradcam_runs_on_ensemble(tmp_path, monkeypatch):
    from app.explainability.gradcam import generate_gradcam
    monkeypatch.setattr(model_loader, '_device', torch.device('cpu'))
    manifest, _, _ = _ensemble(tmp_path)
    assert model_loader.load_image_model(str(manifest), '')
    try:
        image_path = tmp_path / 'skin.jpg'
        Image.new('RGB', (300, 200), (180, 90, 90)).save(image_path)
        tensor = model_loader.get_inference_transform()(Image.open(image_path)).unsqueeze(0)
        result = generate_gradcam(model_loader.get_image_model(), tensor, 0, torch.device('cpu'),
                                  str(image_path), output_dir=str(tmp_path / 'cam'))
        assert result['success'], result.get('error')
    finally:
        model_loader._model, model_loader._preprocessing = None, 'center-crop-224'


def test_ensemble_rejects_mismatched_classes(tmp_path):
    import json
    from app.ml.research_classifier import ResearchClassifier, load_ensemble
    import pytest
    a = _candidate(tmp_path, 0)
    other = tmp_path / 'other.pt'
    m = ResearchClassifier('convnext_atto', 2, scale=16.0)
    torch.save({'format': 'research-classifier-v2', 'backbone': 'convnext_atto', 'classes': ['x', 'y'],
                'scale': 16.0, 'state_dict': m.state_dict()}, other)
    manifest = tmp_path / 'e.json'
    manifest.write_text(json.dumps({'format': 'research-ensemble-v1', 'members': [a.name, other.name]}))
    with pytest.raises(ValueError):
        load_ensemble(manifest)
