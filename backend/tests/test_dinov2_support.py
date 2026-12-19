"""DINOv2 (vision transformer) checkpoints work in the app like ConvNeXt ones."""
import json

import torch
from PIL import Image

from app.ml import model_loader
from app.ml.research_classifier import ResearchClassifier, backbone_kwargs, describe, load_candidate

CLASSES = ['Acne and Rosacea Photos', 'Eczema Photos', 'Melanoma Skin Cancer Nevi and Moles']
VIT = 'vit_small_patch14_dinov2'      # random weights (pretrained=False): no download
CNN = 'convnext_atto'


def _save(tmp_path, backbone, seed=0):
    torch.manual_seed(seed)
    model = ResearchClassifier(backbone, len(CLASSES), scale=16.0)
    path = tmp_path / f'{backbone}-{seed}.pt'
    torch.save({'format': 'research-classifier-v2', 'backbone': backbone, 'classes': CLASSES,
                'scale': 16.0, 'state_dict': model.state_dict()}, path)
    return path


def _photo(tmp_path):
    path = tmp_path / 'skin.jpg'
    Image.new('RGB', (300, 200), (170, 110, 90)).save(path)
    return path


def _reset():
    model_loader._model, model_loader._preprocessing = None, 'center-crop-224'


def test_dinov2_is_built_for_224_px_input(tmp_path):
    assert backbone_kwargs('vit_base_patch14_dinov2.lvd142m') == {'img_size': 224}
    assert backbone_kwargs('convnext_tiny.in12k_ft_in1k') == {}
    model, classes = load_candidate(_save(tmp_path, VIT))
    with torch.no_grad():
        assert model(torch.randn(2, 3, 224, 224)).shape == (2, len(CLASSES))
    assert describe(model) == 'DINOv2-Small' and classes == CLASSES


def test_gradcam_runs_on_dinov2(tmp_path, monkeypatch):
    from app.explainability.gradcam import generate_gradcam
    monkeypatch.setattr(model_loader, '_device', torch.device('cpu'))
    assert model_loader.load_image_model(str(_save(tmp_path, VIT)), str(tmp_path / 'missing.json'))
    try:
        photo = _photo(tmp_path)
        tensor = model_loader.get_inference_transform()(Image.open(photo)).unsqueeze(0)
        result = generate_gradcam(model_loader.get_image_model(), tensor, 2, torch.device('cpu'),
                                  str(photo), output_dir=str(tmp_path / 'cam'))
        assert result['success'], result.get('error')
    finally:
        _reset()


def test_mixed_ensemble_loads_names_and_averages(tmp_path, monkeypatch):
    monkeypatch.setattr(model_loader, '_device', torch.device('cpu'))
    cnn, vit = _save(tmp_path, CNN), _save(tmp_path, VIT, seed=1)
    manifest = tmp_path / 'ensemble.json'
    manifest.write_text(json.dumps({'format': 'research-ensemble-v1', 'members': [cnn.name, vit.name]}))
    assert model_loader.load_image_model(str(manifest), str(tmp_path / 'missing.json'))
    try:
        info = model_loader.get_model_info()
        assert info['name'].startswith('Ensemble: ') and 'DINOv2-Small' in info['name']
        x = torch.randn(1, 3, 224, 224)
        members = [load_candidate(p)[0] for p in (cnn, vit)]
        with torch.no_grad():
            expected = torch.stack([torch.softmax(m(x), 1) for m in members]).mean(0)
            logits, _ = model_loader.get_image_model()(x)
        assert torch.allclose(torch.softmax(logits, 1), expected, atol=1e-5)
    finally:
        _reset()
