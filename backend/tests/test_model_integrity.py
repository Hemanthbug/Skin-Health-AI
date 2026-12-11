"""Model identity and input alignment regressions."""
import json
from types import SimpleNamespace
import pytest
import torch
from PIL import Image, ImageOps


@pytest.mark.parametrize('mapping,embedded', [
    ({'0':'a'}, {}),
    ({'0':'a','1':'a'}, {}),
    ({'0':'b','1':'a'}, {'0':'a','1':'b'}),
])
def test_loader_rejects_missing_duplicate_or_reordered_labels(tmp_path, monkeypatch, mapping, embedded):
    from app.ml import model_loader, image_model
    checkpoint=tmp_path/'model.pth'
    checkpoint.touch()
    labels=tmp_path/'mapping.json'
    labels.write_text(json.dumps(mapping))
    monkeypatch.setattr(model_loader, '_model', None)
    monkeypatch.setattr(model_loader, '_class_mapping', {})
    monkeypatch.setattr(model_loader, '_model_info', {})
    monkeypatch.setattr(image_model, 'load_checkpoint', lambda *args: SimpleNamespace(num_classes=2, checkpoint_metadata={'class_mapping':embedded}))
    assert model_loader.load_image_model(str(checkpoint),str(labels)) is False
    assert not model_loader.is_model_loaded()
    assert model_loader.get_class_mapping() == {}


def test_preprocessing_applies_exif_orientation(tmp_path):
    from app.prediction.service import preprocess_image
    from app.ml.transforms import get_transforms
    image=Image.new('RGB',(400,200),'red')
    image.paste('blue',(200,0,400,200))
    exif=Image.Exif(); exif[274]=6
    path=tmp_path/'oriented.jpg'
    image.save(path,exif=exif)
    with Image.open(path) as original:
        expected=get_transforms('inference')(ImageOps.exif_transpose(original).convert('RGB')).unsqueeze(0)
    assert torch.equal(preprocess_image(str(path)),expected)
    from app.ml.transforms import load_oriented_rgb
    evaluated = get_transforms('test')(load_oriented_rgb(path)).unsqueeze(0)
    assert torch.equal(evaluated, preprocess_image(str(path)))
