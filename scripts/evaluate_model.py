"""Evaluate by class NAME, never by independently assigned ImageFolder indices."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from sklearn.metrics import accuracy_score, classification_report, f1_score
from app.ml.image_model import load_checkpoint, load_class_mapping
from app.ml.transforms import get_transforms, load_oriented_rgb


def evaluate(checkpoint, mapping_path, test_dir, output, batch_size=16, manifest=None):
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    model = load_checkpoint(checkpoint, device)
    mapping = load_class_mapping(mapping_path)
    if set(mapping) != set(range(model.num_classes)) or len(set(mapping.values())) != len(mapping):
        raise ValueError('Checkpoint and class mapping are incompatible')
    embedded = model.checkpoint_metadata.get('class_mapping')
    if embedded and {int(k): v for k, v in embedded.items()} != mapping:
        raise ValueError('External mapping disagrees with checkpoint label order')
    dataset = ImageFolder(test_dir, transform=get_transforms('test'), loader=load_oriented_rgb)
    if manifest:
        records = json.loads(Path(manifest).read_text())
        allowed = {r['file']:r for r in records if r['split']=='test' and not r['reasons']}
        selected = [(p, label) for p, label in dataset.samples if Path(p).relative_to(test_dir).as_posix() in allowed]
        if len(selected) != len(allowed) or not selected:
            raise ValueError('Manifest test files are missing or empty')
        for path, label in selected:
            record = allowed[Path(path).relative_to(test_dir).as_posix()]
            image = load_oriented_rgb(path)
            digest = hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
            if record['label'] != dataset.classes[label] or record['pixel_sha256'] != digest:
                raise ValueError('Image or label changed since manifest preparation')
        dataset.samples = selected
        dataset.imgs = selected
        dataset.targets = [label for _,label in selected]
    truth, predicted, probabilities = [], [], []
    for images, labels in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        with torch.inference_mode():
            logits, _ = model(images.to(device))
            probs = logits.softmax(1).cpu()
        truth.extend(dataset.classes[i] for i in labels.tolist())
        predicted.extend(mapping[i] for i in probs.argmax(1).tolist())
        probabilities.extend(probs.max(1).values.tolist())
        print(f'Evaluated {len(truth)}/{len(dataset)}', flush=True)
    names = sorted(set(truth) | set(mapping.values()))
    supported = [i for i, name in enumerate(truth) if name in mapping.values()]
    report = {
        'checkpoint': str(checkpoint),
        'checkpoint_sha256': hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        'preprocessing': 'EXIF transpose, RGB, resize shortest edge 256, center crop 224, ImageNet normalization',
        'review_manifest': str(manifest) if manifest else None,
        'review_manifest_sha256': hashlib.sha256(Path(manifest).read_bytes()).hexdigest() if manifest else None,
        'test_directory': str(test_dir), 'samples': len(truth),
        'unsupported_classes': sorted(set(truth) - set(mapping.values())),
        'accuracy_all_classes': accuracy_score(truth, predicted),
        'macro_f1_all_classes': f1_score(truth, predicted, labels=names, average='macro', zero_division=0),
        'accuracy_supported_classes': accuracy_score([truth[i] for i in supported], [predicted[i] for i in supported]) if supported else None,
        'per_class': classification_report(truth, predicted, labels=names, output_dict=True, zero_division=0),
        'predictions': [{'file': str(Path(p).relative_to(test_dir)), 'expected': y, 'predicted': yp, 'score': score}
                        for (p, _), y, yp, score in zip(dataset.samples, truth, predicted, probabilities)],
        'limitations': 'Folder labels are not independently reviewed. No patient-level split metadata is available. Scores are uncalibrated.'
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ('per_class', 'predictions')}, indent=2))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default=str(ROOT/'models/convnext_skin_best.pth'))
    p.add_argument('--mapping', default=str(ROOT/'models/class_mapping.json'))
    p.add_argument('--test-dir', default=str(ROOT/'data/raw_images/test'))
    p.add_argument('--output', default=str(ROOT/'outputs/reports/baseline_evaluation.json'))
    p.add_argument('--manifest', help='Local review manifest; verify and evaluate eligible test files only')
    a = p.parse_args()
    evaluate(a.checkpoint, a.mapping, a.test_dir, a.output, manifest=a.manifest)
