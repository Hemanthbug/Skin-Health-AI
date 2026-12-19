"""Candidate classifier format, deliberately separate from the deployed model."""
from PIL import Image, ImageOps
import torch
from torch import nn
import torch.nn.functional as F
from torchvision import transforms


class FullImage:
    """Preserve the whole field of view, padding instead of cropping it away."""
    def __init__(self, size=224): self.size = size
    def __call__(self, image):
        image = ImageOps.exif_transpose(image).convert('RGB')
        return ImageOps.pad(image, (self.size, self.size), method=Image.Resampling.BICUBIC,
                            color=(124,116,104))


def research_transform():
    return transforms.Compose([FullImage(), transforms.ToTensor(),
        transforms.Normalize((.485,.456,.406),(.229,.224,.225))])


def backbone_kwargs(name):
    """DINOv2 weights default to 518 px input; we train and serve at 224 px."""
    return {'img_size': 224} if 'dinov2' in name else {}


_NAMES = {'convnext_tiny': 'ConvNeXt-Tiny', 'convnext_small': 'ConvNeXt-Small', 'convnext_base': 'ConvNeXt-Base',
          'vit_base_patch14_dinov2': 'DINOv2-Base', 'vit_small_patch14_dinov2': 'DINOv2-Small'}


def describe(model) -> str:
    """Readable backbone name, e.g. 'ConvNeXt-Tiny' or 'DINOv2-Base'."""
    arch = getattr(model.backbone, 'pretrained_cfg', {}).get('architecture', '')
    return _NAMES.get(arch, arch or 'unknown backbone')


class ResearchClassifier(nn.Module):
    def __init__(self, backbone, classes, pretrained=False, scale=1.0, drop_path=0.0):
        super().__init__()
        import timm
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0,
                                          drop_path_rate=drop_path, **backbone_kwargs(backbone))
        # Pooled output width: some timm models (e.g. MobileNetV3) expose a wider
        # head_hidden_size than num_features. For ConvNeXt/EfficientNet they match.
        width = getattr(self.backbone, 'head_hidden_size', None) or self.backbone.num_features
        self.head = nn.Linear(width, classes)
        # Logits are computed on L2-normalised features; a fine-tuned head needs a
        # fixed scale so softmax is not capped near uniform. Linear-probe heads use 1.0.
        self.scale = float(scale)

    def features(self, x): return F.normalize(self.backbone(x), dim=1)
    def forward(self, x): return self.head(self.features(x)) * self.scale


def load_candidate(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('format') not in {'research-classifier-v1', 'research-classifier-v2'}:
        raise ValueError('Unsupported candidate format')
    model = ResearchClassifier(state['backbone'], len(state['classes']), scale=state.get('scale', 1.0))
    model.load_state_dict(state['state_dict'])
    model.eval()
    return model, state['classes']


def is_candidate_checkpoint(path) -> bool:
    """True if the file is a research-classifier checkpoint (v1 or v2)."""
    try:
        state = torch.load(path, map_location='cpu', weights_only=True)
    except Exception:
        return False
    return isinstance(state, dict) and state.get('format') in {'research-classifier-v1', 'research-classifier-v2'}


class AppModelAdapter(nn.Module):
    """Expose a ResearchClassifier through the app's model interface.

    The app expects ``model(x) -> (logits, embedding)``, ``num_classes`` and
    ``backbone.stages`` (for Grad-CAM). Features are computed once per forward so
    Grad-CAM hooks see a single, consistent pass.
    """
    def __init__(self, inner: ResearchClassifier, classes):
        super().__init__()
        self.inner = inner
        self.backbone = inner.backbone
        self.num_classes = len(classes)
        self.checkpoint_metadata = {}

    def forward(self, x):
        features = self.inner.features(x)
        return self.inner.head(features) * self.inner.scale, features


ENSEMBLE_FORMAT = 'research-ensemble-v1'


def is_ensemble_manifest(path) -> bool:
    """True if the file is a JSON manifest listing research-classifier members."""
    import json
    from pathlib import Path
    path = Path(path)
    if path.suffix != '.json' or not path.is_file():
        return False
    try:
        return json.loads(path.read_text()).get('format') == ENSEMBLE_FORMAT
    except Exception:
        return False


def load_ensemble(path):
    """Load every member listed in an ensemble manifest (paths relative to it)."""
    import json
    from pathlib import Path
    path = Path(path)
    manifest = json.loads(path.read_text())
    if manifest.get('format') != ENSEMBLE_FORMAT or len(manifest.get('members', [])) < 2:
        raise ValueError('Ensemble manifest needs format research-ensemble-v1 and at least 2 members')
    members, classes, files = [], None, []
    for rel in manifest['members']:
        member_path = (path.parent / rel).resolve()
        model, member_classes = load_candidate(member_path)
        if classes is not None and member_classes != classes:
            raise ValueError(f'Class list differs in ensemble member {rel}')
        classes = member_classes
        members.append(model); files.append(member_path)
    return members, classes, files


class EnsembleAdapter(nn.Module):
    """Average the class probabilities of several ResearchClassifiers.

    Returns log(mean probability) as logits, so the app's softmax gives back the
    averaged probabilities exactly. Grad-CAM hooks the first member's last stage;
    the gradient still comes from the ensemble output.
    """
    def __init__(self, members, classes):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.backbone = members[0].backbone
        self.num_classes = len(classes)
        self.checkpoint_metadata = {}

    def forward(self, x):
        features = [m.features(x) for m in self.members]
        probs = torch.stack([torch.softmax(m.head(f) * m.scale, dim=1)
                             for m, f in zip(self.members, features)]).mean(0)
        return torch.log(probs.clamp_min(1e-12)), features[0]
