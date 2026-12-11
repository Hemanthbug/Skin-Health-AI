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


class ResearchClassifier(nn.Module):
    def __init__(self, backbone, classes, pretrained=False, scale=1.0):
        super().__init__()
        import timm
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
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
