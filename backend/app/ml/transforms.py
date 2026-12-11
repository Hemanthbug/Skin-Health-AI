"""
Image transforms for ConvNeXt training and inference.

ImageNet mean/std are used because ConvNeXt uses ImageNet pretrained weights.
Train augmentation is aggressive to improve generalisation across the 20 classes.
"""

from torchvision import transforms
from PIL import Image, ImageOps


def load_oriented_rgb(path):
    """Match the API's EXIF orientation when loading evaluation/training images."""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert('RGB')

# ── ImageNet normalisation constants ─────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

IMAGE_SIZE = 224          # ConvNeXt-Tiny native size
RESIZE_TO  = 256          # Resize before centre-crop on val/test


# ── Training transforms ───────────────────────────────────────────────────────
# Aggressive augmentation to fight the class imbalance and improve robustness.
train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(degrees=20),
    transforms.ColorJitter(
        brightness=0.3,
        contrast=0.3,
        saturation=0.2,
        hue=0.05,
    ),
    transforms.RandomGrayscale(p=0.05),
    transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), shear=10),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    transforms.RandomErasing(p=0.15, scale=(0.02, 0.1)),
])

# ── Validation / test transforms ──────────────────────────────────────────────
val_transforms = transforms.Compose([
    transforms.Resize(RESIZE_TO),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# Alias — identical to val for inference
inference_transforms = val_transforms


def get_transforms(split: str) -> transforms.Compose:
    """
    Return the correct transform pipeline for the given split.

    Args:
        split: "train" | "val" | "test" | "inference"
    """
    split = split.lower()
    if split == "train":
        return train_transforms
    if split in {"val", "test", "inference"}:
        return val_transforms
    raise ValueError(f"Unknown split '{split}'. Use train | val | test | inference.")
