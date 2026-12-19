"""
Grad-CAM for ConvNeXt-Tiny — Fixed
====================================
Correct target layer: stages[-1].blocks[-1]
Output shape: (1, 768, 7, 7) — proper spatial feature map

The old code hooked LayerNorm which produced vertical line artifacts
because LayerNorm output is (B, H, W, C) and the spatial dims are 7x7
but interpreted incorrectly.

Correct pipeline:
  1. Hook stages[-1].blocks[-1]  → (B, 768, 7, 7) activation
  2. Backward from class score   → (B, 768, 7, 7) gradient
  3. Global average pool grads   → (768,) channel weights
  4. Weighted sum of feature maps → (7, 7) CAM
  5. ReLU + resize to (224, 224)
  6. Normalize → JET colormap → blend with original
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from app.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


class _GradCAMHooks:
    def __init__(self):
        self.activations: torch.Tensor | None = None
        self.gradients:   torch.Tensor | None = None
        self._handles: list = []

    def register(self, layer: torch.nn.Module) -> None:
        self._handles.append(layer.register_forward_hook(self._save_act))
        self._handles.append(layer.register_full_backward_hook(self._save_grad))

    def _save_act(self, module, inp, out):
        # out may be tensor or tuple — always take the tensor
        self.activations = (out[0] if isinstance(out, tuple) else out).detach()

    def _save_grad(self, module, grad_inp, grad_out):
        self.gradients = (grad_out[0] if isinstance(grad_out, tuple) else grad_out).detach()

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()


def _get_target_layer(model: torch.nn.Module) -> torch.nn.Module:
    """
    Return the last ConvNeXt block — gives (B, 768, 7, 7) spatial maps.
    This is the correct layer for Grad-CAM in ConvNeXt-Tiny.

    Vision transformers (DINOv2) have no stages. Their output is the class token, so
    the last block's OUTPUT patch tokens get no gradient. The usual layer is the last
    block's first LayerNorm: patch tokens there still reach the class token through
    attention. Activations are tokens (B, N, C), reshaped in _tokens_to_chw.
    """
    if not hasattr(model.backbone, 'stages') and hasattr(model.backbone, 'blocks'):
        return model.backbone.blocks[-1].norm1
    try:
        # Primary: last block of last stage → (B, 768, 7, 7)
        return model.backbone.stages[-1].blocks[-1]
    except (AttributeError, IndexError):
        pass
    try:
        # Fallback: last stage
        return model.backbone.stages[-1]
    except (AttributeError, IndexError):
        pass
    # Last resort
    return model.backbone


def _tokens_to_chw(t: torch.Tensor, prefix: int) -> torch.Tensor:
    """ViT tokens (1, prefix + h*w, C) -> (C, h, w), dropping class/register tokens."""
    patches = t[0, prefix:]
    side = int(round(patches.shape[0] ** 0.5))
    if side * side != patches.shape[0]:
        raise RuntimeError(f"Cannot reshape {patches.shape[0]} patch tokens into a square grid")
    return patches.T.reshape(patches.shape[1], side, side)


def _to_spatial_chw(t: torch.Tensor) -> torch.Tensor:
    """
    Convert any activation tensor to (C, H, W) with H,W > 1.
    ConvNeXt blocks output (B, C, H, W) = (1, 768, 7, 7).
    """
    # Remove batch dim
    if t.ndim == 4:
        t = t[0]   # (C, H, W) or (H, W, C)

    if t.ndim == 3:
        # Detect channel-last (H, W, C): last dim > first two dims
        if t.shape[2] > t.shape[0] and t.shape[2] > t.shape[1]:
            t = t.permute(2, 0, 1)   # → (C, H, W)
        # Ensure spatial dims are > 1
        if t.shape[1] == 1 and t.shape[2] == 1:
            # 1×1 spatial: expand artificially (shouldn't happen with correct layer)
            logger.warning("Activation is 1×1 spatial — wrong target layer")

    return t   # (C, H, W)


def generate_gradcam(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    class_idx: int,
    device: torch.device,
    original_image_path: str,
    output_dir: str | None = None,
) -> dict[str, Any]:

    out_dir = Path(output_dir or f"{settings.output_dir}/gradcam")
    out_dir.mkdir(parents=True, exist_ok=True)

    uid          = uuid.uuid4().hex
    overlay_path = str(out_dir / f"{uid}_overlay.jpg")
    heatmap_path = str(out_dir / f"{uid}_heatmap.jpg")

    hooks        = _GradCAMHooks()
    target_layer = _get_target_layer(model)
    hooks.register(target_layer)
    model.eval()

    try:
        tensor = image_tensor.to(device)

        # ── Forward ──────────────────────────────────────────────────
        model.zero_grad()
        logits, _ = model(tensor)
        if not 0 <= class_idx < logits.shape[1]:
            raise ValueError("Class index is outside checkpoint outputs")
        score     = logits[0, class_idx]

        # ── Backward ─────────────────────────────────────────────────
        score.backward()

        if hooks.activations is None or hooks.gradients is None:
            raise RuntimeError("Hooks did not fire — check target layer")

        # ── Convert to (C, H, W) ──────────────────────────────────────
        if not hasattr(model.backbone, 'stages') and hooks.activations.ndim == 3:
            prefix = getattr(model.backbone, 'num_prefix_tokens', 1)
            acts  = _tokens_to_chw(hooks.activations, prefix)   # (768, 16, 16) for DINOv2-B at 224 px
            grads = _tokens_to_chw(hooks.gradients, prefix)
        else:
            acts  = _to_spatial_chw(hooks.activations)   # (768, 7, 7)
            grads = _to_spatial_chw(hooks.gradients)     # (768, 7, 7)

        C, H, W = acts.shape
        logger.info("Grad-CAM activations: C=%d H=%d W=%d", C, H, W)

        if H < 2 or W < 2:
            raise RuntimeError(f"Spatial dims too small ({H}×{W}) — wrong target layer")

        # ── Global average pool gradients → channel importance ────────
        alpha = grads.mean(dim=(1, 2), keepdim=True)   # (C, 1, 1)

        # ── Weighted sum of activation maps ───────────────────────────
        cam = F.relu((alpha * acts).sum(dim=0))        # (H, W)

        # ── Resize to image resolution ────────────────────────────────
        cam_up = F.interpolate(
            cam.unsqueeze(0).unsqueeze(0).float(),
            size=(224, 224),
            mode='bilinear',
            align_corners=False,
        ).squeeze().cpu().numpy()

        # ── Normalize to [0, 255] ─────────────────────────────────────
        cam_min, cam_max = cam_up.min(), cam_up.max()
        if cam_max - cam_min < 1e-8:
            logger.warning("Grad-CAM is near-zero — low gradient signal")
            cam_up = np.zeros_like(cam_up)
        else:
            cam_up = (cam_up - cam_min) / (cam_max - cam_min)

        cam_uint8 = (cam_up * 255).astype(np.uint8)

        # ── Apply JET colormap ────────────────────────────────────────
        heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

        # Reconstruct the EXACT normalized model input, including its crop.
        # Resizing the full original here shifts CAM coordinates onto unrelated pixels.
        from app.ml.transforms import IMAGENET_MEAN, IMAGENET_STD
        pixels = image_tensor[0].detach().cpu()
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        orig_224 = ((pixels * std + mean).clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        input_path = str(out_dir / f"{uid}_input.jpg")
        Image.fromarray(orig_224).save(input_path, quality=95)

        # ── Blend: 60% original + 40% heatmap ────────────────────────
        overlay = cv2.addWeighted(orig_224, 0.60, heatmap_rgb, 0.40, 0)

        # ── Save ──────────────────────────────────────────────────────
        Image.fromarray(overlay).save(overlay_path, quality=95)
        Image.fromarray(heatmap_rgb).save(heatmap_path, quality=95)

        logger.info("Grad-CAM saved: %s", overlay_path)

        return {
            "success":      True,
            "version":      "aligned-input-v2",
            "model_input_url": f"/outputs/gradcam/{uid}_input.jpg",
            "overlay_path": overlay_path,
            "heatmap_path": heatmap_path,
            "overlay_url":  f"/outputs/gradcam/{uid}_overlay.jpg",
            "heatmap_url":  f"/outputs/gradcam/{uid}_heatmap.jpg",
            "uid":          uid,
            "spatial_size": f"{H}x{W}",
        }

    except Exception as exc:
        logger.error("Grad-CAM failed: %s", exc, exc_info=True)
        return {
            "success": False, "overlay_path": None, "heatmap_path": None,
            "overlay_url": None, "heatmap_url": None, "uid": uid,
            "error": str(exc),
        }
    finally:
        hooks.remove()
        model.zero_grad()


def generate_gradcam_for_frames(
    model, frame_tensors, class_indices, frame_paths, device,
    output_dir=None, max_frames=3,
):
    return [
        generate_gradcam(model, t, ci, device, p, output_dir)
        for t, ci, p in zip(
            frame_tensors[:max_frames],
            class_indices[:max_frames],
            frame_paths[:max_frames],
        )
    ]
