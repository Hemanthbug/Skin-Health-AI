"""
Video Processor
===============
Extracts frames from uploaded video files, selects sharp/high-quality
frames, runs ConvNeXt inference on each frame, aggregates predictions,
and generates Grad-CAM for the top-confidence frames.

Pipeline:
  1. Open video with OpenCV
  2. Extract 1 frame every N seconds (default: every 2s, max 30 frames)
  3. Filter by Laplacian variance (sharpness gate)
  4. Run ConvNeXt on each frame → (class, confidence, embedding)
  5. Aggregate across frames:
       - Final class: highest mean class probability
       - Model score: mean probability of the selected class
       - Top-3: mean class probabilities
  6. Generate Grad-CAM for top-3 highest-confidence frames
  7. Save selected frame images to outputs/frames/
  8. Return VideoAnalysisResult
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from app.config import get_settings
from app.ml.transforms import get_transforms
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

# ── Constants ─────────────────────────────────────────────────────────────────
FRAME_INTERVAL_SEC   = 2       # extract 1 frame every N seconds
MAX_FRAMES           = 30      # hard cap on frames to analyse
SHARPNESS_THRESHOLD  = 80.0    # Laplacian variance below this → blurry, skip
GRADCAM_TOP_FRAMES   = 3       # generate Grad-CAM for top-N confidence frames


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class FrameResult:
    frame_idx:      int
    timestamp_sec:  float
    predicted_class: str
    confidence:     float
    class_probs:    dict[str, float]   # {class_name: probability}
    embedding:      list[float]
    frame_path:     str                # saved frame image path
    sharpness:      float


@dataclass
class VideoAnalysisResult:
    predicted_class:    str
    confidence:         float
    top_3_predictions:  list[dict]     # [{class_name, confidence}]
    n_frames_total:     int
    n_frames_analysed:  int
    frame_results:      list[FrameResult]
    gradcam_frames:     list[dict]     # [{frame_path, overlay_url, class_name, confidence}]
    embedding:          list[float]    # average embedding across frames
    class_scores:       list[dict] = field(default_factory=list)  # mean score for every class


# ── Frame extraction ──────────────────────────────────────────────────────────

def _laplacian_variance(frame_bgr: np.ndarray) -> float:
    """Measure sharpness via Laplacian variance. Higher = sharper."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_frames(
    video_path: str,
    interval_sec: float = FRAME_INTERVAL_SEC,
    max_frames:   int   = MAX_FRAMES,
    sharpness_threshold: float = SHARPNESS_THRESHOLD,
    output_dir:   str | None = None,
) -> list[dict]:
    """
    Extract frames from a video at fixed time intervals.

    Returns list of dicts:
        {frame_idx, timestamp_sec, frame_bgr, frame_path, sharpness}
    """
    out_dir = Path(output_dir or f"{settings.output_dir}/frames")
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps

    interval_frames = max(1, int(fps * interval_sec))

    logger.info(
        "Video: fps=%.1f total_frames=%d duration=%.1fs interval_frames=%d",
        fps, total_frames, duration_sec, interval_frames,
    )

    extracted: list[dict] = []
    frame_idx  = 0
    kept_count = 0

    while cap.isOpened() and kept_count < max_frames:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        if frame_idx % interval_frames == 0:
            sharpness = _laplacian_variance(frame_bgr)

            if sharpness >= sharpness_threshold:
                uid        = uuid.uuid4().hex[:12]
                frame_path = str(out_dir / f"frame_{uid}.jpg")
                cv2.imwrite(frame_path, frame_bgr)

                extracted.append({
                    "frame_idx":     frame_idx,
                    "timestamp_sec": round(frame_idx / fps, 2),
                    "frame_bgr":     frame_bgr,
                    "frame_path":    frame_path,
                    "sharpness":     sharpness,
                })
                kept_count += 1
            else:
                logger.debug("Frame %d skipped (sharpness=%.1f)", frame_idx, sharpness)

        frame_idx += 1

    cap.release()
    logger.info("Extracted %d usable frames from %d candidates", kept_count, frame_idx // interval_frames + 1)
    return extracted


# ── Per-frame inference ───────────────────────────────────────────────────────

def _bgr_to_tensor(frame_bgr: np.ndarray) -> torch.Tensor:
    """Convert OpenCV BGR frame → normalised (1,3,224,224) tensor."""
    rgb  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil  = Image.fromarray(rgb)
    from app.ml.model_loader import get_inference_transform
    tfm  = get_inference_transform()
    return tfm(pil).unsqueeze(0)


def run_frame_inference(
    frame_data: dict,
    model:        torch.nn.Module,
    class_mapping: dict[int, str],
    device:       torch.device,
) -> FrameResult:
    """Run ConvNeXt on a single frame. Returns FrameResult."""
    from app.ml.image_model import predict_image

    tensor = _bgr_to_tensor(frame_data["frame_bgr"])
    result = predict_image(model, tensor, class_mapping, device, top_k=len(class_mapping))

    # Build full probability dict
    class_probs = {p["class_name"]: p["confidence"] for p in result["top_k_predictions"]}

    return FrameResult(
        frame_idx      = frame_data["frame_idx"],
        timestamp_sec  = frame_data["timestamp_sec"],
        predicted_class= result["predicted_class"],
        confidence     = result["confidence"],
        class_probs    = class_probs,
        embedding      = result["embedding"],
        frame_path     = frame_data["frame_path"],
        sharpness      = frame_data["sharpness"],
    )


# ── Aggregation ───────────────────────────────────────────────────────────────

def aggregate_frame_results(
    frame_results: list[FrameResult],
    class_mapping: dict[int, str],
    top_k: int = 3,
) -> dict[str, Any]:
    """
    Aggregate per-frame predictions into a single video-level prediction.

    Strategy:
      - Mean full class probability distribution across frames
      - Average embedding: mean across all frames
      - Top-3: highest mean class probabilities
    """
    if not frame_results:
        raise ValueError("No frame results to aggregate")

    all_classes = list(class_mapping.values())

    # Average full distributions. Vote agreement is not model confidence:
    # repeated identical 52% frames must remain near 52%, not become 100%.
    class_scores: dict[str, float] = {c: 0.0 for c in all_classes}
    for fr in frame_results:
        probabilities = np.array([fr.class_probs.get(c, 0.0) for c in all_classes])
        if not np.isfinite(probabilities).all() or (probabilities < 0).any() or probabilities.sum() <= 0:
            raise ValueError("Frame probabilities must form a finite positive distribution")
        probabilities = probabilities / probabilities.sum()  # account for serialization rounding
        for cls, probability in zip(all_classes, probabilities):
            class_scores[cls] += float(probability) / len(frame_results)

    # Sort
    sorted_classes = sorted(class_scores.items(), key=lambda x: x[1], reverse=True)
    predicted_class = sorted_classes[0][0]
    confidence      = round(sorted_classes[0][1], 4)

    top_3 = [
        {"class_name": cls, "confidence": round(conf, 4)}
        for cls, conf in sorted_classes[:top_k]
    ]

    # Average embedding
    embeddings  = np.array([fr.embedding for fr in frame_results])
    avg_embedding = embeddings.mean(axis=0).tolist()

    return {
        "predicted_class":   predicted_class,
        "confidence":        confidence,
        "top_3_predictions": top_3,
        "class_scores":      [{"class_name": c, "confidence": round(v, 4)} for c, v in sorted_classes],
        "avg_embedding":     avg_embedding,
    }


# ── Grad-CAM for top frames ───────────────────────────────────────────────────

def generate_gradcam_for_top_frames(
    frame_results:  list[FrameResult],
    model:          torch.nn.Module,
    class_mapping:  dict[int, str],
    device:         torch.device,
    n_frames:       int = GRADCAM_TOP_FRAMES,
) -> list[dict]:
    """
    Generate Grad-CAM overlays for the top-N highest-confidence frames.
    Returns list of dicts with frame info + overlay URLs.
    """
    from app.explainability.gradcam import generate_gradcam

    # Sort by confidence descending, pick top N
    top_frames = sorted(frame_results, key=lambda f: f.confidence, reverse=True)[:n_frames]

    gradcam_outputs = []
    for fr in top_frames:
        try:
            # Get class index for this frame's prediction
            cls_idx = next(
                (k for k, v in class_mapping.items() if v == fr.predicted_class), 0
            )
            # Re-read frame from disk (BGR → tensor)
            frame_bgr = cv2.imread(fr.frame_path)
            if frame_bgr is None:
                continue

            tensor = _bgr_to_tensor(frame_bgr)
            gc = generate_gradcam(
                model=model,
                image_tensor=tensor,
                class_idx=cls_idx,
                device=device,
                original_image_path=fr.frame_path,
            )

            gradcam_outputs.append({
                "frame_path":     fr.frame_path,
                "frame_url":      f"/outputs/frames/{Path(fr.frame_path).name}",
                "overlay_url":    gc.get("overlay_url"),
                "model_input_url": gc.get("model_input_url"),
                "gradcam_version": gc.get("version"),
                "heatmap_url":    gc.get("heatmap_url"),
                "timestamp_sec":  fr.timestamp_sec,
                "predicted_class": fr.predicted_class,
                "confidence":     fr.confidence,
                "gradcam_success": gc.get("success", False),
            })
        except Exception as exc:
            logger.warning("Grad-CAM failed for frame %d: %s", fr.frame_idx, exc)

    return gradcam_outputs


# ── Main entry point ──────────────────────────────────────────────────────────

def process_video(
    video_path: str,
    model:          torch.nn.Module,
    class_mapping:  dict[int, str],
    device:         torch.device,
    interval_sec:   float = FRAME_INTERVAL_SEC,
    max_frames:     int   = MAX_FRAMES,
    sharpness_threshold: float = SHARPNESS_THRESHOLD,
    gradcam_frames: int   = GRADCAM_TOP_FRAMES,
) -> VideoAnalysisResult:
    """
    Full video analysis pipeline.

    Args:
        video_path      : path to uploaded video file
        model           : loaded ConvNeXtSkinClassifier
        class_mapping   : {idx: class_name}
        device          : inference device
        interval_sec    : seconds between extracted frames
        max_frames      : max frames to analyse
        sharpness_threshold: minimum Laplacian variance
        gradcam_frames  : number of top frames to apply Grad-CAM

    Returns VideoAnalysisResult
    """
    # Step 1: extract frames
    raw_frames = extract_frames(
        video_path, interval_sec, max_frames, sharpness_threshold
    )
    n_total = len(raw_frames)

    if n_total == 0:
        # All frames were blurry or video too short — lower the threshold and retry
        logger.warning("No sharp frames found — retrying with lower sharpness threshold")
        raw_frames = extract_frames(
            video_path, interval_sec, max_frames,
            sharpness_threshold=10.0,      # very permissive fallback
        )

    if not raw_frames:
        raise ValueError("Could not extract any usable frames from the video")

    # Step 2: per-frame inference
    frame_results: list[FrameResult] = []
    for fd in raw_frames:
        try:
            fr = run_frame_inference(fd, model, class_mapping, device)
            frame_results.append(fr)
        except Exception as exc:
            logger.warning("Frame %d inference failed: %s", fd["frame_idx"], exc)

    if not frame_results:
        raise ValueError("All frame inferences failed")

    # Step 3: aggregate
    agg = aggregate_frame_results(frame_results, class_mapping)

    # Step 4: Grad-CAM for top frames
    gc_results = generate_gradcam_for_top_frames(
        frame_results, model, class_mapping, device, n_frames=gradcam_frames
    )

    return VideoAnalysisResult(
        predicted_class   = agg["predicted_class"],
        confidence        = agg["confidence"],
        top_3_predictions = agg["top_3_predictions"],
        n_frames_total    = n_total,
        n_frames_analysed = len(frame_results),
        frame_results     = frame_results,
        gradcam_frames    = gc_results,
        embedding         = agg["avg_embedding"],
        class_scores      = agg["class_scores"],
    )
