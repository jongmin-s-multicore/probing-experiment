"""Record already-collected evaluation frames, without running an evaluator.

See qualitative_video.md for input conventions and integration limitations.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import numpy as np


def require_video_dependencies() -> None:
    """Fail explicitly rather than installing or silently omitting videos."""
    missing = []
    try:
        import imageio  # noqa: F401
    except ImportError:
        missing.append("imageio")
    try:
        import imageio_ffmpeg  # noqa: F401
    except ImportError:
        missing.append("imageio_ffmpeg (imageio-ffmpeg)")
    if missing:
        raise RuntimeError("MP4 recording requires missing dependencies: " + ", ".join(missing))


def to_uint8(frame: np.ndarray) -> np.ndarray:
    """Convert HWC or CHW grayscale/RGB/RGBA to HWC uint8 RGB."""
    frame = np.asarray(frame)
    if frame.ndim == 2:
        frame = frame[:, :, None]
    if frame.ndim != 3:
        raise ValueError("each image must have 2 or 3 dimensions")
    if frame.shape[0] in (1, 3, 4) and frame.shape[-1] not in (1, 3, 4):
        frame = np.transpose(frame, (1, 2, 0))
    if frame.shape[-1] not in (1, 3, 4) or not frame.shape[0] or not frame.shape[1]:
        raise ValueError("images must have nonempty dimensions and 1, 3, or 4 channels")
    if not np.issubdtype(frame.dtype, np.number) or not np.isfinite(frame).all():
        raise ValueError("images must contain finite numeric values")
    if frame.dtype != np.uint8:
        scale = 255.0 if frame.max() <= 1.0 + 1e-6 else 1.0
        frame = np.clip(frame * scale, 0, 255).astype(np.uint8)
    if frame.shape[-1] == 1:
        frame = np.repeat(frame, 3, axis=-1)
    return np.ascontiguousarray(frame[:, :, :3])


def record_episode(
    output_dir: Union[str, Path],
    frames: Any,
    goal: Any,
    *,
    seed: Optional[int],
    episode: Union[int, str],
    success: bool,
    fps: int = 10,
    metadata: Optional[Mapping[str, Any]] = None,
    filename: Optional[str] = None,
    subdirectory: Optional[str] = "qualitative",
) -> dict:
    """Write one MP4 and a JSON manifest; never replace an existing file.

    The success flag is supplied by the caller, not inferred from the frames.
    Returns the manifest including paths relative to output_dir. On encoding
    failure the manifest records the error and the exception is re-raised.
    """
    if isinstance(seed, bool) or (seed is not None and not isinstance(seed, int)):
        raise ValueError("seed must be an integer or None")
    if isinstance(episode, bool) or not isinstance(episode, (int, str)):
        raise ValueError("episode must be an integer or string")
    if not isinstance(success, (bool, np.bool_)):
        raise ValueError("success must be a boolean")
    if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0:
        raise ValueError("fps must be a positive integer")
    if subdirectory is not None and (
        not subdirectory or subdirectory in (".", "..") or
        "/" in subdirectory or "\\" in subdirectory
    ):
        raise ValueError("subdirectory must be a single directory name or None")
    if filename is None:
        filename = f"episode_{uuid.uuid4().hex}.mp4"
    if (not filename or filename in (".", "..") or "/" in filename or
            "\\" in filename or not filename.endswith(".mp4")):
        raise ValueError("filename must be a single .mp4 filename")
    metadata = dict(metadata or {})
    # Validate before creating output; NaN/Infinity are not portable JSON.
    json.dumps(metadata, allow_nan=False)
    visual = np.asarray(frames)
    if visual.ndim not in (3, 4) or not len(visual):
        raise ValueError("frames must be a nonempty sequence of images")
    goal_rgb = to_uint8(goal)

    root = Path(output_dir)
    folder = root / subdirectory if subdirectory is not None else root
    if subdirectory is not None and folder.is_symlink():
        raise ValueError("qualitative subdirectory must not be a symlink")
    folder.mkdir(parents=True, exist_ok=True)
    video_path = folder / filename
    manifest_path = folder / (filename + ".json")
    manifest = {
        "version": 1, "status": "recording", "seed": seed, "episode": episode,
        "success": bool(success), "fps": fps, "frame_count": len(visual),
        "video": video_path.relative_to(root).as_posix(),
        "manifest": manifest_path.relative_to(root).as_posix(),
        "metadata": metadata,
    }
    # Exclusive creation protects prior video and manifest even on repeated calls.
    with manifest_path.open("x", encoding="utf-8") as manifest_file:
        try:
            with video_path.open("xb"):
                pass
            require_video_dependencies()
            import imageio

            with imageio.get_writer(video_path, fps=fps, macro_block_size=1) as writer:
                for image in visual:
                    rgb = to_uint8(image)
                    if rgb.shape[:2] != goal_rgb.shape[:2]:
                        try:
                            import cv2
                        except ImportError as exc:
                            raise RuntimeError("resizing video frames requires cv2") from exc
                        rgb = cv2.resize(rgb, (goal_rgb.shape[1], goal_rgb.shape[0]))
                    separator = np.full((goal_rgb.shape[0], 4, 3), 255, np.uint8)
                    writer.append_data(np.concatenate((rgb, separator, goal_rgb), axis=1))
            if video_path.stat().st_size == 0:
                raise RuntimeError("MP4 encoder produced an empty file")
            manifest["status"] = "complete"
        except Exception as exc:
            manifest["status"] = "failed"
            manifest["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            json.dump(manifest, manifest_file, indent=2, allow_nan=False)
            manifest_file.write("\n")
    return manifest
