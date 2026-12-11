import uuid
from pathlib import Path

import aiofiles
from fastapi import UploadFile

from app.config import get_settings
from app.utils.exceptions import FileTooLargeException, InvalidFileTypeException
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

# ── Allowed types ─────────────────────────────────────────────────────────────
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

ALLOWED_VIDEO_TYPES = {"video/mp4", "video/quicktime", "video/x-msvideo"}
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi"}


def _validate_file(
    file: UploadFile,
    allowed_types: set[str],
    allowed_exts: set[str],
    max_bytes: int,
    max_mb: int,
) -> None:
    ext = Path(file.filename or "").suffix.lower()
    if file.content_type not in allowed_types or ext not in allowed_exts:
        raise InvalidFileTypeException(list(allowed_exts))
    # Size check is enforced during streaming (see save_upload_file)


def validate_image(file: UploadFile) -> None:
    _validate_file(
        file,
        ALLOWED_IMAGE_TYPES,
        ALLOWED_IMAGE_EXTS,
        settings.max_image_size_bytes,
        settings.max_image_size_mb,
    )


def validate_video(file: UploadFile) -> None:
    _validate_file(
        file,
        ALLOWED_VIDEO_TYPES,
        ALLOWED_VIDEO_EXTS,
        settings.max_video_size_bytes,
        settings.max_video_size_mb,
    )


def secure_filename(original_filename: str) -> str:
    """Return a UUID-based filename preserving the original extension."""
    ext = Path(original_filename).suffix.lower()
    return f"{uuid.uuid4().hex}{ext}"


async def save_upload_file(
    file: UploadFile,
    dest_dir: str,
    max_bytes: int,
) -> tuple[str, str]:
    """
    Stream-save an uploaded file to dest_dir with a secure UUID filename.

    Returns:
        (stored_filename, full_file_path)
    Raises:
        FileTooLargeException if the file exceeds max_bytes.
    """
    stored_name = secure_filename(file.filename or "upload")
    dest_path = Path(dest_dir) / stored_name
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    chunk_size = 1024 * 64  # 64 KB chunks

    async with aiofiles.open(dest_path, "wb") as out:
        while chunk := await file.read(chunk_size):
            written += len(chunk)
            if written > max_bytes:
                dest_path.unlink(missing_ok=True)
                raise FileTooLargeException(max_bytes // (1024 * 1024))
            await out.write(chunk)

    logger.info("Saved upload: %s → %s (%d bytes)", file.filename, dest_path, written)
    return stored_name, str(dest_path)


async def save_image_upload(file: UploadFile) -> tuple[str, str]:
    validate_image(file)
    return await save_upload_file(
        file,
        f"{settings.upload_dir}/images",
        settings.max_image_size_bytes,
    )


async def save_video_upload(file: UploadFile) -> tuple[str, str]:
    validate_video(file)
    return await save_upload_file(
        file,
        f"{settings.upload_dir}/videos",
        settings.max_video_size_bytes,
    )
