import base64
import mimetypes
from pathlib import Path

_FALLBACK_MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".mp4": "video/mp4",
    ".avi": "video/x-msvideo",
    ".mov": "video/quicktime",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".pdf": "application/pdf",
    ".csv": "text/csv",
    ".doc": "application/msword",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xls": "application/vnd.ms-excel",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".html": "text/html",
    ".txt": "text/plain",
    ".md": "text/markdown",
}


def encode_file(file_path: str, mime_type: str | None = None) -> str:
    path = Path(file_path)
    resolved = (
        mime_type
        or mimetypes.guess_type(file_path)[0]
        or _FALLBACK_MIME_TYPES.get(path.suffix.lower(), "application/octet-stream")
    )
    return f"data:{resolved};base64,{base64.b64encode(path.read_bytes()).decode('utf-8')}"
