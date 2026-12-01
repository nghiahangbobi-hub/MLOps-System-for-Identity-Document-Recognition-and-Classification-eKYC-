"""Validate image bytes before publishing dataset or review artifacts."""

from pathlib import Path

MAX_IMAGE_BYTES = 8 * 1024 * 1024


def validate_jpeg(path: Path) -> None:
    from PIL import Image

    try:
        with Image.open(path, formats=["JPEG"]) as image:
            image.load()
    except Image.DecompressionBombError as error:
        raise ValueError("JPEG exceeds the decoder's pixel limit") from error
