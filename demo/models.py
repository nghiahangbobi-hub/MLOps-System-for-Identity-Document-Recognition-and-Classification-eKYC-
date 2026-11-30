"""Discover model bundles available to the local operator."""

from pathlib import Path


def available_bundles(runs):
    bundles = {}
    for source, root in (("archive", Path("models")), ("runs", runs)):
        root = root.resolve()
        for metadata in sorted(root.rglob("metadata.json")):
            folder = metadata.parent
            relative = folder.relative_to(root)
            weights = folder / "weights.pt"
            if (any(part.startswith(".") for part in relative.parts)
                    or not folder.resolve().is_relative_to(root)
                    or metadata.is_symlink() or weights.is_symlink()
                    or not metadata.is_file() or not weights.is_file()):
                continue
            bundles[f"{source}/{relative.as_posix()}"] = folder
    return bundles
