"""Move generated PNG/PDF files into sibling format folders without rendering them."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FORMATS = {".png", ".pdf"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def migrate(roots: list[Path]) -> dict:
    roots = list(dict.fromkeys(root.resolve() for root in roots))
    files = sorted({path for root in roots if root.is_dir()
                    for path in root.rglob("*") if path.is_file()})
    moves = {}
    for source in files:
        if source.suffix.lower() in FORMATS and source.parent.name != source.suffix.lower()[1:]:
            moves[source] = source.parent / source.suffix.lower()[1:] / source.name
    # Check the complete plan before moving anything. Existing files are never overwritten.
    for source, destination in moves.items():
        if destination.exists():
            raise FileExistsError(f"Figure destination already exists: {source} -> {destination}")
        if destination.parent.exists() and not destination.parent.is_dir():
            raise NotADirectoryError(destination.parent)

    def rewrite(value, metadata_path):
        if isinstance(value, dict):
            return {key: rewrite(item, metadata_path) for key, item in value.items()}
        if isinstance(value, list):
            return [rewrite(item, metadata_path) for item in value]
        if not isinstance(value, str) or Path(value).suffix.lower() not in FORMATS:
            return value
        path = Path(value)
        if path.is_absolute():
            return str(moves.get(path, path))
        for base in (metadata_path.parent, PROJECT_ROOT):
            source = (base / path).resolve()
            if source in moves:
                # Inserting the format folder preserves ../ components and portability.
                return str(path.parent / source.suffix.lower()[1:] / path.name)
        return value

    metadata_updates = []
    for path in files:
        if path.suffix == ".json":
            raw = path.read_text(encoding="utf-8")
            if ".png" not in raw.lower() and ".pdf" not in raw.lower():
                continue
            payload = json.loads(raw)
            updated = rewrite(payload, path)
            if updated != payload:
                metadata_updates.append((path, json.dumps(updated, indent=2, ensure_ascii=False) + "\n"))

    records = []
    for source, destination in moves.items():
        checksum = sha256(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.rename(destination)
        if sha256(destination) != checksum:
            raise RuntimeError(f"Figure checksum changed: {destination}")
        records.append({"source": str(source), "destination": str(destination), "sha256": checksum})
    for path, content in metadata_updates:
        path.write_text(content, encoding="utf-8")
    return {"layout": "<original figure directory>/<png|pdf>/<filename>",
            "moved_files": len(records), "png_files": sum(Path(r["destination"]).suffix.lower() == ".png" for r in records),
            "pdf_files": sum(Path(r["destination"]).suffix.lower() == ".pdf" for r in records),
            "updated_metadata": [str(path) for path, _ in metadata_updates],
            "files": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="*", type=Path,
                        default=[PROJECT_ROOT / "runs", PROJECT_ROOT / "smoke_test/outputs"])
    parser.add_argument("--report", type=Path, help="Save file paths and verified checksums as JSON")
    args = parser.parse_args()
    report = migrate(args.roots)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Moved {report['png_files']} PNG and {report['pdf_files']} PDF files; "
          f"updated {len(report['updated_metadata'])} metadata files; all moved-file checksums verified.")


if __name__ == "__main__":
    main()
