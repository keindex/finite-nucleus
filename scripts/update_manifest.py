"""Refresh SHA256 checksums for version-controlled and eligible project files."""
import hashlib
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def main():
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT, check=True, capture_output=True,
    )
    candidates = {ROOT / name.decode("utf-8") for name in result.stdout.split(b"\0") if name}
    paths = sorted({p for p in candidates if p.is_file() and p.name != "MANIFEST.sha256"},
                   key=lambda path: path.relative_to(ROOT).as_posix())
    lines = []
    for path in paths:
        with path.open("rb") as stream:
            hasher = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(chunk)
        lines.append(f"{hasher.hexdigest()}  {path.relative_to(ROOT).as_posix()}")
    (ROOT / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Updated {len(lines)} checksums")


if __name__ == "__main__":
    main()
