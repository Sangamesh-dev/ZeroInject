"""Load the splits. The final sets open only with final=True, and every opening is logged."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def load_split(name: str, data_dir: Path, final: bool = False) -> list[dict]:
    if name.startswith("final_"):
        if not final:
            raise PermissionError(f"{name} is locked. It opens only with --final")
        with open(data_dir / "final_uses.log", "a", encoding="utf-8") as log:
            log.write(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {name}\n")
    content = (data_dir / "splits" / f"{name}.jsonl").read_bytes()
    manifest = data_dir / "manifest.json"
    if manifest.exists():
        expected = json.loads(manifest.read_text("utf-8"))["splits"][name]["sha256"]
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"{name} does not match data/manifest.json. Run: python -m ml.build")
    return [json.loads(line) for line in content.decode("utf-8").split("\n") if line]
