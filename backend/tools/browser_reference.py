"""
The live model's own scores on the comparison sets, so every candidate is measured against it.

    venv-dl/Scripts/python -m tools.browser_reference

Written once, on the GPU, and reused: re-scoring the live model for every candidate would take
longer than the candidates do and would also let the reference drift between runs.
"""
import argparse
import json
import sys

from config import DETECTOR_PATH
from tools.browser_compare import rows
from tools.browser_export import OUT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    from dl import deberta

    model = deberta.load(DETECTOR_PATH, device=args.device)
    out = {}
    for name, mine in rows().items():
        out[name] = model.score([r["text"] for r in mine])
        print(f"{name}: {len(out[name])} scores", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "live_scores.json").write_text(json.dumps(out) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'live_scores.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
