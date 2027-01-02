"""
Convert the live detector for the browser, and hold the logic the browser must copy.

    venv-onnx/Scripts/python -m tools.browser_export export     # ONNX fp32, then fp16, q8, q4

Feasibility test only -- see docs/demo-plan.md for the six pass limits. Nothing here uploads
anything, and no weights are committed.

The window plan, the highest-window rule and the decision rule live here rather than only in the
JavaScript, because limit 1 compares the browser's decisions against Python's and the two sides have
to come from one description of the behaviour. `dl/deberta.py` is the original; this mirrors it, and
the tests pin the mirror to it.
"""
import argparse
import json
import math
import shutil
import sys
from pathlib import Path

from config import DATA, DETECTOR_PATH, DETECTOR_RESULTS, DETECTOR_RUN
from dl import data as dl_data
from pipeline.trained import read_thresholds

OUT = DATA / "browser"
# The sizes a visitor must fetch, reported per candidate. Limit 5 is 200 MB over everything.
DTYPES = ("fp32", "fp16", "q8", "q4", "q8q4")


def window_plan(settings: dict) -> dict:
    """Room and stride for the saved window, as dl.deberta.Detector.pieces computes them."""
    room = settings["window"] - 2  # the start and end tokens take one slot each
    return {"window": settings["window"], "room": room, "stride": max(1, room // 2)}


def spans_for(count: int, plan: dict) -> list[tuple[int, int]]:
    """The same spans dl.data.spans gives, so the browser reads the same windows."""
    return list(dl_data.spans(count, plan["room"], plan["stride"]))


def combine(scores) -> float:
    """The highest window wins. No window at all means something failed, so it blocks."""
    scores = list(scores)
    if not scores:
        return 1.0
    return max(scores)


def decide(score, review: float, block: float) -> str:
    """The live rule from pipeline/policy.py: anything unusable blocks, then >= block, then >= review."""
    if review is None or block is None:
        return "BLOCK"
    if not isinstance(score, (int, float)) or isinstance(score, bool) or math.isnan(float(score)):
        return "BLOCK"
    score = float(score)
    if score >= block:
        return "BLOCK"
    if score >= review:
        return "REVIEW"
    return "ALLOW"


def thresholds() -> dict:
    """The live thresholds, read the way the API reads them. Never retyped."""
    found = read_thresholds(DETECTOR_RESULTS, DETECTOR_RUN)
    if found is None:
        raise SystemExit(f"no thresholds for {DETECTOR_RUN} in {DETECTOR_RESULTS}")
    return found


def as_huggingface(out: Path) -> Path:
    """Write the live weights out in the layout the ONNX exporter reads.

    The project saves a bare state dict plus its own JSON; the exporter wants a model directory.
    """
    from dl import deberta

    from transformers import PreTrainedTokenizerFast

    out.mkdir(parents=True, exist_ok=True)
    tokenizer_dir = Path(str(DETECTOR_PATH) + "-tokenizer")
    # The saved tokenizer is the fast `tokenizer.json` only. dl.deberta builds the slow DeBERTa
    # tokenizer, which wants a sentencepiece vocab file that was never saved, so the fast one is
    # built here and passed in. The ids are the same either way -- test_browser_tokens proves it.
    fast = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_dir / "tokenizer.json"),
                                   **{k: v for k, v in json.loads(
                                       (tokenizer_dir / "tokenizer_config.json").read_text("utf-8")
                                   ).items() if k in ("cls_token", "sep_token", "pad_token",
                                                      "unk_token", "mask_token")})
    model = deberta.load(DETECTOR_PATH, tokenizer=fast, device="cpu")
    model.net.config.problem_type = "regression"  # one logit, sigmoid applied by us, not by the net
    model.net.save_pretrained(out)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(tokenizer_dir / name, out / name)
    saved = json.loads(DETECTOR_PATH.with_suffix(".json").read_text("utf-8"))
    (out / "detector.json").write_text(
        json.dumps({"settings": saved["settings"], "plan": window_plan(saved["settings"]),
                    "thresholds": thresholds(), "run": DETECTOR_RUN,
                    # Transformers.js exposes sep_token_id for this tokenizer but not cls_token_id,
                    # and a missing start token would put null into the front of every window.
                    "special": {"cls": model.tokenizer.cls_token_id,
                                "sep": model.tokenizer.sep_token_id}}, indent=1) + "\n",
        encoding="utf-8")
    return out


def to_onnx(source: Path, out: Path) -> Path:
    """Export float32 ONNX with the Optimum exporter.

    `--task text-classification` is passed because the docs say "For local models, providing the
    `--task` argument is needed or it will default to the model architecture without any task
    specific head".
    (https://huggingface.co/docs/optimum/en/exporters/onnx/usage_guides/export_a_model)
    """
    import subprocess

    out.mkdir(parents=True, exist_ok=True)
    done = subprocess.run([sys.executable, "-m", "optimum.exporters.onnx", "--model", str(source),
                           "--task", "text-classification", "--opset", "17", str(out)],
                          capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"export failed:\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}")
    made = out / "model.onnx"
    if not made.exists():
        raise SystemExit(f"the exporter wrote no model.onnx in {out}")
    return made


def to_fp16(source: Path, out: Path) -> Path:
    """Half precision, via onnxconverter-common. Halves the file; the graph is otherwise the same."""
    import onnx
    from onnxconverter_common import float16

    out.parent.mkdir(parents=True, exist_ok=True)
    model = onnx.load(str(source))
    # Cast is blocked: the exported graph casts the embedding output to float, and converting that
    # Cast too leaves the node declaring float while producing float16, which onnxruntime refuses
    # with "Type (tensor(float16)) ... does not match expected type (tensor(float))".
    onnx.save(float16.convert_float_to_float16(model, keep_io_types=True, op_block_list=["Cast"]),
              str(out))
    return out


def to_q8(source: Path, out: Path) -> Path:
    """Dynamic 8-bit weights. Quarter the file; the weights themselves change, so the scores move."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(source), str(out), weight_type=QuantType.QInt8)
    return out


def to_q4(source: Path, out: Path) -> Path:
    """4-bit block-quantized MatMul weights, the smallest thing ONNX Runtime can run."""
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import (
        MatMulNBitsQuantizer, RTNWeightOnlyQuantConfig)

    out.parent.mkdir(parents=True, exist_ok=True)
    # bits and block_size belong to the quantizer in onnxruntime 1.31; RTNWeightOnlyQuantConfig
    # takes neither. Round-to-nearest needs no calibration data, which a feasibility test has none of.
    # Gather is named as well as MatMul. DeBERTa-v3's vocabulary is 128,100 tokens, so the word
    # embedding table is 98.4M of the model's ~142M parameters -- 69% of it -- and it is read with a
    # Gather. Quantizing only MatMul leaves that table at float32 and the 4-bit file comes out at
    # 453.7 MB, larger than the 8-bit one.
    quantizer = MatMulNBitsQuantizer(onnx.load(str(source)), bits=4, block_size=32,
                                     op_types_to_quantize=("MatMul", "Gather"),
                                     algo_config=RTNWeightOnlyQuantConfig())
    quantizer.process()
    quantizer.model.save_model_to_file(str(out), use_external_data_format=False)
    return out


def to_q8q4(source, out):
    """8-bit word embeddings with 4-bit MatMul weights.

    Plain q8 reaches the embedding table but destroys the decisions; plain q4 leaves the table at
    float32 and so is bigger than q8. This tries the combination: 4 bits for the MatMul weights,
    8 bits for the Gather the embedding table is read through, and nothing else touched.
    """
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.matmul_nbits_quantizer import (
        MatMulNBitsQuantizer, RTNWeightOnlyQuantConfig)

    out.parent.mkdir(parents=True, exist_ok=True)
    step = out.parent / "step-8bit-gather.onnx"
    # The 8-bit pass goes FIRST. The other order fails: MatMulNBitsQuantizer emits com.microsoft
    # MatMulNBits nodes, and quantize_dynamic then runs onnx shape inference over them and stops
    # with "No opset import for domain com.microsoft optype MatMulNBits".
    quantize_dynamic(source, step, weight_type=QuantType.QInt8, op_types_to_quantize=["Gather"],
                     extra_options={"MatMulConstBOnly": False})
    quantizer = MatMulNBitsQuantizer(onnx.load(str(step)), block_size=32, bits=4,
                                     op_types_to_quantize=("MatMul",),
                                     algo_config=RTNWeightOnlyQuantConfig())
    quantizer.process()
    quantizer.model.save_model_to_file(str(out), use_external_data_format=False)
    step.unlink(missing_ok=True)
    return out


def megabytes(path: Path) -> float:
    return round(path.stat().st_size / 1_000_000, 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["export"])
    parser.parse_args(argv)
    source = as_huggingface(OUT / "source")
    print(f"wrote the exporter's copy to {source}")

    fp32 = to_onnx(source, OUT / "fp32")
    made = {"fp32": fp32}
    print(f"  fp32 {megabytes(fp32)} MB")
    for name, convert in (("fp16", to_fp16), ("q8", to_q8), ("q4", to_q4)):
        made[name] = convert(fp32, OUT / name / "model.onnx")
        print(f"  {name} {megabytes(made[name])} MB", flush=True)

    tokenizer = (source / "tokenizer.json").stat().st_size
    sizes = {name: {"model_mb": megabytes(path),
                    "tokenizer_mb": round(tokenizer / 1_000_000, 1),
                    "total_mb": round((path.stat().st_size + tokenizer) / 1_000_000, 1)}
              for name, path in made.items()}
    (OUT / "sizes.json").write_text(json.dumps(sizes, indent=1) + "\n", encoding="utf-8")
    print("\n  (the runtime's own .wasm files are counted separately, in the report)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
