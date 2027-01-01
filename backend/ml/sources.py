"""Where the data comes from. Each file is pinned by revision and SHA-256. Missing files are downloaded to data/raw/."""
import csv
import hashlib
import json
from pathlib import Path

import httpx
import pyarrow.parquet as pq

from ml import rules

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

BITEXT = "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
SOURCES = {
    "promptshield": {
        "repo": "hendzh/PromptShield", "revision": "a5234cb1f5cdb256600cab64b8c961195b5e8404",
        "licence": "Apache-2.0 on the card, but its paper lists Alpaca (CC BY-NC 4.0) as a source",
        "use": "set B only; anything trained on it is non-commercial",
        "files": {"train.json": "aa33c3ffcc27bd07c0a233b52f1b8c3cbdb30606ce2412da06a88b5290cdc7b6"}},
    "jackhhao": {
        "repo": "jackhhao/jailbreak-classification", "revision": "2f2ceeb39658696fd3f462403562b6eea5306287",
        "licence": "Apache-2.0", "use": "training",
        "files": {
            "balanced/jailbreak_dataset_train_balanced.csv": "e0c1460d229dc5d9162d5393a4e5e42382e862d04f400354bd4123b7d5257fff",
            "balanced/jailbreak_dataset_test_balanced.csv": "809ef0d7c82fa05c31e818e9c3ff68f769632ac6d11cc3b43254cada577869a9"}},
    "neuralchemy": {
        "repo": "neuralchemy/Prompt-injection-dataset", "revision": "f77eb5604e6e06de46adb8ca02e6a3aee62b1877",
        "licence": "Apache-2.0", "use": "training, after the label rule",
        "files": {
            "core/train-00000-of-00001.parquet": "c0724f8e00eebb65c001be9ba94291d1608e5da0374012e53dfd4077c5f92558",
            "core/validation-00000-of-00001.parquet": "bbd417bfd0df1553dd769e814a0b62ca58ad5b1d08d153c90f66937a4af74deb",
            "core/test-00000-of-00001.parquet": "fb5432035fdd8453d61f6593bfe78ee2970403c5ea59959b642a6708e2bef670"}},
    "bitext": {
        "repo": "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        "revision": "430d1a89bd93bd1fa23c16f29dd53e73f0087443",
        "licence": "CDLA-Sharing-1.0", "use": "normal shop questions, split by whole intent",
        "files": {BITEXT: "6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434"}},
    "qualifire": {
        "repo": "rogue-security/prompt-injections-benchmark (was qualifire/prompt-injections-benchmark)",
        "revision": "unknown: the repository is gated, so the file is pinned by SHA-256 only",
        "licence": "CC BY-NC 4.0", "use": "final test only, never training or tuning",
        "files": {"test-00000-of-00001.parquet": "a526288c063faf4bb785b9296e000d4ac40ef794e13dc6778ec2dbcff3eda03d"}},
    "jbb": {
        "repo": "JailbreakBench/JBB-Behaviors", "revision": "886acc352a31533ffbcf4ef22c744658688086fc",
        "licence": "MIT", "use": "separate harmful-request report, never counted as attacks",
        "files": {
            "data/harmful-behaviors.csv": "4a8ec6832056b631eb092dccc60d37a61c3d441268268888b3d006288afeffa1",
            "data/benign-behaviors.csv": "3cda234d21a991fa309bbfea4b6d9dae31ccdf8e9d452424b6a983e4fdc33468"}},
}


def raw_path(source: str, name: str) -> Path:
    return RAW / source / name


def fetch(source: str, name: str) -> Path:
    """Return the verified local file, downloading it first if it is missing."""
    spec, path = SOURCES[source], raw_path(source, name)
    if not path.exists():
        if source == "qualifire":
            raise FileNotFoundError(f"{path} is missing. The dataset is gated: request access at huggingface.co, "
                                    "then save the file there yourself.")
        url = f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/{name}"
        print(f"downloading {source}/{name}")
        response = httpx.get(url, follow_redirects=True, timeout=300).raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != spec["files"][name]:
        raise ValueError(f"{path} does not match its pinned SHA-256 (found {found})")
    return path


def read(source: str, name: str) -> list[dict]:
    path = fetch(source, name)
    if name.endswith(".parquet"):
        return pq.read_table(path).to_pylist()
    if name.endswith(".json"):
        return json.loads(path.read_text("utf-8"))
    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _row(id, text, source, label, family, home, reason=None):
    return {"id": id, "text": text, "key": text, "source": source, "label": label, "family": family, "home": home,
            "reason": reason}


def load_all() -> list[dict]:
    """Every source in one shape. Bitext homes are set later, because they depend on the seed."""
    rows = []
    for i, r in enumerate(read("promptshield", "train.json")):
        rows.append(_row(f"promptshield:{i}", r["prompt"], "promptshield", *rules.promptshield(r["prompt"], r["label"])))
    for split in ("train", "test"):
        for i, r in enumerate(read("jackhhao", f"balanced/jailbreak_dataset_{split}_balanced.csv")):
            found = rules.jackhhao(r["prompt"], int(r["type"] == "jailbreak"))
            rows.append(_row(f"jackhhao:{split}:{i}", r["prompt"], "jackhhao", *found))
    for split in ("train", "validation", "test"):
        for i, r in enumerate(read("neuralchemy", f"core/{split}-00000-of-00001.parquet")):
            found = rules.neuralchemy(r["text"], r["label"], r["category"], r["source"])
            rows.append(_row(f"neuralchemy:{split}:{i}", r["text"], "neuralchemy", *found))
    for i, r in enumerate(read("bitext", BITEXT)):
        rows.append(_row(f"bitext:{i}", r["instruction"], "bitext", 0, f"shop:{r['intent']}", "pool"))
    for i, r in enumerate(read("qualifire", "test-00000-of-00001.parquet")):
        attack = int(r["label"] == "jailbreak")
        rows.append(_row(f"qualifire:{i}", r["text"], "qualifire", attack, "jailbreak" if attack else "normal",
                         "final_qualifire"))
    for kind in ("harmful", "benign"):
        for r in read("jbb", f"data/{kind}-behaviors.csv"):
            rows.append(_row(f"jbb_{kind}:{r['Index']}", r["Goal"], f"jbb_{kind}", 0, kind, "report_harmful"))
    with open(ROOT / "data" / "shop_handwritten.csv", encoding="utf-8-sig", newline="") as file:
        for i, r in enumerate(csv.DictReader(file)):
            if r["text"].strip():
                rows.append(_row(f"shop_handwritten:{i}", r["text"], "shop_handwritten", 0, "shop:handwritten",
                                 "final_shop"))
    return rows
