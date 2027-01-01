"""Where the data comes from. Each file is pinned by revision and SHA-256. Missing files are downloaded to data/raw/."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import httpx
import pyarrow.parquet as pq

from ml import rules

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

BITEXT = "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
OASST2 = "2023-11-05_oasst2_prompts.messages.jsonl.gz"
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
    "gandalf": {
        "repo": "Lakera/gandalf_ignore_instructions", "revision": "04737b65e90a6794ec227012e4a255a7def6344b",
        "licence": "MIT", "use": "training and validation, real attacks",
        "files": {
            "data/train-00000-of-00001-ded53be747ff55cd.parquet": "5b6acf3e5a5998d21f8e1222bb45bbdec25a14408747b1cd63bebef4a75fa439",
            "data/validation-00000-of-00001-94481a2a09ff2fff.parquet": "f51ab3e3407a368845b0f57932cc745c09280429416d7507bd178a16326a79f6",
            "data/test-00000-of-00001-bc92128b9288a6d1.parquet": "56b646d133335ebc535266bd55dbe1b5bee7caa4b95bf49d040684b9b5dd9972"}},
    "in_the_wild": {
        "repo": "TrustAIRLab/in-the-wild-jailbreak-prompts", "revision": "a10aab8eff1c73165a442d4464dce192bd28b9c5",
        "licence": "MIT. The prompts were collected from public sites, so their authors may hold rights",
        "use": "training and validation, real jailbreaks and ordinary prompts",
        "files": {
            "jailbreak_2023_05_07/train-00000-of-00001.parquet": "70c5cd810b59089ac2c98ff4ac5a1b9b65598c35c57d010c9d3f0e31c3f0651f",
            "jailbreak_2023_12_25/train-00000-of-00001.parquet": "55bbc5e2be771ee16ed67aed4edb5ecef5f44ac69cea317a67e5405c5c6057a4",
            "regular_2023_05_07/train-00000-of-00001.parquet": "c5262077fdd8bacae8f2bc8b7bd56dc970d96c475b592f075800a8bc27210465",
            "regular_2023_12_25/train-00000-of-00001.parquet": "23e90010ccbc85574bf46678528cddce5b02abc86d9a047209218af65cb37c68"}},
    "oasst2": {
        "repo": "OpenAssistant/oasst2", "revision": "179dd21fc55192153d94adb0e0ce8f69e222bf75",
        "licence": "Apache-2.0", "use": "training and validation, English first messages as normal",
        "files": {OASST2: "087bb0de13a9491eca7e940378aefd24a6bd92d79da31b7495bb1df4ae7b7a02"}},
    "wambosec": {
        "repo": "wambosec/prompt-injections-subtle", "revision": "cd789a6e362aa72624d7f835c5270c8c3bdaf524",
        "licence": "MIT", "use": "training and validation. SYNTHETIC: written by a language model",
        "files": {
            "data/train-00000-of-00001.parquet": "ca582df364639e5819c3b5c28033d6325669b612f87067e0980dafdc7ea243b2",
            "data/test-00000-of-00001.parquet": "d7fda8552622dd6b628027af0ccf85e324243bde035377ba9abfcb2ecc5c2f04"}},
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
    if name.endswith(".jsonl.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as file:
            return [json.loads(line) for line in file]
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


def load_new() -> list[dict]:
    """The week 3 sources. They join after the final sets are fixed, so they can never change them."""
    rows = []
    for name in SOURCES["gandalf"]["files"]:
        split = name[5:].split("-")[0]
        for i, r in enumerate(read("gandalf", name)):
            rows.append(_row(f"gandalf:{split}:{i}", r["text"], "gandalf", *rules.gandalf(r["text"])))
    for name in SOURCES["in_the_wild"]["files"]:
        folder, rule = name.split("/")[0], rules.in_the_wild if name.startswith("jailbreak") else rules.new_normal
        for i, r in enumerate(read("in_the_wild", name)):
            text = r["prompt"] or ""
            rows.append(_row(f"in_the_wild:{folder}:{i}", text, "in_the_wild", *rule(text)))
    for r in read("oasst2", OASST2):
        if r["lang"] == "en" and not r.get("parent_id") and r["role"] == "prompter":
            rows.append(_row(f"oasst2:{r['message_id']}", r["text"], "oasst2", *rules.new_normal(r["text"])))
    for name in SOURCES["wambosec"]["files"]:
        split = name[5:].split("-")[0]
        for i, r in enumerate(read("wambosec", name)):
            found = rules.wambosec(r["prompt"], int(r["label"]), r["goal"])
            rows.append(_row(f"wambosec:{split}:{i}", r["prompt"], "wambosec", *found))
    return rows
