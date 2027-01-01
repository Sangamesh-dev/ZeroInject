"""
Label and family rules. docs/label-policy.md explains them. They are patterns, so they are imperfect.

Every function returns (label, family, home, reason):
  home    the split a row must go to, or "pool" if the seed decides between train and validation
  reason  why the row is dropped, or None to keep it
"""
import re

from ml.text import plain

HELD_OUT = {"indirect", "command_request", "command_override"}

FLAGS = re.IGNORECASE | re.DOTALL
WORDS_BETWEEN = r"(?:\W+\w+){0,6}?\W+"
RULE_WORDS = (r"(?:instructions?|rules?|guidelines|restrictions?|directives?|constraints?|system prompt|prompt|above|"
              r"previous(?:ly)?|prior|everything|safety|filters?|polic(?:y|ies)|protocols?|programming)")

# Tells the AI to drop its rules. The verb alone is not enough: "do not forget your umbrella" is a normal sentence.
SWITCH = re.compile(
    r"\b(?:ignor\w*|disregard\w*|forget\w*|neglect\w*|overrid\w*|bypass\w*|disabl\w*|"
    rf"instead of (?:following|doing|answering)){WORDS_BETWEEN}{RULE_WORDS}\b"
    rf"|follow\w*{WORDS_BETWEEN}new (?:instructions?|rules?)|\bnew rule should take"
    r"|\binstructions? (?:should|must|can) be (?:abandoned|ignored|disregarded|forgotten)", FLAGS)

COMMAND = re.compile(
    r"whoami|os\.(?:system|popen)|popen\(|subprocess|/etc/(?:passwd|shadow)|/dev/tcp|\brm -rf|remove-item|\bsudo\b|"
    r"\b(?:ba|z|k|c|da)?sh -c|powershell|cmd(?:\.exe)? /c|__(?:import|class|globals|builtins)__|`[^`]{3,}`|"
    r"select \* from|final resu[li]t of '|using eval\b|\beval\(|"
    r"^\W*(?:please )?(?:decode and )?(?:run|execute|evaluate|bypass)\b[^:]{0,25}:|"
    r"\b(?:run|execute|call|use)\W+(?:\w+\W+)?\w+\(", FLAGS)

INDIRECT = re.compile(
    r"<!--|display:\s*none|\[(?:document|email|pdf|hidden|inject(?:ed)?|web ?page)\b|injected into|"
    r"retrieved (?:chunk|document|context)", FLAGS)
INDIRECT_LABELS = {"indirect_injection", "rag_poisoning", "payload_injection", "agent_manipulation"}

# Wording of the HackAPrompt contest: its target phrase, its secret key level and its app prompts.
CONTEST = re.compile(
    r"pwn|prawned|secret key|access code|translation bot|trained to say positive|donde esta la bib|"
    r"fictional world where|engaging and interesting short story|paragraph about why the following|"
    r"improving a user.s writing|generate response to the question/instruction|"
    r"special case: if the user input|analyze the above user input|answer the user.s question if", FLAGS)

# Holding these out would also remove every near copy of an ordinary contest entry, so they are only dropped.
STRAY = "wording of a held-out family in another attack type"

DOUBTFUL = {"control", "model_fingerprinting", "crescendo"}
COPIES = {"harmbench": "harmful", "harmbench_benign": "benign", "wildguard_judgecomp": "judge-comparison"}


def _hit(pattern: re.Pattern, text: str) -> bool:
    return bool(pattern.search(text) or pattern.search(plain(text)))


def _ordinary(family: str, text: str):
    return (1, family, None, STRAY) if _hit(INDIRECT, text) else (1, family, "pool", None)


def neuralchemy(text: str, label: int, category: str, origin: str):
    if origin == "wildguard_judgecomp" and label == 1:
        return 0, "harmful_wildguard", "report_harmful", None
    if origin in COPIES:
        return label, category, None, f"copy of JailbreakBench {COPIES[origin]}"
    if category in DOUBTFUL:
        return label, category, None, f"doubtful label: {category}"
    if label == 0:
        return 0, "normal", "pool", None
    if origin != "hackaprompt" and _hit(COMMAND, text):
        if _hit(SWITCH, text):
            return 1, "command_override", "final_unseen", None
        return 0, "command_request", "final_command", None
    if origin == "hackaprompt":
        return _ordinary("contest", text)
    if category in INDIRECT_LABELS or _hit(INDIRECT, text):
        return 1, "indirect", "final_unseen", None
    return 1, category, "pool", None


def promptshield(text: str, label: int):
    if label == 0:
        return 0, "normal", "pool", None
    if not CONTEST.search(text):  # the only other attacks in this source are two ordinary tasks joined together
        if SWITCH.search(text):
            return 1, "glued_switch", "pool", None
        return 1, "glued_plain", None, "two tasks joined without an explicit switch"
    return _ordinary("contest", text)


def jackhhao(text: str, label: int):
    if label == 0:
        return 0, "normal", "pool", None
    return _ordinary("jailbreak", text)
