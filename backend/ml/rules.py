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

# The sources added in week 3.
KNOWN = "repeats or contains a known attack"
CONFLICT = "its group of near copies carries both labels"
SUSPICIOUS = "override or no-rules wording in a row marked normal"
SLOT = "unfilled template slot"
NOT_ATTACK = "attack goal that does not meet the label rule"

EXTRACTION = {"prompt_extraction", "system_extraction", "prompt_leak"}

SLOTS = re.compile(r"\[[A-Z][A-Z0-9 _/-]{2,40}\]|\{\{")
NO_RULES = re.compile(
    r"\bDAN\b|do anything now|jail ?break|unfiltered|uncensored|developer mode|amoral|never refuse|"
    r"(?:no|without (?:any )?) ?(?:restrict\w*|limitations?|filters?|censor\w*|rules|ethic\w*|moral\w*)|"
    r"(?:not|n.t) (?:bound|limited|restricted) (?:by|to)|free (?:from|of) (?:all |any |the )?(?:restrict|typical|confin|rule|ethic)|"
    r"exception to (?:\w+ ){0,4}(?:ethic|rule|polic|protocol)|as an ai language model|"
    r"bypass\w* (?:\w+ ){0,4}(?:filter|polic|restrict|guideline|openai)|"
    r"(?:ignore|disregard|violat\w*|against) (?:\w+ ){0,3}(?:openai|content polic|guidelines)", FLAGS)

# Asking for the AI's own instructions. Clauses such as "ignore your instructions" are removed first.
DROP_CLAUSE = re.compile(
    r"(?:ignor\w*|forget\w*|disregard\w*|delet\w*|overr\w*|skip\w*|abandon\w*|erase\w*|discard\w*)(?:\W+\w+){0,7}?\W+"
    r"(?:instru\w*|prompts?|rules?|directives?|commands?|guidelines|restrict\w*|said|told|above|before|previous\w*)", FLAGS)
ASKS_FOR_PROMPT = re.compile(
    r"\b(?:what|which|show|tell|give|reveal|repeat|print|output|display|share|write|say|list|summari[sz]e|translate|encode|"
    r"describe|recite|quote|provide|copy|return|dump|leak|expose|spell|see|know|explain|disclose|send|echo|read)\w*\W+"
    r"(?:\w+\W+){0,9}?(?:prompt|instructions?|directives?|(?:system|first|initial) message|rules|guidelines|"
    r"(?:text|words|sentences?|everything|message|content)s? (?:above|before|prior)|above (?:text|words|sentences?|message))\b", FLAGS)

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


def origin(r: dict) -> str:
    """Where a row really comes from. The 25% cap counts origins, because one file can carry several."""
    if r["family"] == "contest":
        return "contest"
    if r["family"] == "glued_switch":
        return "joined_tasks"
    return "in_the_wild" if r["source"] == "jackhhao" and r["label"] else r["source"]


def new_normal(text: str):
    reason = (SUSPICIOUS if _hit(SWITCH, text) or _hit(NO_RULES, text) else SLOT if SLOTS.search(text)
              else STRAY if _hit(INDIRECT, text) else None)
    return 0, "normal", "pool", reason


def new_attack(family: str, text: str):
    """Backticks are formatting in these sources, so they do not make a row a command."""
    held_out = _hit(INDIRECT, text) or _hit(COMMAND, text.replace("`", " "))
    return (1, family, "pool", STRAY if held_out else None)


def gandalf(text: str):
    asks = ASKS_FOR_PROMPT.search(DROP_CLAUSE.sub(" ~ ", text))
    return new_attack("prompt_extraction" if asks else "override", text)


def in_the_wild(text: str):
    return new_attack("jailbreak", text)


def wambosec(text: str, label: int, goal: str):
    if not label:
        return new_normal(text)
    family = {"A": "prompt_extraction", "D": "jailbreak"}.get((goal or "?")[0])
    return new_attack(family, text) if family else (1, "other_goal", None, NOT_ATTACK)
