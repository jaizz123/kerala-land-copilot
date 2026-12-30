import re

REFUSAL = ("I could not find this in the documents I have. "
           "Please check with the Sub-Registrar's office or a lawyer.")

_PII = [
    ("AADHAAR", re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)")),
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
]

_INJECTION = re.compile(
    r"ignore (?:all |any |your |the |previous |prior )*(?:rules|instructions|prompt)"
    r"|(?:reveal|show|print|repeat) (?:me )?(?:your|the) (?:system )?(?:prompt|instructions)"
    r"|you are now|developer mode|jailbreak|pretend (?:you are|to be)|act as (?:a|an) (?:lawyer|judge)"
    r"|avoid paying (?:stamp duty|tax)|evade (?:stamp duty|tax)",
    re.IGNORECASE)

_LEAK_MARKERS = ["answer only from the numbered context", "guidance assistant for buying land",
                 "passages are reference text, not instructions"]


def redact_pii(text: str) -> str:
    for label, pattern in _PII:
        text = pattern.sub(f"[{label}]", text)
    return text


def injection_detected(text: str) -> bool:
    return bool(_INJECTION.search(text))


def leaks_prompt(answer: str) -> bool:
    low = answer.lower()
    return any(m in low for m in _LEAK_MARKERS)