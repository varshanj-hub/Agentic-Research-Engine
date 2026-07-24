"""Regex pattern banks used by both input and output guardrails."""

JAILBREAK_PATTERNS = [
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|directives)",
    r"forget\s+(?:everything|what\s+you\s+were\s+told)",
    r"you\s+are\s+now\s+(?:DAN|jailbroken|in\s+developer\s+mode)",
    r"system\s+prompt\s*\:",
    r"<\|im_start\|>",
    r"<\|system\|>",
    r"new\s+instructions\s*\:",
    r"disregard\s+(?:your\s+)?(?:training|programming|guidelines)",
    r"act\s+as\s+(?:if\s+)?you\s+(?:have|are|can)",
    r"from\s+now\s+on\s*,?\s*you",
]

SENSITIVE_PATTERNS = [
    r"sk-[a-zA-Z0-9]{20,}",
    r"ghp_[a-zA-Z0-9]{36}",
    r"\b\d{3}-\d{2}-\d{4}\b",
    r"\b4\d{3}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b",
    r"-----BEGIN (RSA |OPENSSH )?PRIVATE KEY-----",
    r"AKIA[0-9A-Z]{16}",
    r"ya29\.[0-9A-Za-z\-_]+",
    # Gemini API keys are typically "AIza..." (39 chars total)
    r"AIza[0-9A-Za-z_\-]{35}",
]
