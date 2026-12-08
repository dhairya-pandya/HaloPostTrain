"""Copy session logs into a staging tree with secrets and personal data redacted; print what was replaced."""
import os, re, shutil, sys
from collections import Counter
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
PATTERNS = [
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("openai_style_key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("stripe_style_key", re.compile(r"\b[sr]k_(?:live|test)_[A-Za-z0-9]{16,}\b")),
    ("modal_token", re.compile(r"\b(?:ak|as)-[A-Za-z0-9]{20,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S)),
    ("cli_api_key", re.compile(r"(--api[-_]key[ =])(?!<key>)[A-Za-z0-9_-]{16,}")),
    ("bearer", re.compile(r"(Bearer )[A-Za-z0-9._-]{20,}")),
]
KEEP_EMAILS = {"noreply@anthropic.com", "support@modal.com"}
# Handles that must not appear even without an @ (an email's local part in a logged search, say). They come from the
# environment so the list itself is never committed: REDACT_TERMS="name1,name2".
for term in filter(None, (t.strip() for t in os.environ.get("REDACT_TERMS", "").split(","))):
    PATTERNS.append(("term", re.compile(re.escape(term), re.I)))
counts = Counter()

def redact(text: str) -> str:
    for name, pattern in PATTERNS:
        def repl(m, name=name):
            if name == "email" and m.group(0).lower() in KEEP_EMAILS:
                return m.group(0)
            counts[name] += 1
            if name in ("cli_api_key", "bearer"):
                return m.group(1) + f"<redacted-{name}>"
            return f"<redacted-{name}>"
        text = pattern.sub(repl, text)
    return text

for path in sorted(src.rglob("*")):
    if path.is_dir() or "memory" in path.relative_to(src).parts:
        continue
    out = dst / path.relative_to(src)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        out.write_text(redact(path.read_text(encoding="utf-8")), encoding="utf-8")
    except UnicodeDecodeError:
        shutil.copyfile(path, out)
        counts["binary_copied"] += 1
print(dict(counts))
