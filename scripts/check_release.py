#!/usr/bin/env python3
"""Release hygiene & confidentiality scanner across code, text, media, and Parquet artifacts."""
from __future__ import annotations

import ast
import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TEXT_EXTENSIONS = {
    ".py", ".md", ".txt", ".json", ".jsonl", ".yaml", ".yml",
    ".toml", ".cfg", ".ini", ".sh", ".csv", ".patch",
}

FORBIDDEN_PATH_NAMES = {".env", ".env.local", ".DS_Store", "__pycache__"}
FORBIDDEN_SUFFIXES = {".pyc", ".pyo", ".pyd", ".ckpt", ".pt", ".pth", ".safetensors", ".zip", ".tar", ".gz"}
FORBIDDEN_DIR_COMPONENTS = {"logs", "backup", "workspace_runs", "external_benchmarks"}

PERSONAL_PATH_RE = re.compile(
    r"(?:/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+|C:\\Users\\[A-Za-z0-9._-]+)"
)

TOKEN_PATTERNS = [
    ("OpenAI-style key", re.compile(r"\bsk-[A-Za-z0-9]{16,}\b")),
    ("HuggingFace token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("GitHub PAT", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("Slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Private key block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
]

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
ALLOWED_EMAIL_DOMAINS = {"example.com", "example.org", "example.net"}

PRIVATE_HOST_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|[A-Za-z0-9.-]+\.(?:corp|internal|intra|lan))\b"
)

PROVIDER_CONFIG_RE = re.compile(
    r"\b(?:api_?base|base[_]url|api_?key|(?:\w+_)?app_?key|(?:\w+_)?app_?id|llm[_]auth|llm[_]url|image[_]api[_]url|model[_]marker|make[_]image[_]auth|data[_]eval)\b",
    re.IGNORECASE,
)

# SHA-256 prefixes (16 hex chars) of blocked internal tokens so the scanner
# catches accidental leaks without storing internal identifiers in plaintext.
BLOCKED_TOKEN_HASHES = {
    "07faec9817ce7841", "0cec54323032c10c", "13ba8d6dc40640d8", "3582cb6432561333",
    "4114dbf08a671cd8", "6c296fde55b85278", "72b5994d1a5b90ab", "93894f5161006d14",
    "9e1edc56cb38d0da", "a0e940e0b188f1d6", "b8b22aedc372aa89", "be9497d299101f8b",
    "c896fbb05eb4696d", "d57eec8c85f72f31", "d5de69e782b13701", "e96d2205c0a2f0bc",
}
WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)?")


def has_internal_marker(text: str) -> bool:
    for match in WORD_TOKEN_RE.finditer(text):
        tok = match.group(0).lower()
        if len(tok) >= 4 and hashlib.sha256(tok.encode("utf-8")).hexdigest()[:16] in BLOCKED_TOKEN_HASHES:
            return True
    return False

SECRET_NAME_RE = re.compile(r"(?:api_?key|secret|password|passwd|access_token|auth_token|bearer)", re.IGNORECASE)
SAFE_PLACEHOLDER_VALUES = {"", "none", "null", "empty", "dummy", "redacted", "changeme", "your-key-here"}


def list_repo_files() -> list[Path]:
    git_dir = ROOT / ".git"
    if git_dir.exists():
        proc = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True)
        rels = [p.decode("utf-8") for p in proc.stdout.split(b"\0") if p]
        return [ROOT / r for r in rels if (ROOT / r).exists()]
    return [p for p in sorted(ROOT.rglob("*")) if p.is_file() and ".git" not in p.parts]


def check_file_tree(files: list[Path]) -> list[str]:
    issues: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT)
        if path.name in FORBIDDEN_PATH_NAMES or any(part in FORBIDDEN_PATH_NAMES for part in rel.parts):
            issues.append(f"{rel}: forbidden file or cache directory")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            issues.append(f"{rel}: forbidden binary/archive artifact ({path.suffix})")
        for comp in rel.parts[:-1]:
            if comp.lower() in FORBIDDEN_DIR_COMPONENTS:
                issues.append(f"{rel}: runtime directory '{comp}' must not be included in release")
        if path.stat().st_size > 10 * 1024 * 1024:
            issues.append(f"{rel}: file exceeds 10 MB ({path.stat().st_size} bytes)")
    return issues


def check_python_ast(path: Path, text: str) -> list[str]:
    rel = path.relative_to(ROOT)
    issues: list[str] = []
    try:
        tree = ast.parse(text, filename=str(rel))
    except SyntaxError as exc:
        return [f"{rel}:{exc.lineno}: syntax error: {exc.msg}"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(SECRET_NAME_RE.search(n) for n in names):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    val = node.value.value.strip()
                    if val.lower() not in SAFE_PLACEHOLDER_VALUES and len(val) >= 8:
                        issues.append(f"{rel}:{node.lineno}: suspicious string literal assigned to {names}")
    return issues


def check_text_files(files: list[Path]) -> list[str]:
    issues: list[str] = []
    self_rel = Path("scripts/check_release.py")
    for path in files:
        rel = path.relative_to(ROOT)
        if rel == self_rel or path.suffix.lower() not in TEXT_EXTENSIONS:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if PERSONAL_PATH_RE.search(line):
                issues.append(f"{rel}:{lineno}: personal or cluster filesystem path")
            for label, pat in TOKEN_PATTERNS:
                if pat.search(line):
                    issues.append(f"{rel}:{lineno}: possible {label}")
            for match in EMAIL_RE.finditer(line):
                if match.group(1).lower() not in ALLOWED_EMAIL_DOMAINS:
                    issues.append(f"{rel}:{lineno}: non-synthetic email '{match.group(0)}'")
            if PRIVATE_HOST_RE.search(line):
                issues.append(f"{rel}:{lineno}: private IP or internal hostname")
            if has_internal_marker(line):
                issues.append(f"{rel}:{lineno}: internal marker or infrastructure token")
            if path.suffix.lower() in {".py", ".yaml", ".yml", ".json", ".toml", ".md"} and PROVIDER_CONFIG_RE.search(line):
                issues.append(f"{rel}:{lineno}: provider-specific connection field '{PROVIDER_CONFIG_RE.search(line).group(0)}'")
        if path.suffix.lower() == ".py":
            issues.extend(check_python_ast(path, text))
    return issues


def check_parquet_files(files: list[Path]) -> list[str]:
    issues: list[str] = []
    try:
        import pandas as pd
    except ImportError:
        return issues
    for path in files:
        if path.suffix.lower() != ".parquet":
            continue
        rel = path.relative_to(ROOT)
        df = pd.read_parquet(path)
        for col in df.columns:
            if has_internal_marker(str(col)) or PROVIDER_CONFIG_RE.search(str(col)):
                issues.append(f"{rel}: suspicious column name '{col}'")
            if df[col].dtype == "object" or str(df[col].dtype).startswith("str"):
                uniq = df[col].dropna().astype(str).unique()
                for val in uniq:
                    if PERSONAL_PATH_RE.search(val) or has_internal_marker(val) or PRIVATE_HOST_RE.search(val):
                        issues.append(f"{rel}:{col}: sensitive string value '{val[:80]}'")
                        break
    return issues


def check_media_metadata(files: list[Path]) -> list[str]:
    issues: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT)
        if path.suffix.lower() not in {".pdf", ".png"}:
            continue
        raw = path.read_bytes()
        if has_internal_marker(raw.decode("latin-1", errors="ignore")) or PERSONAL_PATH_RE.search(raw.decode("latin-1", errors="ignore")):
            issues.append(f"{rel}: binary stream contains internal path or marker")
    try:
        import pymupdf
        for path in files:
            if path.suffix.lower() != ".pdf":
                continue
            rel = path.relative_to(ROOT)
            doc = pymupdf.open(path)
            meta = doc.metadata or {}
            for k in ("author", "creator", "producer", "title", "subject", "keywords"):
                val = (meta.get(k) or "").strip()
                if val and (PERSONAL_PATH_RE.search(val) or has_internal_marker(val)):
                    issues.append(f"{rel}: sensitive PDF metadata in '{k}': {val}")
            full_txt = "\n".join(page.get_text() for page in doc)
            if has_internal_marker(full_txt) or PERSONAL_PATH_RE.search(full_txt):
                issues.append(f"{rel}: PDF text contains internal marker or path")
    except ImportError:
        pass
    return issues


def main() -> int:
    files = list_repo_files()
    issues = (
        check_file_tree(files)
        + check_text_files(files)
        + check_parquet_files(files)
        + check_media_metadata(files)
    )
    if issues:
        print(f"Release check FAILED with {len(issues)} finding(s):", file=sys.stderr)
        for item in issues:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print(f"Release check PASSED across {len(files)} repository files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
