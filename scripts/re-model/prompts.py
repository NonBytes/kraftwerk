"""Shared Kraftwerk RE prompt templates and identifier helpers.

Kept in sync with `kNamingPrompt`, `kNamingVariablesPrompt`, and `runNaming`
in `tools/kraftwerk-server/kraftwerk-server.cpp`.
"""

from __future__ import annotations

import re
from typing import Any

NAMING_PROMPT = (
    "You name functions in a reverse-engineering tool. You get one function "
    "of a binary: its C-like signature, its lifted code as LLVM IR (already "
    "simplified; calls show the names of callees that were understood "
    "before), and the strings and imports it references. Decide what the "
    "function does and reply with ONLY a JSON object:\n"
    '{"name": "descriptive_snake_case_name", "comment": "one short '
    'sentence: what it does", "confidence": 0.0-1.0}\n'
    "Rules: names are 2-5 words in snake_case, start with a verb when it "
    "acts (parse_, init_, check_, copy_, alloc_, hash_, decrypt_, ...), "
    "describe behaviour not syntax, no addresses, no 'sub_' or 'func'. "
    "Known library routines get their usual name (memcpy, strlen, "
    "__security_check_cookie, ...). If unsure, still give the best "
    "descriptive guess with a low confidence."
)

NAMING_VARIABLES_PROMPT = (
    "\nThe code is pseudo C. Also name its parameters and local variables: "
    'add "variables": {"current name": "new_name", ...} to the JSON '
    "object, for the variables whose meaning you can tell (buf, len, count, "
    "key, index, out, ctx, ...): short snake_case C identifiers, unique in "
    "the function, no C keywords. Parameters are named after their "
    "registers (rdi, rsi, x0, x1, ...); temporaries are t1, t2, ...; leave "
    "out the ones you cannot tell."
)

TYPE_RECOVERY_PROMPT = (
    "You recover C function prototypes and struct definitions in a "
    "reverse-engineering tool. Given a lifted pseudo-C function (with raw "
    "pointer offsets and generic integer types), infer the function's C "
    "prototype and any struct definitions it accesses. Reply with ONLY a JSON "
    "object:\n"
    '{"prototype": "ret_type func_name(param_type param_name, ...)", '
    '"structs": ["struct foo { ... };"]}\n'
    "Use standard C types, accurate field offsets where visible, and leave "
    '"structs" empty if no composite types are accessed.'
)

C_RESERVED = frozenset({
    "auto", "break", "case", "char", "const", "continue", "default", "do",
    "double", "else", "enum", "extern", "float", "for", "goto", "if",
    "inline", "int", "long", "register", "restrict", "return", "short",
    "signed", "sizeof", "static", "struct", "switch", "typedef", "union",
    "unsigned", "void", "volatile", "while", "bool", "true", "false",
    "NULL", "_Bool", "__int128", "int8_t", "int16_t", "int32_t", "int64_t",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t", "size_t", "uintptr_t",
    "intptr_t", "c", "UNSUPPORTED", "UNSUPPORTED_TYPE",
})

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+")


def is_valid_c_ident(name: str) -> bool:
    return bool(name) and bool(_IDENT_RE.match(name)) and name not in C_RESERVED


def sanitize_name(name: str) -> str:
    out = []
    for ch in name.strip():
        if ch.isalnum() or ch == "_":
            out.append(ch)
        elif ch in " -.:":
            out.append("_")
    res = "".join(out).lstrip("0123456789")
    return res[:64]


def split_subtokens(ident: str) -> list[str]:
    """Split snake_case, camelCase, and C++ qualified names into lowercase tokens."""
    parts: list[str] = []
    for chunk in re.split(r"[^A-Za-z0-9]+", ident):
        if not chunk:
            continue
        for tok in _SPLIT_RE.findall(chunk):
            low = tok.lower()
            if low:
                parts.append(low)
    return parts


def build_naming_user_prompt(
    record: dict[str, Any],
    *,
    use_ir: bool = False,
    max_code_chars: int = 7000,
) -> str:
    """Build the exact user prompt that `runNaming` sends to the LLM."""
    addr = record.get("addr", "0x0")
    bare = addr[2:] if addr.startswith("0x") else addr
    sig_line = record.get("sig_line", "")
    imports = record.get("imports", [])
    strings = record.get("strings", [])
    code = record.get("stripped_ir", "") if use_ir else record.get("stripped_c", "")
    if max_code_chars > 0 and len(code) > max_code_chars:
        code = code[:max_code_chars] + "\n... (cut)"

    lines = [f"Function sub_{bare} at {bare}"]
    if sig_line:
        lines.append(sig_line)
    if imports:
        lines.append("Imports used: " + " ".join(imports))
    if strings:
        lines.append("Strings referenced:")
        for s in strings:
            lines.append(f'  "{s}"')
    lines.append("")
    lines.append("Code:")
    lines.append(code)
    return "\n".join(lines)


def build_naming_system_prompt(*, with_variables: bool) -> str:
    return NAMING_PROMPT + (NAMING_VARIABLES_PROMPT if with_variables else "")
