#!/usr/bin/env python3
"""AST-Based Static Blindness Source Scanner (`decompilers/blind/verify_blindness.py`).

Static AST source scan over Python source files inside `decompilers/blind/` (recursively,
excluding ONLY the two root-relative files `stage5_unblind_audit.py` and
`verify_blindness.py`). Note: this is a static source-token/import scanner (paired with
exact graph-schema validation in `oracle.py`), NOT an OS/process filesystem sandbox.
Machine-checks that EVERY scanned module contains:
  1. ZERO imports of non-blind project modules (`fly_brain`, `decoded_fly_brain`, `models`,
     `decompilers.functional`, `decompilers.semantic`) OR the exempt unblinding module
     (`stage5_unblind_audit`), including resolved relative imports and dynamic import builtins
  2. ZERO executable accesses to FlyWire biological metadata keys (as strings, identifiers,
     keyword arguments, or attribute accesses)
  3. ZERO biological anatomical, cell-type, or sensory-modality names
  4. Complete coverage of all required blind pipeline modules
"""
from __future__ import annotations

import ast
import json
import re
import string
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set

BLIND_DIR = Path(__file__).resolve().parent

FORBIDDEN_IMPORT_PREFIXES: Set[str] = {
    "fly_brain",
    "decoded_fly_brain",
    "models",
    "decompilers.functional",
    "decompilers.semantic",
    "decompilers.blind.stage5_unblind_audit",
    "stage5_unblind_audit",
}

FORBIDDEN_DYNAMIC_IMPORTS: Set[str] = {"__import__", "import_module"}

FORBIDDEN_METADATA_KEYS: Set[str] = {
    "primary_type", "super_class", "sub_class", "hemilineage", "nerve",
    "neuron_nt", "edge_nt", "nt_score", "roots",
    "build_semantic_ports", "PORT_NAMES", "RO_NAMES",
}

FORBIDDEN_EXACT_KEYS_AND_ATTRS: Set[str] = FORBIDDEN_METADATA_KEYS | {"class", "flow", "side"}

FORBIDDEN_BIO_TERMS: List[str] = [
    r"(?:^|[^a-z])EPG(?:$|[^a-z])", r"(?:^|[^a-z])PEN(?:$|[^a-z])",
    r"(?:^|[^a-z])PEN_a(?:$|[^a-z])", r"(?:^|[^a-z])PEN_b(?:$|[^a-z])",
    r"(?:^|[^a-z])PFL2(?:$|[^a-z0-9])", r"(?:^|[^a-z])PFL3(?:$|[^a-z0-9])",
    r"(?:^|[^a-z])PFNv(?:$|[^a-z])", r"(?:^|[^a-z])hDeltaB(?:$|[^a-z])",
    r"(?:^|[^a-z])APL(?:$|[^a-z])", r"(?:^|[^a-z])MBON(?:$|[^a-z])",
    r"(?:^|[^a-z])DAN(?:$|[^a-z])", r"(?:^|[^a-z])ORN_\w*",
    r"(?:^|[^a-z])ALPN(?:$|[^a-z])", r"(?:^|[^a-z])KC(?:$|[^a-z])", r"(?:^|[^a-z])KCg(?:$|[^a-z])",
    r"(?:^|[^a-z])T4[abcd](?:$|[^a-z])", r"(?:^|[^a-z])LPLC2(?:$|[^a-z0-9])",
    r"(?:^|[^a-z])LC4(?:$|[^a-z0-9])", r"(?:^|[^a-z])LC10(?:$|[^a-z0-9])",
    r"(?:^|[^a-z])CB0216(?:$|[^a-z0-9])", r"(?:^|[^a-z])PS061(?:$|[^a-z0-9])",
    r"(?:^|[^a-z])CB0910(?:$|[^a-z0-9])", r"(?:^|[^a-z])pC1(?:$|[^a-z0-9])",
    r"(?:^|[^a-z])mAL(?:$|[^a-z])", r"(?:^|[^a-z])DNa01(?:$|[^a-z0-9])",
    r"(?:^|[^a-z])DNa02(?:$|[^a-z0-9])", r"(?:^|[^a-z])DNp02(?:$|[^a-z0-9])",
    r"(?:^|[^a-z])MN9(?:$|[^a-z0-9])", r"(?:^|[^a-z])MDN(?:$|[^a-z])",
    r"proboscis", r"mushroom_body", r"central_complex", r"optic_lobe",
    r"(?:^|[^a-z])sugar(?:$|[^a-z])", r"(?:^|[^a-z])bitter(?:$|[^a-z])",
    r"(?:^|[^a-z])looming(?:$|[^a-z])", r"(?:^|[^a-z])grooming(?:$|[^a-z])",
    r"(?:^|[^a-z])visual(?:$|[^a-z])", r"(?:^|[^a-z])olfactory(?:$|[^a-z])",
    r"(?:^|[^a-z])gustatory(?:$|[^a-z])", r"(?:^|[^a-z])mechanosensory(?:$|[^a-z])",
    r"(?:^|[^a-z])auditory(?:$|[^a-z])", r"(?:^|[^a-z])thermosensory(?:$|[^a-z])",
    r"(?:^|[^a-z])hygrosensory(?:$|[^a-z])",
]

# Exact root-relative exemptions ONLY (never matches nested files of the same basename)
EXEMPT_REL_PATHS: Set[str] = {"stage5_unblind_audit.py", "verify_blindness.py"}

REQUIRED_FILES: Set[str] = {
    "oracle.py",
    "stage1_blind_partition.py",
    "stage2_blind_topology.py",
    "stage3_symbolic_gp.py",
    "stage4_adversarial_swapin.py",
    "stage6_blind_compiler.py",
    "stage6_blind_semantic_compiler.py",
    "blind_compiled_brain.py",
    "blind_semantic_brain.py",
    "run_blind_decompiler.py",
}


def _docstring_node_ids(tree: ast.AST) -> Set[int]:
    doc_ids: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    doc_ids.add(id(val))
    return doc_ids


def _check_format_fields(token: str, hits: Set[str], depth: int = 0) -> None:
    if depth > 8:
        return
    try:
        parsed = list(string.Formatter().parse(token))
    except ValueError:
        parsed = []
    for _, field_name, format_spec, _ in parsed:
        if field_name:
            for part in re.split(r"[.\[\]]+", field_name):
                cleaned = part.strip().strip("'\"")
                if not cleaned:
                    continue
                if cleaned in FORBIDDEN_DYNAMIC_IMPORTS:
                    hits.add(f"forbidden_dynamic_import_format:{cleaned}")
                if cleaned in FORBIDDEN_EXACT_KEYS_AND_ATTRS:
                    hits.add(f"metadata_format:{cleaned}")
        if format_spec and "{" in format_spec and "}" in format_spec:
            _check_format_fields(format_spec, hits, depth=depth + 1)


def _check_percent_mapping_fields(token: str, hits: Set[str]) -> None:
    for m in re.finditer(r"%\(([^)]+)\)", token):
        key = m.group(1)
        if key in FORBIDDEN_DYNAMIC_IMPORTS:
            hits.add(f"forbidden_dynamic_import_format:{key}")
        if key in FORBIDDEN_EXACT_KEYS_AND_ATTRS:
            hits.add(f"metadata_format:{key}")


def _check_text(token: str, kind: str, hits: Set[str]) -> None:
    if token in FORBIDDEN_EXACT_KEYS_AND_ATTRS:
        hits.add(f"metadata_{kind}:{token}")
    if kind in ("string", "bytes"):
        if token in FORBIDDEN_DYNAMIC_IMPORTS:
            hits.add(f"forbidden_dynamic_import_{kind}:{token}")
        for kw in FORBIDDEN_METADATA_KEYS:
            if kw in token:
                hits.add(f"metadata:{kw}")
        if "{" in token and "}" in token:
            _check_format_fields(token, hits)
        if "%(" in token:
            _check_percent_mapping_fields(token, hits)
    for pat in FORBIDDEN_BIO_TERMS:
        if re.search(pat, token, re.IGNORECASE):
            hits.add(f"bio:{pat}")


def _resolve_relative_module(package_name: str, level: int, module: str) -> str:
    if level <= 0:
        return module
    parts = [p for p in package_name.split(".") if p]
    up = level - 1
    if up > len(parts):
        base = []
    else:
        base = parts[: len(parts) - up]
    if module:
        base.append(module)
    return ".".join(base)


def _is_forbidden_import(mod_name: str) -> bool:
    for pref in FORBIDDEN_IMPORT_PREFIXES:
        if mod_name == pref or mod_name.startswith(pref + "."):
            return True
    return False


def audit_source(source_text: str, package_name: str = "decompilers.blind") -> List[str]:
    """Audit a Python source string using AST inspection; returns sorted list of violations."""
    tree = ast.parse(source_text)
    doc_ids = _docstring_node_ids(tree)
    hits: Set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_forbidden_import(alias.name):
                    hits.add(f"forbidden_import:{alias.name}")
                for part in alias.name.split("."):
                    if part in FORBIDDEN_DYNAMIC_IMPORTS:
                        hits.add(f"forbidden_dynamic_import:{part}")
                    _check_text(part, "ident", hits)
                if alias.asname:
                    _check_text(alias.asname, "ident", hits)
        elif isinstance(node, ast.ImportFrom):
            resolved_mod = _resolve_relative_module(package_name, int(node.level or 0), node.module or "")
            if _is_forbidden_import(resolved_mod):
                hits.add(f"forbidden_import:{resolved_mod}")
            if resolved_mod:
                for part in resolved_mod.split("."):
                    _check_text(part, "ident", hits)
            for alias in node.names:
                if alias.name in FORBIDDEN_DYNAMIC_IMPORTS:
                    hits.add(f"forbidden_dynamic_import:{alias.name}")
                full = f"{resolved_mod}.{alias.name}" if resolved_mod else alias.name
                if _is_forbidden_import(full):
                    hits.add(f"forbidden_import:{full}")
                _check_text(alias.name, "ident", hits)
                if alias.asname:
                    _check_text(alias.asname, "ident", hits)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in doc_ids:
                _check_text(node.value, "string", hits)
        elif isinstance(node, ast.Constant) and isinstance(node.value, bytes):
            _check_text(node.value.decode("utf-8", errors="ignore"), "string", hits)
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_DYNAMIC_IMPORTS:
                hits.add(f"forbidden_dynamic_import:{node.id}")
            _check_text(node.id, "ident", hits)
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_DYNAMIC_IMPORTS:
                hits.add(f"forbidden_dynamic_import:{node.attr}")
            _check_text(node.attr, "attr", hits)
        elif isinstance(node, ast.keyword) and node.arg is not None:
            _check_text(node.arg, "kwarg", hits)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in FORBIDDEN_DYNAMIC_IMPORTS:
                hits.add(f"forbidden_dynamic_import:{node.name}")
            _check_text(node.name, "ident", hits)
        elif isinstance(node, ast.arg):
            if node.arg in FORBIDDEN_DYNAMIC_IMPORTS:
                hits.add(f"forbidden_dynamic_import:{node.arg}")
            _check_text(node.arg, "ident", hits)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            if node.name in FORBIDDEN_DYNAMIC_IMPORTS:
                hits.add(f"forbidden_dynamic_import:{node.name}")
            _check_text(node.name, "ident", hits)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for gname in node.names:
                if gname in FORBIDDEN_DYNAMIC_IMPORTS:
                    hits.add(f"forbidden_dynamic_import:{gname}")
                _check_text(gname, "ident", hits)
        elif hasattr(ast, "MatchClass") and isinstance(node, ast.MatchClass):
            for kw_attr in node.kwd_attrs:
                if kw_attr in FORBIDDEN_DYNAMIC_IMPORTS:
                    hits.add(f"forbidden_dynamic_import:{kw_attr}")
                _check_text(kw_attr, "attr", hits)
        elif hasattr(ast, "MatchAs") and isinstance(node, ast.MatchAs) and node.name:
            if node.name in FORBIDDEN_DYNAMIC_IMPORTS:
                hits.add(f"forbidden_dynamic_import:{node.name}")
            _check_text(node.name, "ident", hits)
        elif hasattr(ast, "MatchStar") and isinstance(node, ast.MatchStar) and node.name:
            if node.name in FORBIDDEN_DYNAMIC_IMPORTS:
                hits.add(f"forbidden_dynamic_import:{node.name}")
            _check_text(node.name, "ident", hits)
        elif hasattr(ast, "MatchMapping") and isinstance(node, ast.MatchMapping) and node.rest:
            if node.rest in FORBIDDEN_DYNAMIC_IMPORTS:
                hits.add(f"forbidden_dynamic_import:{node.rest}")
            _check_text(node.rest, "ident", hits)
        elif hasattr(ast, "TypeVar") and isinstance(node, (ast.TypeVar, ast.ParamSpec, ast.TypeVarTuple)) and isinstance(getattr(node, "name", None), str):
            tname = node.name
            if tname in FORBIDDEN_DYNAMIC_IMPORTS:
                hits.add(f"forbidden_dynamic_import:{tname}")
            _check_text(tname, "ident", hits)
    return sorted(hits)


def audit_all(overrides: Optional[Dict[str, str]] = None) -> dict:
    """Scan all non-exempt `.py` files under `decompilers/blind/`.
    If `overrides` maps root-relative POSIX paths (e.g. `'blind_semantic_brain.py'`) to
    candidate source strings, those candidates are audited in place of disk files (allowing
    pre-publication audits even if the target file is missing or corrupt on disk)."""
    ov = dict(overrides or {})
    violations: Dict[str, List[str]] = {}
    checked: List[str] = []
    seen_rels: Set[str] = set()
    for p in sorted(BLIND_DIR.rglob("*.py")):
        rel = p.relative_to(BLIND_DIR).as_posix()
        if rel in EXEMPT_REL_PATHS:
            continue
        if p.parent.name == "__pycache__" and p.suffix != ".py":
            continue
        seen_rels.add(rel)
        checked.append(rel)
        rel_parts = list(p.relative_to(BLIND_DIR).parts[:-1])
        pkg = ".".join(["decompilers", "blind"] + rel_parts)
        src_text = ov[rel] if rel in ov else p.read_text(encoding="utf-8")
        hits = audit_source(src_text, package_name=pkg)
        if hits:
            violations[rel] = hits
    for rel, src_text in sorted(ov.items()):
        if rel in EXEMPT_REL_PATHS or rel in seen_rels:
            continue
        seen_rels.add(rel)
        checked.append(rel)
        rel_parts = list(Path(rel).parts[:-1])
        pkg = ".".join(["decompilers", "blind"] + rel_parts)
        hits = audit_source(src_text, package_name=pkg)
        if hits:
            violations[rel] = hits
    checked.sort()
    missing = sorted(REQUIRED_FILES - set(checked))
    if missing:
        violations["__missing_required_files__"] = missing
    strictly_blind = (len(checked) > 0) and (len(violations) == 0)
    return {
        "scan_scope": "static_ast_source_scan",
        "checked_files": checked,
        "violations": violations,
        "strictly_blind": strictly_blind,
    }


if __name__ == "__main__":
    res = audit_all()
    print(json.dumps(res, indent=2))
    if not res["strictly_blind"]:
        print(f"BLINDNESS AUDIT FAILED: checked={len(res['checked_files'])}, violations={res['violations']}", file=sys.stderr)
        sys.exit(1)
