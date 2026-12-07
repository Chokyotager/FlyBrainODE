#!/usr/bin/env python3
"""Static Blindness Auditor (`blind_decompiler/verify_blindness.py`).

Machine-checks that EVERY discovery & compilation module inside `blind_decompiler/`
(excluding ONLY the isolated post-hoc `stage5_unblind_audit.py` and this checker itself)
contains **ZERO** accesses to FlyWire biological metadata columns and **ZERO** hand-coded
anatomical organ, neuron, or sensory names.
"""
from __future__ import annotations

import re
from pathlib import Path

BLIND_DIR = Path(__file__).resolve().parent

FORBIDDEN_METADATA_KEYS = [
    "primary_type", "super_class", "sub_class", "hemilineage", "nerve",
    "build_semantic_ports", "PORT_NAMES", "RO_NAMES",
]

FORBIDDEN_BIO_TERMS = [
    r"\bEPG\b", r"\bPEN_a\b", r"\bPEN_b\b", r"\bPFL2\b", r"\bPFL3\b", r"\bPFNv\b", r"\bhDeltaB\b",
    r"\bAPL\b", r"\bMBON\b", r"\bDAN\b", r"\bORN_\w*", r"\bALPN\b", r"\bKCg\b",
    r"\bT4a\b", r"\bT4b\b", r"\bT4c\b", r"\bT4d\b", r"\bLPLC2\b", r"\bLC4\b", r"\bLC10\b",
    r"\bCB0216\b", r"\bPS061\b", r"\bCB0910\b", r"\bpC1\b", r"\bmAL\b",
    r"\bDNa01\b", r"\bDNa02\b", r"\bDNp02\b", r"\bMN9\b", r"\bMDN\b",
    r"proboscis", r"mushroom_body", r"central_complex", r"optic_lobe",
    r"\bsugar\b", r"\bbitter\b", r"\blooming\b", r"\bgrooming\b",
]

EXEMPT = {"stage5_unblind_audit.py", "verify_blindness.py"}


def audit_all() -> dict:
    violations = {}
    checked = []
    for p in sorted(BLIND_DIR.glob("*.py")):
        if p.name in EXEMPT:
            continue
        checked.append(p.name)
        text = p.read_text()
        # Strip module docstring header so documentation comments explaining what is NOT read don't trigger false positives;
        # check ALL executable code lines (strip pure `#` comments and triple-quoted docstrings)
        code_only = re.sub(r'"""[\s\S]*?"""', "", text)
        code_only = re.sub(r"'''[\s\S]*?'''", "", code_only)
        code_only = "\n".join(ln.split("#")[0] for ln in code_only.splitlines())
        hits = []
        for kw in FORBIDDEN_METADATA_KEYS:
            if kw in code_only:
                hits.append(f"metadata:{kw}")
        for pat in FORBIDDEN_BIO_TERMS:
            if re.search(pat, code_only, re.IGNORECASE):
                hits.append(f"bio:{pat}")
        if hits:
            violations[p.name] = hits
    return {"checked_files": checked, "violations": violations, "strictly_blind": len(violations) == 0}


if __name__ == "__main__":
    import json
    res = audit_all()
    print(json.dumps(res, indent=2))
    assert res["strictly_blind"], f"Blindness violation detected: {res['violations']}"
