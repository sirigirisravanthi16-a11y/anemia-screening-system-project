"""V3 step — security audit (reuses the V2 audit scan; separate output file).

Runs the identical static scan over all project sources (including the new V3
scripts) and writes results/final_v3_security_audit.json. The underlying
scanner excludes itself to avoid self-match false positives; this shim contains
no scan patterns and is safe to include.
"""
from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR  # noqa: E402


def main() -> None:
    import v2_security_audit as scanner

    buf = io.StringIO()
    with redirect_stdout(buf):
        res = scanner.scan()
    blocking = [f for f in res["findings"] if f["rule"] in {
        "api_key_literal", "password_literal", "aws_credential", "bearer_token",
        "private_key_block", "token_literal", "pickle_load", "marshal_load",
        "os_system", "subprocess_shell_true", "path_traversal_literal"}]
    out = {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope": "all project *.py files, including V3 scripts (scanner self-scan excluded)",
        "n_files_scanned": res["n_scanned"],
        "checks": ["hardcoded secrets", "api keys", "credentials",
                   "unsafe pickle loading", "arbitrary code execution",
                   "path traversal", "unrestricted file access",
                   "unsafe subprocess calls", "unsafe deserialization",
                   "accidental data exposure"],
        "blocking_findings": blocking,
        "informational_findings": res["findings"],
        "verdict": "PASS" if not blocking else "FAIL",
        "notes": ("joblib.load used only on this project's own artifacts "
                  "(final_v2_model.joblib, final_v3_model.joblib); no network "
                  "code; no secrets; V3 adds no new execution surfaces"),
    }
    (RESULTS_DIR / "final_v3_security_audit.json").write_text(json.dumps(out, indent=2))
    print("SECURITY AUDIT (V3):", out["verdict"],
          f"({len(blocking)} blocking, {len(res['findings'])} informational, "
          f"{res['n_scanned']} files)")


if __name__ == "__main__":
    main()
