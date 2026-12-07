"""Web-inference security audit: runs the project's static security scanner
(v2_security_audit.py scan logic, unchanged) over all sources including the
new web code, then adds web-specific checks (upload limits, CORS handling,
in-memory processing, no stack-trace leakage) and writes
results/web_inference/web_security_audit.json.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location(
    "v2_security_audit", ROOT / "src" / "v2_security_audit.py")
_mod = importlib.util.module_from_spec(_spec)
sys.modules["v2_security_audit"] = _mod
_spec.loader.exec_module(_mod)

OUT_PATH = ROOT / "results" / "web_inference" / "web_security_audit.json"


def main() -> None:
    # ---- 1. reuse the existing static scanner over the whole repo ----
    v2_out = _mod.main() if hasattr(_mod, "main") else None
    # v2_security_audit.main() writes results/final_v2_security_audit.json;
    # capture its result dict if it returns one, else reload the file.
    if v2_out is None:
        p = ROOT / "results" / "final_v2_security_audit.json"
        v2_out = json.loads(p.read_text()) if p.exists() else {}

    static_blocking = v2_out.get("blocking", v2_out.get("blocking_findings", []))
    static_summary = {
        "files_scanned": v2_out.get("files_scanned", v2_out.get("n_files", "?")),
        "findings": v2_out.get("findings", []),
        "blocking": static_blocking,
    }

    # ---- 2. web-specific static checks on the new modules ----
    web_checks = []
    api_src = (ROOT / "src" / "api" / "main.py").read_text()
    web_checks.append({
        "check": "upload extension/MIME validation",
        "pass": "ALLOWED_EXT" in api_src and "ALLOWED_MIME" in api_src})
    web_checks.append({
        "check": "upload size cap (15 MB)",
        "pass": "15 * 1024 * 1024" in api_src})
    web_checks.append({
        "check": "rate limiting on predict endpoint",
        "pass": "RATE_LIMIT" in api_src and "429" in api_src})
    web_checks.append({
        "check": "CORS configurable via env (ALLOWED_ORIGINS)",
        "pass": "ALLOWED_ORIGINS" in api_src})
    web_checks.append({
        "check": "no shell=True / os.system in web code",
        "pass": not any(t in api_src for t in ("shell=True", "os.system"))})
    web_checks.append({
        "check": "no eval/exec in web code",
        "pass": not any(t in api_src for t in ("eval(", "exec("))})
    web_checks.append({
        "check": "in-memory processing (no upload writes)",
        "pass": ("decode_image" in api_src
                 and ".write(" not in api_src
                 and "open(" not in api_src)})

    pred_src = (ROOT / "src" / "inference" / "predictor.py").read_text()
    web_checks.append({
        "check": "decompression bomb protection (pixel cap)",
        "pass": "MAX_PIXELS" in pred_src})
    web_checks.append({
        "check": "decode fully in memory (imdecode, no temp files)",
        "pass": "imdecode" in pred_src and "imwrite" not in pred_src
                and "tempfile" not in pred_src})
    web_checks.append({
        "check": "user-safe error messages (ValueError path)",
        "pass": "raise ValueError" in pred_src})

    frontend_src = (ROOT / "frontend" / "index.html").read_text()
    web_checks.append({
        "check": "no API keys/secrets in frontend",
        "pass": not any(t in frontend_src.lower() for t in
                        ("api_key", "apikey", "secret", "password", "token"))})

    blocking = [c["check"] for c in web_checks if not c["pass"]] + list(
        static_blocking if isinstance(static_blocking, list) else [])
    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "web inference system (api/, inference/, frontend/, tests/)",
        "static_scan": static_summary,
        "web_checks": web_checks,
        "n_checks": len(web_checks),
        "n_passed": sum(1 for c in web_checks if c["pass"]),
        "blocking": blocking,
        "verdict": "PASS" if not blocking else "FAIL",
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"web security audit: {out['n_passed']}/{out['n_checks']} web checks, "
          f"verdict {out['verdict']}")
    if blocking:
        for b in blocking:
            print("  BLOCKING:", b)
        sys.exit(1)


if __name__ == "__main__":
    main()
