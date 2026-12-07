"""One-shot deploy of the HemoVision API to Render from this repository.

Creates (or adopts) the free-plan Docker web service described by render.yaml,
triggers a deploy, waits for it to go live and then polls /api/v1/health until
the model reports ready. If Render assigns a hostname other than the default,
the frontend API base is rewritten in both HTML copies.

Usage (bash):
    RENDER_API_KEY=rnd_xxx py scripts/deploy_render.py
    py scripts/deploy_render.py --api-key rnd_xxx --sync-frontend

Requires only the standard library. The API key comes from
Render Dashboard -> Account Settings -> API Keys.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.render.com/v1"
ROOT = Path(__file__).resolve().parents[1]
FRONTEND_FILES = [ROOT / "frontend" / "index.html",
                  ROOT / "firebase-hosting" / "index.html"]
DEFAULT_HOST = "hemovision-ml-api.onrender.com"
REPO = "https://github.com/harsha-vardhan-2006/HemoVision-ML"
SERVICE_NAME = "hemovision-ml-api"
BRANCH = "main"
REGION = "oregon"
LIVE_STATES = {"live"}
FAILED_STATES = {"build_failed", "update_failed", "canceled", "deactivated"}


class ApiError(RuntimeError):
    def __init__(self, status, body):
        super().__init__(f"HTTP {status}: {body}")
        self.status = status
        self.body = body


def request(key: str, method: str, path: str, payload: dict | None = None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(API + path, data=data, method=method,
                                 headers={"Authorization": f"Bearer {key}",
                                          "Accept": "application/json",
                                          "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read().decode() or "null"
            return json.loads(raw)
    except urllib.error.HTTPError as e:
        raise ApiError(e.code, e.read().decode(errors="replace")[:800]) from None


def pick_owner(key: str) -> tuple:
    owners = request(key, "GET", "/owners?limit=20")
    if not owners:
        raise RuntimeError("this Render workspace has no owners visible to the key")
    owner = owners[0]["owner"]
    return owner["id"], owner.get("name", owner["id"])


def find_service(key: str) -> dict | None:
    for item in request(key, "GET", "/services?limit=100") or []:
        svc = item.get("service", item)
        if svc.get("name") == SERVICE_NAME:
            return svc
    return None


def create_service(key: str, owner_id: str) -> dict:
    payload = {
        "type": "web_service",
        "name": SERVICE_NAME,
        "ownerId": owner_id,
        "repo": REPO,
        "branch": BRANCH,
        "autoDeploy": "yes",
        "serviceDetails": {
            "env": "docker",
            "plan": "free",
            "region": REGION,
            "healthCheckPath": "/api/v1/health",
            "envSpecificDetails": {"dockerfilePath": "./Dockerfile",
                                   "dockerContext": "."},
        },
        "envVars": [{"key": "ALLOWED_ORIGINS", "value": "*"}],
    }
    return request(key, "POST", "/services", payload)


def latest_deploy(key: str, service_id: str) -> dict | None:
    items = request(key, "GET", f"/services/{service_id}/deploys?limit=1")
    if not items:
        return None
    item = items[0]
    return item.get("deploy", item)


def wait_for_live(key: str, service_id: str, timeout: int = 1500) -> dict:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        dep = latest_deploy(key, service_id)
        if dep:
            status = dep.get("status")
            if status != last:
                print(f"  deploy {dep.get('id','?')[:8]} -> {status}", flush=True)
                last = status
            if status in LIVE_STATES:
                return dep
            if status in FAILED_STATES:
                raise RuntimeError(f"deploy ended as {status}")
        time.sleep(15)
    raise RuntimeError("timed out waiting for the deploy to go live")


def fetch_json(url: str, timeout: int = 120):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_for_health(host: str, timeout: int = 900) -> dict:
    url = f"https://{host}/api/v1/health"
    deadline = time.time() + timeout
    last_error = "no response"
    while time.time() < deadline:
        try:
            body = fetch_json(url)
            if body.get("status") == "ready":
                return body
            last_error = f"status={body.get('status')}"
        except Exception as e:  # cold start: 502/503/timeout are expected
            last_error = f"{type(e).__name__}: {e}"
        time.sleep(10)
    raise RuntimeError(f"health check never became ready ({last_error})")


def patch_frontend(host: str) -> None:
    pattern = re.compile(r"(window\.__HEMOVISION_API__\s*=\s*')([^']*)(')")
    changed = []
    for path in FRONTEND_FILES:
        text = path.read_text(encoding="utf-8")
        new, n = pattern.subn(lambda m: m.group(1) + f"https://{host}" + m.group(3),
                              text)
        if n and new != text:
            path.write_text(new, encoding="utf-8")
            changed.append(path.relative_to(ROOT).as_posix())
    if changed:
        print("updated API base in: " + ", ".join(changed))
        print("redeploy the site: firebase deploy --only hosting --project hemovision-ml")
    else:
        print(f"API base already points at https://{host}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--api-key", default=os.environ.get("RENDER_API_KEY"))
    ap.add_argument("--sync-frontend", action="store_true",
                    help="rewrite the frontend API base if the hostname differs")
    ap.add_argument("--print-config", action="store_true",
                    help="show the service payload and exit without calling the API")
    args = ap.parse_args()

    if args.print_config:
        print(json.dumps({"repo": REPO, "branch": BRANCH, "name": SERVICE_NAME,
                          "plan": "free", "region": REGION}, indent=2))
        return 0
    if not args.api_key:
        print("error: no Render API key. Set RENDER_API_KEY or pass --api-key.",
              file=sys.stderr)
        return 2

    key = args.api_key.strip()
    try:
        owner_id, owner_name = pick_owner(key)
        print(f"workspace: {owner_name} ({owner_id})")

        svc = find_service(key)
        if svc:
            print(f"service exists: {svc.get('name')} ({svc.get('id')})")
            dash = svc.get("dashboardUrl")
            if dash:
                print(f"dashboard: {dash}")
            request(key, "POST", f"/services/{svc['id']}/deploys", {})
        else:
            created = create_service(key, owner_id)
            svc = created.get("service", created)
            print(f"service created: {svc.get('name')} ({svc.get('id')})")

        host = (svc.get("serviceDetails") or {}).get("url") or f"https://{DEFAULT_HOST}"
        host = host.replace("https://", "").rstrip("/")
        print(f"host: {host}")

        wait_for_live(key, svc["id"])
        body = wait_for_health(host)
        print("health: " + json.dumps({k: body.get(k) for k in
                                       ("status", "model_loaded", "model_version",
                                        "feature_count", "threshold")}))
        if host != DEFAULT_HOST:
            if args.sync_frontend:
                patch_frontend(host)
            else:
                print(f"NOTE: the page still calls {DEFAULT_HOST}; rerun with "
                      f"--sync-frontend to repoint it.")
        print("backend is live.")
        return 0
    except ApiError as e:
        print(f"Render API error {e.status}: {e.body}", file=sys.stderr)
        if e.status == 401:
            print("check that the key is active and has workspace access.",
                  file=sys.stderr)
        if e.status == 404 and "repo" in (e.body or "").lower():
            print("Render cannot read the repo. The repo is private, so grant "
                  "access via the Render GitHub App, or make the repo public.",
                  file=sys.stderr)
        return 1
    except RuntimeError as e:
        print(f"deploy failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
