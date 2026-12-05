"""Publish this allowlisted companion repository using Git's stored credential."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from urllib import error, request

from version_assets import version_asset_urls
from build_catalog import build_catalog

ROOT = Path(__file__).resolve().parents[1]
OWNER = "xcding1212"
NAME = "nldr-book"
REPOSITORY = f"{OWNER}/{NAME}"
API = "https://api.github.com"
ENV = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="Never")


def git(*args):
    return subprocess.run(["git", "-c", f"safe.directory={ROOT.as_posix()}", "-C", str(ROOT), *args], check=True,
                          capture_output=True, text=True, env=ENV, timeout=90).stdout.strip()


def get_credential():
    result = subprocess.run(["git", "credential", "fill"],
                            input="protocol=https\nhost=github.com\n\n",
                            capture_output=True, text=True, env=ENV, timeout=30)
    fields = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    if not fields.get("password"):
        raise RuntimeError("GitHub sign-in is required. No credential was saved by this tool.")
    return fields["password"]


def api(token, method, path, body=None, *, missing_ok=False):
    payload = json.dumps(body).encode() if body is not None else None
    req = request.Request(API + path, method=method, data=payload,
                          headers={"Authorization": "Bearer " + token,
                                   "Accept": "application/vnd.github+json",
                                   "Content-Type": "application/json",
                                   "User-Agent": "nldr-book-companion-setup",
                                   "X-GitHub-Api-Version": "2026-03-10"})
    try:
        with request.urlopen(req, timeout=35) as response:
            raw = response.read()
            return json.loads(raw) if raw else {}
    except error.HTTPError as exc:
        if exc.code == 404 and missing_ok:
            return None
        detail = json.loads(exc.read().decode()).get("message", "Request failed")
        raise RuntimeError(f"GitHub {method} {path}: HTTP {exc.code}: {detail}") from None


def publish():
    build_catalog(ROOT / "docs")
    version_asset_urls(ROOT / "docs")
    token = get_credential()
    user = api(token, "GET", "/user")
    if user["login"].lower() != OWNER:
        raise RuntimeError("Stored GitHub account does not match the approved owner.")
    print("Verified GitHub owner:", OWNER, flush=True)
    existing = api(token, "GET", "/repos/" + REPOSITORY, missing_ok=True)
    remote_url = f"https://github.com/{REPOSITORY}.git"
    if existing and not (ROOT / ".git").exists():
        raise RuntimeError("The repository already exists. Stopped rather than overwrite an unrelated project.")
    if not existing:
        api(token, "POST", "/user/repos", {
            "name": NAME,
            "description": "Companion code and resources for Nonlinear Dimension Reduction for High-Dimensional and Noisy Data, by Xiucai Ding.",
            "homepage": f"https://{OWNER}.github.io/{NAME}/",
            "private": False, "auto_init": False, "has_issues": True,
        })
        print("Created public repository:", REPOSITORY, flush=True)
    if not (ROOT / ".git").exists():
        git("init", "-b", "main")
    git("config", "user.name", "Xiucai Ding")
    git("config", "user.email", f"{user['id']}+{OWNER}@users.noreply.github.com")
    remotes = git("remote").splitlines()
    if "origin" in remotes:
        if git("remote", "get-url", "origin") != remote_url:
            raise RuntimeError("Unexpected remote; refusing to publish.")
    else:
        git("remote", "add", "origin", remote_url)
    git("add", "--", "docs", "tools", "README.md", ".gitignore", ".gitattributes")
    staged = git("diff", "--cached", "--name-only").splitlines()
    for filename in staged:
        if not filename.startswith(("docs/", "tools/")) and filename not in ("README.md", ".gitignore", ".gitattributes"):
            raise RuntimeError("Unexpected staged file: " + filename)
        if Path(filename).suffix.lower() in (".tex", ".pdf", ".docx"):
            raise RuntimeError("Manuscript or correspondence staged; refusing publication.")
    if staged:
        git("commit", "-m", "Create book companion website and approved Figure 1.1 resources")
    git("push", "-u", "origin", "main")
    print("Pushed website and approved example; personal website unchanged.", flush=True)
    pages = api(token, "GET", "/repos/" + REPOSITORY + "/pages", missing_ok=True)
    if pages is None:
        pages = api(token, "POST", "/repos/" + REPOSITORY + "/pages",
                    {"build_type": "legacy", "source": {"branch": "main", "path": "/docs"}})
    elif pages.get("source") != {"branch": "main", "path": "/docs"}:
        raise RuntimeError("Pages already has a different source; stopped without changing it.")
    url = pages.get("html_url", f"https://{OWNER}.github.io/{NAME}/")
    state = {"repository": "https://github.com/" + REPOSITORY, "website": url,
             "commit": git("rev-parse", "HEAD"), "status": pages.get("status")}
    state_file = ROOT.parent / "nldr-book-deployment.json"
    for _ in range(24):
        pages = api(token, "GET", "/repos/" + REPOSITORY + "/pages")
        state["status"] = pages.get("status")
        state_file.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        latest_build = api(token, "GET", "/repos/" + REPOSITORY + "/pages/builds/latest", missing_ok=True)
        if (pages.get("status") == "built" and latest_build
                and latest_build.get("commit") == state["commit"]
                and latest_build.get("status") == "built"):
            try:
                with request.urlopen(request.Request(url, headers={"User-Agent": "nldr-book-companion-setup"}), timeout=25) as response:
                    html = response.read().decode()
                    if "data-figure-catalog" in html and "figures/figure-1-1.html" in html:
                        state["live_verified"] = True
                        state_file.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
                        print(json.dumps(state, indent=2), flush=True)
                        return
            except error.HTTPError:
                pass
        if pages.get("status") == "errored":
            raise RuntimeError("GitHub Pages reported a build error. Repository is saved; inspect the Pages build.")
        print("Waiting for GitHub Pages:", pages.get("status"), flush=True)
        time.sleep(10)
    print(json.dumps(state, indent=2), flush=True)
    raise RuntimeError("Repository published, but the Pages build is still pending.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", required=True)
    parser.parse_args()
    try:
        publish()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"Git command failed (exit {exc.returncode}); no credentials have been printed.") from None
    except (RuntimeError, error.URLError) as exc:
        raise SystemExit(str(exc)) from None
