"""Download offline web benchmarks that pair page structure (HTML/DOM/bboxes) with screenshots into
the shared HF cache, and write a manifest with the exact revisions.

Run inside the HF image with the HF cache mounted read-write (download only; experiments mount it ro):
  docker run ... -v ~/.cache/huggingface:/hf -e HF_HOME=/hf ... python scripts/fetch_benchmarks.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from fnmatch import fnmatch

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.errors import HfHubHTTPError

WEBLINX_FULL_SPLITS = ["valid", "test_iid"]          # other test splits (~95 GB) on request
SKIP_IN_DEMOS = ["*/video.mp4"]                       # screen recordings, not needed (screenshots kept)

JOBS = {
    # processed WebLINX turns (candidates, chat-formatted HTML, splits)
    "McGill-NLP/WebLINX": {},
    # web screenshots with element bboxes / action prediction / grounding / QA
    "visualwebbench/VisualWebBench": {},
    # screenshots + HTML pages + bboxes + replay for the selected splits only (100k-file repo: listing the
    # whole tree hits the anonymous rate limit, so list and fetch one demonstration folder at a time)
    "McGill-NLP/WebLINX-full": {"weblinx_splits": WEBLINX_FULL_SPLITS},
}


def retry(fn, *a, tries=8, **kw):
    for k in range(tries):
        try:
            return fn(*a, **kw)
        except HfHubHTTPError as e:
            if getattr(e.response, "status_code", None) != 429 or k == tries - 1:
                raise
            wait = 30 * 2 ** k
            print(f"  429, sleeping {wait}s", flush=True)
            time.sleep(wait)


def fetch_weblinx_full(api, repo, rev, splits_wanted):
    sp = retry(hf_hub_download, repo, "splits.json", repo_type="dataset", revision=rev)
    retry(hf_hub_download, repo, "README.md", repo_type="dataset", revision=rev)
    splits = json.loads(Path(sp).read_text())
    demos = sorted({d for s in splits_wanted for d in splits[s]})
    root = Path(sp).parent
    for i, d in enumerate(demos):
        files = [f.path for f in retry(lambda: list(api.list_repo_tree(repo, path_in_repo=f"demonstrations/{d}",
                                                                         recursive=True, repo_type="dataset",
                                                                         revision=rev)))
                 if getattr(f, "size", None) is not None]
        for f in files:
            if any(fnmatch(f, pat) for pat in SKIP_IN_DEMOS):
                continue
            retry(hf_hub_download, repo, f, repo_type="dataset", revision=rev)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(demos)} demos", flush=True)
    return str(root), len(demos)


def main(out: str = "/data/benchmarks/manifest.json"):
    api = HfApi()
    prev = json.loads(Path(out).read_text())["datasets"] if Path(out).exists() else {}
    manifest = {"fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "datasets": {}}
    for repo, opt in JOBS.items():
        if repo in prev:
            manifest["datasets"][repo] = prev[repo]
            print(f"[{repo}] already fetched, skip", flush=True)
            continue
        info = retry(api.dataset_info, repo)
        rev = info.sha
        ignore = None
        t0 = time.time()
        print(f"[{repo}] rev {rev} ...", flush=True)
        if "weblinx_splits" in opt:
            ignore = SKIP_IN_DEMOS
            path, n_demos = fetch_weblinx_full(api, repo, rev, opt["weblinx_splits"])
        else:
            path = retry(snapshot_download, repo, repo_type="dataset", revision=rev, max_workers=4)
        size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
        manifest["datasets"][repo] = {"revision": rev, "snapshot": path, "bytes": size,
                                      "splits": opt.get("weblinx_splits"), "ignore": ignore,
                                      "seconds": round(time.time() - t0)}
        print(f"[{repo}] {size / 1e9:.2f} GB in {time.time() - t0:.0f}s", flush=True)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(manifest, indent=2))
    print("done", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
