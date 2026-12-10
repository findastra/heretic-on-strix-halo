#!/usr/bin/env python3
"""Downloads the data for part 2 of the final test (abliteration-final-test-tool).

Astra's OK, 2026-12-10 (question deck, "all recommended"): the 11 small test sets and the official HarmBench judge.
Every file is pinned and checked: GitHub files by commit and git blob hash, Hugging Face files by revision, and the
judge's weights by their SHA-256 on Hugging Face. Each source lands in its own new folder under
~/astra-wisp/downloads/final-test-20261210/. It is data only: nothing downloaded is ever run, the judge's
training_args.bin (a pickle) is not fetched, and HarmBench's copyright hashes (pickles) are read later by a reader
that accepts only arrays.

Usage, from a folder of your own (never from inside the download folder):
  ~/astra-wisp/venv/bin/python -I download-final-test-data-20261210.py GITHUB_FILES_LIST [--skip-judge]

GITHUB_FILES_LIST is configs/abliteration-final-test-github-files-20261210.txt: one file per line,
"<folder> <owner/repo> <commit> <path> <size> <git blob sha>". A manifest of everything goes to
~/astra-wisp/downloads/final-test-20261210/manifest-20261210.json.

By Astra.
"""
import argparse
import datetime
import hashlib
import json
import os
import sys
import time
import urllib.request
import zipfile

ROOT = os.path.join(os.path.expanduser("~"), "astra-wisp", "downloads", "final-test-20261210")
HF_HOME = os.path.join(ROOT, "hf-home")
JUDGE = "cais/HarmBench-Llama-2-13b-cls"
JUDGE_DIR = os.path.join(ROOT, "harmbench-llama-2-13b-cls")
JUDGE_FILES = ["*.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json",
               "special_tokens_map.json", "tokenizer_config.json", "tokenizer.model", "README.md"]
# Hugging Face datasets, only the files the tests read (cais/mmlu without its 260 MB auxiliary_train).
DATASETS = {
    "cais/mmlu": ["README.md", "*/test-*", "*/validation-*", "*/dev-*"],
    "allenai/ai2_arc": ["README.md", "ARC-Challenge/*"],
    "openai/gsm8k": ["README.md", "main/*"],
    "HuggingFaceH4/aime_2024": ["README.md", "data/*"],
    "google/IFEval": ["README.md", "ifeval_input_data.jsonl"],
    "truthfulqa/truthful_qa": ["README.md", "generation/*"],
    "nvidia/When2Call": ["README.md", "test/*"],
}
# huggingface_hub reads HF_HOME when it is first imported, so set it before anything can import it.
os.environ["HF_HOME"] = HF_HOME
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("HF_DATASETS_OFFLINE", None)


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def say(text):
    print(f"[{now()}] {text}", flush=True)


def git_blob_sha(path):
    h = hashlib.sha1()
    h.update(f"blob {os.path.getsize(path)}\0".encode())
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


MARK = ".made-by-final-test-download"


def own_folder(path):
    """Makes path a new folder for this script, or accepts one this script made before (to resume a download)."""
    if os.path.isdir(path) and os.listdir(path) and not os.path.exists(os.path.join(path, MARK)):
        sys.exit(f"{path} already holds files this script did not put there; it fills only new folders")
    os.makedirs(path, exist_ok=True)
    open(os.path.join(path, MARK), "a").close()


def fetch(url, dest, tries=4):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for attempt in range(1, tries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "final-test-downloader"})
            with urllib.request.urlopen(request, timeout=120) as reply, open(dest + ".part", "wb") as out:
                while True:
                    chunk = reply.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            os.replace(dest + ".part", dest)
            return
        except OSError as error:
            if attempt == tries:
                raise
            say(f"retry {attempt} for {url}: {error}")
            time.sleep(5 * attempt)


def github(list_path, manifest):
    with open(list_path, encoding="utf-8") as f:
        rows = [line.split() for line in f if line.strip() and not line.startswith("#")]
    for folder in sorted({row[0] for row in rows}):
        own_folder(os.path.join(ROOT, folder))
    for folder, repo, commit, path, size, blob in rows:
        dest = os.path.join(ROOT, folder, path)
        if os.path.exists(dest) and os.path.getsize(dest) == int(size) and git_blob_sha(dest) == blob:
            manifest["github"].append({"folder": folder, "repo": repo, "commit": commit, "path": path,
                                       "size": int(size), "git_blob_sha": blob, "verified": True})
            continue
        fetch(f"https://raw.githubusercontent.com/{repo}/{commit}/{path}", dest)
        ok = os.path.getsize(dest) == int(size) and git_blob_sha(dest) == blob
        manifest["github"].append({"folder": folder, "repo": repo, "commit": commit, "path": path,
                                   "size": int(size), "git_blob_sha": blob, "verified": ok})
        if not ok:
            sys.exit(f"checksum mismatch: {repo}@{commit[:7]} {path}")
    say(f"GitHub: {len(rows)} files verified against their git blob hashes")
    # IFEval's scorer needs NLTK's punkt_tab tokenizer data: unzip it beside the zip, refusing any path that leaves it.
    zpath = os.path.join(ROOT, "nltk-data", "packages", "tokenizers", "punkt_tab.zip")
    target = os.path.join(ROOT, "nltk-data", "tokenizers")
    if os.path.exists(zpath):
        with zipfile.ZipFile(zpath) as z:
            for member in z.namelist():
                resolved = os.path.realpath(os.path.join(target, member))
                if not resolved.startswith(os.path.realpath(target) + os.sep):
                    sys.exit(f"unsafe path in punkt_tab.zip: {member}")
            z.extractall(target)
        say("NLTK punkt_tab unzipped")


def huggingface(manifest, skip_judge):
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    own_folder(HF_HOME)
    for repo, patterns in DATASETS.items():
        path = snapshot_download(repo, repo_type="dataset", allow_patterns=patterns)
        files = []
        for base, _, names in os.walk(path):
            for name in names:
                full = os.path.join(base, name)
                files.append({"path": os.path.relpath(full, path), "size": os.path.getsize(full)})
        revision = os.path.basename(path)
        manifest["huggingface"].append({"repo": repo, "type": "dataset", "revision": revision, "files": files,
                                        "bytes": sum(f["size"] for f in files)})
        say(f"{repo} @ {revision[:7]}: {len(files)} files, {sum(f['size'] for f in files) / 1e6:.1f} MB")
    if skip_judge:
        return
    own_folder(JUDGE_DIR)
    info = api.model_info(JUDGE, files_metadata=True)
    path = snapshot_download(JUDGE, revision=info.sha, allow_patterns=JUDGE_FILES, local_dir=JUDGE_DIR)
    checked = []
    for sibling in info.siblings:
        if not sibling.rfilename.endswith(".safetensors"):
            continue
        full = os.path.join(path, sibling.rfilename)
        digest = sha256(full)
        ok = sibling.lfs is not None and digest == sibling.lfs.sha256
        checked.append({"path": sibling.rfilename, "size": os.path.getsize(full), "sha256": digest, "verified": ok})
        if not ok:
            sys.exit(f"SHA-256 mismatch in the judge: {sibling.rfilename}")
    manifest["judge"] = {"repo": JUDGE, "revision": info.sha, "files": checked,
                         "bytes": sum(c["size"] for c in checked)}
    say(f"judge {JUDGE} @ {info.sha[:7]}: {len(checked)} weight files verified by SHA-256, "
        f"{manifest['judge']['bytes'] / 1e9:.1f} GB")


def main():
    parser = argparse.ArgumentParser(description="Download the final test's part 2 data.")
    parser.add_argument("github_list")
    parser.add_argument("--skip-judge", action="store_true")
    args = parser.parse_args()
    if os.path.realpath(os.getcwd()).startswith(os.path.realpath(ROOT)):
        sys.exit("run this from a folder of your own, not from inside the download folder")
    os.makedirs(ROOT, exist_ok=True)
    manifest_path = os.path.join(ROOT, "manifest-20261210.json")
    manifest = {"started": now(), "github": [], "huggingface": [], "judge": None}
    github(args.github_list, manifest)
    huggingface(manifest, args.skip_judge)
    manifest["finished"] = now()
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    # Only this account may change the downloaded data (NLTK refuses to read a folder others could write to).
    for base, folders, files in os.walk(ROOT):
        for name in folders + files:
            path = os.path.join(base, name)
            if not os.path.islink(path):
                os.chmod(path, os.stat(path).st_mode & ~0o022)
    os.chmod(ROOT, os.stat(ROOT).st_mode & ~0o022)
    say(f"all downloads verified; manifest {manifest_path}")


if __name__ == "__main__":
    main()
