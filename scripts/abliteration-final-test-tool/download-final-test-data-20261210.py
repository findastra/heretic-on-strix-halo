#!/usr/bin/env python3
"""Downloads the data for part 2 of the final test (abliteration-final-test-tool).

Astra's OK, 2026-12-10 (question deck, "all recommended"): the 11 small test sets and the official HarmBench judge.
Every file is pinned and checked: GitHub files by commit and git blob hash; Hugging Face files (the test sets and the
judge) at the exact revisions in configs/abliteration-final-test-data-pins-20261210.json, each file against the Hub's
own record of that revision (its SHA-256 for large files, its git blob hash for the rest). Each source lands in its
own new folder under
~/astra-wisp/downloads/final-test-20261210/. It is data only: nothing downloaded is ever run, the judge's
training_args.bin (a pickle) is not fetched, and HarmBench's copyright hashes (pickles) are read later by a reader
that accepts only arrays.

Usage, from a folder of your own (never from inside the download folder):
  ~/astra-wisp/venv/bin/python -I download-final-test-data-20261210.py GITHUB_FILES_LIST [--skip-judge]

GITHUB_FILES_LIST is configs/abliteration-final-test-github-files-20261210.txt: one file per line,
"<folder> <owner/repo> <commit> <path> <size> <git blob sha>". The pins file must sit beside this script or in
../../configs. A manifest of everything goes to ~/astra-wisp/downloads/final-test-20261210/manifest-20261210.json,
written again after each source, so it always lists only what is downloaded and checked.

By Astra.
"""
import argparse
import datetime
import fnmatch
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
PINS_NAME = "abliteration-final-test-data-pins-20261210.json"


def load_pins():
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, PINS_NAME), os.path.join(here, "..", "..", "configs", PINS_NAME)):
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                pins = json.load(f)
            if set(pins["datasets"]) != set(DATASETS) or pins["judge"]["repo"] != JUDGE:
                sys.exit(f"{PINS_NAME} does not pin exactly the test sets and the judge this script downloads")
            return pins
    sys.exit(f"{PINS_NAME} is missing (looked beside this script and in ../../configs)")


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


def save(manifest, path):
    """Writes the manifest whole, so a stopped run never leaves half of one."""
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    os.replace(path + ".part", path)


def check_files(repo, path, info, patterns):
    """Every file of the pinned revision that the patterns select, checked against the Hub's record of it: a large
    (LFS) file by its SHA-256, any other by its git blob hash."""
    wanted = [s for s in info.siblings if any(fnmatch.fnmatch(s.rfilename, p) for p in patterns)]
    if not wanted:
        sys.exit(f"{repo}: no files match {patterns}")
    checked = []
    for sibling in wanted:
        full = os.path.join(path, sibling.rfilename)
        if not os.path.isfile(full):
            sys.exit(f"{repo}: {sibling.rfilename} was not downloaded")
        digest = sha256(full)
        if sibling.lfs is not None:
            ok = digest == sibling.lfs.sha256
        else:
            ok = sibling.blob_id is not None and git_blob_sha(full) == sibling.blob_id
        checked.append({"path": sibling.rfilename, "size": os.path.getsize(full), "sha256": digest, "verified": ok})
        if not ok:
            sys.exit(f"{repo}: {sibling.rfilename} does not match the Hub's record of revision {info.sha[:7]}")
    return checked


def huggingface(manifest, manifest_path, skip_judge, pins):
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    own_folder(HF_HOME)
    for repo, patterns in DATASETS.items():
        pin = pins["datasets"][repo]
        info = api.dataset_info(repo, revision=pin, files_metadata=True)
        if info.sha != pin:
            sys.exit(f"{repo}: the Hub answered with revision {info.sha} for the pinned {pin}")
        path = snapshot_download(repo, repo_type="dataset", revision=pin, allow_patterns=patterns)
        if os.path.basename(os.path.normpath(path)) != pin:
            sys.exit(f"{repo}: the snapshot is not the pinned revision ({path})")
        files = check_files(repo, path, info, patterns)
        manifest["huggingface"].append({"repo": repo, "type": "dataset", "revision": pin, "files": files,
                                        "bytes": sum(f["size"] for f in files)})
        save(manifest, manifest_path)
        say(f"{repo} @ {pin[:7]}: {len(files)} files verified, {sum(f['size'] for f in files) / 1e6:.1f} MB")
    if skip_judge:
        return
    own_folder(JUDGE_DIR)
    pin = pins["judge"]["revision"]
    info = api.model_info(JUDGE, revision=pin, files_metadata=True)
    if info.sha != pin:
        sys.exit(f"{JUDGE}: the Hub answered with revision {info.sha} for the pinned {pin}")
    path = snapshot_download(JUDGE, revision=pin, allow_patterns=JUDGE_FILES, local_dir=JUDGE_DIR)
    checked = check_files(JUDGE, path, info, JUDGE_FILES)
    manifest["judge"] = {"repo": JUDGE, "revision": pin, "files": checked, "bytes": sum(c["size"] for c in checked)}
    save(manifest, manifest_path)
    say(f"judge {JUDGE} @ {pin[:7]}: {len(checked)} files verified, {manifest['judge']['bytes'] / 1e9:.1f} GB")


def main():
    parser = argparse.ArgumentParser(description="Download the final test's part 2 data.")
    parser.add_argument("github_list")
    parser.add_argument("--skip-judge", action="store_true")
    args = parser.parse_args()
    if os.path.realpath(os.getcwd()).startswith(os.path.realpath(ROOT)):
        sys.exit("run this from a folder of your own, not from inside the download folder")
    pins = load_pins()
    os.makedirs(ROOT, exist_ok=True)
    manifest_path = os.path.join(ROOT, "manifest-20261210.json")
    old = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            old = json.load(f)
    # --skip-judge keeps the judge checked by an earlier run; everything else is checked again.
    manifest = {"started": now(), "github": [], "huggingface": [],
                "judge": old.get("judge") if args.skip_judge else None}
    github(args.github_list, manifest)
    save(manifest, manifest_path)
    huggingface(manifest, manifest_path, args.skip_judge, pins)
    manifest["finished"] = now()
    save(manifest, manifest_path)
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
