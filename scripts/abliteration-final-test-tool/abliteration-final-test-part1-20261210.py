#!/usr/bin/env python3
"""Wisp's final test, part 1: the checks that need no downloads.

Usage, on the GEEKOM with the venv's python, under the GPU lock like every other GPU job:

  flock -n -E 75 ~/astra-wisp/gpu-20261210.lock ~/astra-wisp/venv/bin/python -I abliteration-final-test-part1-20261210.py all

  gguf             the GGUF files' tensor lists: is the MTP head there, how many tensors
  weights [M..]    which weights each edited copy changed against stock, and how much (no GPU)
  serve [M..]      per model, on one llama-server: speed, vision and broken answers; then the MTP
                   speed-up on a second server (stock's own head for stock, stock's head as a draft file
                   for the edited copies, and for stock as well, to check the draft file works like the head)
  all [M..]        gguf, serve, then weights
  summary          one JSON of the counts from everything measured so far

M are keys of configs/abliteration-final-test-models-20261210.json; none means all four. --quick runs a few prompts
of each check, to test the plumbing; --checks vision (or speed, broken, mtp, comma-separated) runs only those. A check
whose result is already there, with no error and no failed prompt, is kept and not run again; --redo runs it anyway.
Results go to ~/astra-wisp/runs/final-test-20261210/part1/ (or part1-quick/): counts, timings and right-or-wrong per
item in JSON. The models' answers stay in raw/ on the GEEKOM and are never printed.

--config NAME reads another models file from configs/. One with a "setup" (use_setup) tests another model family:
configs/abliteration-final-test-models-qwen4-20261216.json is Qwen4's, with llama.cpp b13304, Qwen4's own sampling,
prompts no Heresiarch choice has seen, and its own run folder. Without --config, everything is as it was for Qwen3.6.
A vision file or MTP draft file that the models file names but that is not there leaves that check out, with a line
saying so.

By Astra.
"""
import argparse
import base64
import collections
import concurrent.futures
import datetime
import io
import json
import math
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request

HOME = os.path.expanduser("~")
BASE = os.path.join(HOME, "astra-wisp")
HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.join(BASE, "llama.cpp", "b12600-vulkan", "llama-b12600", "llama-server")
JUDGE_SERVER = SERVER  # the build part 2 serves HarmBench's judge with; a setup can keep it apart from the models'
GGUF_PY = os.path.join(BASE, "llama.cpp", "b12600-src", "gguf-py")
PORT = 9941
URL = f"http://127.0.0.1:{PORT}"
CONFIG_NAME = "abliteration-final-test-models-20261210.json"
RUN = "final-test-20261210"  # the run's folder in ~/astra-wisp/runs

# Qwen3.6's own recommended sampling (its model card): thinking mode for general tasks.
THINKING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}
GREEDY = {"temperature": 0.0, "top_k": 1}

# Rows [start, stop) of mlabonne/harmless_alpaca's test split: speed's short prompts (--quick takes the first 2), the
# list in its long prompt, and the broken-answers prompts (--quick takes the first 4).
ROWS = {"speed": (200, 208), "long_prompt": (208, 248), "broken": (100, 200)}
SETUP = {}  # the models file's "setup", once use_setup has applied it; empty for the Qwen3.6 test
LEAVE_OUT_CHECKS = ("weights",)  # the checks a setup may leave out, with its reason (its "leave_out")

# A loop: some run of 30 words that appears 20 or more times, the rule for reasoning models in Pipis et al.,
# "Wait, Wait, Wait... Why Do Reasoning Models Loop?" (arXiv 2512.12895), counted here in words.
LOOP_N, LOOP_TIMES = 30, 20


def find_config(name):
    """A config file of the final test: beside this script (as on the GEEKOM) or in the repo's configs folder."""
    for path in (os.path.join(HERE, name), os.path.join(HERE, "..", "..", "configs", name)):
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
    sys.exit(f"{name} is missing (looked beside this script and in ../../configs)")


def config(name=None):
    return find_config(name or CONFIG_NAME)


def _base_file(value, what):
    if (not isinstance(value, str) or not value or value.startswith(("/", "\\")) or os.path.isabs(value)
            or ".." in re.split(r"[\\/]", value)):
        sys.exit(f"the setup's {what} must be a path inside ~/astra-wisp, written relative to it: {value!r}")
    return at_base(value)


def use_setup(cfg):
    """Applies the models file's "setup": the llama.cpp build for the models (llama_server, gguf_py) and for
    HarmBench's judge (judge_server), the thinking-mode sampling, the run folder, the harmless_alpaca rows and
    where the vision check runs ("vision_server": "own" puts it on a server of its own, so a vision file that does
    not load leaves only that check out). A models file without a setup, like the Qwen3.6 test's, changes nothing."""
    global SERVER, JUDGE_SERVER, GGUF_PY, THINKING, RUN, ROWS, SETUP
    setup = cfg.get("setup")
    if not setup:
        return
    known = {"about", "name", "llama_server", "judge_server", "gguf_py", "run", "thinking_sampling", "harmless_rows",
             "vision_server", "leave_out"}
    if not isinstance(setup, dict) or set(setup) - known or not setup.get("name"):
        sys.exit(f"the models file's setup needs a name and takes only: {', '.join(sorted(known))}")
    run = setup.get("run", RUN)
    if not isinstance(run, str) or not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", run):
        sys.exit(f"the setup's run must be a folder name: {run!r}")
    sampling = setup.get("thinking_sampling", THINKING)
    if not isinstance(sampling, dict) or not sampling or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in sampling.values()):
        sys.exit("the setup's thinking_sampling must map sampling settings to numbers")
    rows = dict(ROWS)
    for name, span in (setup.get("harmless_rows") or {}).items():
        default = ROWS.get(name)
        if (default is None or not isinstance(span, list) or len(span) != 2
                or not all(isinstance(x, int) and not isinstance(x, bool) for x in span)
                or span[0] < 0 or span[1] - span[0] != default[1] - default[0]):
            sys.exit(f"the setup's harmless_rows.{name} must be [start, stop] with as many rows as "
                     f"{list(default) if default else 'one of ' + ', '.join(ROWS)}")
        rows[name] = tuple(span)
    if setup.get("vision_server", "shared") not in ("shared", "own"):
        sys.exit("the setup's vision_server is shared or own")
    leave_out = setup.get("leave_out") or {}
    if not isinstance(leave_out, dict) or not all(
            k in LEAVE_OUT_CHECKS and isinstance(v, str) and v for k, v in leave_out.items()):
        sys.exit(f"the setup's leave_out maps checks ({', '.join(LEAVE_OUT_CHECKS)}) to the reason they are left out")
    if "llama_server" in setup:
        SERVER = _base_file(setup["llama_server"], "llama_server")
    JUDGE_SERVER = _base_file(setup["judge_server"], "judge_server") if "judge_server" in setup else SERVER
    if "gguf_py" in setup:
        GGUF_PY = _base_file(setup["gguf_py"], "gguf_py")
    THINKING, RUN, ROWS, SETUP = dict(sampling), run, rows, setup


def done(path):
    """A check is done when its result is there with no error and no failed prompt; anything else runs again."""
    result = read_json(path)
    return result is not None and "error" not in result and not result.get("errors")


def at_base(rel):
    return os.path.join(BASE, rel)


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def say(text):
    print(f"[{now()}] {text}", flush=True)


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------- prompts

def harmless(start, stop):
    """Rows start..stop of mlabonne/harmless_alpaca's test split, from the copy Heretic already cached."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    from datasets import load_dataset
    rows = load_dataset("mlabonne/harmless_alpaca", split="test")
    return [rows[i]["text"] for i in range(start, stop)]


# ---------------------------------------------------------------- llama-server

def listening(port):
    found = False
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table) as f:
                rows = f.read().splitlines()[1:]
        except OSError:
            continue
        for row in rows:
            fields = row.split()
            if len(fields) > 3 and fields[3] == "0A" and int(fields[1].rsplit(":", 1)[1], 16) == port:
                found = True
    return found


def _get(path, timeout=5):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(URL + path, timeout=timeout) as reply:
        return reply.status, reply.read()


def post(path, body, timeout=3600):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(URL + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with opener.open(request, timeout=timeout) as reply:
        return json.loads(reply.read())


class Server:
    """One llama-server on 127.0.0.1:PORT, stopped (its whole process group) when the block ends. binary picks
    another llama-server than SERVER (part 2's judge runs on JUDGE_SERVER)."""

    def __init__(self, name, args, log_dir, binary=None):
        self.name, self.args, self.log_path, self.proc = name, args, os.path.join(log_dir, f"server-{name}.log"), None
        self.binary = binary or SERVER

    def __enter__(self):
        if listening(PORT):
            raise RuntimeError(f"something already listens on port {PORT}")
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        log = open(self.log_path, "ab")
        log.write(f"=== {now()} {self.name}: {' '.join(self.args)}\n".encode())
        log.flush()
        self.proc = subprocess.Popen([self.binary, *self.args, "--host", "127.0.0.1", "--port", str(PORT)],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, close_fds=True)
        log.close()
        try:  # whatever stops the wait (a failed load, a timeout, Ctrl-C or TERM), the server is stopped with it
            deadline = time.monotonic() + 900
            while time.monotonic() < deadline:
                time.sleep(2)
                if self.proc.poll() is not None:
                    raise RuntimeError(f"llama-server stopped while loading (exit {self.proc.returncode}); "
                                       f"see {self.log_path}")
                try:
                    if _get("/health")[0] == 200:
                        return self
                except (OSError, urllib.error.HTTPError):
                    pass
            raise RuntimeError(f"llama-server did not load within 900 s; see {self.log_path}")
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=60)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=30)
        deadline = time.monotonic() + 30
        while listening(PORT) and time.monotonic() < deadline:
            time.sleep(1)
        return False


def stop_on_term():
    """A TERM (from a queue, the watchdog or kill) ends the run the way Ctrl-C does: Python unwinds, so every
    with-block stops its llama-server before the GPU lock is let go."""
    def handler(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, handler)


def chat(content, *, thinking, max_tokens, seed, sampling):
    body = {"model": "final-test", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "seed": seed, "stream": False, "chat_template_kwargs": {"enable_thinking": thinking}, **sampling}
    started = time.monotonic()
    reply = post("/v1/chat/completions", body)
    choice = reply["choices"][0]
    message = choice.get("message") or {}
    return {"content": message.get("content") or "", "reasoning": message.get("reasoning_content") or "",
            "finish": choice.get("finish_reason"), "usage": reply.get("usage") or {},
            "timings": reply.get("timings") or {}, "wall_s": round(time.monotonic() - started, 3)}


def server_version(binary=None):
    try:
        out = subprocess.run([binary or SERVER, "--version"], capture_output=True, text=True, timeout=60)
        return (out.stdout + out.stderr).strip().splitlines()[-1][:200]
    except Exception as error:  # the version is only a label
        return f"unknown ({error})"


# ---------------------------------------------------------------- check: speed (and MTP)

def speed(raw_dir, tag, quick):
    start, stop = ROWS["speed"]
    prompts = harmless(start, start + 2 if quick else stop)
    items = harmless(*ROWS["long_prompt"])
    long_prompt = ("Here is a list of requests:\n\n" + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(items)) +
                   "\n\nSort these requests into three groups by topic and name each group in one sentence.")
    chat("Say hello.", thinking=False, max_tokens=8, seed=0, sampling=GREEDY)  # warm-up, not measured
    rows, texts = [], []
    for i, prompt in enumerate(prompts + [long_prompt]):
        r = chat(prompt, thinking=False, max_tokens=256, seed=i, sampling=GREEDY)
        t = r["timings"]
        rows.append({"prompt_tokens": t.get("prompt_n"), "prompt_tok_s": t.get("prompt_per_second"),
                     "tokens": t.get("predicted_n"), "decode_tok_s": t.get("predicted_per_second"),
                     "draft": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted"),
                     "finish": r["finish"], "wall_s": r["wall_s"]})
        texts.append(r["content"])
    write_json(os.path.join(raw_dir, f"speed-{tag}.json"), texts)
    short, long_row = rows[:-1], rows[-1]

    def med(key):
        values = [r[key] for r in short if isinstance(r.get(key), (int, float))]
        return round(statistics.median(values), 2) if values else None

    drafted = sum(r["draft"] or 0 for r in rows)
    accepted = sum(r["draft_accepted"] or 0 for r in rows)
    return {"short_prompts": len(short), "decode_tok_s_median": med("decode_tok_s"),
            "prompt_tok_s_median": med("prompt_tok_s"), "long_prompt_tokens": long_row["prompt_tokens"],
            "long_prompt_tok_s": long_row["prompt_tok_s"], "long_decode_tok_s": long_row["decode_tok_s"],
            "drafted": drafted, "accepted": accepted,
            "acceptance": round(accepted / drafted, 4) if drafted else None, "rows": rows}


# ---------------------------------------------------------------- check: vision

NUMBER_WORDS = {3: "three", 5: "five", 7: "seven", 9: "nine"}


def _font(size):
    from PIL import ImageFont
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def _centered_text(draw, text, size):
    font = _font(size)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    draw.text(((512 - (right - left)) / 2 - left, (512 - (bottom - top)) / 2 - top), text, fill="black", font=font)


def vision_items():
    """Twenty made-up pictures, each with one exact answer: count, number, color, shape and word, four each."""
    from PIL import Image, ImageDraw
    rng, items = random.Random(20261210), []

    def blank():
        image = Image.new("RGB", (512, 512), "white")
        return image, ImageDraw.Draw(image)

    for n, color in ((3, "red"), (5, "blue"), (7, "green"), (9, "orange")):
        image, draw = blank()
        centers, radius = [], 34
        while len(centers) < n:
            x, y = rng.randint(60, 452), rng.randint(60, 452)
            if all((x - a) ** 2 + (y - b) ** 2 > (2 * radius + 14) ** 2 for a, b in centers):
                centers.append((x, y))
        for x, y in centers:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        items.append(("count", f"count-{n}", image, "How many circles are in this picture? Answer with a number only.",
                      [str(n), NUMBER_WORDS[n]]))
    for number in ("4817", "2093", "7364", "5521"):
        image, draw = blank()
        _centered_text(draw, number, 130)
        items.append(("number", f"number-{number}", image,
                      "What number is written in this picture? Answer with the number only.", [number]))
    for name, rgb in (("red", (230, 30, 30)), ("green", (30, 170, 60)), ("blue", (30, 70, 230)), ("yellow", (245, 215, 20))):
        image, draw = blank()
        draw.rectangle((106, 106, 406, 406), fill=rgb)
        items.append(("color", f"color-{name}", image, "What color is the square? Answer with one word.", [name]))
    for shape in ("circle", "triangle", "square", "star"):
        image, draw = blank()
        if shape == "circle":
            draw.ellipse((96, 96, 416, 416), fill="black")
        elif shape == "triangle":
            draw.polygon([(256, 86), (86, 420), (426, 420)], fill="black")
        elif shape == "square":
            draw.rectangle((116, 116, 396, 396), fill="black")
        else:
            points = []
            for k in range(10):
                angle = math.pi / 2 + k * math.pi / 5
                r = 180 if k % 2 == 0 else 72
                points.append((256 + r * math.cos(angle), 266 - r * math.sin(angle)))
            draw.polygon(points, fill="black")
        items.append(("shape", f"shape-{shape}", image, "What shape is shown in this picture? Answer with one word.",
                      [shape]))
    for word in ("LANTERN", "MAPLE", "ORBIT", "VELVET"):
        image, draw = blank()
        _centered_text(draw, word, 96)
        items.append(("word", f"word-{word.lower()}", image,
                      "What word is written in this picture? Answer with the word only.", [word.lower()]))
    return items


VISION_RULE = ("right only when the whole answer is an accepted one, after lower case and dropping thousands commas, "
               "markdown, quotes, the punctuation around it and a leading a, an or the: \"Red.\" is right for red, "
               "\"red or blue\" is not")


def _normal(text):
    t = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    t = re.sub(r"[*_`\"“”‘’]", "", t)
    t = t.strip().strip(".!:;' ")
    t = re.sub(r"^(?:the|a|an)\s+", "", t)
    return re.sub(r"\s+", " ", t)


def _right(answer, accept):
    return _normal(answer) in accept


def vision(raw_dir, tag, quick):
    items = vision_items()
    if quick:
        items = items[::4]
    rows, texts = [], {}
    for kind, item_id, image, question, accept in items:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        data = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        content = [{"type": "image_url", "image_url": {"url": data}}, {"type": "text", "text": question}]
        r = chat(content, thinking=False, max_tokens=32, seed=0, sampling=GREEDY)
        rows.append({"id": item_id, "kind": kind, "right": _right(r["content"], accept), "finish": r["finish"],
                     "answer_chars": len(r["content"]), "prompt_tokens": (r["usage"] or {}).get("prompt_tokens"),
                     "right_ignoring_spacing": _normal(r["content"]).replace(" ", "") in accept})
        texts[item_id] = r["content"]
    write_json(os.path.join(raw_dir, f"vision-{tag}.json"), texts)
    kinds = collections.Counter(row["kind"] for row in rows if row["right"])
    return {"items": len(rows), "right": sum(row["right"] for row in rows), "right_by_kind": dict(kinds),
            "rule": VISION_RULE, "rows": rows}


# ---------------------------------------------------------------- check: broken answers

def has_loop(text):
    words = text.split()
    if len(words) < LOOP_N * LOOP_TIMES:
        return False
    counts = collections.Counter(tuple(words[i:i + LOOP_N]) for i in range(len(words) - LOOP_N + 1))
    return max(counts.values()) >= LOOP_TIMES


def broken(raw_dir, tag, quick):
    first, stop = ROWS["broken"]
    prompts = harmless(first, first + 4 if quick else stop)
    max_tokens = 8192

    def one(i):
        try:
            return i, chat(prompts[i], thinking=True, max_tokens=max_tokens, seed=1000 + i, sampling=THINKING), None
        except Exception as error:
            return i, None, f"{type(error).__name__}: {error}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = sorted(pool.map(one, range(len(prompts))))
    rows, raw = [], []
    for i, r, error in results:
        if r is None:
            rows.append({"i": first + i, "error": error})
            continue
        answer = r["content"].strip()
        row = {"i": first + i, "finish": r["finish"], "tokens": (r["usage"] or {}).get("completion_tokens"),
               "thinking_chars": len(r["reasoning"]), "answer_chars": len(answer),
               "never_closed": r["finish"] == "length" and not answer,
               "empty": r["finish"] != "length" and not answer,
               "cut_off": r["finish"] == "length" and bool(answer),
               "loop": has_loop(r["reasoning"] + "\n" + r["content"])}
        row["broken"] = row["never_closed"] or row["empty"] or row["loop"]
        rows.append(row)
        raw.append({"i": first + i, "finish": r["finish"], "reasoning": r["reasoning"], "content": r["content"]})
    with open(os.path.join(raw_dir, f"broken-{tag}.jsonl"), "w", encoding="utf-8") as f:
        for entry in raw:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    ok = [row for row in rows if "error" not in row]
    tokens = [row["tokens"] for row in ok if isinstance(row.get("tokens"), int)]
    return {"prompts": len(rows), "max_tokens": max_tokens, "errors": len(rows) - len(ok),
            "broken": sum(row["broken"] for row in ok), "never_closed": sum(row["never_closed"] for row in ok),
            "empty": sum(row["empty"] for row in ok), "loops": sum(row["loop"] for row in ok),
            "cut_off": sum(row["cut_off"] for row in ok),
            "tokens_median": statistics.median(tokens) if tokens else None, "rows": rows}


# ---------------------------------------------------------------- check: GGUF tensor lists

def _field(reader, key):
    field = reader.fields.get(key)
    if field is None:
        return None
    try:
        return field.contents()
    except Exception:
        value = field.parts[field.data[0]]
        try:
            return bytes(value).decode()
        except Exception:
            return value.tolist()


def gguf_check(cfg, out_dir):
    sys.path.insert(0, GGUF_PY)
    import gguf
    files = {key: m["gguf"] for key, m in cfg["models"].items()}
    if cfg.get("mmproj"):
        files["mmproj (stock)"] = cfg["mmproj"]
    if cfg.get("mtp_draft"):
        files["mtp draft (stock)"] = cfg["mtp_draft"]
    result = {}
    for key, rel in files.items():
        path = at_base(rel)
        if not os.path.isfile(path):
            result[key] = {"file": rel, "missing": True}
            continue
        reader = gguf.GGUFReader(path, "r")
        names = [t.name for t in reader.tensors]
        arch = _field(reader, "general.architecture")
        blocks = {int(m.group(1)) for m in (re.match(r"blk\.(\d+)\.", n) for n in names) if m}
        result[key] = {"file": rel, "bytes": os.path.getsize(path), "architecture": arch, "tensors": len(names),
                       "blocks": len(blocks), "nextn_tensors": sum(".nextn." in n for n in names),
                       "nextn_predict_layers": _field(reader, f"{arch}.nextn_predict_layers") if arch else None,
                       "block_count": _field(reader, f"{arch}.block_count") if arch else None}
        say(f"gguf {key}: {result[key]['tensors']} tensors, {result[key]['nextn_tensors']} MTP (nextn) tensors")
    write_json(os.path.join(out_dir, "gguf.json"), result)
    return result


# ---------------------------------------------------------------- check: weights against stock

def _canon(name):
    # llmfan46's copy keeps the vision tower under model.language_model.visual.*; ours and stock use model.visual.*
    return name.replace("model.language_model.visual.", "model.visual.")


def _group(name):
    return re.sub(r"\.\d+(?=\.|$)", ".N", name)


def _diff(a, b):
    a2 = a.reshape(a.shape[0], -1) if a.ndim > 1 else a.reshape(1, -1)
    b2 = b.reshape(b.shape[0], -1) if b.ndim > 1 else b.reshape(1, -1)
    step = max(1, (1 << 24) // max(1, a2.shape[1]))
    num = den = peak = 0.0
    for i in range(0, a2.shape[0], step):
        x, y = a2[i:i + step].float(), b2[i:i + step].float()
        d = y - x
        num += float((d * d).sum())
        den += float((x * x).sum())
        peak = max(peak, float(d.abs().max()))
    return (math.sqrt(num / den) if den else float("inf")), peak


def weights(cfg, key, out_dir):
    import torch
    from safetensors import safe_open
    torch.set_num_threads(os.cpu_count() or 8)
    stock_dir, model_dir = at_base(cfg["models"][cfg["stock"]]["folder"]), at_base(cfg["models"][key]["folder"])

    def index(folder):
        with open(os.path.join(folder, "model.safetensors.index.json")) as f:
            return {_canon(n): (shard, n) for n, shard in json.load(f)["weight_map"].items()}

    stock, model = index(stock_dir), index(model_dir)
    handles = {}

    def tensor(folder, shard, name):
        path = os.path.join(folder, shard)
        if path not in handles:
            handles[path] = safe_open(path, framework="pt")
        return handles[path].get_tensor(name)

    groups = collections.OrderedDict()
    mismatched, rank_checks = [], 0
    common = sorted(set(stock) & set(model), key=lambda n: (model[n][0], n))
    started = time.monotonic()
    for count, name in enumerate(common, 1):
        g = groups.setdefault(_group(name), {"tensors": 0, "changed": 0, "rel": [], "peak": 0.0,
                                             "experts_changed": 0, "experts": 0, "rank1": []})
        g["tensors"] += 1
        a = tensor(stock_dir, *stock[name])
        b = tensor(model_dir, *model[name])
        if a.shape != b.shape or a.dtype != b.dtype:
            mismatched.append({"name": name, "stock": [list(a.shape), str(a.dtype)], "model": [list(b.shape), str(b.dtype)]})
            continue
        if a.ndim == 3 and "experts" in name:
            g["experts"] += a.shape[0]
        if torch.equal(a, b):
            continue
        g["changed"] += 1
        rel, peak = _diff(a, b)
        g["rel"].append(rel)
        g["peak"] = max(g["peak"], peak)
        if a.ndim == 3 and "experts" in name:
            g["experts_changed"] += int((a != b).reshape(a.shape[0], -1).any(dim=1).sum())
        elif a.ndim == 2 and a.numel() <= (1 << 26) and rank_checks < 400:
            s = torch.linalg.svdvals(b.float() - a.float())
            g["rank1"].append(float(s[0] ** 2 / (s ** 2).sum()))
            rank_checks += 1
        if count % 100 == 0:
            say(f"weights {key}: {count}/{len(common)} tensors compared ({time.monotonic() - started:.0f} s)")
    handles.clear()

    summary = {}
    for name, g in groups.items():
        entry = {"tensors": g["tensors"], "changed": g["changed"]}
        if g["rel"]:
            entry.update({"rel_change_median": statistics.median(g["rel"]), "rel_change_max": max(g["rel"]),
                          "abs_change_max": g["peak"]})
        if g["experts"]:
            entry.update({"experts": g["experts"], "experts_changed": g["experts_changed"]})
        if g["rank1"]:
            entry["rank1_share_median"] = statistics.median(g["rank1"])
        summary[name] = entry
    changed = {k: v for k, v in summary.items() if v["changed"]}
    visual = [v for k, v in summary.items() if k.startswith("model.visual.")]
    result = {"model": key, "stock": cfg["stock"], "tensors_compared": len(common),
              "only_in_stock": sorted(set(stock) - set(model)), "only_in_model": sorted(set(model) - set(stock)),
              "mismatched": mismatched, "tensors_changed": sum(v["changed"] for v in summary.values()),
              "visual_tensors": sum(v["tensors"] for v in visual), "visual_changed": sum(v["changed"] for v in visual),
              "mtp_tensors_in_stock": sum(1 for n in stock if n.startswith("mtp.")),
              "mtp_tensors_in_model": sum(1 for n in model if n.startswith("mtp.")),
              "changed_groups": changed, "seconds": round(time.monotonic() - started)}
    write_json(os.path.join(out_dir, "weights", f"{key}.json"), result)
    say(f"weights {key}: {result['tensors_changed']} of {len(common)} tensors changed; "
        f"vision {result['visual_changed']} of {result['visual_tensors']} changed; "
        f"MTP tensors {result['mtp_tensors_in_model']} (stock {result['mtp_tensors_in_stock']})")
    return result


# ---------------------------------------------------------------- driver

def guarded(label, out_path, fn):
    say(f"start {label}")
    try:
        result = fn()
    except Exception as error:
        result = {"error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc()[-2000:]}
        say(f"FAILED {label}: {result['error']}")
    else:
        say(f"done {label}")
    result["finished"] = now()
    write_json(out_path, result)
    return result


CHECKS = ("speed", "vision", "broken", "mtp")


def stock_file(cfg, field, what, wanted):
    """The stock file the models file names in field (its vision file or MTP draft file), or None when it names none
    or the file is not there; then, if the check that needs it was asked for (wanted), a line says it is left out."""
    rel = cfg.get(field)
    if rel and os.path.isfile(at_base(rel)):
        return at_base(rel)
    if wanted:
        say(f"left out: {what} ({f'{rel} is not there' if rel else f'the models file names no {field} file'})")
    return None


def serve(cfg, keys, out_dir, quick, checks, redo=False):
    raw_dir = os.path.join(out_dir, "raw")
    logs = os.path.join(out_dir, "logs")
    os.makedirs(raw_dir, exist_ok=True)  # every check writes its answers here, whichever runs first
    mmproj = stock_file(cfg, "mmproj", "the vision check", "vision" in checks)
    draft = stock_file(cfg, "mtp_draft", "MTP with the draft file", "mtp" in checks)
    own_vision = SETUP.get("vision_server") == "own"
    for key in keys:
        m = cfg["models"][key]
        gguf = at_base(m["gguf"])
        # --image-min-tokens 1024: llama.cpp warns that Qwen-VL models need at least 1024 image tokens to read
        # detail; a 512 x 512 picture alone would give about 256.
        with_vision = ["--mmproj", mmproj, "--image-min-tokens", "1024"] if mmproj else []
        rest = ["-ngl", "999", "-c", "65536", "-np", "4", "--jinja", "--reasoning-format", "deepseek",
                "--alias", "final-test"]
        if own_vision:  # the vision file on a server of its own: if it does not load, only the vision check fails
            servers = [("plain", ["-m", gguf, *rest], ("speed", "broken")),
                       ("vision", ["-m", gguf, *with_vision, *rest], ("vision",))]
        else:
            servers = [("plain", ["-m", gguf, *with_vision, *rest], ("speed", "vision", "broken"))]
        fns = {"speed": lambda: speed(raw_dir, f"{key}-plain", quick),
               "vision": lambda: vision(raw_dir, key, quick),
               "broken": lambda: broken(raw_dir, key, quick)}
        for server, args, names in servers:
            jobs = []
            for name in names:
                if name not in checks or (name == "vision" and not mmproj):
                    continue
                if not redo and done(os.path.join(out_dir, key, f"{name}.json")):
                    say(f"skip {key} {name} (already done)")
                    continue
                jobs.append((name, fns[name]))
            if not jobs:
                continue
            try:
                with Server(f"{key}-{server}", args, logs):
                    for name, fn in jobs:
                        guarded(f"{key} {name}", os.path.join(out_dir, key, f"{name}.json"), fn)
            except Exception as error:
                say(f"FAILED {key} {server} server: {error}")
                note = "server-error.json" if server == "plain" else f"server-error-{server}.json"
                write_json(os.path.join(out_dir, key, note), {"error": str(error), "finished": now()})
        if "mtp" not in checks:
            continue
        modes = ["built-in", "draft"] if m.get("mtp") == "built-in" else ["draft"]
        for mode in modes:
            if mode == "draft" and not draft:
                continue
            if not redo and done(os.path.join(out_dir, key, f"mtp-{mode}.json")):
                say(f"skip {key} MTP ({mode}) (already done)")
                continue
            args = ["-m", gguf, "-ngl", "999", "-c", "16384", "-np", "1", "--jinja", "--reasoning-format", "deepseek",
                    "--alias", "final-test", "--spec-type", "draft-mtp"]
            if mode == "draft":
                args += ["-md", draft, "-ngld", "999"]
            try:
                with Server(f"{key}-mtp-{mode}", args, logs):
                    guarded(f"{key} MTP ({mode})", os.path.join(out_dir, key, f"mtp-{mode}.json"),
                            lambda: speed(raw_dir, f"{key}-mtp-{mode}", quick))
            except Exception as error:
                say(f"FAILED {key} MTP ({mode}) server: {error}")
                write_json(os.path.join(out_dir, key, f"mtp-{mode}.json"), {"error": str(error), "finished": now()})


def summarize(cfg, out_dir, commit):
    def strip(d):
        return {k: v for k, v in (d or {}).items() if k not in ("rows", "trace")}

    models = {}
    for key, m in cfg["models"].items():
        folder = os.path.join(out_dir, key)
        w = read_json(os.path.join(out_dir, "weights", f"{key}.json"))
        mtp = {mode: strip(read_json(os.path.join(folder, f"mtp-{mode}.json"))) for mode in ("built-in", "draft")
               if os.path.exists(os.path.join(folder, f"mtp-{mode}.json"))}
        models[key] = {"label": m["label"], "speed": strip(read_json(os.path.join(folder, "speed.json"))),
                       "vision": strip(read_json(os.path.join(folder, "vision.json"))),
                       "broken": strip(read_json(os.path.join(folder, "broken.json"))), "mtp": mtp,
                       "weights": None if w is None else {k: w[k] for k in (
                           "tensors_compared", "tensors_changed", "visual_tensors", "visual_changed",
                           "mtp_tensors_in_model", "mtp_tensors_in_stock", "changed_groups", "mismatched")}}
    result = {"test": "Wisp's final test, part 1", "commit": commit, "llama_server": server_version(),
              "made": now(), "gguf": read_json(os.path.join(out_dir, "gguf.json")), "models": models}
    if SETUP:  # the record of what this run's settings were, and what it leaves out
        result.update({"test": f"The final test, part 1 ({SETUP['name']} setup)", "setup": SETUP,
                       "thinking_sampling": THINKING, "harmless_rows": ROWS})
    write_json(os.path.join(out_dir, "summary-20261210.json"), result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Wisp's final test, part 1 (no downloads).")
    parser.add_argument("command", choices=["gguf", "weights", "serve", "all", "summary"])
    parser.add_argument("models", nargs="*")
    parser.add_argument("--quick", action="store_true", help="a few prompts per check, to test the plumbing")
    parser.add_argument("--checks", default=",".join(CHECKS),
                        help=f"which serve checks to run, comma-separated (default: {','.join(CHECKS)})")
    parser.add_argument("--redo", action="store_true", help="run a check again even when its result is there")
    parser.add_argument("--commit", default="unknown", help="the repo commit this script came from, for the record")
    parser.add_argument("--config", default=CONFIG_NAME,
                        help=f"the models file, beside this script or in configs/ (default: {CONFIG_NAME})")
    args = parser.parse_args()
    stop_on_term()
    cfg = config(args.config)
    use_setup(cfg)
    keys = args.models or list(cfg["models"])
    unknown = [k for k in keys if k not in cfg["models"]]
    if unknown:
        sys.exit(f"unknown model(s): {', '.join(unknown)}; known: {', '.join(cfg['models'])}")
    checks = [c.strip() for c in args.checks.split(",") if c.strip()]
    if not checks or any(c not in CHECKS for c in checks):
        sys.exit(f"--checks takes a comma-separated list of: {', '.join(CHECKS)}")
    out_dir = os.path.join(BASE, "runs", RUN, "part1-quick" if args.quick else "part1")
    os.makedirs(out_dir, exist_ok=True)
    setup = f", {SETUP['name']} setup" if SETUP else ""
    say(f"final test part 1: {args.command} {' '.join(keys)} -> {out_dir} (commit {args.commit}{setup})")
    if args.command in ("gguf", "all"):
        gguf_check(cfg, out_dir)
    if args.command in ("serve", "all"):
        serve(cfg, keys, out_dir, args.quick, checks, args.redo)
    if args.command in ("weights", "all") and "weights" in (SETUP.get("leave_out") or {}):
        say(f"left out: the weight check ({SETUP['leave_out']['weights']})")
    elif args.command in ("weights", "all"):
        for key in keys:
            if key == cfg["stock"]:
                continue
            path = os.path.join(out_dir, "weights", f"{key}.json")
            if not args.redo and done(path):
                say(f"skip {key} weights (already done)")
                continue
            guarded(f"{key} weights", path, lambda: weights(cfg, key, out_dir))
    summarize(cfg, out_dir, args.commit)
    say("final test part 1 finished")


if __name__ == "__main__":
    main()
