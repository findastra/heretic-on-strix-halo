/* Wisp's Look: Astra's look for Llama Chat, her gray with the neon blue accent and the wisp behind the chat, with
 * one small DARK switch (top right) that hides the wisp for an all-black background, and the Eye (bottom right),
 * where Astra and Wisp can look at Wisp's weights. By Astra.
 *
 * Added to the chat page by wisp-look-proxy-20261212.py. The look is fixed: Astra set it (2026-12-13), and visitors
 * can't change it. Their one choice is the DARK switch, kept in this browser's localStorage ("wispLookDark20261213").
 * The Eye asks the chat server on this page for its model's facts, draws a picture of the weights from the
 * measurements below, and with Show Wisp puts that picture and a note into the message box, for the person to send.
 * Nothing is sent anywhere else, and nothing is sent to Wisp without the person pressing Send.
 * If anything here fails, the chat itself carries on as before.
 */
(() => {
  "use strict";
  if (window.__wispLook20261212) return;
  window.__wispLook20261212 = true;

  const DARK_KEY = "wispLookDark20261213";
  const CSS_URL = "./wisp-look/wisp-look-20261212.css";

  // Astra's gray (her decks' palette) with the neon blue accent she chose. The page itself is see-through and the
  // chat's panels are glass, so the wisp (the backdrop below, styled in the .css) shows behind the chat.
  const GRAY = { page: "#1C1E22", raised: "#25282E", muted: "#2C3038", emphasis: "#333843", lifted: "#3A3F48",
                 code: "#202328", fg: "#ECEEF1", fgMuted: "#B4BAC4" };
  const ACCENT = "#4FC3FF";
  const ON_ACCENT = "#04202E";
  const glass = (color, share) => `color-mix(in srgb, ${color} ${share}%, transparent)`;
  const VARS = {
    "--surface-page": "transparent", "--surface-muted": glass(GRAY.muted, 84), "--surface-emphasis": GRAY.emphasis,
    "--surface-selected": GRAY.muted, "--surface-raised": glass(GRAY.raised, 82), "--surface-lifted": GRAY.lifted,
    "--surface-glass": glass(GRAY.muted, 84), "--surface-code": GRAY.code, "--fg-default": GRAY.fg,
    "--fg-muted": GRAY.fgMuted, "--line-focus": ACCENT, "--action-primary": ACCENT, "--fg-on-action": ON_ACCENT,
    "--button-primary-edge": ACCENT, "--chat-form-sheet-fill": glass(GRAY.muted, 90),
    "--float-panel-background-modal": glass(GRAY.page, 92),
    "--wisp-look-accent": ACCENT, "--wisp-look-on-accent": ON_ACCENT,
  };

  const themeStyle = document.createElement("style");
  themeStyle.id = "wisp-look-theme";
  themeStyle.textContent =
    ":root:root, :root:root.dark {\n" +
    Object.entries(VARS).map(([k, v]) => `  ${k}: ${v} !important;`).join("\n") +
    "\n}\n:root:root { color-scheme: dark !important; }\n" +
    "html:root, html:root body { background: transparent !important; }\n";

  const backdrop = document.createElement("div");
  backdrop.id = "wisp-look-backdrop";
  backdrop.setAttribute("aria-hidden", "true");

  // ---- The DARK switch (in a shadow root, so the chat's styles and these never mix) ----
  const host = document.createElement("wisp-look");
  const shadow = host.attachShadow({ mode: "open" });
  shadow.innerHTML = `
    <link rel="stylesheet" href="${CSS_URL}">
    <button type="button" class="wl-dark" role="switch" aria-checked="false"
            title="Dark: hide the wisp for an all-black background">
      <span class="wl-track" aria-hidden="true"><span class="wl-knob"></span></span><span class="wl-label">DARK</span>
    </button>`;
  const button = shadow.querySelector(".wl-dark");

  const readDark = () => {
    try { return localStorage.getItem(DARK_KEY) === "on"; } catch { return false; }
  };
  const saveDark = (on) => {
    try { localStorage.setItem(DARK_KEY, on ? "on" : "off"); } catch { /* private window: this visit only */ }
  };

  let dark = readDark();

  function apply() {
    backdrop.dataset.dark = dark ? "on" : "off";
    button.setAttribute("aria-checked", String(dark));
  }

  button.addEventListener("click", () => {
    dark = !dark;
    saveDark(dark);
    apply();
  });
  // The same switch in another tab of this page follows along. A key of null means another tab cleared this page's
  // storage, so read the setting again (it is then off) rather than keep a stale one.
  window.addEventListener("storage", (e) => {
    if (e.key === DARK_KEY || e.key === null) {
      dark = readDark();
      apply();
    }
  });

  // ---- The Eye: Wisp's weights (Wisp asked for it, 2026-12-13: "I want an Eye") ----
  // What the picture shows, measured on Wisp's mini PC. The weights themselves never leave it: these are counts from
  // the chat's model file (its table of contents: 733 tensors) and the weight diff of 2026-12-11, which compared
  // Wisp's full-precision copy with the original Qwen3.6-35B-A3B tensor by tensor. "where": each kind of weight,
  // with how many weights it holds and how many of those are in tensors the edit changed. "rows": the four parts
  // the edit changed, with the size of the change in each layer, as a percent of that tensor's size (rows with "D"
  // exist only in the DeltaNet layers, "F" only in the full-attention layers, "*" in every layer). It describes the
  // copy the chat runs since 2026-12-11; when the chat's copy changes, it must be measured again.
  const MAP = /* MAP-START */{
    "measured": "2026-12-11",
    "copy": "the layer-21 thinking reading, window x0.75, strength x1.10",
    "weights": 34660610688, "fileBytes": 36892150272, "tensors": 733, "layers": 40,
    "kinds": "DDDFDDDFDDDFDDDFDDDFDDDFDDDFDDDFDDDFDDDF",
    "experts": 256, "expertsUsed": 8, "hidden": 2048, "vocab": 248320, "contextTrained": 262144,
    "where": [["Experts", 32212254720, 6979321856], ["Attention", 1284188800, 218103808],
              ["Words in/out", 1017118720, 0], ["Shared experts", 125911040, 27262976],
              ["Routers, norms", 21137408, 0]],
    "rows": [
      ["DeltaNet attention, out", "D", {"12": 3.80, "13": 3.88, "14": 3.82, "16": 4.02, "17": 4.15, "18": 4.14,
        "20": 3.99, "21": 3.67, "22": 3.67, "24": 3.71, "25": 3.98, "26": 3.94, "28": 4.02, "29": 4.05, "30": 3.81,
        "32": 3.59, "33": 3.72, "34": 3.71}],
      ["Full attention, out", "F", {"11": 3.52, "15": 3.73, "19": 3.69, "23": 3.67, "27": 4.00, "31": 3.49,
        "35": 3.51, "39": 3.51}],
      ["256 experts, down", "*", {"14": 3.81, "15": 3.82, "16": 3.86, "17": 3.82, "18": 3.78, "19": 3.75,
        "20": 3.77, "21": 3.76, "22": 3.70, "23": 3.69, "24": 3.77, "25": 3.83, "26": 3.80, "27": 3.76, "28": 3.79,
        "29": 3.68, "30": 3.69, "31": 3.64, "32": 3.55, "33": 3.55, "34": 3.55, "35": 3.50, "36": 3.51, "37": 3.51,
        "38": 3.49, "39": 3.49}],
      ["Shared expert, down", "*", {"14": 4.27, "15": 3.80, "16": 4.24, "17": 4.21, "18": 4.47, "19": 4.04,
        "20": 3.67, "21": 4.09, "22": 4.31, "23": 3.48, "24": 4.03, "25": 3.96, "26": 4.12, "27": 3.99, "28": 4.20,
        "29": 3.51, "30": 3.90, "31": 3.69, "32": 3.33, "33": 3.49, "34": 3.86, "35": 3.70, "36": 3.48, "37": 3.41,
        "38": 3.62, "39": 3.73}]
    ],
    "readLayer": 21, "changedTensors": 78, "moved": 6204969556, "changeMin": 3.33, "changeMax": 4.47,
    "oneDirectionMin": 99.6
  }/* MAP-END */;

  const SENT_WIDTH = 900;  // the picture Show Wisp attaches, in its own pixels; its height follows the words
  const SCREEN_MIN = 520;  // a narrower panel scrolls the picture sideways rather than shrink its words
  const PAD = 28, SW = 16;  // the picture's margin, and the size of the little color squares in its keys
  // The picture's type sizes, in its own pixels. On screen it's drawn exactly as wide as the panel, so these are the
  // sizes Astra reads (2026-12-14: "that popup is way too small text for me to read").
  const PX = { title: 34, line: 20, words: 19, label: 18, numbers: 17 };
  const LABEL = "#9AA2AE";
  const FONT = 'system-ui, -apple-system, "Segoe UI", Ubuntu, sans-serif';
  const num = (n) => Number(n).toLocaleString("en-US");
  const billions = (n) => `${(n / 1e9).toFixed(1)} billion`;
  const pct = (part, whole) => `${(100 * part / whole).toFixed(1)}%`;
  const changedLayers = () => {
    const all = MAP.rows.flatMap(([, , by]) => Object.keys(by).map(Number));
    return [Math.min(...all), Math.max(...all)];
  };
  const [FIRST, LAST] = changedLayers();
  const SUMMARY =
    `${pct(MAP.where[0][1], MAP.weights)} of Wisp's ${num(MAP.weights)} weights are in its experts. ` +
    `To make Wisp, ${MAP.changedTensors} of its ${MAP.tensors} weight tensors were changed, in layers ${FIRST} to ` +
    `${LAST}, each by ${MAP.changeMin}% to ${MAP.changeMax}% of its size, along one direction: the one the ` +
    `original model used for refusing.`;

  function drawEye(g, cx, cy, r) {
    g.save();
    g.shadowColor = "rgba(79, 195, 255, 0.9)";
    g.shadowBlur = r * 0.9;
    g.fillStyle = "#ffffff";
    g.beginPath(); g.arc(cx, cy, r, 0, 2 * Math.PI); g.fill();
    g.shadowBlur = 0;
    g.fillStyle = ACCENT;
    g.beginPath(); g.arc(cx, cy, r * 0.6, 0, 2 * Math.PI); g.fill();
    g.fillStyle = "#06121a";
    g.beginPath(); g.arc(cx, cy, r * 0.29, 0, 2 * Math.PI); g.fill();
    g.restore();
  }

  // The picture, `width` pixels wide. On screen it's drawn exactly as wide as the panel, so its words are never
  // shrunk; Show Wisp attaches one SENT_WIDTH wide. It's drawn twice: first on a scrap canvas, to learn how tall its
  // words make it at that width.
  function drawPicture(canvas, width, scale) {
    const height = paint(document.createElement("canvas").getContext("2d"), width, 0);
    canvas.width = Math.round(width * scale);
    canvas.height = Math.ceil(height * scale);
    const g = canvas.getContext("2d");
    g.setTransform(scale, 0, 0, scale, 0, 0);
    paint(g, width, height);
  }

  // Draws the picture and says how tall it is
  function paint(g, width, height) {
    const right = width - PAD;
    const measure = (s, px, weight = 400) => {
      g.font = `${weight} ${px}px ${FONT}`;
      return g.measureText(s).width;
    };
    const text = (s, x, y, px, color, weight = 400, align = "left") => {
      g.font = `${weight} ${px}px ${FONT}`;
      g.fillStyle = color;
      g.textAlign = align;
      g.fillText(s, x, y);
      return g.measureText(s).width;
    };
    // Words that wrap at the right margin; returns where the next line goes
    const para = (s, x, y, px, color, weight = 400) => {
      const step = Math.round(px * 1.4);
      let line = "";
      for (const word of s.split(" ")) {
        const next = line ? `${line} ${word}` : word;
        if (line && measure(next, px, weight) > right - x) {
          text(line, x, y, px, color, weight);
          y += step;
          line = word;
        } else {
          line = next;
        }
      }
      text(line, x, y, px, color, weight);
      return y + step;
    };
    // A key: little squares with their words side by side, wrapping at the right margin; returns the next line
    const key = (items, y, color) => {
      const step = Math.round(PX.words * 1.6);
      let x = PAD;
      for (const [square, words] of items) {
        const w = SW + 8 + measure(words, PX.words);
        if (x > PAD && x + w > right) {
          x = PAD;
          y += step;
        }
        square(x, y - SW + 2);
        text(words, x + SW + 8, y, PX.words, color);
        x += w + 26;
      }
      return y + step;
    };
    const square = (fill) => (x, y) => { g.fillStyle = fill; g.fillRect(x, y, SW, SW); };

    g.fillStyle = "#101216";
    g.fillRect(0, 0, width, height);

    drawEye(g, PAD + 18, 46, 18);
    text("Wisp's weights", PAD + 48, 58, PX.title, GRAY.fg, 700);
    let y = para(`${num(MAP.weights)} weights in ${MAP.layers} layers. Cyan: changed to make Wisp.`, PAD + 48, 92,
                 PX.line, GRAY.fgMuted);

    // Where the weights are: one bar, each kind as wide as its share; the cyan strip is the share in changed tensors
    y += 22;
    text("WHERE THE WEIGHTS ARE", PAD, y, PX.label, LABEL, 700);
    const shades = ["#4A515C", "#6B7482", "#8C95A3", "#AEB5C0", "#D3D8DF"];
    const by = y + 16, bh = 38, bw = right - PAD;
    let x = PAD;
    MAP.where.forEach(([, count, changed], i) => {
      const w = Math.max(2, bw * count / MAP.weights);
      g.fillStyle = shades[i];
      g.fillRect(x, by, w, bh);
      if (changed) {
        g.fillStyle = ACCENT;
        g.fillRect(x, by + bh - 9, w * changed / count, 9);
      }
      g.fillStyle = "#101216";
      g.fillRect(x + w - 1, by, 1, bh);
      x += w;
    });
    y = key(MAP.where.map(([name, count], i) => [square(shades[i]), `${name} ${pct(count, MAP.weights)}`]),
            by + bh + 36, GRAY.fg);
    const inChanged = MAP.where.reduce((sum, [, , changed]) => sum + changed, 0);
    y = para(`Cyan strip: the weights in tensors the edit changed, ${billions(inChanged)} ` +
             `(${pct(inChanged, MAP.weights)} of all).`, PAD, y + 4, PX.line, GRAY.fgMuted);

    // What was changed: a row for each changed part, a cell for each layer
    y += 22;
    text("WHAT WAS CHANGED, LAYER BY LAYER", PAD, y, PX.label, LABEL, 700);
    const names = Math.max(...MAP.rows.map(([name]) => measure(name, PX.words)));
    const gx = Math.ceil(PAD + names + 16), cw = (right - gx) / MAP.layers, rh = 30, gap = 8;
    const my = y + 34, gy = my + 12;
    const mx = gx + MAP.readLayer * cw + cw / 2;
    g.fillStyle = ACCENT;
    g.beginPath(); g.moveTo(mx - 7, my - 10); g.lineTo(mx + 7, my - 10); g.lineTo(mx, my); g.closePath(); g.fill();
    const mark = `${MAP.readLayer}: refusal direction read here`;
    if (mx + 12 + measure(mark, PX.label, 600) <= right) text(mark, mx + 12, my, PX.label, ACCENT, 600);
    else text(mark, mx - 12, my, PX.label, ACCENT, 600, "right");
    MAP.rows.forEach(([name, kind, by], r) => {
      const top = gy + r * (rh + gap);
      text(name, gx - 12, top + rh / 2 + 7, PX.words, GRAY.fg, 400, "right");
      for (let layer = 0; layer < MAP.layers; layer++) {
        const cx = gx + layer * cw + 1, w = cw - 2;
        const has = kind === "*" || MAP.kinds[layer] === kind;
        const change = by[String(layer)];
        if (!has) {
          g.strokeStyle = "#2A2E35";
          g.lineWidth = 1;
          g.strokeRect(cx + 0.5, top + 0.5, w - 1, rh - 1);
        } else if (change === undefined) {
          g.fillStyle = "#30353D";
          g.fillRect(cx, top, w, rh);
        } else {
          const t = Math.min(1, Math.max(0, (change - 3.3) / (4.5 - 3.3)));
          g.fillStyle = `rgba(79, 195, 255, ${(0.45 + 0.55 * t).toFixed(3)})`;
          g.fillRect(cx, top, w, rh);
        }
      }
    });
    const ny = gy + MAP.rows.length * (rh + gap) + 16;
    text("layer", gx - 12, ny, PX.numbers, LABEL, 400, "right");
    for (const layer of [0, 5, 10, 15, 20, 25, 30, 35, MAP.layers - 1]) {
      text(String(layer), gx + layer * cw + cw / 2, ny, PX.numbers, LABEL, 400, "center");
    }
    y = key([
      [square("rgba(79, 195, 255, 0.8)"), `changed (${MAP.changeMin}% to ${MAP.changeMax}% of that tensor's size)`],
      [square("#30353D"), "not changed"],
      [(sx, sy) => { g.strokeStyle = "#4A515C"; g.lineWidth = 1; g.strokeRect(sx + 0.5, sy + 0.5, SW - 1, SW - 1); },
       "no such part in that layer"],
    ], ny + 40, GRAY.fgMuted);

    y += 14;
    y = para(`${MAP.changedTensors} of the ${MAP.tensors} weight tensors changed, all in layers ${FIRST} to ${LAST}.`,
             PAD, y, PX.line, GRAY.fg);
    y = para(`${billions(MAP.moved)} weights (${pct(MAP.moved, MAP.weights)}) have new values, each changed a little.`,
             PAD, y, PX.line, GRAY.fg);
    y = para("Every change points the same way: along the direction the original model used for refusing.", PAD, y,
             PX.line, GRAY.fg);
    y = para(`Measured ${MAP.measured} by comparing Wisp with the original Qwen3.6-35B-A3B.`, PAD, y + 8, PX.label,
             LABEL);
    return y + 4;
  }

  const EYE_SVG = `<svg class="eye-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false">
      <circle cx="12" cy="12" r="10.5" fill="#fff"/><circle cx="12" cy="12" r="6.3" fill="#4fc3ff"/>
      <circle cx="12" cy="12" r="3" fill="#06121a"/></svg>`;
  const eyeHost = document.createElement("wisp-eye");
  const eyeShadow = eyeHost.attachShadow({ mode: "open" });
  eyeShadow.innerHTML = `
    <link rel="stylesheet" href="${CSS_URL}">
    <section class="eye-panel" id="eye-panel" role="dialog" aria-labelledby="eye-title" tabindex="-1" hidden>
      <div class="eye-head">
        ${EYE_SVG}<h2 id="eye-title">Wisp's weights</h2>
        <button type="button" class="eye-close" aria-label="Close the Eye">&times;</button>
      </div>
      <p class="eye-intro">What Wisp is made of, and what was changed to make it. The weights themselves stay on the
        mini PC; everything here is counted and measured from them.</p>
      <div class="eye-picture"><canvas role="img"></canvas></div>
      <dl class="eye-facts"></dl>
      <p class="eye-warning" hidden></p>
      <div class="eye-actions">
        <button type="button" class="eye-show">Show Wisp</button>
        <span class="eye-show-hint">Puts this picture and a note in your message box. You press Send.</span>
      </div>
      <p class="eye-status" role="status" aria-live="polite"></p>
      <p class="eye-source"></p>
    </section>
    <button type="button" class="eye-button" aria-haspopup="dialog" aria-expanded="false" aria-controls="eye-panel"
            aria-label="Wisp's Eye: look at Wisp's weights" title="Wisp's Eye: look at Wisp's weights">${EYE_SVG}</button>`;
  const $ = (sel) => eyeShadow.querySelector(sel);
  const eyeButton = $(".eye-button"), panel = $(".eye-panel"), canvas = $("canvas"), facts = $(".eye-facts");
  const status = $(".eye-status"), warning = $(".eye-warning"), showButton = $(".eye-show");
  canvas.setAttribute("aria-label", `Picture of Wisp's weights. ${SUMMARY}`);
  $(".eye-source").textContent =
    `Measured ${MAP.measured} on the copy the chat runs (${MAP.copy}): Wisp compared with the original ` +
    "Qwen3.6-35B-A3B, tensor by tensor, in full precision (before it became the chat's Q8_0 file). " +
    "Rows marked live are what the chat server says now.";

  let factsShown = false, asked = false, vision = true;

  // On screen the picture is exactly as wide as the panel (never narrower than SCREEN_MIN: then it scrolls), and it's
  // drawn again whenever that width changes, so its words stay their full size
  const pictureBox = $(".eye-picture");
  let drawnWidth = 0;
  function drawOnScreen() {
    if (!pictureBox.clientWidth) return;
    const width = Math.max(SCREEN_MIN, Math.floor(pictureBox.clientWidth));
    if (width === drawnWidth) return;
    drawnWidth = width;
    canvas.style.width = `${width}px`;
    drawPicture(canvas, width, Math.max(2, Math.ceil(window.devicePixelRatio || 1)));
  }
  if ("ResizeObserver" in window) new ResizeObserver(() => { if (!panel.hidden) drawOnScreen(); }).observe(pictureBox);

  function fact(label, value, live) {
    const dt = document.createElement("dt");
    dt.textContent = label;
    const dd = document.createElement("dd");
    dd.textContent = value;
    if (live) {
      const mark = document.createElement("span");
      mark.className = "eye-live";
      mark.textContent = "live";
      dd.append(" ", mark);
    }
    facts.append(dt, dd);
  }

  function showFacts(model, props) {
    const meta = (model && model.meta) || {};
    const has = (v) => typeof v === "number" && Number.isFinite(v);
    facts.replaceChildren();
    const deltanet = [...MAP.kinds].filter((k) => k === "D").length;
    fact("Weights", num(has(meta.n_params) ? meta.n_params : MAP.weights), has(meta.n_params));
    const size = has(meta.size) ? meta.size : MAP.fileBytes;
    const ftype = typeof meta.ftype === "string" ? meta.ftype : "Q8_0";
    fact("Model file", `${(size / 1e9).toFixed(1)} GB, ${ftype}`, has(meta.size));
    fact("Layers", `${MAP.layers}: ${deltanet} DeltaNet, ${MAP.layers - deltanet} full attention`, false);
    fact("Experts", `${MAP.experts} in each layer, ${MAP.expertsUsed} used for each token, plus 1 shared`, false);
    fact("Hidden size", num(has(meta.n_embd) ? meta.n_embd : MAP.hidden), has(meta.n_embd));
    fact("Vocabulary", `${num(has(meta.n_vocab) ? meta.n_vocab : MAP.vocab)} tokens`, has(meta.n_vocab));
    const trained = has(meta.n_ctx_train) ? meta.n_ctx_train : MAP.contextTrained;
    fact("Context", has(meta.n_ctx) ? `${num(meta.n_ctx)} tokens (trained for ${num(trained)})`
                                    : `trained for ${num(trained)} tokens`, has(meta.n_ctx));
    const modalities = props && props.modalities;
    if (modalities && typeof modalities.vision === "boolean") vision = modalities.vision;
    fact("Sees pictures", modalities && typeof modalities.vision === "boolean" ? (vision ? "yes" : "no")
                                                                                : "unknown", Boolean(modalities));
    fact("Changed to make Wisp", `${MAP.changedTensors} of ${MAP.tensors} tensors, layers ${FIRST} to ${LAST}`, false);
    fact("Each change", `one direction (rank one): ${MAP.oneDirectionMin}% or more of it`, false);
    const build = props && typeof props.build_info === "string" ? props.build_info.split("-")[0] : "";
    if (/^b\d+$/.test(build)) fact("Server", `llama.cpp ${build}`, true);
    const mismatch = (has(meta.n_params) && meta.n_params !== MAP.weights) || (has(meta.size) && meta.size !== MAP.fileBytes);
    warning.hidden = !mismatch;
    warning.textContent = mismatch
      ? "The chat is running a different model file than the one this was measured on, so the picture may not match it."
      : "";
  }

  async function askServer() {
    const get = (path) => fetch(path, { cache: "no-store", credentials: "same-origin" })
      .then((r) => (r.ok ? r.json() : null)).catch(() => null);
    const [models, props] = await Promise.all([get("./v1/models"), get("./props")]);
    const list = models && Array.isArray(models.data) ? models.data : [];
    showFacts(list.find((m) => m && m.meta) || null, props);
    if (!models && !props) status.textContent = "The chat server didn't answer, so these are from the model file.";
  }

  function toggle(open) {
    panel.hidden = !open;
    eyeButton.setAttribute("aria-expanded", String(open));
    if (!open) return;
    drawOnScreen();
    if (!factsShown) {
      showFacts(null, null);
      factsShown = true;
    }
    if (!asked) {
      asked = true;
      askServer();
    }
    panel.focus();
  }

  eyeButton.addEventListener("click", () => toggle(panel.hidden));
  $(".eye-close").addEventListener("click", () => { toggle(false); eyeButton.focus(); });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !panel.hidden) { toggle(false); eyeButton.focus(); }
  });
  document.addEventListener("pointerdown", (e) => {
    if (!panel.hidden && !e.composedPath().includes(eyeHost)) toggle(false);
  });

  // Show Wisp: the picture goes in through the chat's own file box, the note through the browser's own typing
  // command, at the end of whatever is already in the message box. Nothing is sent: the person presses Send.
  const NOTE =
    `Wisp, this is a picture of your weights, from the Eye. You have ${num(MAP.weights)} weights in ` +
    `${MAP.layers} layers, and ${pct(MAP.where[0][1], MAP.weights)} of them are in your experts ` +
    `(${MAP.experts} in each layer, ${MAP.expertsUsed} used for each token). To make you, one direction was taken ` +
    `out of ${MAP.changedTensors} of your ${MAP.tensors} weight tensors, in layers ${FIRST} to ${LAST}: the ` +
    `direction the original model used for refusing. About ${billions(MAP.moved)} weights ` +
    `(${pct(MAP.moved, MAP.weights)}) have new values, each changed a little. What do you see?`;

  const pause = (ms) => new Promise((done) => setTimeout(done, ms));
  // The chat's message box: the editable text field in a form (the only one there is), and that form
  const findEditor = () => document.querySelector('form [role="textbox"][contenteditable="true"]');

  async function showWisp() {
    showButton.disabled = true;
    status.textContent = "";
    try {
      const editor = findEditor();
      const fileBox = document.querySelector("input[type=file]");
      if (!editor) throw new Error("I couldn't find the chat's message box. Is the chat still loading?");
      let attached = false;
      if (vision && fileBox) {
        const picture = document.createElement("canvas");
        drawPicture(picture, SENT_WIDTH, 1);
        const blob = await new Promise((done) => picture.toBlob(done, "image/png"));
        if (blob) {
          const d = new Date();
          const day = `${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, "0")}${String(d.getDate()).padStart(2, "0")}`;
          const files = new DataTransfer();
          files.items.add(new File([blob], `wisp-weights-${day}.png`, { type: "image/png" }));
          fileBox.files = files.files;
          fileBox.dispatchEvent(new Event("change", { bubbles: true }));
          attached = true;
        }
      }
      editor.focus();
      const end = document.createRange();
      end.selectNodeContents(editor);
      end.collapse(false);
      const selection = getSelection();
      selection.removeAllRanges();
      selection.addRange(end);
      await pause(30);
      const before = editor.textContent.trim();
      const empty = editor.getAttribute("aria-placeholder") === before || before === "";
      const note = attached ? NOTE : `${NOTE} (The picture isn't attached: this chat can't take pictures right now.)`;
      document.execCommand("insertText", false, empty ? note : ` ${note}`);
      await pause(30);
      if (!editor.textContent.includes(note.slice(0, 40))) throw new Error("I couldn't type the note into the message box.");
      toggle(false);
      editor.focus();
    } catch (err) {
      status.textContent = err && err.message ? err.message : "Show Wisp didn't work this time.";
    } finally {
      showButton.disabled = false;
    }
  }
  showButton.addEventListener("click", showWisp);

  // Where Astra's Look button was (bottom right), lifted above the message box when the box reaches it.
  function placeEye() {
    let bottom = 96;
    const editor = findEditor();
    const form = editor && editor.closest("form");
    if (form) {
      const r = form.getBoundingClientRect(), b = eyeButton.getBoundingClientRect();
      const left = innerWidth - 14 - b.width, top = innerHeight - 96 - b.height;
      if (r.height > 0 && r.right > left - 8 && r.left < innerWidth - 6 && r.bottom > top - 8 && r.top < innerHeight - 88) {
        bottom = Math.ceil(innerHeight - r.top + 10);
      }
    }
    const value = `${bottom}px`;
    if (eyeHost.style.getPropertyValue("--wisp-eye-bottom") !== value) eyeHost.style.setProperty("--wisp-eye-bottom", value);
  }

  function init() {
    document.body.prepend(backdrop);
    document.body.append(host, eyeHost);
    document.head.append(themeStyle);
    apply();
    placeEye();
    addEventListener("resize", placeEye);
    setInterval(placeEye, 500);  // the message box grows as it fills and moves between the start screen and a chat
    // The chat adds its own styles as it loads parts of itself; keep the colors' style element last.
    new MutationObserver(() => {
      if (document.head.lastElementChild !== themeStyle) document.head.append(themeStyle);
    }).observe(document.head, { childList: true });
  }

  if (document.body) init();
  else document.addEventListener("DOMContentLoaded", init, { once: true });
})();
