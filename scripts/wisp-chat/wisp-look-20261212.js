/* Wisp's Look: a Look button for Llama Chat, to change its colors and put a picture behind it. By Astra.
 *
 * Added to the chat page by wisp-look-proxy-20261212.py. Everything stays in this browser: the choices in
 * localStorage ("wispLook20261212"), the picture in IndexedDB ("wisp-look-20261212"), shrunk to at most
 * 2560 pixels on its long side and saved again as a JPEG, so its original file and details (where it was taken,
 * say) are never kept. Nothing is sent anywhere. If anything here fails, the chat itself carries on as before.
 */
(() => {
  "use strict";
  if (window.__wispLook20261212) return;
  window.__wispLook20261212 = true;

  const KEY = "wispLook20261212";
  const DB_NAME = "wisp-look-20261212";
  const STORE = "pictures";
  const PICTURE = "background";
  const MAX_SIDE = 2560;
  const CSS_URL = "./wisp-look/wisp-look-20261212.css";

  // Astra's gray (her decks' palette) with one neon accent each; "llama" is Llama Chat's own look.
  const GRAY = { page: "#1C1E22", raised: "#25282E", muted: "#2C3038", emphasis: "#333843", lifted: "#3A3F48",
                 code: "#202328", fg: "#ECEEF1", fgMuted: "#B4BAC4" };
  const LLAMA = { page: "var(--neutral-925)", raised: "var(--neutral-900)", muted: "var(--neutral-800)" };
  const THEMES = [
    { id: "llama", name: "Llama Chat's own" },
    { id: "green", name: "Gray + neon green", accent: "#3DF5A8", onAccent: "#102018" },
    { id: "pink", name: "Gray + neon pink", accent: "#FF5FD2", onAccent: "#2B0A22" },
    { id: "blue", name: "Gray + neon blue", accent: "#4FC3FF", onAccent: "#04202E" },
    { id: "violet", name: "Gray + neon violet", accent: "#B58CFF", onAccent: "#1A0B33" },
  ];
  const DEFAULTS = { theme: "llama", dim: 35, blur: 0 };

  const load = () => {
    try {
      const saved = JSON.parse(localStorage.getItem(KEY) || "{}");
      const theme = THEMES.some((t) => t.id === saved.theme) ? saved.theme : DEFAULTS.theme;
      const clamp = (v, lo, hi, d) => (Number.isFinite(v) ? Math.min(hi, Math.max(lo, Math.round(v))) : d);
      return { theme, dim: clamp(saved.dim, 0, 80, DEFAULTS.dim), blur: clamp(saved.blur, 0, 20, DEFAULTS.blur) };
    } catch {
      return { ...DEFAULTS };
    }
  };
  const save = () => {
    try { localStorage.setItem(KEY, JSON.stringify(state)); } catch { /* private window: this visit only */ }
  };

  let state = load();
  let pictureUrl = null;

  // ---- The picture, in IndexedDB ----
  const openDb = () => new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  const dbDo = async (mode, work) => {
    const db = await openDb();
    try {
      return await new Promise((resolve, reject) => {
        const tx = db.transaction(STORE, mode);
        const req = work(tx.objectStore(STORE));
        tx.oncomplete = () => resolve(req && req.result);
        tx.onerror = tx.onabort = () => reject(tx.error);
      });
    } finally {
      db.close();
    }
  };
  const readPicture = () => dbDo("readonly", (s) => s.get(PICTURE));
  const writePicture = (blob) => dbDo("readwrite", (s) => s.put(blob, PICTURE));
  const deletePicture = () => dbDo("readwrite", (s) => s.delete(PICTURE));

  async function shrink(file) {
    if (!file.type.startsWith("image/")) throw new Error("That file isn't a picture.");
    let bitmap;
    try {
      bitmap = await createImageBitmap(file);
    } catch {
      throw new Error("This browser can't read that kind of picture. A JPEG, PNG or WebP works.");
    }
    const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(bitmap.width * scale));
    canvas.height = Math.max(1, Math.round(bitmap.height * scale));
    canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.88));
    if (!blob) throw new Error("The picture couldn't be prepared.");
    return blob;
  }

  // ---- Applying the look ----
  const themeStyle = document.createElement("style");
  themeStyle.id = "wisp-look-theme";
  const backdrop = document.createElement("div");
  backdrop.id = "wisp-look-backdrop";
  backdrop.setAttribute("aria-hidden", "true");

  function themeCss() {
    const theme = THEMES.find((t) => t.id === state.theme);
    const picture = Boolean(pictureUrl);
    const base = theme.accent ? GRAY : LLAMA;
    const glass = (color, share) => (picture ? `color-mix(in srgb, ${color} ${share}%, transparent)` : color);
    const vars = {};
    if (theme.accent) {
      Object.assign(vars, {
        "--surface-page": GRAY.page, "--surface-muted": GRAY.muted, "--surface-emphasis": GRAY.emphasis,
        "--surface-selected": GRAY.muted, "--surface-raised": GRAY.raised, "--surface-lifted": GRAY.lifted,
        "--surface-glass": GRAY.muted, "--surface-code": GRAY.code, "--fg-default": GRAY.fg,
        "--fg-muted": GRAY.fgMuted, "--line-focus": theme.accent, "--action-primary": theme.accent,
        "--fg-on-action": theme.onAccent, "--button-primary-edge": theme.accent,
        "--chat-form-sheet-fill": GRAY.muted, "--float-panel-background-modal": GRAY.page,
        "--wisp-look-accent": theme.accent, "--wisp-look-on-accent": theme.onAccent,
      });
    }
    if (picture) {
      Object.assign(vars, {
        "--surface-page": "transparent",
        "--surface-raised": glass(base.raised, 82), "--surface-muted": glass(base.muted, 84),
        "--surface-glass": glass(base.muted, 84), "--chat-form-sheet-fill": glass(base.muted, 90),
        "--float-panel-background-modal": glass(base.page, 92),
      });
    }
    const body = Object.entries(vars).map(([k, v]) => `  ${k}: ${v} !important;`).join("\n");
    let css = body ? `:root:root, :root:root.dark {\n${body}\n}\n` : "";
    if (theme.accent) css += ":root:root { color-scheme: dark !important; }\n";
    if (picture) css += "html:root, html:root body { background: transparent !important; }\n";
    return css;
  }

  function apply() {
    themeStyle.textContent = themeCss();
    if (pictureUrl) {
      backdrop.style.backgroundImage = `url("${pictureUrl}")`;
      backdrop.style.filter = `brightness(${(100 - state.dim) / 100})` + (state.blur ? ` blur(${state.blur}px)` : "");
      backdrop.style.transform = state.blur ? "scale(1.06)" : "";
      if (!backdrop.isConnected) document.body.prepend(backdrop);
    } else {
      backdrop.remove();
    }
    if (!themeStyle.isConnected || themeStyle !== document.head.lastElementChild) {
      document.head.append(themeStyle); // kept last, after any style the chat adds later
    }
    refreshPanel();
  }

  async function setPicture(blob) {
    if (pictureUrl) URL.revokeObjectURL(pictureUrl);
    pictureUrl = blob ? URL.createObjectURL(blob) : null;
    apply();
  }

  // ---- The Look button and its panel (in a shadow root, so the chat's styles and these never mix) ----
  const host = document.createElement("wisp-look");
  const shadow = host.attachShadow({ mode: "open" });
  shadow.innerHTML = `
    <link rel="stylesheet" href="${CSS_URL}">
    <div class="wl-panel" role="dialog" aria-label="Look" hidden>
      <h2>Look</h2>
      <h3>Colors</h3>
      <div class="wl-themes" role="radiogroup" aria-label="Colors"></div>
      <h3>Background picture</h3>
      <div class="wl-row">
        <button type="button" class="wl-action wl-primary" data-act="choose">Choose a picture…</button>
        <button type="button" class="wl-action" data-act="remove">Remove it</button>
      </div>
      <input class="wl-file" type="file" accept="image/*">
      <label class="wl-slider"><span>Dim</span><input type="range" min="0" max="80" data-key="dim"><output></output></label>
      <label class="wl-slider"><span>Blur</span><input type="range" min="0" max="20" data-key="blur"><output></output></label>
      <p class="wl-note" data-role="message">Kept in this browser only; nothing is uploaded.</p>
      <div class="wl-row" style="margin-top:12px">
        <button type="button" class="wl-action" data-act="reset">Back to Llama Chat's own look</button>
      </div>
    </div>
    <button type="button" class="wl-button" aria-haspopup="dialog" aria-expanded="false" title="Colors and background picture">
      <span class="wl-dot" aria-hidden="true"></span>Look
    </button>`;
  const $ = (sel) => shadow.querySelector(sel);
  const panel = $(".wl-panel");
  const button = $(".wl-button");
  const fileInput = $(".wl-file");
  const message = $('[data-role="message"]');

  const themeList = $(".wl-themes");
  for (const theme of THEMES) {
    const item = document.createElement("button");
    item.type = "button";
    item.className = "wl-theme";
    item.setAttribute("role", "radio");
    item.dataset.theme = theme.id;
    const swatch = document.createElement("span");
    swatch.className = "wl-swatch";
    swatch.style.background = theme.accent
      ? `linear-gradient(90deg, ${GRAY.page} 0 50%, ${theme.accent} 50% 100%)`
      : "linear-gradient(90deg, #292929 0 50%, #e5e5e5 50% 100%)";
    item.append(swatch, document.createTextNode(theme.name));
    item.addEventListener("click", () => { state.theme = theme.id; save(); apply(); });
    themeList.append(item);
  }

  function say(text, isError = false) {
    message.textContent = text;
    message.classList.toggle("wl-error", isError);
  }

  function refreshPanel() {
    for (const item of themeList.children) {
      item.setAttribute("aria-checked", String(item.dataset.theme === state.theme));
    }
    for (const slider of shadow.querySelectorAll("input[type=range]")) {
      slider.value = state[slider.dataset.key];
      slider.disabled = !pictureUrl;
      slider.nextElementSibling.textContent = slider.dataset.key === "dim" ? `${state.dim}%` : `${state.blur}px`;
    }
    $('[data-act="remove"]').disabled = !pictureUrl;
  }

  function toggle(open) {
    panel.hidden = !open;
    button.setAttribute("aria-expanded", String(open));
    if (open) (themeList.querySelector('[aria-checked="true"]') || themeList.firstElementChild).focus();
  }

  button.addEventListener("click", () => toggle(panel.hidden));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !panel.hidden) { toggle(false); button.focus(); }
  });
  document.addEventListener("pointerdown", (e) => {
    if (!panel.hidden && !e.composedPath().includes(host)) toggle(false);
  });

  shadow.addEventListener("input", (e) => {
    const key = e.target.dataset && e.target.dataset.key;
    if (!key) return;
    state[key] = Number(e.target.value);
    save();
    apply();
  });

  shadow.addEventListener("click", async (e) => {
    const act = e.target.closest && e.target.closest("[data-act]") && e.target.closest("[data-act]").dataset.act;
    if (act === "choose") fileInput.click();
    if (act === "remove") {
      try { await deletePicture(); } catch { /* nothing kept to delete */ }
      await setPicture(null);
      say("Picture removed.");
    }
    if (act === "reset") {
      state = { ...DEFAULTS };
      save();
      try { await deletePicture(); } catch { /* nothing kept to delete */ }
      await setPicture(null);
      say("Back to Llama Chat's own look.");
    }
  });

  fileInput.addEventListener("change", async () => {
    const file = fileInput.files && fileInput.files[0];
    fileInput.value = "";
    if (!file) return;
    say("Preparing the picture…");
    try {
      const blob = await shrink(file);
      try {
        await writePicture(blob);
        say("Picture set. Kept in this browser only.");
      } catch {
        say("Picture set for this visit; this browser won't keep it (a private window?).", true);
      }
      await setPicture(blob);
    } catch (error) {
      say(error.message || "That picture couldn't be used.", true);
    }
  });

  async function init() {
    document.body.append(host);
    try {
      const blob = await readPicture();
      if (blob instanceof Blob) pictureUrl = URL.createObjectURL(blob);
    } catch { /* no picture kept, or storage is off */ }
    apply();
    // The chat adds its own styles as it loads parts of itself; keep the colors' style element last.
    new MutationObserver(() => {
      if (document.head.lastElementChild !== themeStyle) document.head.append(themeStyle);
    }).observe(document.head, { childList: true });
  }

  if (document.body) init();
  else document.addEventListener("DOMContentLoaded", init, { once: true });
})();
