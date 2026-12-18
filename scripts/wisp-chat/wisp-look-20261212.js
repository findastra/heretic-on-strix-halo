/* Wisp's Look: Astra's look for Llama Chat, her gray with the neon blue accent and the wisp behind the chat, with
 * one small DARK switch (top right) that hides the wisp for an all-black background. By Astra.
 *
 * Added to the chat page by wisp-look-proxy-20261212.py. The look is fixed: Astra set it (2026-12-13), and visitors
 * can't change it. Their one choice is the DARK switch, kept in this browser's localStorage ("wispLookDark20261213").
 * Nothing is sent anywhere. If anything here fails, the chat itself carries on as before.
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

  function init() {
    document.body.prepend(backdrop);
    document.body.append(host);
    document.head.append(themeStyle);
    apply();
    // The chat adds its own styles as it loads parts of itself; keep the colors' style element last.
    new MutationObserver(() => {
      if (document.head.lastElementChild !== themeStyle) document.head.append(themeStyle);
    }).observe(document.head, { childList: true });
  }

  if (document.body) init();
  else document.addEventListener("DOMContentLoaded", init, { once: true });
})();
