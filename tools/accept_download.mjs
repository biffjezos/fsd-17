// For the browser tests: the page asks before it downloads a network (dialog #model-dlg: "Download and save to file" / "Load from
// file…" / X). A test acts as the user who clicks "Download and save to file": this init script clicks that button whenever the
// dialog opens, and removes `showSaveFilePicker` so the page saves through a plain download (headless Chromium would open a native
// window). Use:  import { ACCEPT_DOWNLOADS } from './accept_download.mjs';  await page.addInitScript(ACCEPT_DOWNLOADS);
// A test of the dialog itself must NOT use it.
export const ACCEPT_DOWNLOADS = () => {
  delete window.showSaveFilePicker;
  let clicked = false;
  const look = () => {
    const d = document.getElementById('model-dlg');
    const open = !!d && d.classList.contains('show');
    if (open && !clicked) { clicked = true; setTimeout(() => document.getElementById('md-save')?.click(), 50); }
    if (!open) clicked = false;
  };
  new MutationObserver(look).observe(document, { subtree: true, attributes: true, attributeFilter: ['class', 'style'], childList: true });
};
