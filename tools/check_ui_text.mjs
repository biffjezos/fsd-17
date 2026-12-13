// Lint of the UI text (Biff, 13 Dec 2026: no verbose text). Static, no browser. Limits (written before the first run, see CLAUDE.md rule):
//   1 web/index.html: no explanatory paragraphs in the settings (no class "dnote")
//   2 web/index.html: every button / label / option text and every title / aria-label has at most 5 words
//   3 the Rust sources: every string literal passed to status(...), message(...) or out(...) has at most 12 words (placeholders count as one)
// Lines with `// ui-text-ok` are skipped (diagnostic dumps for development mode, copied by the Copy button).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const words = (t) => t.replace(/\{[^}]*\}/g, 'X').split(/\s+/).filter(Boolean).length;
const bad = [];
const html = fs.readFileSync(path.join(root, 'web/index.html'), 'utf8');
if (/class="[^"]*\bdnote\b/.test(html.replace(/#settings \.dnote[^}]*}/, ''))) bad.push('index.html: a "dnote" paragraph is back');
for (const m of html.matchAll(/<(button|label|option|legend|summary)\b[^>]*>([^<]*)</g)) {
  const t = m[2].trim();
  if (t && words(t) > 5) bad.push(`index.html <${m[1]}> "${t}" (${words(t)} words)`);
}
for (const m of html.matchAll(/\b(title|aria-label)="([^"]*)"/g)) if (words(m[2]) > 5) bad.push(`index.html ${m[1]}="${m[2]}" (${words(m[2])} words)`);
const dir = path.join(root, 'crates/perception/src');
for (const f of fs.readdirSync(dir).filter((x) => x.endsWith('.rs'))) {
  const lines = fs.readFileSync(path.join(dir, f), 'utf8').split('\n');
  const src = lines.join('\n');
  for (const m of src.matchAll(/\b(status|message|out)\(\s*(?:&format!\(\s*)?"((?:[^"\\]|\\.)*)"/g)) {
    const line = src.slice(0, m.index).split('\n').length;
    if (/ui-text-ok/.test(lines[line - 1] || '') || /ui-text-ok/.test(lines[line - 2] || '')) continue;
    const t = m[2].replace(/\\n/g, ' ');
    if (words(t) > 12) bad.push(`${f}:${line} ${m[1]}("${t.slice(0, 90)}…") ${words(t)} words`);
  }
}
if (bad.length) { console.log(bad.join('\n')); console.log(`${bad.length} UI text problems`); process.exit(1); }
console.log('UI text ok');
