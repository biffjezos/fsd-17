#!/usr/bin/env python3
"""Cuts web/icons.woff2 + web/icons.css from the full Bootstrap Icons font (MIT) to the glyphs the page uses.

Usage: tools/cut_icons.py <dir with bootstrap-icons.woff2 and bootstrap-icons.min.css>
  The full files are in git history: git show bb28a50^:web/vendor/bootstrap/icons/fonts/bootstrap-icons.woff2
                                      git show bb28a50^:web/vendor/bootstrap/icons/bootstrap-icons.min.css
Every `bi-<name>` that appears in web/index.html or crates/perception/src/*.rs is kept; a name that does not exist is an error.
"""
import re, sys, pathlib
from fontTools import subset
from fontTools.ttLib import TTFont

src = pathlib.Path(sys.argv[1])
root = pathlib.Path(__file__).resolve().parent.parent
text = (root / "web/index.html").read_text()
for f in (root / "crates/perception/src").glob("*.rs"):
    text += f.read_text()
# icons chosen at run time (update_sbar in lib.rs builds the class name from a glyph name): listed here
DYNAMIC = ["geo-alt", "geo-alt-fill", "camera-video", "film", "cpu", "gpu-card", "lightning-charge-fill", "cloud-download",
           "check-circle-fill", "exclamation-triangle-fill", "mortarboard"]
used = sorted((set(re.findall(r"\bbi-([a-z0-9-]+)", text)) | set(DYNAMIC)) - {"bi"})
css = (src / "bootstrap-icons.min.css").read_text()
codes = {m.group(1): m.group(2) for m in re.finditer(r'\.bi-([a-z0-9-]+)::before\{content:"\\([0-9a-f]+)"\}', css)}
missing = [n for n in used if n not in codes]
if missing:
    sys.exit("no such icon in Bootstrap Icons: " + ", ".join(missing))
opts = subset.Options()
opts.flavor = "woff2"
opts.layout_features = []
opts.glyph_names = False
font = TTFont(src / "bootstrap-icons.woff2")
sub = subset.Subsetter(opts)
sub.populate(unicodes=[int(codes[n], 16) for n in used])
sub.subset(font)
font.flavor = "woff2"
font.save(root / "web/icons.woff2")
out = ['/* The icons the page uses, cut from Bootstrap Icons (MIT) with tools/cut_icons.py: one small font instead of the 1,800-glyph one. */',
       '@font-face{font-family:"fsd-icons";src:url("icons.woff2") format("woff2");font-display:block}',
       '.bi::before{display:inline-block;font-family:"fsd-icons";font-style:normal;font-weight:400;line-height:1;vertical-align:-.125em;-webkit-font-smoothing:antialiased}']
out += ['.bi-%s::before{content:"\\%s"}' % (n, codes[n]) for n in used]
(root / "web/icons.css").write_text("\n".join(out) + "\n")
print(len(used), "icons:", " ".join(used))
