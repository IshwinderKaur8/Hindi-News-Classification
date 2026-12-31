"""Link the dedicated benchmark dashboard from the existing GitHub Pages overview.

This only changes the known benchmark anchor from the Phase 4 site. All other
bytes of index.html remain untouched. If the anchor was customized, update it
manually instead of allowing a broad rewrite.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
page = ROOT / "docs" / "index.html"
dashboard = ROOT / "docs" / "benchmarks.html"
old = b'href="https://github.com/IshwinderKaur8/Hindi-News-Classification/tree/main/benchmarks">Inspect all 25 frozen candidates'
new = b'href="benchmarks.html">Explore all 25 frozen candidates'

if not page.is_file() or not dashboard.is_file():
    raise SystemExit("Missing docs/index.html or docs/benchmarks.html. Extract into the existing public repository.")
content = page.read_bytes()
if new in content:
    print("Already linked; no changes.")
elif content.count(old) == 1:
    page.write_bytes(content.replace(old, new, 1))
    print("Linked the benchmark dashboard from docs/index.html.")
else:
    raise SystemExit('Original benchmark link not found. No changes made. Add <a href="benchmarks.html">Explore all 25 frozen candidates</a> to the Results section manually.')
