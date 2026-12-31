"""Non-destructively link the approved public technical report.

Run from any working directory: python scripts/integrate_technical_report.py
Add --check to check without writing. No dependencies or network access.
"""
from pathlib import Path
import argparse
import re
import sys
import tempfile
import os

ROOT = Path(__file__).resolve().parents[1]
PDF = "technical-report.pdf"
URL = "https://ishwinderkaur8.github.io/Hindi-News-Classification/technical-report.pdf"
README_BLOCK = f"""<!-- technical-report:start -->
## Technical case study

[Read the technical report (PDF, 8 pages)]({URL}) · [View PDF in repository](docs/technical-report.pdf)

A concise engineering case study covering corpus integrity, feature selection, classical ML, scratch NumPy neural networks, optimization, held-out evaluation and the limitations of the study. Includes the complete comparison of all 25 frozen candidates.

<!-- technical-report:end -->

"""
CSS = '  <link rel="stylesheet" href="site-assets/technical-report.css">\n'
REPORT_HERO = '<a class="hero-video-link" href="technical-report.pdf">Read technical report (PDF) <span aria-hidden="true">↗</span></a>'
CARD = '''    <!-- technical-report-card:start -->
    <a class="resource technical-report-resource" href="technical-report.pdf">
      <span class="resource-tag">Technical case study · PDF · 8 pages</span>
      <strong>Read the research and engineering report</strong>
      <span>Data integrity, feature engineering, scratch neural network, optimizer experiments, all 25 frozen evaluations, reproducibility and limitations.</span>
      <span class="resource-arrow" aria-hidden="true">↗</span>
    </a>
    <!-- technical-report-card:end -->
'''
BENCH_LINK = '<a class="inline-link" href="technical-report.pdf">Technical report (PDF) ↗</a>'

def one_match(pattern, content, description):
    matches = list(re.finditer(pattern, content, re.M))
    if len(matches) != 1:
        raise ValueError(f"Expected one {description}; found {len(matches)}. No changes made.")
    return matches[0]

def insert_before(content, anchor, block, description):
    m = one_match(anchor, content, description)
    return content[:m.start()] + block + content[m.start():]

def read_text(path):
    raw = path.read_bytes()
    # Keep BOM and newline convention when writing.
    text = raw.decode("utf-8-sig")
    return text.replace("\r\n", "\n"), raw

def encode(text, raw):
    newline = "\r\n" if b"\r\n" in raw else "\n"
    bom = b"\xef\xbb\xbf" if raw.startswith(b"\xef\xbb\xbf") else b""
    return bom + text.replace("\n", newline).encode("utf-8")

def marked(content, start, end):
    n, z = content.count(start), content.count(end)
    if n != z or n > 1 or (n and content.index(start) > content.index(end)):
        raise ValueError(f"Malformed markers: {start} / {end}. No changes made.")
    return n == 1

def plan(root):
    doc = root / "docs" / PDF
    if not doc.is_file() or not doc.read_bytes().startswith(b"%PDF-"):
        raise ValueError("Missing or invalid docs/technical-report.pdf. Extract the entire kit first.")
    if not (root / "docs/site-assets/technical-report.css").is_file():
        raise ValueError("Missing report stylesheet. Extract the entire kit first.")
    for name in ["README.md", "docs/index.html", "docs/benchmarks.html"]:
        if not (root/name).is_file():
            raise ValueError(f"Missing existing file {name}. No changes made.")
    changes = {}
    p = root / "README.md"
    md, raw = read_text(p)
    if not marked(md, "<!-- technical-report:start -->", "<!-- technical-report:end -->"):
        if re.search(r"\]\([^\n)]*technical-report\.pdf\)", md, re.I):
            raise ValueError("README already contains an unmanaged report link. No changes made.")
        md = insert_before(md, r"^## Results at a glance[ \t]*$", README_BLOCK, "README results heading")
    changes[p] = encode(md,raw)
    p = root / "docs/index.html"
    html, raw = read_text(p)
    if CSS not in html:
        if "site-assets/technical-report.css" in html:
            raise ValueError("Unmanaged report stylesheet link. No changes made.")
        # Insert after the existing CSS and before the first deferred script.
        html = insert_before(html, r'^  <script defer src="site-assets/walkthrough\.js[^"]*"></script>\n' if "walkthrough.js" in html else r'^  <script defer src="site-assets/site-data\.js"></script>\n', CSS, "first site script")
    if not marked(html, "<!-- technical-report-hero:start -->", "<!-- technical-report-hero:end -->"):
        m = one_match(r'^      <a class="hero-video-link" href="#walkthrough">[^\n]*</a>\s*$', html, "existing video hero link")
        existing = m.group(0).strip()
        # Retain the original video anchor unchanged.
        block = ('      <!-- technical-report-hero:start -->\n'
                 '      <div class="report-hero-links">\n'
                 f'        {existing}\n'
                 f'        {REPORT_HERO}\n'
                 '      </div>\n'
                 '      <!-- technical-report-hero:end -->')
        html = html[:m.start()] + block + html[m.end():]
    if not marked(html, "<!-- technical-report-card:start -->", "<!-- technical-report-card:end -->"):
        html = insert_before(html, r'^    <div class="resource-grid">', CARD, "existing engineering resource grid")
    if html.count('href="technical-report.pdf"') != 2:
        raise ValueError("Expected exactly two homepage report links. No changes made.")
    changes[p] = encode(html,raw)
    p = root / "docs/benchmarks.html"
    html, raw = read_text(p)
    if BENCH_LINK not in html:
        m = one_match(r'(<div class="benchmark-links">[^\n]*)(</div>)', html, "benchmark source links")
        html = html[:m.start()] + m.group(1) + BENCH_LINK + m.group(2) + html[m.end():]
    if html.count('href="technical-report.pdf"') != 1:
        raise ValueError("Expected exactly one benchmark report link. No changes made.")
    changes[p] = encode(html,raw)
    return changes

def run(root=ROOT, check=False):
    # Validate the entire plan before writing any managed file.
    changes = plan(root)
    pending = [p for p, data in changes.items() if p.read_bytes() != data]
    for p in changes:
        print(f"{'Would update' if check and p in pending else 'Update' if p in pending else 'Unchanged'}: {p.relative_to(root)}")
    if check:
        print(f"Plan valid: {len(pending)} file(s) would change.")
        return
    for p in pending:
        # Write in the same directory; atomic replacement avoids partial file writes.
        with tempfile.NamedTemporaryFile(dir=p.parent, prefix=p.name+".", delete=False) as f:
            tmp = Path(f.name)
            f.write(changes[p])
        try:
            os.chmod(tmp, p.stat().st_mode)
            os.replace(tmp, p)
        finally:
            if tmp.exists():
                tmp.unlink()
    print("Technical report integration complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    try:
        run(check=a.check)
    except (ValueError, OSError, UnicodeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
