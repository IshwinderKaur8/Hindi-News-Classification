"""Upgrade the existing Pages video player without rewriting the website."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
page = ROOT / "docs/index.html"
script = ROOT / "docs/site-assets/walkthrough.js"
if not page.is_file() or not script.is_file():
    sys.exit("ERROR: Extract the fix into the public repository root.")
raw = page.read_bytes()
html = raw.decode("utf-8")
tag = re.search(r'<video\b[^>]*\bid=["\']project-demo-video["\'][^>]*>', html)
if not tag:
    sys.exit("ERROR: Project demonstration player not found.")
pattern = r'(<script\b[^>]*\bsrc=["\'])site-assets/walkthrough\.js(?:\?[^"\']*)?(["\'])'
if len(re.findall(pattern, html)) != 1:
    sys.exit("ERROR: Expected one walkthrough script reference. No HTML changes made.")
new_tag = tag.group(0)
if re.search(r'\bpreload\s*=\s*["\'][^"\']*["\']', new_tag):
    new_tag = re.sub(r'\bpreload\s*=\s*["\'][^"\']*["\']', 'preload="metadata"', new_tag)
else:
    new_tag = new_tag[:-1] + ' preload="metadata">'
html = html[:tag.start()] + new_tag + html[tag.end():]
html = re.sub(pattern, lambda m: m[1] + "site-assets/walkthrough.js?v=2" + m[2], html, count=1)
new = html.encode("utf-8")
if new == raw:
    print("Chapter navigation fix already installed.")
else:
    page.write_bytes(new)
    print("Updated docs/index.html: metadata preload and cache-busted chapter script.")
print("Chapter navigation fix ready. Test locally before pushing.")
