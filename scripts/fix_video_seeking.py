"""Apply the standalone seekable-demo player; keep the rest of Pages intact."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
page = ROOT / "docs/index.html"
script = ROOT / "docs/site-assets/walkthrough.js"
media = ROOT / "docs/media/project-demo.mp4"
if not all(path.is_file() for path in (page, script, media)):
    sys.exit("ERROR: Extract the patch into the public repository that already contains the project video.")
if media.stat().st_size < 100000:
    sys.exit("ERROR: project-demo.mp4 is too small; verify it is the actual MP4, not a placeholder.")
raw = page.read_bytes()
html = raw.decode("utf-8")
pattern = r'(<script\b[^>]*\bsrc=["\'])site-assets/walkthrough\.js(?:\?[^"\']*)?(["\'])'
tag = re.search(r'<video\b[^>]*\bid=["\']project-demo-video["\'][^>]*>', html)
if tag is None or len(re.findall(pattern, html)) != 1:
    sys.exit("ERROR: Existing video player/script not found. No HTML changes made.")
new_tag = tag.group(0)
if re.search(r'\bpreload\s*=\s*["\'][^"\']*["\']', new_tag):
    new_tag = re.sub(r'\bpreload\s*=\s*["\'][^"\']*["\']', 'preload="none"', new_tag)
else:
    new_tag = new_tag[:-1] + ' preload="none">'
html = html[:tag.start()] + new_tag + html[tag.end():]
html = re.sub(pattern, lambda m: m[1] + "site-assets/walkthrough.js?v=3" + m[2], html, count=1)
new = html.encode("utf-8")
if new == raw:
    print("Seekable video player already installed.")
else:
    page.write_bytes(new)
    print("Updated docs/index.html to seekable video player v3.")
print("The original project-demo.mp4 is unchanged.")
