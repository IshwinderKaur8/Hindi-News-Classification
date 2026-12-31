"""Add the public demo to the existing Pages site and README, without replacing them."""
from pathlib import Path
import argparse
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
URL = "https://ishwinderkaur8.github.io/Hindi-News-Classification/#walkthrough"
START = "<!-- project-walkthrough:start -->"
END = "<!-- project-walkthrough:end -->"

def insert_once(content, anchor, block, before=True):
    if block in content:
        return content
    if content.count(anchor) != 1:
        raise ValueError(f"Expected exactly one anchor: {anchor!r}. No changes made.")
    return content.replace(anchor, block + anchor if before else anchor + block, 1)

def plan(root):
    page = root / "docs/index.html"
    readme = root / "README.md"
    required = ["docs/media/project-demo.mp4", "docs/media/project-demo-poster.png",
                "docs/media/project-demo.srt", "docs/site-assets/walkthrough.css",
                "docs/site-assets/walkthrough.js", "scripts/walkthrough_section.html"]
    for path in [page, readme, *(root / x for x in required)]:
        if not path.is_file():
            raise ValueError(f"Missing {path}")
    def read(p):
        raw = p.read_bytes()
        return raw.decode("utf-8-sig").replace("\r\n", "\n"), raw
    original, raw = read(page)
    out = original
    section, _ = read(root / "scripts/walkthrough_section.html")
    if (START in out) != (END in out):
        raise ValueError("Incomplete project walkthrough markers. No changes made.")
    if START not in out:
        match = re.search(r'^\s*<section\b[^>]*\bid=["\']demo["\'][^>]*>', out, re.M)
        if not match:
            raise ValueError('Cannot find existing section id="demo". No changes made.')
        # Keep the existing demo section and whitespace untouched.
        pos = match.start()
        while pos < len(out) and out[pos] in "\r\n":
            pos += 1
        out = out[:pos] + section + out[pos:]
    elif out.count(START) != 1 or out.count(END) != 1:
        raise ValueError("Duplicate walkthrough markers. No changes made.")
    out = insert_once(out, '  <script defer src="site-assets/site-data.js"></script>',
        '  <link rel="stylesheet" href="site-assets/walkthrough.css">\n  <script defer src="site-assets/walkthrough.js"></script>\n')
    out = insert_once(out, '      <a href="#demo">Demo</a>',
        '      <a href="#walkthrough">Video</a>\n')
    out = insert_once(out, '      <p class="hero-note">',
        '      <a class="hero-video-link" href="#walkthrough">Watch project walkthrough · 1:56 <span aria-hidden="true">→</span></a>\n')
    md, md_raw = read(readme)
    block = f'''<!-- project-video:start -->
## Project demonstration

[![Watch the 1 minute 56 second Hindi News Classification project walkthrough](docs/media/project-demo-poster.png)]({URL})

[Watch the video with chapters]({URL}) · [Download the captioned MP4](https://ishwinderkaur8.github.io/Hindi-News-Classification/media/project-demo.mp4)

Actual local model inference, word-level explainability, frozen model evaluation and the public benchmark dashboard. The video contains embedded English captions and no audio.

<!-- project-video:end -->

'''
    if ("<!-- project-video:start -->" in md) != ("<!-- project-video:end -->" in md):
        raise ValueError("Incomplete README video markers. No changes made.")
    if "<!-- project-video:start -->" not in md:
        # Prefer immediately before results; otherwise below the first H1.
        anchor = re.search(r"^## Results at a glance\s*$", md, re.M)
        if anchor:
            md = md[:anchor.start()] + block + md[anchor.start():]
        else:
            headings = list(re.finditer(r"^##\s+.+$", md, re.M))
            if not headings:
                raise ValueError("No README section heading found. No changes made.")
            idx = headings[0].start()
            md = md[:idx] + block + md[idx:]
    elif md.count("<!-- project-video:start -->") != 1 or md.count("<!-- project-video:end -->") != 1:
        raise ValueError("Duplicate README video markers. No changes made.")
    def encode(s, old):
        if b"\r\n" in old: s = s.replace("\n", "\r\n")
        return (b"\xef\xbb\xbf" if old.startswith(b"\xef\xbb\xbf") else b"") + s.encode("utf-8")
    return [(page, raw, encode(out, raw)), (readme, md_raw, encode(md, md_raw))]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate inputs and show planned changes without writing")
    args = parser.parse_args()
    try:
        changes = plan(ROOT)
    except (ValueError, UnicodeError) as exc:
        sys.exit(f"ERROR: {exc}")
    # All preconditions checked before writing either file.
    for path, old, new in changes:
        if old == new:
            print(f"Already integrated: {path.relative_to(ROOT)}")
        elif args.check:
            print(f"Would update: {path.relative_to(ROOT)}")
        else:
            path.write_bytes(new)
            print(f"Updated: {path.relative_to(ROOT)}")
    print("Video integration check complete." if args.check else "Video integration complete. Review git diff before committing.")

if __name__ == "__main__":
    main()
