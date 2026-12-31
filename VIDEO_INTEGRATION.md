# Add the project video to GitHub Pages

This additive kit assumes your public repository already has the previously supplied
GitHub Pages layout at `docs/index.html` and a README. It does not include raw
data, trained models, private academic reports, or original recordings. The MP4
is the approved fixed-frame silent version (116 s, 1080p, 30 fps), copied without
re-encoding. Native controls, chapter links, a transcript, and a download link
are included. The transcript includes the title, architecture and closing panels.

## Windows PowerShell

Open the **public repository clone** (not the complete private project). Confirm
its remote:

```powershell
git remote -v
git status --short
```

If there are unrelated changes, commit or safely preserve them first.
Download the ZIP to Downloads and extract into your public repository root:

```powershell
Expand-Archive -Path "$HOME\Downloads\Hindi_News_Video_Integration.zip" -DestinationPath .
python scripts/integrate_project_video.py --check
python scripts/integrate_project_video.py
git diff -- README.md docs/index.html
```

The installer only adds marked HTML/README blocks and checks the known layout before
writing. If the layout differs and it reports an error, do not overwrite your
existing site; share the current index/README or apply the snippet manually.

Preview before committing:

```powershell
python -m http.server 8000 --directory docs
```

Visit http://localhost:8000/#walkthrough. Test video playback, chapter selection,
the transcript, download, and mobile view. Check Results / Demo / Benchmark links.
Press Ctrl+C to stop the local server.

```powershell
git add README.md docs/index.html docs/media/project-demo.mp4 docs/media/project-demo-poster.png docs/media/project-demo.srt docs/site-assets/walkthrough.css docs/site-assets/walkthrough.js scripts/integrate_project_video.py scripts/walkthrough_section.html VIDEO_INTEGRATION.md
git diff --cached --stat
git commit -m "docs: add captioned project walkthrough and interactive video chapters"
git push origin main
```

Only proceed if the staged files are the expected public assets. After your existing
Pages deployment finishes, verify:

https://ishwinderkaur8.github.io/Hindi-News-Classification/#walkthrough

The video is embedded on Pages; the README thumbnail links to the embedded player.
No external video host, new workflow, dependency, or model artifacts are needed.
The Pages address assumes the existing repository/Pages configuration.
