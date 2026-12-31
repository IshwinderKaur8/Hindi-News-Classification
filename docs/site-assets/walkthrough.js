(() => {
  "use strict";

  const player = document.getElementById("project-demo-video");
  if (!player) return;
  const chapters = Array.from(document.querySelectorAll("#walkthrough [data-demo-time]"));
  const source = player.querySelector("source[src]");
  const mediaURL = source ? source.src : player.getAttribute("src");
  if (!mediaURL || !chapters.length) return;

  // Download this small, static 7.5 MB demo only when the video comes into
  // view or a chapter is clicked. A local Blob URL has the entire seekable
  // media file, independently of the host's HTTP Range implementation.
  // Do not intercept, correct or reset the browser's native timeline.
  let state = "idle";
  let objectURL = null;
  let pendingChapter = null;
  let loadPromise = null;

  const status = document.createElement("p");
  status.className = "muted small";
  status.setAttribute("role", "status");
  status.style.padding = "8px 17px";
  status.hidden = true;
  player.insertAdjacentElement("afterend", status);

  function message(text) {
    status.textContent = text;
    status.hidden = !text;
  }

  function updateChapter() {
    const time = pendingChapter === null ? player.currentTime : pendingChapter;
    let active = null;
    for (const link of chapters) {
      if (Number(link.dataset.demoTime) <= time + 0.01) active = link;
    }
    for (const link of chapters) {
      if (link === active) link.setAttribute("aria-current", "true");
      else link.removeAttribute("aria-current");
    }
  }

  function applyChapter() {
    if (pendingChapter === null ||
        player.readyState < 1 ||
        !Number.isFinite(player.duration) ||
        !["ready", "fallback-ready"].includes(state)) return;

    const target = Math.max(0, Math.min(pendingChapter, player.duration - 0.05));
    // Consume the one requested seek. There is deliberately NO retry loop:
    // future timeupdate, seeking and seeked events must not override a drag.
    pendingChapter = null;
    try {
      player.currentTime = target;
      updateChapter();
      const result = player.play();
      if (result && typeof result.catch === "function") {
        result.catch(() => message("Chapter selected. Press Play to resume."));
      }
    } catch {
      message("Could not seek. Try the native timeline or download the MP4.");
    }
  }

  function metadataReady() {
    if (state !== "blob-loading" && state !== "fallback-loading") return;
    state = state === "blob-loading" ? "ready" : "fallback-ready";
    player.controls = true;
    player.removeAttribute("aria-busy");
    message(state === "fallback-ready"
      ? "Standard playback mode. If seeking is unavailable, download the MP4."
      : "");
    applyChapter();
    updateChapter();
  }

  function fallback() {
    if (state === "fallback-loading" || state === "fallback-ready" || state === "error") return;
    state = "fallback-loading";
    if (objectURL) {
      URL.revokeObjectURL(objectURL);
      objectURL = null;
    }
    player.controls = true;
    player.removeAttribute("aria-busy");
    message("Could not prepare the seekable copy. Loading standard video…");
    player.preload = "metadata";
    player.src = mediaURL;
    player.load();
  }

  function prepare() {
    if (loadPromise) return loadPromise;
    state = "fetching";
    player.controls = false;
    player.setAttribute("aria-busy", "true");
    message("Preparing the video for timeline and chapter seeking (7.5 MB)…");
    loadPromise = (async () => {
      try {
        // A full GET, not a Range request. This works with static hosts and
        // Python's built-in HTTP server, which may ignore byte ranges.
        const response = await fetch(mediaURL, {credentials: "same-origin"});
        if (!response.ok) throw new Error("Video HTTP " + response.status);
        const data = await response.blob();
        if (!data.size) throw new Error("Empty video response");
        if (data.size < 100000) throw new Error("Video response is not the full MP4");
        const videoBlob = data.type === "video/mp4" ? data : data.slice(0, data.size, "video/mp4");
        objectURL = URL.createObjectURL(videoBlob);
        state = "blob-loading";
        player.muted = true; // This particular video has no audio.
        player.preload = "auto";
        player.src = objectURL;
        player.load();
      } catch {
        fallback();
      }
    })();
    return loadPromise;
  }

  for (const link of chapters) {
    link.addEventListener("click", event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey ||
          (typeof event.button === "number" && event.button !== 0)) return;
      const target = Number(link.dataset.demoTime);
      if (!Number.isFinite(target) || target < 0 || state === "error") return;
      event.preventDefault();
      pendingChapter = target;
      updateChapter();
      if (state === "ready" || state === "fallback-ready") {
        applyChapter();
      } else {
        prepare();
        message("Loading selected chapter…");
      }
      if (window.matchMedia("(max-width: 840px)").matches) {
        player.scrollIntoView({block: "nearest", behavior: "auto"});
      }
    });
  }

  player.addEventListener("loadedmetadata", metadataReady);
  player.addEventListener("timeupdate", updateChapter);
  player.addEventListener("seeking", updateChapter);
  player.addEventListener("seeked", updateChapter);
  player.addEventListener("error", () => {
    if (state === "blob-loading" || state === "ready") fallback();
    else if (state === "fallback-loading" || state === "fallback-ready") {
      state = "error";
      pendingChapter = null;
      player.controls = true;
      player.removeAttribute("aria-busy");
      message("Video could not load. Use the Download MP4 link.");
      updateChapter();
    }
  });

  // Native controls are available as soon as the local seekable source has
  // metadata. With JavaScript disabled, the original HTML player still works.
  player.controls = false;
  message("Video will prepare when it comes into view.");
  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting)) {
        observer.disconnect();
        prepare();
      }
    }, {rootMargin: "400px"});
    observer.observe(player);
  } else {
    prepare();
  }
  window.addEventListener("pagehide", event => {
    if (!event.persisted && objectURL) URL.revokeObjectURL(objectURL);
  });
  updateChapter();
})();
