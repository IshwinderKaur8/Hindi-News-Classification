(() => {
  "use strict";
  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const screens = [
    {stem: "01_application_overview", ext: "webp", title: "Application overview", alt: "Classification form and initial prediction panel in the local Streamlit application", caption: "Classification form, model selection, comparison controls, and prediction panel."},
    {stem: "02_model_evaluation", ext: "webp", title: "Model evaluation", alt: "Actual model evaluation with SVM and DNN test and validation metrics and a 25-candidate comparison", caption: "Frozen independent-test results, filters and comparison table for the 25 recorded candidates."},
    {stem: "03_per-category_evaluation", ext: "webp", title: "Per-category evaluation", alt: "Linear SVM's 11-class confusion matrix in the local application", caption: "Per-category evaluation and confusion matrix for the Linear SVM."},
    {stem: "04_deployment_details", ext: "webp", title: "Deployment details", alt: "Data partitions, default classifier configuration and model integrity verification in the local application", caption: "Dataset sizes, classifier representation, inference pipeline and artifact integrity, including the recorded runtime-version notice."},
    {stem: "05_linear_svm_example_classification", ext: "webp", title: "Linear SVM inference", alt: "Linear SVM predicts sports for the original Hindi cricket sample, with a decision margin of 0.424", caption: "Actual sports example prediction, signed SVM decision margin and local inference timing."},
    {stem: "06_dnn_model_example_classification", ext: "png", title: "DNN inference", alt: "Scratch DNN predicts education for the original Hindi university sample with a softmax probability of 96.54 percent", caption: "Actual education example prediction and DNN softmax probability. The output is not calibrated confidence."},
    {stem: "07_dnn_model_example_prediction_analysis", ext: "png", title: "Prediction analysis", alt: "DNN category probabilities and word-removal sensitivity explanation for the education example", caption: "Category probability distribution and word-level perturbation explanation."}
  ];
  const capturedExamples = {
    svm: {
      text: "भारतीय क्रिकेट टीम ने शानदार बल्लेबाजी और गेंदबाजी के प्रदर्शन से अंतरराष्ट्रीय मुकाबले में जीत दर्ज की। टीम के कप्तान ने खिलाड़ियों की मेहनत की सराहना की।",
      words: 27, name: "Linear SVM", category: "खेल · Sports", scoreLabel: "Decision margin", score: "0.424", time: "4.8",
      note: "Signed SVM decision margin, not a probability. Timing is from the captured local run, not a standardized latency benchmark.",
      screenIndex: 4, explanation: false
    },
    dnn: {
      text: "विश्वविद्यालय ने विद्यार्थियों के लिए नए कंप्यूटर विज्ञान पाठ्यक्रम की घोषणा की है, जिसमें मशीन लर्निंग और डेटा विज्ञान के व्यावहारिक प्रशिक्षण पर जोर दिया जाएगा।",
      words: 26, name: "Scratch NumPy DNN", category: "शिक्षा · Education", scoreLabel: "Softmax probability", score: "96.54%", time: "35.6",
      note: "Softmax probabilities sum to 1 but are not necessarily calibrated confidence. Timing is from the captured local run, not a standardized latency benchmark.",
      screenIndex: 5, explanation: true
    }
  };

  // Both formats are supported because the repository may contain the original PNGs
  // or the WebP attachments. Never insert generated or invented screenshot images.
  const screenshotPaths = screen => [
    "screenshots/" + screen.stem + "." + screen.ext,
    "screenshots/" + screen.stem + "." + (screen.ext === "webp" ? "png" : "webp")
  ];
  const screenshotFor = stem => screens.find(screen => screen.stem === stem);
  const installedImagePaths = new Map();
  const imageStates = new WeakMap();
  function setImage(img, screen, onReady = () => {}, onFailure = () => {}) {
    const previous = imageStates.get(img);
    if (previous) previous.cancel();
    const paths = screenshotPaths(screen);
    if (installedImagePaths.has(screen.stem)) {
      const found = installedImagePaths.get(screen.stem);
      paths.splice(0, paths.length, found, ...paths.filter(path => path !== found));
    }
    const parent = img.parentElement;
    const missing = parent.querySelector(".image-missing");
    if (missing) missing.remove();
    img.hidden = false;
    img.alt = screen.alt;
    let index = 0;
    let cancelled = false;
    function clean() {
      img.removeEventListener("load", loaded);
      img.removeEventListener("error", failed);
    }
    function loaded() {
      if (cancelled || !img.naturalWidth) return;
      clean();
      installedImagePaths.set(screen.stem, paths[index]);
      onReady(paths[index]);
    }
    function failed() {
      if (cancelled) return;
      index += 1;
      if (index < paths.length) {
        img.src = paths[index];
      } else {
        clean();
        img.hidden = true;
        const notice = document.createElement("span");
        notice.className = "image-missing";
        notice.textContent = "Screenshot unavailable. Check the repository's docs/screenshots folder.";
        parent.appendChild(notice);
        onFailure();
      }
    }
    imageStates.set(img, {cancel() { cancelled = true; clean(); }});
    img.addEventListener("load", loaded);
    img.addEventListener("error", failed);
    if (img.getAttribute("src") !== paths[index]) img.src = paths[index];
    else if (img.complete) {
      if (img.naturalWidth) loaded();
      else failed();
    }
  }

  // Desktop/mobile navigation and meaningful active-section state.
  const menu = $(".nav-toggle");
  const nav = $("#main-nav");
  function closeNav() {
    menu.setAttribute("aria-expanded", "false");
    nav.classList.remove("open");
  }
  menu.addEventListener("click", () => {
    const open = menu.getAttribute("aria-expanded") === "true";
    menu.setAttribute("aria-expanded", String(!open));
    nav.classList.toggle("open", !open);
  });
  $$("#main-nav a").forEach(link => link.addEventListener("click", closeNav));
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && menu.getAttribute("aria-expanded") === "true") {
      closeNav();
      menu.focus();
    }
  });
  let scrollRequested = false;
  const navLinks = $$("#main-nav a");
  const navSections = navLinks.map(link => document.querySelector(link.getAttribute("href")));
  function updateNav() {
    let selected = 0;
    navSections.forEach((section, index) => {
      if (section && section.getBoundingClientRect().top <= 145) selected = index;
    });
    navLinks.forEach((link, index) => {
      link.classList.toggle("active", index === selected);
      if (index === selected) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });
    scrollRequested = false;
  }
  window.addEventListener("scroll", () => {
    if (!scrollRequested) {
      scrollRequested = true;
      requestAnimationFrame(updateNav);
    }
  }, {passive: true});
  updateNav();

  // Recorded outcomes only. No model calls or editable input.
  let selectedExample = "svm";
  function chooseExample(key) {
    const example = capturedExamples[key];
    if (!example) return;
    selectedExample = key;
    $$(".example-button").forEach(button => {
      const selected = button.dataset.example === key;
      button.classList.toggle("active", selected);
      button.setAttribute("aria-pressed", String(selected));
    });
    $("#sample-text").textContent = example.text;
    $("#sample-meta").textContent = example.words + " normalized words";
    $("#model-kind").textContent = example.name;
    $("#prediction-title").textContent = example.category;
    $("#score-label").textContent = example.scoreLabel;
    $("#prediction-score").textContent = example.score;
    const timing = $("#prediction-time");
    timing.replaceChildren(document.createTextNode(example.time + " "));
    const unit = document.createElement("small");
    unit.textContent = "ms";
    timing.appendChild(unit);
    $("#score-note").textContent = example.note;
    $("#explanation-panel").hidden = !example.explanation;
    const screenshot = screens[example.screenIndex];
    $("#demo-evidence").dataset.image = screenshot.stem;
    $("#demo-evidence").dataset.caption = screenshot.caption;
  }
  $$(".example-button").forEach(button => button.addEventListener("click", () => chooseExample(button.dataset.example)));

  let toastTimeout;
  function toast(message) {
    const el = $("#toast");
    el.textContent = message;
    el.hidden = false;
    clearTimeout(toastTimeout);
    toastTimeout = setTimeout(() => { el.hidden = true; }, 2500);
  }
  $("#copy-example").addEventListener("click", async () => {
    const value = capturedExamples[selectedExample].text;
    try {
      if (navigator.clipboard && window.isSecureContext) await navigator.clipboard.writeText(value);
      else {
        const field = document.createElement("textarea");
        field.value = value;
        field.setAttribute("readonly", "");
        field.style.position = "fixed";
        field.style.opacity = "0";
        document.body.appendChild(field);
        field.select();
        const success = document.execCommand("copy");
        field.remove();
        if (!success) throw new Error("Clipboard unavailable");
      }
      toast("Example text copied.");
    } catch {
      toast("Clipboard unavailable. Select the article text to copy it manually.");
    }
  });

  // The only displayed metrics are derived from the supplied aggregate summary.
  const metricNames = {testMacroF1:"test Macro-F1",testAccuracy:"test accuracy",validationMacroF1:"validation Macro-F1"};
  const chartData = window.HINDI_NEWS_DATA?.models;
  function setMetric(metric) {
    if (!chartData || chartData.length !== 2 || !metricNames[metric]) return;
    const [ml, dnn] = chartData.map(model => model[metric]);
    if (![ml, dnn].every(value => Number.isFinite(value) && value >= 0 && value <= 1)) return;
    $$(".metric-switch button").forEach(button => {
      const chosen = button.dataset.metric === metric;
      button.classList.toggle("active", chosen);
      button.setAttribute("aria-pressed", String(chosen));
    });
    const percent = value => (value * 100).toFixed(2) + "%";
    $("#svm-value").textContent = percent(ml);
    $("#dnn-value").textContent = percent(dnn);
    $("#svm-bar").style.width = percent(ml);
    $("#dnn-bar").style.width = percent(dnn);
    const strong = document.createElement("strong");
    const difference = (ml - dnn) * 100;
    strong.textContent = (difference >= 0 ? "+" : "−") + Math.abs(difference).toFixed(2) + " percentage points";
    $("#chart-context").replaceChildren(strong, document.createTextNode(" in " + metricNames[metric] + " for Linear SVM."));
  }
  $$(".metric-switch button").forEach(button => button.addEventListener("click", () => setMetric(button.dataset.metric)));
  setMetric("testMacroF1");

  // Gallery has seven real screens. An accessible dialog enlarges screenshots.
  setImage($(".hero-image img"), screens[4]);
  setImage($("#gallery-image"), screens[0]);
  let currentScreen = 0;
  function chooseScreen(index) {
    const screen = screens[index];
    if (!screen) return;
    currentScreen = index;
    $$(".gallery-button").forEach((button, i) => {
      button.classList.toggle("active", i === index);
      button.setAttribute("aria-pressed", String(i === index));
    });
    $("#gallery-title").textContent = screen.title;
    $("#gallery-caption").textContent = screen.caption;
    for (const button of [$("#gallery-enlarge"), $("#gallery-image-button")]) {
      button.dataset.image = screen.stem;
      button.dataset.caption = screen.caption;
    }
    setImage($("#gallery-image"), screen);
  }
  $$(".gallery-button").forEach(button => button.addEventListener("click", () => chooseScreen(Number(button.dataset.screen))));
  const dialog = $("#image-dialog");
  const dialogImage = $("#dialog-image");
  const openLink = $("#dialog-open");
  let opener = null;
  function openScreenshot(button) {
    const screen = screenshotFor(button.dataset.image);
    if (!screen) return;
    opener = button;
    $("#image-dialog-title").textContent = screen.title;
    $("#dialog-caption").textContent = button.dataset.caption || screen.caption;
    openLink.hidden = true;
    openLink.removeAttribute("href");
    setImage(dialogImage, screen, path => {
      openLink.href = path;
      openLink.hidden = false;
    }, () => { openLink.hidden = true; });
    if (typeof dialog.showModal === "function") dialog.showModal();
    else dialog.setAttribute("open", "");
    $(".dialog-close").focus();
  }
  $$("[data-image]").forEach(button => button.addEventListener("click", () => openScreenshot(button)));
  $(".dialog-close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", event => {
    if (event.target === dialog) {
      const rect = dialog.getBoundingClientRect();
      if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
    }
  });
  dialog.addEventListener("close", () => { if (opener) opener.focus(); });
})();
