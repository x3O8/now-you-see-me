"use strict";

(function () {
  const MAX_ENROL_FILES = 5;
  const MAX_NAME_LEN = 80;

  let selectedEnrolFiles = [];
  let enrolObjectUrls = [];
  let probeObjectUrl = null;
  let lastIdentifyFile = null;

  const healthBadge = document.getElementById("healthBadge");
  const metaModel = document.getElementById("metaModel");
  const metaTau = document.getElementById("metaTau");
  const metaTargets = document.getElementById("metaTargets");
  const metaImages = document.getElementById("metaImages");
  const refreshHealthBtn = document.getElementById("refreshHealthBtn");

  const enrolForm = document.getElementById("enrolForm");
  const targetNameInput = document.getElementById("targetName");
  const nameCounter = document.getElementById("nameCounter");
  const enrolFilesInput = document.getElementById("enrolFiles");
  const enrolCounter = document.getElementById("enrolCounter");
  const enrolPreviews = document.getElementById("enrolPreviews");
  const enrolSubmitBtn = document.getElementById("enrolSubmitBtn");
  const enrolClearBtn = document.getElementById("enrolClearBtn");
  const enrolFeedback = document.getElementById("enrolFeedback");

  const identifyForm = document.getElementById("identifyForm");
  const probeFileInput = document.getElementById("probeFile");
  const probeCounter = document.getElementById("probeCounter");
  const probePreviewWrap = document.getElementById("probePreviewWrap");
  const probeInputImg = document.getElementById("probeInputImg");
  const probeInputMeta = document.getElementById("probeInputMeta");
  const identifySubmitBtn = document.getElementById("identifySubmitBtn");
  const identifyClearBtn = document.getElementById("identifyClearBtn");
  const identifyFeedback = document.getElementById("identifyFeedback");

  const resultsSection = document.getElementById("resultsSection");
  const verdictBadge = document.getElementById("verdictBadge");
  const resultsHeading = document.getElementById("resultsHeading");
  const verdictDetail = document.getElementById("verdictDetail");
  const resScore = document.getElementById("resScore");
  const resDistance = document.getElementById("resDistance");
  const resLimit = document.getElementById("resLimit");
  const resReqId = document.getElementById("resReqId");
  const resProbeImg = document.getElementById("resProbeImg");
  const resProbeName = document.getElementById("resProbeName");
  const candidatesHeading = document.getElementById("candidatesHeading");
  const candidatesGrid = document.getElementById("candidatesGrid");

  function fmt(num, digits) {
    if (num === null || num === undefined || Number.isNaN(Number(num))) {
      return "—";
    }
    return Number(num).toFixed(digits);
  }

  function clearFeedback(el) {
    el.className = "feedback hidden";
    el.textContent = "";
  }

  function showFeedback(el, kind, message, reqId, retryFn) {
    el.className = "feedback " + kind;
    el.textContent = "";
    const msgNode = document.createElement("div");
    msgNode.textContent = message;
    el.appendChild(msgNode);

    if (reqId) {
      const idNode = document.createElement("div");
      idNode.className = "micro-help mono";
      idNode.textContent = "Request ID: " + reqId;
      el.appendChild(idNode);
    }

    if (retryFn) {
      const wrap = document.createElement("div");
      wrap.className = "feedback-actions";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-quiet";
      btn.textContent = "Retry";
      btn.addEventListener("click", retryFn);
      wrap.appendChild(btn);
      el.appendChild(wrap);
    }
  }

  async function parseError(resp) {
    const headerId = resp.headers.get("X-Request-ID") || "";
    try {
      const data = await resp.json();
      return {
        message: data.message || ("HTTP " + resp.status),
        code: data.error_code || "error",
        reqId: data.request_id || headerId,
      };
    } catch (_) {
      return {
        message: "Request failed with HTTP " + resp.status,
        code: "http_" + resp.status,
        reqId: headerId,
      };
    }
  }

  async function refreshHealth() {
    healthBadge.className = "status-pill status-pending";
    healthBadge.textContent = "STATUS: CHECKING";
    try {
      const resp = await fetch("/health", { cache: "no-store" });
      if (!resp.ok) {
        const err = await parseError(resp);
        healthBadge.className = "status-pill status-err";
        healthBadge.textContent = "STATUS: UNAVAILABLE";
        metaModel.textContent = "—";
        metaTau.textContent = "—";
        metaTargets.textContent = "—";
        metaImages.textContent = "—";
        return;
      }
      const data = await resp.json();
      healthBadge.className = "status-pill status-ok";
      healthBadge.textContent = "STATUS: READY";
      metaModel.textContent = data.model_version;
      metaTau.textContent = fmt(data.distance_limit, 4);
      metaTargets.textContent = String(data.target_count);
      metaImages.textContent = String(data.image_count);
    } catch (_) {
      healthBadge.className = "status-pill status-err";
      healthBadge.textContent = "STATUS: OFFLINE";
    }
  }

  function revokeEnrolUrls() {
    enrolObjectUrls.forEach(function (u) {
      URL.revokeObjectURL(u);
    });
    enrolObjectUrls = [];
  }

  function renderEnrolPreviews() {
    revokeEnrolUrls();
    enrolPreviews.textContent = "";
    enrolCounter.textContent = selectedEnrolFiles.length + " / " + MAX_ENROL_FILES;
    selectedEnrolFiles.forEach(function (file, index) {
      const url = URL.createObjectURL(file);
      enrolObjectUrls.push(url);

      const box = document.createElement("div");
      box.className = "preview-item";

      const img = document.createElement("img");
      img.src = url;
      img.alt = "Enrolment preview " + (index + 1);

      const rm = document.createElement("button");
      rm.type = "button";
      rm.className = "remove-btn";
      rm.setAttribute("aria-label", "Remove " + file.name);
      rm.textContent = "×";
      rm.addEventListener("click", function () {
        selectedEnrolFiles.splice(index, 1);
        renderEnrolPreviews();
      });

      const label = document.createElement("span");
      label.textContent = file.name;

      box.appendChild(img);
      box.appendChild(rm);
      box.appendChild(label);
      enrolPreviews.appendChild(box);
    });
  }

  targetNameInput.addEventListener("input", function () {
    nameCounter.textContent = targetNameInput.value.length + " / " + MAX_NAME_LEN;
  });

  enrolFilesInput.addEventListener("change", function () {
    clearFeedback(enrolFeedback);
    const incoming = Array.from(enrolFilesInput.files || []);
    if (selectedEnrolFiles.length + incoming.length > MAX_ENROL_FILES) {
      enrolFilesInput.value = "";
      showFeedback(enrolFeedback, "err", "Select up to 5 photos in total. No new photos added.", "", null);
      return;
    }
    selectedEnrolFiles = selectedEnrolFiles.concat(incoming);
    enrolFilesInput.value = "";
    renderEnrolPreviews();
  });

  enrolClearBtn.addEventListener("click", function () {
    targetNameInput.value = "";
    nameCounter.textContent = "0 / " + MAX_NAME_LEN;
    selectedEnrolFiles = [];
    enrolFilesInput.value = "";
    renderEnrolPreviews();
    clearFeedback(enrolFeedback);
  });

  async function submitEnrol() {
    clearFeedback(enrolFeedback);
    const name = targetNameInput.value.trim();
    if (!name) {
      showFeedback(enrolFeedback, "err", "Enter a display name (1–80 characters).", "", null);
      targetNameInput.focus();
      return;
    }
    if (selectedEnrolFiles.length < 1 || selectedEnrolFiles.length > MAX_ENROL_FILES) {
      showFeedback(enrolFeedback, "err", "Select between 1 and 5 photos.", "", null);
      return;
    }

    const fd = new FormData();
    fd.append("name", name);
    selectedEnrolFiles.forEach(function (f) {
      fd.append("images", f, f.name);
    });

    enrolSubmitBtn.disabled = true;
    enrolSubmitBtn.textContent = "Enrolling…";
    try {
      const resp = await fetch("/targets", { method: "POST", body: fd });
      const reqId = resp.headers.get("X-Request-ID") || "";
      if (!resp.ok) {
        const err = await parseError(resp);
        const canRetry = resp.status >= 500 || resp.status === 429;
        showFeedback(
          enrolFeedback,
          "err",
          err.message,
          err.reqId,
          canRetry ? submitEnrol : null
        );
        return;
      }
      const data = await resp.json();
      showFeedback(
        enrolFeedback,
        "ok",
        "Enrolled \"" + data.name + "\" (" + data.image_count + " photo(s)).",
        reqId,
        null
      );
      targetNameInput.value = "";
      nameCounter.textContent = "0 / " + MAX_NAME_LEN;
      selectedEnrolFiles = [];
      renderEnrolPreviews();
      await refreshHealth();
    } catch (_) {
      showFeedback(
        enrolFeedback,
        "err",
        "Network error while enrolling target.",
        "",
        submitEnrol
      );
    } finally {
      enrolSubmitBtn.disabled = false;
      enrolSubmitBtn.textContent = "Enrol target";
    }
  }

  enrolForm.addEventListener("submit", function (e) {
    e.preventDefault();
    submitEnrol();
  });

  function updateProbePreview() {
    if (probeObjectUrl) {
      URL.revokeObjectURL(probeObjectUrl);
      probeObjectUrl = null;
    }
    if (!lastIdentifyFile) {
      probeCounter.textContent = "0 / 1";
      probePreviewWrap.classList.add("hidden");
      return;
    }
    probeCounter.textContent = "1 / 1";
    probeObjectUrl = URL.createObjectURL(lastIdentifyFile);
    probeInputImg.src = probeObjectUrl;
    const kb = Math.round(lastIdentifyFile.size / 1024);
    probeInputMeta.textContent = lastIdentifyFile.name + " (" + kb + " KiB)";
    probePreviewWrap.classList.remove("hidden");
  }

  probeFileInput.addEventListener("change", function () {
    clearFeedback(identifyFeedback);
    resultsSection.classList.add("hidden");
    lastIdentifyFile = probeFileInput.files && probeFileInput.files[0] ? probeFileInput.files[0] : null;
    updateProbePreview();
  });

  identifyClearBtn.addEventListener("click", function () {
    lastIdentifyFile = null;
    probeFileInput.value = "";
    updateProbePreview();
    clearFeedback(identifyFeedback);
    resultsSection.classList.add("hidden");
  });

  function renderResults(data, reqId, probeUrl, probeFilename) {
    resultsSection.classList.remove("hidden");
    const isMatch = data.decision === "match" && data.match !== null;

    verdictBadge.className = "verdict-badge " + (isMatch ? "match" : "new");
    verdictBadge.textContent = isMatch ? "MATCH" : "NEW";

    if (isMatch) {
      resultsHeading.textContent = "Matched: " + data.match.name;
      verdictDetail.textContent =
        "Top candidate met the decision limit (d <= tau).";
      candidatesHeading.textContent = "Top " + data.nearest.length + " ranked target(s)";
    } else if (!data.nearest || data.nearest.length === 0) {
      resultsHeading.textContent = "New — gallery is empty";
      verdictDetail.textContent = data.message || "Enrol at least one target to begin matching.";
      candidatesHeading.textContent = "Closest alternatives";
    } else {
      resultsHeading.textContent = "New — no accepted match";
      verdictDetail.textContent =
        "Closest candidate exceeded the distance limit (d > tau). It was not enrolled automatically.";
      candidatesHeading.textContent = "Closest alternatives";
    }

    resScore.textContent = fmt(data.score, 4);
    resDistance.textContent = fmt(data.distance, 4);
    resLimit.textContent = fmt(data.distance_limit, 4);
    resReqId.textContent = reqId || "—";

    resProbeImg.src = probeUrl;
    resProbeName.textContent = probeFilename;

    candidatesGrid.textContent = "";
    if (!data.nearest || data.nearest.length === 0) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.textContent = "No enrolled targets available for comparison yet.";
      candidatesGrid.appendChild(empty);
      return;
    }

    data.nearest.forEach(function (item, idx) {
      const card = document.createElement("article");
      card.className = "candidate-card" + (isMatch && idx === 0 ? " accepted" : "");

      const tag = document.createElement("div");
      tag.className = "card-tag";
      const rankSpan = document.createElement("span");
      rankSpan.textContent = "#" + (idx + 1);
      const stateSpan = document.createElement("span");
      stateSpan.textContent = isMatch && idx === 0 ? "ACCEPTED" : (isMatch ? "ALT" : "BELOW LIMIT");
      if (!isMatch) {
        stateSpan.textContent = "NOT MATCH";
      }
      tag.appendChild(rankSpan);
      tag.appendChild(stateSpan);

      const frame = document.createElement("div");
      frame.className = "img-frame";
      const img = document.createElement("img");
      img.src = item.thumbnail_url;
      img.alt = "Exemplar for " + item.name;
      frame.appendChild(img);

      const body = document.createElement("div");
      body.className = "card-body";
      const nameEl = document.createElement("strong");
      nameEl.textContent = item.name;
      const scoreEl = document.createElement("span");
      scoreEl.textContent = "Score: " + fmt(item.score, 4);
      const distEl = document.createElement("span");
      distEl.className = "micro-help";
      distEl.textContent = "Distance: " + fmt(item.distance, 4);

      body.appendChild(nameEl);
      body.appendChild(scoreEl);
      body.appendChild(distEl);

      card.appendChild(tag);
      card.appendChild(frame);
      card.appendChild(body);
      candidatesGrid.appendChild(card);
    });
  }

  async function submitIdentify() {
    clearFeedback(identifyFeedback);
    if (!lastIdentifyFile) {
      showFeedback(identifyFeedback, "err", "Choose a single probe image first.", "", null);
      return;
    }

    const fd = new FormData();
    fd.append("image", lastIdentifyFile, lastIdentifyFile.name);

    // Keep the result paired with the uploaded photo until this request settles.
    resultsSection.classList.add("hidden");
    identifyClearBtn.disabled = true;
    probeFileInput.disabled = true;
    identifySubmitBtn.disabled = true;
    identifySubmitBtn.textContent = "Searching…";
    try {
      const resp = await fetch("/identify", { method: "POST", body: fd });
      const reqId = resp.headers.get("X-Request-ID") || "";
      if (!resp.ok) {
        const err = await parseError(resp);
        const canRetry = resp.status >= 500 || resp.status === 429;
        showFeedback(
          identifyFeedback,
          "err",
          err.message,
          err.reqId,
          canRetry ? submitIdentify : null
        );
        return;
      }
      const data = await resp.json();
      renderResults(data, reqId, probeObjectUrl, lastIdentifyFile.name);
      showFeedback(
        identifyFeedback,
        "ok",
        "Decision: " + data.decision.toUpperCase(),
        reqId,
        null
      );
    } catch (_) {
      showFeedback(
        identifyFeedback,
        "err",
        "Network error while identifying image.",
        "",
        submitIdentify
      );
    } finally {
      identifyClearBtn.disabled = false;
      probeFileInput.disabled = false;
      identifySubmitBtn.disabled = false;
      identifySubmitBtn.textContent = "Identify";
    }
  }

  identifyForm.addEventListener("submit", function (e) {
    e.preventDefault();
    submitIdentify();
  });

  refreshHealthBtn.addEventListener("click", refreshHealth);
  refreshHealth();
})();
