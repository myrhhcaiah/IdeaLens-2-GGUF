/* IdeaLens 2 Mini local UI */
(function () {
  "use strict";

  const MODES = ["catch_more", "default", "cautious"];
  const DEFAULT_CUTOFFS = {
    ideas: { catch_more: 0.8, default: 0.85, cautious: 0.95 },
    prose: { catch_more: 0.8, default: 0.85, cautious: 0.95 },
  };
  const FAVICON_NORMAL =
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Ccircle cx='16' cy='16' r='13' fill='%232f6feb'/%3E%3Ccircle cx='16' cy='16' r='5' fill='white'/%3E%3C/svg%3E";
  const FAVICON_ALERT =
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Ccircle cx='16' cy='16' r='13' fill='%23d64545'/%3E%3Ccircle cx='16' cy='16' r='5' fill='white'/%3E%3C/svg%3E";

  const els = {
    favicon: document.getElementById("favicon"),
    serverStatus: document.getElementById("server-status"),
    serverStatusText: document.getElementById("server-status-text"),
    btnRetryServer: document.getElementById("btn-retry-server"),
    modeWrap: document.getElementById("mode-wrap"),
    modeSelect: document.getElementById("mode-select"),
    btnNewText: document.getElementById("btn-new-text"),
    btnEditText: document.getElementById("btn-edit-text"),
    btnBackResult: document.getElementById("btn-back-result"),
    inputView: document.getElementById("input-view"),
    resultView: document.getElementById("result-view"),
    textInput: document.getElementById("text-input"),
    wordCount: document.getElementById("word-count"),
    charCount: document.getElementById("char-count"),
    contextNote: document.getElementById("context-note"),
    explainCheckbox: document.getElementById("explain-checkbox"),
    btnClear: document.getElementById("btn-clear"),
    btnScore: document.getElementById("btn-score"),
    inputError: document.getElementById("input-error"),
    scoreCards: document.getElementById("score-cards"),
    cardIdeas: document.getElementById("card-ideas"),
    cardProse: document.getElementById("card-prose"),
    ideasVerdict: document.getElementById("ideas-verdict"),
    proseVerdict: document.getElementById("prose-verdict"),
    ideasPct: document.getElementById("ideas-pct"),
    prosePct: document.getElementById("prose-pct"),
    ideasProb: document.getElementById("ideas-prob"),
    proseProb: document.getElementById("prose-prob"),
    ideasFlags: document.getElementById("ideas-flags"),
    proseFlags: document.getElementById("prose-flags"),
    resultMeta: document.getElementById("result-meta"),
    timingLine: document.getElementById("timing-line"),
    resultTextMeta: document.getElementById("result-text-meta"),
    progressPanel: document.getElementById("progress-panel"),
    progressStage: document.getElementById("progress-stage"),
    progressElapsed: document.getElementById("progress-elapsed"),
    resultError: document.getElementById("result-error"),
    resultErrorText: document.getElementById("result-error-text"),
    btnRetryScore: document.getElementById("btn-retry-score"),
    explainPrompt: document.getElementById("explain-prompt"),
    explainPromptText: document.getElementById("explain-prompt-text"),
    btnGenerateExplain: document.getElementById("btn-generate-explain"),
    resultTabsWrap: document.getElementById("result-tabs-wrap"),
    tabButtons: Array.from(document.querySelectorAll(".tab-btn")),
    panelAnnotated: document.getElementById("panel-annotated"),
    panelRaw: document.getElementById("panel-raw"),
    panelPlain: document.getElementById("panel-plain"),
    annotatedControls: document.getElementById("annotated-controls"),
    annotatedEmpty: document.getElementById("annotated-empty"),
    annotatedLayout: document.getElementById("annotated-layout"),
    annotatedText: document.getElementById("annotated-text"),
    evidenceIdeas: document.getElementById("evidence-ideas"),
    evidenceProse: document.getElementById("evidence-prose"),
    toggleIdeas: document.getElementById("toggle-ideas"),
    toggleProse: document.getElementById("toggle-prose"),
    rawJson: document.getElementById("raw-json"),
    plainText: document.getElementById("plain-text"),
    liveRegion: document.getElementById("live-region"),
  };

  const state = {
    server: { status: "checking", ready: false, contextSize: null, modelError: null },
    modes: MODES.slice(),
    cutoffs: JSON.parse(JSON.stringify(DEFAULT_CUTOFFS)),
    mode: "default",
    view: "input",
    result: null,
    previousResult: null,
    activeTab: "annotated",
    hideIdeas: false,
    hideProse: false,
    busy: false,
    runId: 0,
    abortController: null,
    timerId: null,
    attention: false,
    selectedItemId: null,
    statusInFlight: false,
    annData: null,
  };

  function announce(message) {
    els.liveRegion.textContent = "";
    window.setTimeout(() => {
      els.liveRegion.textContent = message;
    }, 25);
  }

  function countWords(text) {
    const trimmed = text.trim();
    return trimmed ? trimmed.split(/\s+/).length : 0;
  }

  function formatNumber(n) {
    return Number(n).toLocaleString();
  }

  function getCutoffs(axis) {
    return (state.cutoffs && state.cutoffs[axis]) || DEFAULT_CUTOFFS[axis];
  }

  function applyModeToScore(score, mode) {
    if (!score) return;
    for (const axis of ["ideas", "prose"]) {
      if (!score[axis]) continue;
      const cuts = getCutoffs(axis);
      const flags = {};
      for (const m of MODES) {
        flags[m] = score[axis].p_ai >= (cuts[m] ?? score[axis].cutoff ?? 0.85);
      }
      score[axis].flags = flags;
      const chosen = cuts[mode] ?? score[axis].cutoff ?? 0.85;
      score[axis].cutoff = chosen;
      score[axis].ai = score[axis].p_ai >= chosen;
    }
  }

  function setMode(mode) {
    if (!MODES.includes(mode)) return;
    state.mode = mode;
    els.modeSelect.value = mode;
    if (state.result && state.result.score) {
      applyModeToScore(state.result.score, mode);
      renderScoreCards();
      renderRawAndPlain();
      announce("Decision mode: " + mode);
    }
  }

  function resetAttention() {
    state.attention = false;
    document.title = "IdeaLens 2";
    els.favicon.href = FAVICON_NORMAL;
  }

  function notifyAttention(title, isError) {
    if (!document.hidden) {
      resetAttention();
      return;
    }
    state.attention = true;
    document.title = title;
    els.favicon.href = FAVICON_ALERT;
  }

  function showInputError(message) {
    els.inputError.textContent = message;
    els.inputError.classList.remove("hidden");
  }

  function hideInputError() {
    els.inputError.classList.add("hidden");
    els.inputError.textContent = "";
  }

  function updateCounts() {
    const value = els.textInput.value;
    const words = countWords(value);
    const chars = value.length;
    els.wordCount.textContent = `${formatNumber(words)} ${words === 1 ? "word" : "words"}`;
    els.charCount.textContent = `${formatNumber(chars)} ${chars === 1 ? "character" : "characters"}`;
    els.contextNote.classList.remove("context-warn");
    if (state.server.ready && state.server.contextSize) {
      const ctx = state.server.contextSize;
      if (words > 0 && words > Math.floor(ctx * 0.45)) {
        els.contextNote.textContent =
          `Very long text may exceed the server context (${formatNumber(ctx)} tokens).`;
        els.contextNote.classList.add("context-warn");
      } else {
        els.contextNote.textContent = `Server context: ${formatNumber(ctx)} tokens`;
      }
    } else {
      els.contextNote.textContent = "";
    }
  }

  function renderStatus() {
    const s = state.server;
    els.serverStatus.classList.remove("status-checking", "status-pending", "status-ready", "status-offline");
    if (s.status === "ready") {
      els.serverStatus.classList.add("status-ready");
      els.serverStatusText.textContent = "Model ready";
      els.serverStatus.title = s.contextSize
        ? `Model server ready (${formatNumber(s.contextSize)} token context)`
        : "Model server ready";
      els.btnRetryServer.classList.add("hidden");
    } else if (s.status === "offline") {
      els.serverStatus.classList.add("status-offline");
      els.serverStatusText.textContent = "Model offline";
      els.serverStatus.title = s.modelError || "Model server is offline";
      els.btnRetryServer.classList.remove("hidden");
    } else {
      els.serverStatus.classList.add("status-checking");
      els.serverStatusText.textContent = "Checking model...";
      els.serverStatus.title = "Checking model server";
      els.btnRetryServer.classList.add("hidden");
    }
    els.btnScore.disabled = !s.ready;
    els.btnScore.title = s.ready ? "" : "Model server is offline. Run start-idealens.ps1.";
    els.modeWrap.classList.toggle("hidden", !state.modes.length);
    if (state.modes.length) {
      els.modeSelect.value = state.mode;
    }
    updateCounts();
  }

  async function refreshStatus() {
    if (state.statusInFlight) return;
    state.statusInFlight = true;
    try {
      const resp = await fetch("/api/status", { cache: "no-store" });
      if (!resp.ok) throw new Error(`Status request failed (HTTP ${resp.status})`);
      const data = await resp.json();
      state.server = {
        status: data.model_ready ? "ready" : "offline",
        ready: !!data.model_ready,
        contextSize: typeof data.context_size === "number" ? data.context_size : null,
        modelError: data.model_error || null,
      };
      if (data.cutoffs && Object.keys(data.cutoffs).length) {
        state.cutoffs = data.cutoffs;
      }
      if (Array.isArray(data.modes) && data.modes.length) {
        state.modes = data.modes.slice();
        if (!state.modes.includes(state.mode)) state.mode = state.modes[0];
      } else {
        state.modes = [];
      }
    } catch (err) {
      state.server = {
        status: "offline",
        ready: false,
        contextSize: null,
        modelError: err && err.message ? err.message : String(err),
      };
    } finally {
      state.statusInFlight = false;
      renderStatus();
    }
  }

  function renderTopbarButtons() {
    const inResult = state.view === "result";
    els.btnNewText.classList.toggle("hidden", !inResult);
    els.btnEditText.classList.toggle("hidden", !inResult);
    els.btnBackResult.classList.toggle("hidden", !(state.view === "input" && state.result));
  }

  function renderView() {
    els.inputView.classList.toggle("hidden", state.view !== "input");
    els.resultView.classList.toggle("hidden", state.view !== "result");
    renderTopbarButtons();
  }

  function renderScoreCards() {
    const result = state.result;
    if (!result || !result.score) {
      els.scoreCards.classList.add("hidden");
      els.resultMeta.classList.add("hidden");
      return;
    }
    els.scoreCards.classList.remove("hidden");
    els.resultMeta.classList.remove("hidden");
    for (const axis of ["ideas", "prose"]) {
      const entry = result.score[axis];
      const card = axis === "ideas" ? els.cardIdeas : els.cardProse;
      const verdict = axis === "ideas" ? els.ideasVerdict : els.proseVerdict;
      const pct = axis === "ideas" ? els.ideasPct : els.prosePct;
      const prob = axis === "ideas" ? els.ideasProb : els.proseProb;
      const flagWrap = axis === "ideas" ? els.ideasFlags : els.proseFlags;
      const isAi = !!entry.ai;
      card.classList.toggle("is-ai", isAi);
      card.classList.toggle("is-human", !isAi);
      verdict.classList.toggle("is-ai", isAi);
      verdict.classList.toggle("is-human", !isAi);
      verdict.textContent = isAi ? "AI-like" : "Human-like";
      pct.textContent = (entry.p_ai * 100).toFixed(1);
      prob.textContent =
        `p(AI) = ${entry.p_ai.toFixed(4)}  |  cutoff (${state.mode}) = ${Number(entry.cutoff).toFixed(2)}`;
      flagWrap.replaceChildren();
      for (const mode of state.modes.length ? state.modes : MODES) {
        const flags = entry.flags || {};
        const yes = mode === state.mode ? isAi : !!flags[mode];
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "flag-badge " + (yes ? "is-yes" : "is-no") + (mode === state.mode ? " selected" : "");
        btn.textContent = `${mode}: ${yes ? "AI" : "Human"}`;
        btn.title = `Switch decision mode to ${mode} (cutoff ${Number(getCutoffs(axis)[mode] ?? entry.cutoff).toFixed(2)})`;
        btn.addEventListener("click", () => setMode(mode));
        flagWrap.appendChild(btn);
      }
    }
    renderTiming();
  }

  function renderTiming() {
    const result = state.result;
    if (!result) return;
    const parts = [];
    if (typeof result.scoreTime === "number") parts.push(`Score: ${result.scoreTime.toFixed(1)}s`);
    if (typeof result.explainTime === "number") parts.push(`Explanation: ${result.explainTime.toFixed(1)}s`);
    if (typeof result.totalTime === "number") parts.push(`Total: ${result.totalTime.toFixed(1)}s`);
    els.timingLine.textContent = parts.join("  |  ");
    if (result.text) {
      const words = countWords(result.text);
      els.resultTextMeta.textContent =
        `${formatNumber(words)} ${words === 1 ? "word" : "words"}  |  ${formatNumber(result.text.length)} characters`;
    } else {
      els.resultTextMeta.textContent = "";
    }
  }

  function updateProgressElapsed() {
    const result = state.result;
    if (!result || !result.progressStartedAt) return;
    const elapsed = (performance.now() - result.progressStartedAt) / 1000;
    els.progressElapsed.textContent = `${elapsed.toFixed(1)}s`;
  }

  function startTimer() {
    stopTimer();
    updateProgressElapsed();
    state.timerId = window.setInterval(updateProgressElapsed, 100);
  }

  function stopTimer() {
    if (state.timerId !== null) {
      window.clearInterval(state.timerId);
      state.timerId = null;
    }
  }

  function renderProgress() {
    const result = state.result;
    const show = !!(result && state.busy && (result.status === "scoring" || result.status === "explaining"));
    els.progressPanel.classList.toggle("hidden", !show);
    if (!show) return;
    if (result.status === "explaining") {
      els.progressStage.textContent = "Generating explanation and evidence...";
    } else {
      els.progressStage.textContent = "Scoring ideas and prose...";
    }
    updateProgressElapsed();
  }

  function renderError() {
    const result = state.result;
    const show = !!(result && result.status === "error" && result.error);
    els.resultError.classList.toggle("hidden", !show);
    if (show) {
      els.resultErrorText.textContent = result.error;
    } else {
      els.resultErrorText.textContent = "";
    }
  }

  function renderExplainPrompt() {
    const result = state.result;
    const show = !!(result && result.score && !state.busy && !result.explanation);
    els.explainPrompt.classList.toggle("hidden", !show);
    if (!show) return;
    if (result.explanationError) {
      els.explainPromptText.textContent = "Explanation failed: " + result.explanationError;
      els.btnGenerateExplain.textContent = "Try explanation again";
    } else {
      els.explainPromptText.textContent = "Explanation was not generated for this text.";
      els.btnGenerateExplain.textContent = "Generate explanation";
    }
  }

  function renderRawAndPlain() {
    const result = state.result;
    if (!result) return;
    els.plainText.textContent = result.text || "";
    const raw = {};
    if (result.score) {
      raw.ideas = result.score.ideas;
      raw.prose = result.score.prose;
    }
    if (result.explanation) raw.explanation = result.explanation;
    els.rawJson.textContent = Object.keys(raw).length ? JSON.stringify(raw, null, 2) : "";
  }

  function renderTabs() {
    const result = state.result;
    const showTabs = !!(result && result.score);
    els.resultTabsWrap.classList.toggle("hidden", !showTabs);
    if (!showTabs) return;
    const panels = {
      annotated: els.panelAnnotated,
      raw: els.panelRaw,
      plain: els.panelPlain,
    };
    for (const btn of els.tabButtons) {
      const tab = btn.dataset.tab;
      const selected = tab === state.activeTab;
      btn.setAttribute("aria-selected", selected ? "true" : "false");
      btn.tabIndex = selected ? 0 : -1;
    }
    for (const [key, panel] of Object.entries(panels)) {
      panel.classList.toggle("hidden", key !== state.activeTab);
    }
  }

  function collectEvidence(text, explanation) {
    const items = [];
    const sections = (explanation && explanation.sections) || {};
    for (const axis of ["ideas", "prose"]) {
      const sec = sections[axis];
      if (!sec) continue;
      let rawItems = Array.isArray(sec.items) ? sec.items.slice() : [];
      if (!rawItems.length) {
        const flatQuotes = Array.isArray(sec.quotes)
          ? sec.quotes
              .map((q) => (typeof q === "string" ? q : q && q.text))
              .filter((q) => typeof q === "string" && q.length)
          : [];
        if (flatQuotes.length || sec.decisive) {
          rawItems = [{ label: "", strength: "", title: "", quotes: flatQuotes, why: "" }];
        }
      }
      rawItems.forEach((it, idx) => {
        const quotes = Array.isArray(it.quotes)
          ? it.quotes
              .map((q) => (typeof q === "string" ? q : q && q.text))
              .filter((q) => typeof q === "string" && q.length)
          : [];
        items.push({
          axis,
          itemId: `${axis}-${idx}`,
          label: String(it.label || "").toLowerCase(),
          strength: String(it.strength || "").toLowerCase(),
          title: String(it.title || ""),
          why: String(it.why || ""),
          quotes: quotes.map((q) => ({ text: q, inDoc: text.includes(q) })),
          decisive: String(sec.decisive || ""),
        });
      });
    }
    return items;
  }

  function buildHighlights(text, items) {
    const candidates = [];
    for (const item of items) {
      for (const quote of item.quotes) {
        if (!quote.inDoc || !quote.text) continue;
        let from = 0;
        let count = 0;
        while (count < 50) {
          const idx = text.indexOf(quote.text, from);
          if (idx === -1) break;
          candidates.push({
            start: idx,
            end: idx + quote.text.length,
            axis: item.axis,
            itemId: item.itemId,
          });
          from = idx + quote.text.length;
          count += 1;
        }
      }
    }
    candidates.sort((a, b) => (b.end - b.start) - (a.end - a.start) || a.start - b.start);
    const accepted = [];
    for (const c of candidates) {
      if (accepted.some((a) => c.start < a.end && c.end > a.start)) continue;
      accepted.push(c);
    }
    accepted.sort((a, b) => a.start - b.start);
    return accepted;
  }

  function clearSelection() {
    state.selectedItemId = null;
    els.annotatedText.querySelectorAll(".hl.active").forEach((el) => el.classList.remove("active"));
    document.querySelectorAll(".evidence-card.selected").forEach((el) => el.classList.remove("selected"));
  }

  function selectItem(itemId, source) {
    if (!itemId) return;
    state.selectedItemId = itemId;
    const spans = Array.from(els.annotatedText.querySelectorAll(".hl"));
    const matchingSpans = spans.filter((el) => el.dataset.itemId === itemId);
    spans.forEach((el) => el.classList.toggle("active", el.dataset.itemId === itemId));
    const cards = Array.from(document.querySelectorAll(".evidence-card"));
    const matchingCards = cards.filter((el) => el.dataset.itemId === itemId);
    cards.forEach((el) => el.classList.toggle("selected", el.dataset.itemId === itemId));
    if (source === "evidence" && matchingSpans.length) {
      matchingSpans[0].scrollIntoView({ behavior: "smooth", block: "center" });
      matchingSpans.forEach((el) => {
        el.classList.remove("flash");
        void el.offsetWidth;
        el.classList.add("flash");
        window.setTimeout(() => el.classList.remove("flash"), 1200);
      });
    } else if (source === "text" && matchingCards.length) {
      matchingCards[0].scrollIntoView({ behavior: "smooth", block: "nearest" });
      matchingCards.forEach((el) => {
        el.classList.remove("flash");
        void el.offsetWidth;
        el.classList.add("flash");
        window.setTimeout(() => el.classList.remove("flash"), 1200);
      });
    }
  }

  function renderAnnotatedText(text, highlights) {
    const container = els.annotatedText;
    container.replaceChildren();
    let pos = 0;
    highlights.forEach((occ) => {
      if (occ.start > pos) {
        container.appendChild(document.createTextNode(text.slice(pos, occ.start)));
      }
      const span = document.createElement("span");
      span.className = `hl hl-${occ.axis}`;
      span.dataset.itemId = occ.itemId;
      span.dataset.axis = occ.axis;
      span.tabIndex = 0;
      span.title = `Show ${occ.axis} evidence`;
      span.textContent = text.slice(occ.start, occ.end);
      span.addEventListener("click", () => selectItem(occ.itemId, "text"));
      span.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          selectItem(occ.itemId, "text");
        }
      });
      container.appendChild(span);
      pos = occ.end;
    });
    if (pos < text.length) {
      container.appendChild(document.createTextNode(text.slice(pos)));
    }
  }

  function renderEvidenceSection(axis, items, container) {
    container.replaceChildren();
    const heading = document.createElement("h3");
    const swatch = document.createElement("span");
    swatch.className = `axis-swatch ${axis}`;
    heading.appendChild(swatch);
    heading.appendChild(document.createTextNode(axis === "ideas" ? "Ideas" : "Prose"));
    container.appendChild(heading);

    const sectionItems = items.filter((it) => it.axis === axis);
    const decisive =
      sectionItems.length && sectionItems[0].decisive
        ? sectionItems[0].decisive
        : ((state.result.explanation.sections || {})[axis] || {}).decisive || "";
    if (decisive) {
      const box = document.createElement("div");
      box.className = "decisive-box";
      const label = document.createElement("strong");
      label.textContent = "Decisive factor";
      box.appendChild(label);
      box.appendChild(document.createTextNode(decisive));
      container.appendChild(box);
    }

    if (!sectionItems.length) {
      const empty = document.createElement("div");
      empty.className = "evidence-empty";
      empty.textContent = "No evidence items were parsed for this section.";
      container.appendChild(empty);
      return;
    }

    for (const item of sectionItems) {
      const card = document.createElement("div");
      card.className = "evidence-card";
      card.dataset.itemId = item.itemId;
      card.tabIndex = 0;

      const head = document.createElement("div");
      head.className = "evidence-card-head";
      if (item.label || item.strength) {
        const badge = document.createElement("span");
        let classes = "evidence-badge";
        if (item.label === "ai") classes += " badge-ai";
        if (item.label === "human") classes += " badge-human";
        badge.className = classes;
        const text = [item.label, item.strength ? `(${item.strength})` : ""].filter(Boolean).join(" ");
        badge.textContent = text;
        head.appendChild(badge);
      }
      card.appendChild(head);

      if (item.title) {
        const title = document.createElement("div");
        title.className = "evidence-title";
        title.textContent = item.title;
        card.appendChild(title);
      }

      if (item.quotes.length) {
        const quoteWrap = document.createElement("div");
        quoteWrap.className = "evidence-quotes";
        for (const quote of item.quotes) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "quote-btn" + (quote.inDoc ? "" : " missing");
          if (quote.inDoc) {
            btn.textContent = `"${quote.text}"`;
            btn.title = "Show this quote in the text";
            btn.addEventListener("click", (e) => {
              e.stopPropagation();
              selectItem(item.itemId, "evidence");
            });
          } else {
            btn.disabled = true;
            btn.textContent = `"${quote.text}"`;
            const tag = document.createElement("span");
            tag.className = "quote-missing-tag";
            tag.textContent = "not found verbatim";
            btn.appendChild(tag);
          }
          quoteWrap.appendChild(btn);
        }
        card.appendChild(quoteWrap);
      }

      if (item.why) {
        const why = document.createElement("p");
        why.className = "evidence-why";
        why.textContent = item.why;
        card.appendChild(why);
      }

      card.addEventListener("click", (e) => {
        if (e.target.closest("button")) return;
        selectItem(item.itemId, "evidence");
      });
      card.addEventListener("keydown", (e) => {
        if (e.target === card && (e.key === "Enter" || e.key === " ")) {
          e.preventDefault();
          selectItem(item.itemId, "evidence");
        }
      });
      container.appendChild(card);
    }
  }

  function renderAnnotated() {
    const result = state.result;
    const hasExplanation = !!(result && result.explanation);
    if (!hasExplanation) {
      els.annotatedControls.classList.add("hidden");
      els.annotatedLayout.classList.add("hidden");
      els.annotatedEmpty.classList.remove("hidden");
      if (!result) return;
      if (state.busy && result.status === "explaining") {
        els.annotatedEmpty.textContent = "Generating explanation and evidence...";
      } else if (result.explanationError) {
        els.annotatedEmpty.textContent = "Explanation failed: " + result.explanationError;
      } else if (result.status === "error") {
        els.annotatedEmpty.textContent = "No result is available.";
      } else if (result.score && !result.explainRequested) {
        els.annotatedEmpty.textContent =
          "Explanation was not generated. Use Generate explanation above, or edit the text and enable Include explanation.";
      } else {
        els.annotatedEmpty.textContent =
          "Run an explanation to see which parts of the text look like AI ideas or AI prose.";
      }
      return;
    }

    const sections = (result.explanation && result.explanation.sections) || {};
    const hasSections = Object.keys(sections).length > 0;
    if (!hasSections) {
      els.annotatedControls.classList.add("hidden");
      els.annotatedLayout.classList.add("hidden");
      els.annotatedEmpty.classList.remove("hidden");
      els.annotatedEmpty.textContent =
        "The model reply did not contain parseable IDEAS/PROSE sections. See Raw results for the raw reply.";
      return;
    }

    els.annotatedControls.classList.remove("hidden");
    els.annotatedEmpty.classList.add("hidden");
    els.annotatedLayout.classList.remove("hidden");
    els.annotatedLayout.classList.toggle("hide-ideas", !els.toggleIdeas.checked);
    els.annotatedLayout.classList.toggle("hide-prose", !els.toggleProse.checked);

    const items = collectEvidence(result.text, result.explanation);
    const highlights = buildHighlights(result.text, items);
    state.annData = { items, highlights };
    renderAnnotatedText(result.text, highlights);
    renderEvidenceSection("ideas", items, els.evidenceIdeas);
    renderEvidenceSection("prose", items, els.evidenceProse);
    if (state.selectedItemId) {
      const spans = Array.from(els.annotatedText.querySelectorAll(".hl"));
      const cards = Array.from(document.querySelectorAll(".evidence-card"));
      Array.from(els.annotatedText.querySelectorAll(".hl.active")).forEach((el) => el.classList.remove("active"));
      spans.forEach((el) => el.classList.toggle("active", el.dataset.itemId === state.selectedItemId));
      cards.forEach((el) => el.classList.toggle("selected", el.dataset.itemId === state.selectedItemId));
    }
  }

  function renderResult() {
    renderView();
    const result = state.result;
    if (!result) return;
    renderScoreCards();
    renderProgress();
    renderError();
    renderExplainPrompt();
    renderRawAndPlain();
    renderTabs();
    renderAnnotated();
    renderTiming();
  }

  async function parseResponse(resp) {
    const text = await resp.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch (err) {
      const e = new Error("Invalid response from the local UI server.");
      e.status = resp.status;
      throw e;
    }
    if (!resp.ok) {
      const message =
        data && typeof data.error === "string"
          ? data.error
          : `Request failed (HTTP ${resp.status}).`;
      const e = new Error(message);
      e.status = resp.status;
      throw e;
    }
    return data;
  }

  function friendlyError(err) {
    if (!err) return "Unknown error.";
    if (err.name === "AbortError") return "Aborted.";
    if (typeof err.status === "number" && err.message) return err.message;
    if (
      err instanceof TypeError ||
      /failed to fetch|networkerror|load failed/i.test(String(err.message || ""))
    ) {
      return "Could not reach the local UI server. Is it still running? Start it with start-idealens.ps1.";
    }
    return err.message ? err.message : String(err);
  }

  function preservePreviousResult() {
    if (state.result && state.result.status === "done") {
      state.previousResult = state.result;
    }
  }

  async function runAnalysis(text, mode, wantExplain) {
    if (state.busy) return;
    if (!text.trim()) {
      showInputError("Enter some text to score.");
      return;
    }
    if (!state.server.ready) {
      await refreshStatus();
      if (!state.server.ready) {
        showInputError("Model server is offline. Run start-idealens.ps1 to start it, then try again.");
        return;
      }
    }
    preservePreviousResult();
    const runId = ++state.runId;
    const controller = new AbortController();
    state.abortController = controller;
    const startedAt = performance.now();
    const result = {
      text,
      mode,
      explainRequested: wantExplain,
      score: null,
      explanation: null,
      explanationError: null,
      scoreTime: null,
      explainTime: null,
      totalTime: null,
      status: "scoring",
      error: null,
      startedAt,
      progressStartedAt: startedAt,
      stageStartedAt: startedAt,
    };
    state.result = result;
    state.busy = true;
    state.view = "result";
    state.activeTab = "annotated";
    state.selectedItemId = null;
    state.hideIdeas = false;
    state.hideProse = false;
    els.toggleIdeas.checked = true;
    els.toggleProse.checked = true;
    hideInputError();
    resetAttention();
    document.title = "Scoring - IdeaLens 2";
    renderResult();
    startTimer();
    announce("Scoring started");

    try {
      let resp;
      try {
        resp = await fetch("/api/score", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, mode }),
          signal: controller.signal,
        });
      } catch (err) {
        if (err && err.name === "AbortError") return;
        throw err;
      }
      if (runId !== state.runId) return;
      const score = await parseResponse(resp);
      if (runId !== state.runId) return;
      result.score = score;
      applyModeToScore(result.score, state.mode);
      result.scoreTime = (performance.now() - startedAt) / 1000;
      announce("Scores ready");

      if (wantExplain) {
        result.status = "explaining";
        result.stageStartedAt = performance.now();
        renderResult();
        document.title = "Generating explanation - IdeaLens 2";
        announce("Generating explanation");
        const explStart = performance.now();
        try {
          let explResp;
          try {
            explResp = await fetch("/api/explain", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ text }),
              signal: controller.signal,
            });
          } catch (err) {
            if (err && err.name === "AbortError") return;
            throw err;
          }
          if (runId !== state.runId) return;
          const explanation = await parseResponse(explResp);
          if (runId !== state.runId) return;
          result.explanation = explanation;
          result.explanationError = null;
          result.explainTime = (performance.now() - explStart) / 1000;
        } catch (err) {
          if (runId !== state.runId) return;
          if (err && err.name === "AbortError") return;
          result.explanationError = friendlyError(err);
          result.explainTime = (performance.now() - explStart) / 1000;
        }
      }

      if (runId !== state.runId) return;
      result.status = "done";
      result.totalTime = (performance.now() - startedAt) / 1000;
      state.busy = false;
      stopTimer();
      renderResult();
      if (result.explanationError) {
        announce("Scores ready, but explanation failed: " + result.explanationError);
        notifyAttention("[!!!] Explanation failed - IdeaLens 2", true);
      } else if (result.explanation) {
        announce("Analysis complete. Scores and explanation are ready.");
        notifyAttention("[!!!] Result ready - IdeaLens 2", false);
      } else {
        announce("Analysis complete. Scores are ready.");
        notifyAttention("[!!!] Result ready - IdeaLens 2", false);
      }
    } catch (err) {
      if (runId !== state.runId) return;
      if (err && err.name === "AbortError") return;
      result.status = "error";
      result.error = friendlyError(err);
      result.totalTime = (performance.now() - startedAt) / 1000;
      state.busy = false;
      stopTimer();
      renderResult();
      announce("Scoring failed: " + result.error);
      notifyAttention("[!!!] IdeaLens error", true);
      refreshStatus();
    } finally {
      if (runId === state.runId) {
        state.abortController = null;
      }
    }
  }

  async function generateExplanation() {
    const result = state.result;
    if (!result || !result.score || state.busy) return;
    state.runId += 1;
    const runId = state.runId;
    const controller = new AbortController();
    state.abortController = controller;
    state.busy = true;
    result.status = "explaining";
    result.explanation = null;
    result.explanationError = null;
    result.explainRequested = true;
    result.explainTime = null;
    result.progressStartedAt = performance.now();
    result.stageStartedAt = performance.now();
    resetAttention();
    document.title = "Generating explanation - IdeaLens 2";
    renderResult();
    startTimer();
    announce("Generating explanation");
    const explStart = performance.now();

    try {
      let resp;
      try {
        resp = await fetch("/api/explain", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: result.text }),
          signal: controller.signal,
        });
      } catch (err) {
        if (err && err.name === "AbortError") return;
        throw err;
      }
      if (runId !== state.runId) return;
      const explanation = await parseResponse(resp);
      if (runId !== state.runId) return;
      result.explanation = explanation;
      result.explanationError = null;
      result.explainTime = (performance.now() - explStart) / 1000;
      result.totalTime = (result.scoreTime || 0) + result.explainTime;
      result.status = "done";
      state.busy = false;
      stopTimer();
      renderResult();
      announce("Analysis complete. Scores and explanation are ready.");
      notifyAttention("[!!!] Result ready - IdeaLens 2", false);
    } catch (err) {
      if (runId !== state.runId) return;
      if (err && err.name === "AbortError") return;
      result.explanationError = friendlyError(err);
      result.explainTime = (performance.now() - explStart) / 1000;
      result.totalTime = (result.scoreTime || 0) + result.explainTime;
      result.status = "done";
      state.busy = false;
      stopTimer();
      renderResult();
      announce("Explanation failed: " + result.explanationError);
      notifyAttention("[!!!] Explanation failed - IdeaLens 2", true);
    } finally {
      if (runId === state.runId) state.abortController = null;
    }
  }

  function canLeaveRunning() {
    if (!state.busy) return true;
    if (!window.confirm("An analysis is still running. Discard it and continue?")) return false;
    state.runId += 1;
    if (state.abortController) {
      try {
        state.abortController.abort();
      } catch (err) {
        /* ignore */
      }
      state.abortController = null;
    }
    state.busy = false;
    stopTimer();
    if (state.previousResult) {
      state.result = state.previousResult;
    } else {
      state.result = null;
    }
    resetAttention();
    return true;
  }

  function showNewText() {
    if (!canLeaveRunning()) return;
    state.view = "input";
    els.textInput.value = "";
    updateCounts();
    hideInputError();
    renderView();
    renderTopbarButtons();
    els.textInput.focus();
  }

  function showEditText() {
    const result = state.result;
    if (!result) return;
    const text = result.text || "";
    if (!canLeaveRunning()) return;
    state.view = "input";
    els.textInput.value = text;
    updateCounts();
    hideInputError();
    renderView();
    renderTopbarButtons();
    els.textInput.focus();
  }

  function showBackToResult() {
    if (!state.result) return;
    state.view = "result";
    renderResult();
  }

  function clearInput() {
    els.textInput.value = "";
    updateCounts();
    hideInputError();
    els.textInput.focus();
  }

  function submitFromInput() {
    const text = els.textInput.value;
    if (!text.trim()) {
      showInputError("Enter some text to score.");
      return;
    }
    if (!state.server.ready) {
      refreshStatus().then(() => {
        if (!state.server.ready) {
          showInputError("Model server is offline. Run start-idealens.ps1 to start it, then try again.");
        } else {
          hideInputError();
          runAnalysis(text, state.mode, els.explainCheckbox.checked);
        }
      });
      return;
    }
    hideInputError();
    runAnalysis(text, state.mode, els.explainCheckbox.checked);
  }

  function retryScore() {
    const result = state.result;
    if (!result) return;
    runAnalysis(result.text, state.mode, result.explainRequested);
  }

  function setActiveTab(tab) {
    if (!["annotated", "raw", "plain"].includes(tab)) return;
    state.activeTab = tab;
    renderTabs();
  }

  function bindEvents() {
    els.textInput.addEventListener("input", () => {
      updateCounts();
      hideInputError();
    });
    els.textInput.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        submitFromInput();
      }
    });
    els.btnScore.addEventListener("click", submitFromInput);
    els.btnClear.addEventListener("click", clearInput);
    els.btnNewText.addEventListener("click", showNewText);
    els.btnEditText.addEventListener("click", showEditText);
    els.btnBackResult.addEventListener("click", showBackToResult);
    els.btnRetryServer.addEventListener("click", refreshStatus);
    els.btnRetryScore.addEventListener("click", retryScore);
    els.btnGenerateExplain.addEventListener("click", generateExplanation);
    els.modeSelect.addEventListener("change", () => setMode(els.modeSelect.value));
    els.toggleIdeas.addEventListener("change", () => {
      els.annotatedLayout.classList.toggle("hide-ideas", !els.toggleIdeas.checked);
    });
    els.toggleProse.addEventListener("change", () => {
      els.annotatedLayout.classList.toggle("hide-prose", !els.toggleProse.checked);
    });
    for (const btn of els.tabButtons) {
      btn.addEventListener("click", () => setActiveTab(btn.dataset.tab));
      btn.addEventListener("keydown", (e) => {
        if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
        e.preventDefault();
        const idx = els.tabButtons.indexOf(btn);
        const next =
          e.key === "ArrowRight"
            ? els.tabButtons[(idx + 1) % els.tabButtons.length]
            : els.tabButtons[(idx - 1 + els.tabButtons.length) % els.tabButtons.length];
        next.focus();
        setActiveTab(next.dataset.tab);
      });
    }
    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape") return;
      if (state.view === "input") {
        if (state.result && els.textInput.value.trim() === "") {
          showBackToResult();
        } else {
          els.textInput.blur();
        }
      } else if (state.view === "result") {
        if (document.activeElement && typeof document.activeElement.blur === "function") {
          document.activeElement.blur();
        }
        clearSelection();
      }
    });
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) {
        if (state.attention) resetAttention();
        refreshStatus();
      }
    });
    window.addEventListener("focus", () => {
      if (state.attention) resetAttention();
    });
  }

  function init() {
    bindEvents();
    renderView();
    renderStatus();
    refreshStatus();
    window.setInterval(refreshStatus, 5000);
  }

  init();
})();
