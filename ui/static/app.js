document.addEventListener("DOMContentLoaded", () => {
  // Navigation elements
  const tabWorkspace = document.getElementById("tabWorkspace");
  const tabSettings = document.getElementById("tabSettings");
  const viewWorkspace = document.getElementById("viewWorkspace");
  const viewSettings = document.getElementById("viewSettings");
  const btnJumpSettings = document.getElementById("btnJumpSettings");

  // Status badges & summary
  const tierBadge = document.getElementById("tierBadge");
  const activeModelBadge = document.getElementById("activeModelBadge");
  const summaryProvider = document.getElementById("summaryProvider");
  const summaryLLM = document.getElementById("summaryLLM");
  const summaryEmbedding = document.getElementById("summaryEmbedding");
  const summaryMode = document.getElementById("summaryMode");

  // Chat Workspace Elements
  const btnNewChat = document.getElementById("btnNewChat");
  const chatsList = document.getElementById("chatsList");
  const documentsList = document.getElementById("documentsList");
  const chatThread = document.getElementById("chatThread");
  const queryInput = document.getElementById("queryInput");
  const btnSearch = document.getElementById("btnSearch");
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("fileInput");
  const uploadStatus = document.getElementById("uploadStatus");

  // Settings & Credentials elements
  const providerSelect = document.getElementById("providerSelect");
  const apiKeyInput = document.getElementById("apiKeyInput");
  const apiKeyGroup = document.getElementById("apiKeyGroup");
  const ollamaUrlGroup = document.getElementById("ollamaUrlGroup");
  const ollamaUrlInput = document.getElementById("ollamaUrlInput");
  const btnToggleKeyVis = document.getElementById("btnToggleKeyVis");
  const btnSaveCredentials = document.getElementById("btnSaveCredentials");

  // Model Management elements
  const activeLlmSelect = document.getElementById("activeLlmSelect");
  const activeEmbeddingSelect = document.getElementById("activeEmbeddingSelect");
  const newModelId = document.getElementById("newModelId");
  const newModelName = document.getElementById("newModelName");
  const newModelProvider = document.getElementById("newModelProvider");
  const newModelType = document.getElementById("newModelType");
  const btnAddModel = document.getElementById("btnAddModel");
  const btnPingNewModel = document.getElementById("btnPingNewModel");
  const newModelPingStatus = document.getElementById("newModelPingStatus");
  const modelsTableBody = document.getElementById("modelsTableBody");

  // Retrieval & Toggle controls
  const hybridAlpha = document.getElementById("hybridAlpha");
  const alphaVal = document.getElementById("alphaVal");
  const mmrLambda = document.getElementById("mmrLambda");
  const lambdaVal = document.getElementById("lambdaVal");
  const topKPool = document.getElementById("topKPool");
  const topkVal = document.getElementById("topkVal");
  const topNContext = document.getElementById("topNContext");
  const topnVal = document.getElementById("topnVal");

  const toggleReranker = document.getElementById("toggleReranker");
  const toggleHyde = document.getElementById("toggleHyde");
  const toggleStrict = document.getElementById("toggleStrict");
  const toggleConfirmDelete = document.getElementById("toggleConfirmDelete");
  const btnClearIndex = document.getElementById("btnClearIndex");
  const btnResetConfig = document.getElementById("btnResetConfig");

  let currentConfig = null;
  let activeChatId = null;
  let modelPingResults = {};

  // ----------------------------------------------------
  // In-Memory Tab Switching
  // ----------------------------------------------------
  function switchTab(target) {
    const wTab = document.getElementById("tabWorkspace");
    const sTab = document.getElementById("tabSettings");
    const wView = document.getElementById("viewWorkspace");
    const sView = document.getElementById("viewSettings");
    const tBadge = document.getElementById("tierBadge");

    if (target === "settings") {
      if (wTab) wTab.classList.remove("active");
      if (sTab) sTab.classList.add("active");
      if (wView) wView.classList.remove("active");
      if (sView) sView.classList.add("active");
      if (tBadge) tBadge.style.display = "none";
    } else {
      if (sTab) sTab.classList.remove("active");
      if (wTab) wTab.classList.add("active");
      if (sView) sView.classList.remove("active");
      if (wView) wView.classList.add("active");
      if (tBadge) tBadge.style.display = "inline-flex";
    }
  }

  function openSettingsPanel(panelId) {
    switchTab("settings");
    document.querySelectorAll(".settings-nav-item").forEach(b => {
      b.classList.toggle("active", b.getAttribute("data-target") === panelId);
    });
    document.querySelectorAll(".settings-panel").forEach(p => {
      p.classList.toggle("active", p.id === panelId);
    });
  }

  if (tabWorkspace) tabWorkspace.addEventListener("click", () => switchTab("workspace"));
  if (tabSettings) tabSettings.addEventListener("click", () => switchTab("settings"));
  if (btnJumpSettings) btnJumpSettings.addEventListener("click", () => openSettingsPanel("setPanelModels"));

  // Sidebar Collapse/Expand Toggle
  const btnCollapseSidebar = document.getElementById("btnCollapseSidebar");
  const btnToggleSidebarHeader = document.getElementById("btnToggleSidebarHeader");
  const chatLayout = document.querySelector(".chat-workspace-layout");

  if (btnCollapseSidebar && chatLayout) {
    btnCollapseSidebar.addEventListener("click", () => {
      chatLayout.classList.add("sidebar-collapsed");
    });
  }

  if (btnToggleSidebarHeader && chatLayout) {
    btnToggleSidebarHeader.addEventListener("click", () => {
      chatLayout.classList.toggle("sidebar-collapsed");
    });
  }

  // Scroll to bottom button handler
  const btnScrollBottom = document.getElementById("btnScrollBottom");
  if (chatThread && btnScrollBottom) {
    const checkScroll = () => {
      const distanceToBottom = chatThread.scrollHeight - chatThread.scrollTop - chatThread.clientHeight;
      if (distanceToBottom > 60) {
        btnScrollBottom.classList.add("visible");
      } else {
        btnScrollBottom.classList.remove("visible");
      }
    };

    chatThread.addEventListener("scroll", checkScroll);
    window.addEventListener("resize", checkScroll);

    btnScrollBottom.addEventListener("click", () => {
      chatThread.scrollTo({
        top: chatThread.scrollHeight,
        behavior: "smooth"
      });
    });
  }

  // Settings Internal Sidebar Navigation
  document.querySelectorAll(".settings-nav-item").forEach(btn => {
    btn.addEventListener("click", () => {
      openSettingsPanel(btn.getAttribute("data-target"));
    });
  });

  // Toast Helper
  function showToast(msg, type = "info") {
    const container = document.getElementById("toastContainer");
    if (!container) return;
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.innerText = msg;
    container.appendChild(toast);
    setTimeout(() => toast.remove(), 4000);
  }

  // ----------------------------------------------------
  // Initial Load
  // ----------------------------------------------------
  loadConfig();
  loadStats();
  loadChats();
  loadDocuments();

  async function loadConfig() {
    try {
      const res = await fetch("/api/config");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      currentConfig = await readSettings(res);
      renderConfigUI(currentConfig);
    } catch (err) {
      console.error("Failed to load config:", err);
      showToast("Failed to load system config.", "error");
    }
  }

  async function loadStats() {
    try {
      const res = await fetch("/api/stats");
      const stats = await res.json();
      tierBadge.innerText = `Corpus: ${stats.corpus_tier} (${stats.total_chunks} Chunks)`;
      tierBadge.className = `badge ${stats.corpus_tier.toLowerCase()}`;
    } catch (err) {
      console.error("Failed to load stats:", err);
    }
  }

  // ----------------------------------------------------
  // Document File Manager & Chunk Purging
  // ----------------------------------------------------
  async function loadDocuments() {
    if (!documentsList) return;
    try {
      const res = await fetch("/api/documents");
      const docs = await res.json();
      renderDocumentsList(docs);
    } catch (err) {
      console.error("Failed to load documents list:", err);
    }
  }

  function renderDocumentsList(docs) {
    if (!documentsList) return;
    documentsList.innerHTML = "";
    if (!docs || docs.length === 0) {
      documentsList.innerHTML = `<div style="font-size:0.75rem; color:var(--text-muted); text-align:center; padding:0.5rem;">No documents uploaded</div>`;
      return;
    }

    docs.forEach(d => {
      const item = document.createElement("div");
      item.className = "doc-item";
      const sizeMb = (d.size_bytes / (1024 * 1024)).toFixed(2);
      item.innerHTML = `
        <div style="overflow:hidden;">
          <div class="doc-item-title" title="${escapeHtml(d.filename)}">📄 ${escapeHtml(d.filename)}</div>
          <div class="doc-item-meta">${d.chunk_count} chunks • ${sizeMb} MB</div>
        </div>
        <button class="doc-item-del" data-filename="${escapeHtml(d.filename)}" title="Delete document & chunks">🗑️</button>
      `;
      documentsList.appendChild(item);
    });

    documentsList.querySelectorAll(".doc-item-del").forEach(btn => {
      btn.addEventListener("click", () => {
        deleteDocument(btn.getAttribute("data-filename"));
      });
    });
  }

  async function deleteDocument(filename) {
    const shouldConfirm = !currentConfig || currentConfig.confirm_deletion !== false;
    if (shouldConfirm && !confirm(`Are you sure you want to delete document '${filename}' and purge all its vector chunks?`)) return;
    try {
      const res = await fetch(`/api/documents/${encodeURIComponent(filename)}`, { method: "DELETE" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail);
      showToast(data.message, "info");
      loadDocuments();
      loadStats();
    } catch (err) {
      showToast("Failed to delete document: " + err.message, "error");
    }
  }

  // ----------------------------------------------------
  // Chat Session Management
  // ----------------------------------------------------
  async function loadChats() {
    try {
      const res = await fetch("/api/chats");
      const chats = await res.json();
      renderChatsList(chats);
      if (chats.length > 0 && !activeChatId) {
        selectChat(chats[0].id);
      } else if (chats.length === 0) {
        createNewChat();
      }
    } catch (err) {
      console.error("Failed to load chats:", err);
    }
  }

  function renderChatsList(chats) {
    chatsList.innerHTML = "";
    if (chats.length === 0) {
      chatsList.innerHTML = `<div style="font-size:0.8rem; color:var(--text-muted); text-align:center; padding:1rem;">No active chats</div>`;
      return;
    }

    chats.forEach(c => {
      const item = document.createElement("div");
      item.className = `chat-item ${c.id === activeChatId ? 'active' : ''}`;
      item.innerHTML = `
        <span class="chat-item-title">💬 ${escapeHtml(c.title)}</span>
        <button class="chat-item-del" data-id="${c.id}" title="Delete chat">🗑️</button>
      `;
      item.addEventListener("click", (e) => {
        if (!e.target.classList.contains("chat-item-del")) {
          selectChat(c.id);
        }
      });
      chatsList.appendChild(item);
    });

    chatsList.querySelectorAll(".chat-item-del").forEach(btn => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        deleteChat(btn.getAttribute("data-id"));
      });
    });
  }

  async function createNewChat() {
    try {
      const res = await fetch("/api/chats", { method: "POST" });
      if (!res.ok) throw new Error("Could not save the new chat.");
      const newChat = await res.json();
      activeChatId = newChat.id;
      await loadChats();
      await selectChat(newChat.id);
    } catch (err) {
      showToast("Error creating chat: " + err.message, "error");
    }
  }

  if (btnNewChat) btnNewChat.addEventListener("click", createNewChat);

  async function selectChat(chatId) {
    activeChatId = chatId;
    try {
      const res = await fetch(`/api/chats/${chatId}`);
      if (!res.ok) return;
      const chat = await res.json();
      if (activeChatId !== chatId) return;
      renderChatMessages(chat.messages || []);
      loadChats();
    } catch (err) {
      console.error("Failed to select chat:", err);
    }
  }

  async function deleteChat(chatId) {
    const shouldConfirm = !currentConfig || currentConfig.confirm_deletion !== false;
    if (shouldConfirm && !confirm("Are you sure you want to delete this conversation session?")) return;
    try {
      const response = await fetch(`/api/chats/${chatId}`, { method: "DELETE" });
      if (!response.ok) throw new Error("Chat was not deleted.");
      if (activeChatId === chatId) activeChatId = null;
      loadChats();
      showToast("Chat session deleted.", "info");
    } catch (err) {
      showToast("Failed to delete chat.", "error");
    }
  }

  // ----------------------------------------------------
  // Robust Scroll-to-Bottom Helper
  // ----------------------------------------------------
  function scrollToBottom(smooth = false) {
    if (!chatThread) return;
    const doScroll = () => {
      chatThread.scrollTo({
        top: chatThread.scrollHeight,
        behavior: smooth ? "smooth" : "auto"
      });
    };
    doScroll();
    requestAnimationFrame(doScroll);
    setTimeout(doScroll, 50);
    setTimeout(doScroll, 200);
  }

  // ----------------------------------------------------
  // Pretty Chat Message Thread Rendering
  // ----------------------------------------------------
  function renderChatMessages(messages) {
    chatThread.innerHTML = "";
    if (messages.length === 0) {
      chatThread.innerHTML = `
        <div class="chat-welcome">
          <div class="welcome-icon">💬</div>
          <h2>Interactive RAG Document Chat</h2>
          <p>Upload your documents and start chatting continuously. Context & history are preserved across messages!</p>
        </div>
      `;
      return;
    }

    messages.forEach(m => {
      appendMessageToThread(m, false);
    });

    scrollToBottom(false);
  }

  function appendMessageToThread(m, shouldScroll = true) {
    // Remove welcome state if present
    const welcome = chatThread.querySelector(".chat-welcome");
    if (welcome) welcome.remove();

    const msgWrapper = document.createElement("div");
    msgWrapper.className = `chat-msg ${m.role}`;

    if (m.role === "user") {
      msgWrapper.innerHTML = `<div class="msg-bubble-user">${escapeHtml(m.content)}</div>`;
    } else {
      // AI Assistant Message with Pretty Markdown & Collapsible Drawers
      let parsedHTML = formatMarkdown(m.content);

      // Collapsible Metrics & Telemetry Breakdown Drawer
      let metricsHTML = "";
      if (m.metrics || m.telemetry) {
        const percent = x => Number.isFinite(x) ? Math.round(x * 100) + "%" : "—";
        const modelName = m.model || m.telemetry?.settings?.llm_model || 'Unrecorded';
        const providerName = (m.provider || m.telemetry?.settings?.provider || 'Unrecorded').toUpperCase();
        const modeStr = escapeHtml(m.telemetry?.spans?.find(s => s.name === "Retrieval settings")?.details || "Unrecorded");
        const totalMs = m.telemetry?.total_latency_ms || 0;

        const colors = ['#00f2fe', '#c084fc', '#34d399', '#fbbf24', '#f87171', '#38bdf8'];
        let waterfallSpans = "";
        let barSegments = "";

        const spans = m.telemetry?.spans || [];
        spans.forEach((s, idx) => {
          const color = s.status === "error" ? "#f87171" : s.status === "fallback" ? "#fbbf24" : colors[idx % colors.length];
          const offset = totalMs > 0 ? 100 * (s.start_ms || 0) / totalMs : 0;
          const pct = totalMs > 0 ? Math.min(100, Math.max(0, (s.duration_ms / totalMs) * 100)) : 0;
          
          barSegments += `<div class="waterfall-bar-segment" style="width: ${pct}%; background: ${color}; ${s.start_ms != null ? `position:absolute;left:${offset}%` : ""}" title="${escapeHtml(s.name)}: ${s.duration_ms} ms (${pct.toFixed(1)}%)"></div>`;

          waterfallSpans += `
            <div class="waterfall-row">
              <span class="waterfall-name">
                <span class="waterfall-dot" style="background: ${color};"></span>
                ${escapeHtml(s.name)} · ${escapeHtml(s.status || "unrecorded")}
                ${s.details ? `<span style="color:var(--text-muted); font-size:0.7rem;">(${escapeHtml(s.details)})</span>` : ''}
              </span>
              <span class="waterfall-val">${s.duration_ms} ms <span style="opacity:0.6;">(${pct.toFixed(1)}%)</span></span>
            </div>
          `;
        });

        metricsHTML = `
          <div class="collapsible-drawer">
            <div class="drawer-header" onclick="this.nextElementSibling.classList.toggle('open')">
              <span>Execution breakdown · ${escapeHtml(m.telemetry?.status || "unrecorded")} ${totalMs > 0 ? '(' + totalMs + ' ms)' : ''}</span>
              <span>▼</span>
            </div>
            <div class="drawer-body">
              <div style="display:flex; justify-content:space-between; align-items:center; border-bottom: 1px solid var(--bg-card-border); padding-bottom: 0.55rem; margin-bottom: 0.75rem; font-size: 0.78rem; flex-wrap: wrap; gap: 0.4rem;">
                <span style="color:var(--accent-cyan); font-weight:700;">🤖 Model: ${escapeHtml(modelName)}</span>
                <span style="color:var(--text-muted);">Provider: <strong style="color:var(--text-main);">${escapeHtml(providerName)}</strong> | Mode: <strong style="color:var(--text-main);">${modeStr}</strong></span>
              </div>
              <div>Trace ${escapeHtml(m.telemetry?.query_id || "unrecorded")}</div>
              <div>Word overlap only. These values cannot verify factual accuracy.</div>
              <div class="metrics-grid">
                <div class="metric-box"><div class="metric-val">${percent(m.metrics?.faithfulness)}</div><div class="metric-label">Answer words in sources</div></div>
                <div class="metric-box"><div class="metric-val">${percent(m.metrics?.context_precision)}</div><div class="metric-label">Passages sharing a query word</div></div>
                <div class="metric-box"><div class="metric-val">${percent(m.metrics?.context_recall)}</div><div class="metric-label">Query words in sources</div></div>
              </div>
              ${waterfallSpans ? `
                <div class="waterfall-container">
                  <div class="waterfall-title">
                    <span>Stage timings</span>
                    <span>Total: ${totalMs} ms</span>
                  </div>
                  <div class="waterfall-bar-track">${barSegments}</div>
                  ${waterfallSpans}
                </div>
              ` : ''}
            </div>
          </div>
        `;
      }

      // Collapsible Excerpts Drawer
      let excerptsHTML = "";
      if (m.contexts && m.contexts.length > 0) {
        let items = "";
        m.contexts.forEach((c, idx) => {
          items += `
            <div style="background:rgba(255,255,255,0.03); border:1px solid var(--bg-card-border); padding:0.6rem; border-radius:6px; margin-bottom:0.4rem; font-size:0.8rem;">
              <strong style="color:var(--accent-cyan);">Excerpt [${idx+1}] - ${escapeHtml(c.metadata?.source || 'doc')} (Page ${c.metadata?.page || 1})</strong>
              <div style="color:#d0d7de; margin-top:0.2rem;">${escapeHtml(c.content)}</div>
            </div>
          `;
        });

        excerptsHTML = `
          <div class="collapsible-drawer">
            <div class="drawer-header" onclick="this.nextElementSibling.classList.toggle('open')">
              <span>📚 Retrieved Document Excerpts (${m.contexts.length})</span>
              <span>▼</span>
            </div>
            <div class="drawer-body">
              ${items}
            </div>
          </div>
        `;
      }

      msgWrapper.innerHTML = `
        <div class="msg-bubble-assistant">
          <div class="markdown-body">${parsedHTML}</div>
          ${metricsHTML}
          ${excerptsHTML}
        </div>
      `;

      // Attach floating copy buttons to all code blocks
      msgWrapper.querySelectorAll("pre").forEach(pre => {
        pre.style.position = "relative";
        const btnCopy = document.createElement("button");
        btnCopy.className = "btn-copy-code";
        btnCopy.innerText = "📋 Copy";
        btnCopy.addEventListener("click", () => {
          const codeText = pre.querySelector("code") ? pre.querySelector("code").innerText : pre.innerText;
          if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(codeText).then(() => {
              btnCopy.innerText = "✓ Copied!";
              setTimeout(() => { btnCopy.innerText = "📋 Copy"; }, 2000);
            }).catch(() => {
              btnCopy.innerText = "Copy Failed";
            });
          } else {
            const ta = document.createElement("textarea");
            ta.value = codeText;
            document.body.appendChild(ta);
            ta.select();
            document.execCommand("copy");
            document.body.removeChild(ta);
            btnCopy.innerText = "✓ Copied!";
            setTimeout(() => { btnCopy.innerText = "📋 Copy"; }, 2000);
          }
        });
        pre.appendChild(btnCopy);
      });
    }

    chatThread.appendChild(msgWrapper);
    if (shouldScroll) scrollToBottom(true);
  }

  function formatMarkdown(text) {
    if (!text) return "";
    let rawHtml = "";
    if (window.DOMPurify && window.marked && typeof window.marked.parse === "function") {
      rawHtml = window.DOMPurify.sanitize(window.marked.parse(text), {USE_PROFILES: {html: true}, FORBID_TAGS: ["img", "style", "form"]});
    } else {
      // Basic fallback formatting
      rawHtml = escapeHtml(text).replace(/\n/g, "<br>");
    }

    return rawHtml;
  }

  function escapeHtml(str) {
    if (!str) return "";
    return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  // ----------------------------------------------------
  // Send RAG Query in Chat
  // ----------------------------------------------------
  if (btnSearch) btnSearch.addEventListener("click", sendChatQuery);
  if (queryInput) {
    queryInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendChatQuery();
      }
    });
  }

  async function sendChatQuery() {
    const query = queryInput.value.trim();
    if (!query || btnSearch.disabled) return;

    if (!activeChatId) await createNewChat();
    if (!activeChatId) return;
    const requestChat = activeChatId;

    // Immediately display user message bubble
    appendMessageToThread({ role: "user", content: query });
    queryInput.value = "";

    // Show temporary thinking state
    const tempWrapper = document.createElement("div");
    tempWrapper.className = "chat-msg assistant temp-thinking";
    tempWrapper.innerHTML = `<div class="msg-bubble-assistant" style="color:var(--accent-cyan); font-weight:600;">⚡ RAG Engine is synthesizing context & retrieving answer...</div>`;
    chatThread.appendChild(tempWrapper);
    chatThread.scrollTop = chatThread.scrollHeight;

    btnSearch.innerText = "⏳ Synthesizing...";
    btnSearch.disabled = true;

    try {
      const res = await fetch("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: query, chat_id: activeChatId })
      });

      if (!res.ok) {
        const err = await res.json();
        throw Object.assign(new Error(err.detail || "Query failed"), {telemetry: err.telemetry});
      }

      const data = await res.json();
      tempWrapper.remove();

      if (activeChatId !== requestChat) return loadChats();
      // Append real AI message response
      appendMessageToThread({
        role: "assistant",
        content: data.answer,
        contexts: data.contexts,
        telemetry: data.telemetry,
        metrics: data.metrics,
        model: data.model,
        provider: data.provider
      });

      // Refresh chat list for auto-generated titles
      loadChats();
    } catch (err) {
      tempWrapper.remove();
      if (activeChatId !== requestChat) return;
      appendMessageToThread({
        role: "assistant",
        content: `⚠️ **Error executing RAG query:** ${err.message}`,
        telemetry: err.telemetry
      });
    } finally {
      btnSearch.innerText = "⚡ Send";
      btnSearch.disabled = false;
    }
  }

  // ----------------------------------------------------
  // Config UI & Settings Handlers
  // ----------------------------------------------------
  function renderConfigUI(cfg) {
    if (!cfg) return;
    currentConfig = cfg;
    providerSelect.value = cfg.provider;
    apiKeyInput.value = "";
    apiKeyInput.placeholder = cfg.has_openrouter_key ? "Key configured • enter to replace" : "OpenRouter API key";
    ollamaUrlInput.value = cfg.ollama_base_url || "http://localhost:11434";
    updateProviderVisibility();

    hybridAlpha.value = cfg.hybrid_alpha;
    alphaVal.innerText = cfg.hybrid_alpha;
    mmrLambda.value = cfg.mmr_lambda;
    lambdaVal.innerText = cfg.mmr_lambda;
    topKPool.value = cfg.top_k_candidates;
    topkVal.innerText = cfg.top_k_candidates;
    topNContext.value = cfg.top_n_final;
    topnVal.innerText = cfg.top_n_final;

    toggleReranker.checked = cfg.enable_reranker;
    toggleHyde.checked = cfg.enable_hyde;
    toggleStrict.checked = cfg.strict_evidence;
    if (toggleConfirmDelete) toggleConfirmDelete.checked = cfg.confirm_deletion !== false;

    populateModelSelectors(cfg);
    renderModelsTable(cfg.custom_models || []);

    if (summaryProvider) summaryProvider.innerText = cfg.provider.toUpperCase();
    if (summaryLLM) summaryLLM.innerText = cfg.llm_model;
    if (summaryEmbedding) summaryEmbedding.innerText = cfg.embedding_model;
    if (summaryMode) summaryMode.innerText = `Hybrid (α=${cfg.hybrid_alpha})`;
    if (activeModelBadge) activeModelBadge.innerText = `Model: ${cfg.llm_model}`;
  }

  function updateProviderVisibility() {
    const providers = [providerSelect.value, currentConfig?.embedding_provider];
    apiKeyGroup.style.display = providers.includes("openrouter") ? "flex" : "none";
    ollamaUrlGroup.style.display = providers.includes("ollama") ? "flex" : "none";
  }

  async function readSettings(res) {
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Settings update failed");
    return data;
  }

  providerSelect.addEventListener("change", () => {
    const model = currentConfig.custom_models.find(m => m.provider === providerSelect.value && m.type === "llm");
    if (model) activeLlmSelect.value = model.id;
    else {
      providerSelect.value = currentConfig.provider;
      showToast("Register a chat model for that provider first.", "error");
    }
    updateProviderVisibility();
  });

  if (btnToggleKeyVis) {
    btnToggleKeyVis.addEventListener("click", () => {
      apiKeyInput.type = apiKeyInput.type === "password" ? "text" : "password";
    });
  }

  async function saveConfig(showNotification = true, skipReRender = false) {
    if (!currentConfig) return;

    const payload = {
      provider: currentConfig.custom_models.find(m => m.id === activeLlmSelect.value)?.provider || providerSelect.value,
      ...(apiKeyInput.value.trim() ? {openrouter_api_key: apiKeyInput.value.trim()} : {}),
      ollama_base_url: ollamaUrlInput.value,
      llm_model: activeLlmSelect.value || currentConfig.llm_model,
      embedding_model: activeEmbeddingSelect.value || currentConfig.embedding_model,
      hybrid_alpha: parseFloat(hybridAlpha.value),
      mmr_lambda: parseFloat(mmrLambda.value),
      top_k_candidates: parseInt(topKPool.value),
      top_n_final: parseInt(topNContext.value),
      enable_reranker: toggleReranker.checked,
      enable_hyde: toggleHyde.checked,
      strict_evidence: toggleStrict.checked,
      confirm_deletion: toggleConfirmDelete ? toggleConfirmDelete.checked : true
    };

    try {
      const res = await fetch("/api/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      currentConfig = await readSettings(res);
      
      if (!skipReRender) {
        renderConfigUI(currentConfig);
      } else {
        if (summaryProvider) summaryProvider.innerText = currentConfig.provider.toUpperCase();
        if (summaryLLM) summaryLLM.innerText = currentConfig.llm_model;
        if (summaryEmbedding) summaryEmbedding.innerText = currentConfig.embedding_model;
        if (summaryMode) summaryMode.innerText = `Hybrid (α=${currentConfig.hybrid_alpha})`;
        if (activeModelBadge) activeModelBadge.innerText = `Model: ${currentConfig.llm_model}`;
      }

      if (showNotification) showToast("Settings saved successfully!", "success");
    } catch (err) {
      console.error("Failed to save config:", err);
      renderConfigUI(currentConfig);
      showToast(err.message, "error");
    }
  }

  if (btnSaveCredentials) btnSaveCredentials.addEventListener("click", () => saveConfig(true));
  if (activeLlmSelect) activeLlmSelect.addEventListener("change", () => saveConfig(true));
  if (activeEmbeddingSelect) activeEmbeddingSelect.addEventListener("change", () => saveConfig(true));

  [toggleReranker, toggleHyde, toggleStrict, toggleConfirmDelete].forEach(el => {
    if (el) el.addEventListener("change", () => saveConfig(false, true));
  });

  if (hybridAlpha) {
    hybridAlpha.addEventListener("input", () => { alphaVal.innerText = hybridAlpha.value; });
    hybridAlpha.addEventListener("change", () => { saveConfig(false, true); });
  }

  if (mmrLambda) {
    mmrLambda.addEventListener("input", () => { lambdaVal.innerText = mmrLambda.value; });
    mmrLambda.addEventListener("change", () => { saveConfig(false, true); });
  }

  if (topKPool) {
    topKPool.addEventListener("input", () => { topkVal.innerText = topKPool.value; });
    topKPool.addEventListener("change", () => { saveConfig(false, true); });
  }

  if (topNContext) {
    topNContext.addEventListener("input", () => { topnVal.innerText = topNContext.value; });
    topNContext.addEventListener("change", () => { saveConfig(false, true); });
  }

  // Model Selectors & Models Table
  function populateModelSelectors(cfg) {
    const models = cfg.custom_models || [];
    const llmModels = models.filter(m => m.type === "llm" || !m.type);
    const embedModels = models.filter(m => m.type === "embedding");

    activeLlmSelect.innerHTML = "";
    llmModels.forEach(m => {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.innerText = `${m.name} (${m.provider})`;
      if (m.id === cfg.llm_model) opt.selected = true;
      activeLlmSelect.appendChild(opt);
    });

    activeEmbeddingSelect.innerHTML = "";
    embedModels.forEach(m => {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.innerText = `${m.name} (${m.provider})`;
      if (m.id === cfg.embedding_model) opt.selected = true;
      activeEmbeddingSelect.appendChild(opt);
    });
  }

  function renderModelsTable(models) {
    modelsTableBody.innerHTML = "";
    if (models.length === 0) {
      modelsTableBody.innerHTML = `<tr><td colspan="5" style="text-align:center; color: var(--text-muted);">No models registered. Add a model above!</td></tr>`;
      return;
    }

    models.forEach(m => {
      const tr = document.createElement("tr");
      const isLLMActive = currentConfig && m.id === currentConfig.llm_model;
      const isEmbedActive = currentConfig && m.id === currentConfig.embedding_model;
      const pingRes = modelPingResults[m.id];

      let pingBadgeHTML = `<span class="ping-badge" id="pingBadge_${cssEscape(m.id)}">📡 Untested</span>`;
      if (pingRes) {
        const badgeClass = pingRes.status === "ok" ? "ok" : (pingRes.status === "warning" ? "warning" : "error");
        const statusIcon = pingRes.status === "ok" ? "🟢" : (pingRes.status === "warning" ? "🟡" : "🔴");
        const dimStr = pingRes.dimension ? ` (${pingRes.dimension}d)` : '';
        pingBadgeHTML = `<span class="ping-badge ${badgeClass}" id="pingBadge_${cssEscape(m.id)}" title="${escapeHtml(pingRes.message)}">${statusIcon} ${pingRes.latency_ms}ms${dimStr}</span>`;
      }

      tr.innerHTML = `
        <td>
          <div class="model-name">${escapeHtml(m.name)} ${isLLMActive ? '<span class="model-status-badge">Active LLM</span>' : ''} ${isEmbedActive ? '<span class="model-status-badge model-status-badge--embed">Active Embedding</span>' : ''}</div>
          <div class="model-id">${escapeHtml(m.id)}</div>
        </td>
        <td><span class="badge">${m.provider.toUpperCase()}</span></td>
        <td><span class="badge" style="color: var(--accent-cyan);">${(m.type || 'llm').toUpperCase()}</span></td>
        <td>${pingBadgeHTML}</td>
        <td>
          <div style="display: flex; gap: 0.4rem;">
            <button class="btn-secondary btn-sm-ping" data-id="${escapeHtml(m.id)}" data-provider="${m.provider}" data-type="${m.type || 'llm'}">📡 Ping</button>
            ${!isLLMActive && m.type === 'llm' ? `<button class="btn-primary btn-sm-activate" data-id="${escapeHtml(m.id)}">🎯 Set Active</button>` : ''}
            <button class="btn-danger btn-sm-delete" data-id="${escapeHtml(m.id)}">🗑️</button>
          </div>
        </td>
      `;
      modelsTableBody.appendChild(tr);
    });

    modelsTableBody.querySelectorAll(".btn-sm-ping").forEach(btn => {
      btn.addEventListener("click", () => pingSingleModel(btn.getAttribute("data-id"), btn.getAttribute("data-provider"), btn.getAttribute("data-type")));
    });

    modelsTableBody.querySelectorAll(".btn-sm-activate").forEach(btn => {
      btn.addEventListener("click", () => {
        activeLlmSelect.value = btn.getAttribute("data-id");
        saveConfig(true);
      });
    });

    modelsTableBody.querySelectorAll(".btn-sm-delete").forEach(btn => {
      btn.addEventListener("click", () => deleteModel(btn.getAttribute("data-id")));
    });
  }

  function cssEscape(str) {
    return str.replace(/[^a-zA-Z0-9_-]/g, "_");
  }

  if (btnAddModel) {
    btnAddModel.addEventListener("click", async () => {
      const id = newModelId.value.trim();
      const name = newModelName.value.trim();
      const provider = newModelProvider.value;
      const type = newModelType.value;

      if (!id || !name) {
        showToast("Please provide both Model ID and Display Name.", "error");
        return;
      }

      try {
        const res = await fetch("/api/models", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id, name, provider, type })
        });
        currentConfig = await readSettings(res);
        renderConfigUI(currentConfig);
        showToast(`Model '${name}' registered successfully!`, "success");
        newModelId.value = "";
        newModelName.value = "";
      } catch (err) {
        showToast("Failed to add model: " + err.message, "error");
      }
    });
  }

  if (btnPingNewModel) {
    btnPingNewModel.addEventListener("click", async () => {
      const id = newModelId.value.trim();
      const provider = newModelProvider.value;
      const type = newModelType.value;
      if (!id) {
        showToast("Enter a Model ID to ping test.", "error");
        return;
      }
      btnPingNewModel.innerText = "⏳ Pinging...";
      btnPingNewModel.disabled = true;
      newModelPingStatus.style.display = "block";
      newModelPingStatus.className = "ping-result-box";
      newModelPingStatus.innerText = "Testing connectivity & vector dimensions...";

      const res = await performModelPing(id, provider, type);
      btnPingNewModel.innerText = "📡 Ping Test Model";
      btnPingNewModel.disabled = false;

      newModelPingStatus.className = `ping-result-box ${res.status}`;
      newModelPingStatus.innerText = res.message;
    });
  }

  async function pingSingleModel(modelId, provider, type = "llm") {
    const badgeEl = document.getElementById(`pingBadge_${cssEscape(modelId)}`);
    if (badgeEl) badgeEl.innerText = "⏳ Pinging...";

    const res = await performModelPing(modelId, provider, type);
    modelPingResults[modelId] = res;
    renderModelsTable(currentConfig.custom_models || []);
    
    if (res.status === "ok") {
      const dimInfo = res.dimension ? ` (Dimension: ${res.dimension}d)` : '';
      showToast(`Ping Success [${modelId}]: ${res.latency_ms}ms${dimInfo}`, "success");
    } else {
      showToast(`Ping Failed [${modelId}]: ${res.message}`, "error");
    }
  }

  async function performModelPing(modelId, provider, type = "llm") {
    try {
      const res = await fetch("/api/models/ping", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: modelId,
          provider: provider,
          type: type,
          ...(apiKeyInput.value.trim() ? {openrouter_api_key: apiKeyInput.value.trim()} : {}),
          ollama_base_url: ollamaUrlInput.value
        })
      });
      return await res.json();
    } catch (err) {
      return { status: "error", latency_ms: 0, message: "Connection Error: " + err.message };
    }
  }

  async function deleteModel(modelId) {
    if (!confirm(`Are you sure you want to delete model '${modelId}'?`)) return;
    try {
      const res = await fetch(`/api/models/${encodeURIComponent(modelId)}`, { method: "DELETE" });
      currentConfig = await readSettings(res);
      renderConfigUI(currentConfig);
      showToast(`Model '${modelId}' removed.`, "info");
    } catch (err) {
      showToast("Failed to delete model: " + err.message, "error");
    }
  }

  // ----------------------------------------------------
  // Document Ingestion
  // ----------------------------------------------------
  if (dropZone) {
    dropZone.addEventListener("click", () => fileInput.click());
    dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.style.borderColor = "var(--accent-cyan)"; });
    dropZone.addEventListener("dragleave", () => { dropZone.style.borderColor = "var(--bg-card-border)"; });
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.style.borderColor = "var(--bg-card-border)";
      if (e.dataTransfer.files.length) handleFiles(e.dataTransfer.files);
    });
  }

  if (fileInput) {
    fileInput.addEventListener("change", () => {
      if (fileInput.files.length) handleFiles(fileInput.files);
    });
  }

  async function handleFiles(files) {
    const formData = new FormData();
    for (let f of files) formData.append("files", f);

    const progressBox = document.getElementById("uploadProgressBox");
    if (progressBox) {
      progressBox.style.display = "block";
      progressBox.innerHTML = "";
    }

    if (uploadStatus) uploadStatus.innerText = "⏳ Processing upload stream...";

    // Poll status interval
    const pollInterval = setInterval(async () => {
      try {
        const sRes = await fetch("/api/upload/status");
        if (sRes.ok) {
          const sData = await sRes.json();
          
          // Live update chunk counter badge in top header
          if (tierBadge && sData.total_chunks !== undefined) {
            tierBadge.innerText = `Corpus: ${sData.corpus_tier || 'Nano'} (${sData.total_chunks} Chunks)`;
            tierBadge.className = `badge ${(sData.corpus_tier || 'nano').toLowerCase()}`;
          }

          if (sData.active && sData.files && progressBox) {
            let html = "";
            sData.files.forEach(f => {
              html += `
                <div style="margin-bottom:0.4rem; font-size:0.75rem; text-align:left;">
                  <div style="display:flex; justify-content:space-between; color:var(--text-main); margin-bottom:0.15rem;">
                    <span style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap; max-width:140px;" title="${escapeHtml(f.filename)}">📄 ${escapeHtml(f.filename)}</span>
                    <span style="color:var(--accent-cyan); font-weight:600;">${f.status} (${f.percent}%)</span>
                  </div>
                  <div class="progress-bar-track">
                    <div class="progress-bar-fill" style="width:${f.percent}%;"></div>
                  </div>
                </div>
              `;
            });
            progressBox.innerHTML = html;
          }
        }
      } catch (e) {}
    }, 250);

    try {
      const res = await fetch("/api/upload", { method: "POST", body: formData });
      clearInterval(pollInterval);

      if (res.ok) {
        const data = await res.json();
        const errors = data.errors || [];
        const message = [data.message, ...errors].join("\n");
        if (uploadStatus) uploadStatus.innerText = (errors.length ? "⚠️ " : "✅ ") + message;
        showToast(message, errors.length ? "error" : "success");
        loadStats();
        loadDocuments();
      } else {
        if (uploadStatus) uploadStatus.innerText = `❌ Upload failed: HTTP ${res.status}`;
        showToast("Upload failed", "error");
      }
    } catch (err) {
      clearInterval(pollInterval);
      if (uploadStatus) uploadStatus.innerText = `❌ Error: ${err.message}`;
      showToast("Upload failed: " + err.message, "error");
    } finally {
      setTimeout(() => {
        if (progressBox) progressBox.style.display = "none";
        if (uploadStatus) uploadStatus.innerText = "";
      }, 4000);
    }
  }

  if (btnClearIndex) {
    btnClearIndex.addEventListener("click", async () => {
      if (confirm("Delete all uploaded documents and both indexes? This action cannot be undone.")) {
        const res = await fetch("/api/clear", { method: "POST" });
        if (!res.ok) return showToast("Could not clear corpus. Check active uploads.", "error");
        uploadStatus.innerText = "Corpus index cleared.";
        showToast("Corpus index cleared successfully.", "info");
        loadStats();
        loadDocuments();
        setTimeout(() => { if (uploadStatus) uploadStatus.innerText = ""; }, 4000);
      }
    });
  }

  if (btnResetConfig) {
    btnResetConfig.addEventListener("click", async () => {
      if (confirm("Are you sure you want to clear saved credentials and reset system config to defaults?")) {
        try {
          const res = await fetch("/api/config/reset", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ clear_credentials: true, clear_custom_models: false })
          });
          currentConfig = await readSettings(res);
          renderConfigUI(currentConfig);
          showToast("Credentials cleared and system config reset.", "info");
        } catch (err) {
          showToast("Failed to reset config: " + err.message, "error");
        }
      }
    });
  }
});
