// 记忆控制台卡片：统计概览、管理员后台阶段执行与高危操作服务器预览确认
(function () {
  const bridge = window.AstrBotPluginView;
  const titleEl = document.querySelector("#view-title");
  const modeBadgeEl = document.querySelector("#mode-badge");
  const refreshBtn = document.querySelector("#refresh-btn");
  const adminScopeEl = document.querySelector("#admin-scope");
  const scopePersonalBtn = document.querySelector("#scope-personal-btn");
  const scopeAllBtn = document.querySelector("#scope-all-btn");
  const noticeEl = document.querySelector("#notice");
  const errorEl = document.querySelector("#error");
  const overviewTitleEl = document.querySelector("#overview-title");
  const totalLabelEl = document.querySelector("#total-label");
  const totalValueEl = document.querySelector("#total-value");
  const normalLabelEl = document.querySelector("#normal-label");
  const normalValueEl = document.querySelector("#normal-value");
  const permanentLabelEl = document.querySelector("#permanent-label");
  const permanentValueEl = document.querySelector("#permanent-value");
  const compressedLabelEl = document.querySelector("#compressed-label");
  const compressedValueEl = document.querySelector("#compressed-value");
  const scopesCardEl = document.querySelector("#scopes-card");
  const scopesTitleEl = document.querySelector("#scopes-title");
  const adminStatsCardEl = document.querySelector("#admin-stats-card");
  const adminStatsTitleEl = document.querySelector("#admin-stats-title");
  const deprecatedValueEl = document.querySelector("#deprecated-value");
  const linksValueEl = document.querySelector("#links-value");
  const pendingValueEl = document.querySelector("#pending-value");
  const overflowValueEl = document.querySelector("#overflow-value");
  const inboxBacklogValueEl = document.querySelector("#inbox-backlog-value");
  const inboxOldestValueEl = document.querySelector("#inbox-oldest-value");
  const stageCardEl = document.querySelector("#stage-card");
  const stageTitleEl = document.querySelector("#stage-title");
  const stageSelectLabelEl = document.querySelector("#stage-select-label");
  const stageSelectEl = document.querySelector("#stage-select");
  const runStageBtn = document.querySelector("#run-stage-btn");
  const stageHintEl = document.querySelector("#stage-hint");
  const dangerCardEl = document.querySelector("#danger-card");
  const dangerTitleEl = document.querySelector("#danger-title");
  const dangerHintEl = document.querySelector("#danger-hint");
  const clearSelfBtn = document.querySelector("#clear-self-btn");
  const clearAllBtn = document.querySelector("#clear-all-btn");
  const rebuildBtn = document.querySelector("#rebuild-btn");
  const dangerDialog = document.querySelector("#danger-dialog");
  const dialogTitleEl = document.querySelector("#dialog-title");
  const dialogScopeEl = document.querySelector("#dialog-scope");
  const dialogTextEl = document.querySelector("#dialog-text");
  const dialogWarningEl = document.querySelector("#dialog-warning");
  const dialogErrorEl = document.querySelector("#dialog-error");
  const dialogCancelBtn = document.querySelector("#dialog-cancel-btn");
  const dialogConfirmBtn = document.querySelector("#dialog-confirm-btn");

  const STAGES = ["purge", "extract", "organizer", "analyst", "reviewer", "cycle"];
  const SCOPE_KEYS = ["personal", "group", "conversation", "global"];
  const SCOPE_FALLBACKS = {
    personal: "个人",
    group: "群聊",
    conversation: "会话",
    global: "全局",
  };
  const STAGE_FALLBACKS = {
    purge: "清理废弃",
    extract: "提取记忆",
    organizer: "存量巡检",
    analyst: "关系分析",
    reviewer: "审核提案",
    cycle: "完整周期",
  };
  const STAGE_HINT_FALLBACKS = {
    purge: "物理清理超过保留期的已废弃记忆，并清理失效关联边。",
    extract: "从待处理对话缓冲中提取新记忆并执行相似度去重。",
    organizer: "巡检存量记忆，生成清洗、更新或合并提案。",
    analyst: "分析记忆间的关联、矛盾与重复关系。",
    reviewer: "裁决待审操作并执行已通过的变更。",
    cycle: "依次运行清理、提取、巡检、分析与审核完整周期。",
  };

  let busy = false;
  let lastData = null;
  let lastStageProp = null;
  let selectedStage = "";
  let optionsLocale = null;
  let dialogOp = "";
  let dialogScopeLabel = "";
  let dialogCanConfirm = false;

  function t(key, fallback) {
    return bridge.t(`views.memory_console.${key}`, fallback);
  }

  function formatCount(value) {
    if (value === null || value === undefined || value === "") return "—";
    const num = Number(value);
    return Number.isFinite(num) ? String(Math.max(0, Math.round(num))) : "—";
  }

  function formatTemplate(template, values) {
    let text = String(template || "");
    for (const [key, val] of Object.entries(values)) {
      text = text.replace(`{${key}}`, String(val));
    }
    return text;
  }

  function stageLabel(stage) {
    const name = t(`stage_${stage}`, STAGE_FALLBACKS[stage] || stage);
    return `${name} (${stage})`;
  }

  function buildStageOptions() {
    stageSelectEl.replaceChildren();
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = t("stage_placeholder", "请选择维护阶段");
    stageSelectEl.appendChild(placeholder);
    for (const stage of STAGES) {
      const option = document.createElement("option");
      option.value = stage;
      option.textContent = stageLabel(stage);
      stageSelectEl.appendChild(option);
    }
    stageSelectEl.value = selectedStage;
    optionsLocale = bridge.getLocale ? bridge.getLocale() : "";
  }

  function updateStageHint() {
    const stage = stageSelectEl.value;
    stageHintEl.textContent = STAGES.includes(stage)
      ? t(`stage_hint_${stage}`, STAGE_HINT_FALLBACKS[stage])
      : t("stage_hint_default", "选择阶段后点击执行，执行结果会显示在上方提示区。");
  }

  function currentPreview() {
    const preview = lastData && lastData.preview;
    if (!preview || typeof preview !== "object") return null;
    if (preview.op !== "clear" && preview.op !== "rebuild") return null;
    return preview;
  }

  function previewScopeText(preview) {
    if (preview.op === "rebuild" || preview.scope === "all") {
      return t("dialog_scope_all", "操作范围：全库");
    }
    if (preview.scope === "user" || String(preview.user_id || "").trim()) {
      const userId = String(preview.user_id || "").trim();
      return userId
        ? formatTemplate(t("dialog_scope_user", "操作范围：用户 {user_id}"), {
            user_id: userId,
          })
        : t("dialog_scope_target_user", "操作范围：指定用户");
    }
    return t("dialog_scope_personal", "操作范围：本人");
  }

  function renderDialogLabels() {
    if (!dialogOp) return;
    dialogTitleEl.textContent =
      dialogOp === "clear"
        ? t("dialog_clear_title", "确认清空记忆")
        : t("dialog_rebuild_title", "确认重建记忆");
    dialogScopeEl.textContent = dialogScopeLabel;
    dialogWarningEl.textContent =
      dialogOp === "clear"
        ? t("dialog_clear_warning", "清空后记忆及同范围接触记录将被删除且无法恢复。")
        : t("dialog_rebuild_warning", "重建会重新生成记忆索引，耗时取决于记忆数量，请确认范围。");
    dialogCancelBtn.textContent = t("button_cancel", "取消");
    dialogConfirmBtn.textContent =
      dialogOp === "clear"
        ? t("button_confirm_clear", "确认清空")
        : t("button_confirm_rebuild", "确认重建");
  }

  function syncDialog() {
    const preview = currentPreview();
    if (!preview) {
      dialogOp = "";
      dialogCanConfirm = false;
      if (dangerDialog.open) dangerDialog.close();
      updateControls();
      return;
    }
    dialogOp = preview.op;
    dialogScopeLabel = previewScopeText(preview);
    const previewText = String(preview.text || "").trim();
    dialogCanConfirm = previewText.length > 0;
    renderDialogLabels();
    dialogTextEl.textContent =
      previewText ||
      t("dialog_fallback_text", "未获取到影响范围与数量，无法确认执行，请取消后重试。");
    if (!dangerDialog.open) dangerDialog.showModal();
    updateControls();
  }

  function updateControls() {
    const admin = Boolean(lastData && lastData.admin);
    refreshBtn.disabled = busy;
    scopePersonalBtn.disabled = busy;
    scopeAllBtn.disabled = busy;
    stageSelectEl.disabled = busy || !admin;
    runStageBtn.disabled = busy || !admin || !STAGES.includes(stageSelectEl.value);
    clearSelfBtn.disabled = busy;
    clearAllBtn.disabled = busy || !admin;
    rebuildBtn.disabled = busy || !admin;
    dialogCancelBtn.disabled = busy;
    dialogConfirmBtn.disabled = busy || !dialogOp || !dialogCanConfirm;
  }

  function renderStaticLabels(admin, allUsers) {
    document.title = t("title", "记忆控制台");
    titleEl.textContent = t("title", "记忆控制台");
    modeBadgeEl.textContent = allUsers
      ? t("mode_all", "全库记忆")
      : t("mode_personal", "本人记忆");
    refreshBtn.textContent = t("button_refresh", "刷新");

    adminScopeEl.hidden = !admin;
    scopePersonalBtn.textContent = t("button_scope_personal", "本人");
    scopeAllBtn.textContent = t("button_scope_all", "全库");
    scopePersonalBtn.classList.toggle("active", !allUsers);
    scopeAllBtn.classList.toggle("active", allUsers);
    scopePersonalBtn.setAttribute("aria-pressed", String(!allUsers));
    scopeAllBtn.setAttribute("aria-pressed", String(allUsers));

    overviewTitleEl.textContent = t("section_overview", "记忆概览");
    totalLabelEl.textContent = t("total_label", "记忆总数");
    normalLabelEl.textContent = t("metric_normal", "普通记忆");
    permanentLabelEl.textContent = t("metric_permanent", "永久记忆");
    compressedLabelEl.textContent = t("metric_compressed", "历史已压缩");

    scopesTitleEl.textContent = t("section_scopes", "作用域分布");
    for (const scope of SCOPE_KEYS) {
      const label = t(`scope_${scope}`, SCOPE_FALLBACKS[scope]);
      document.querySelector(`#scope-${scope}-label`).textContent = label;
    }

    adminStatsTitleEl.textContent = t("section_admin_stats", "维护概况");
    document.querySelector("#deprecated-label").textContent = t(
      "metric_deprecated",
      "已废弃",
    );
    document.querySelector("#links-label").textContent = t("metric_links", "关联边");
    document.querySelector("#pending-label").textContent = t(
      "metric_pending",
      "待审（含溢出）",
    );
    document.querySelector("#overflow-label").textContent = t(
      "metric_overflow",
      "待审溢出",
    );
    document.querySelector("#inbox-backlog-label").textContent = t(
      "metric_inbox_backlog",
      "缓冲待提取",
    );
    document.querySelector("#inbox-oldest-label").textContent = t(
      "metric_inbox_oldest",
      "最老缓冲时间",
    );

    stageTitleEl.textContent = t("section_stage", "后台维护");
    stageSelectLabelEl.textContent = t("stage_label", "选择维护阶段");
    runStageBtn.textContent = t("button_run_stage", "执行阶段");

    dangerTitleEl.textContent = t("section_danger", "危险操作");
    dangerHintEl.textContent = t(
      "danger_hint",
      "以下操作会修改或删除记忆数据，执行前需要二次确认。",
    );
    clearSelfBtn.textContent = t("button_clear_self", "清空本人记忆");
    clearAllBtn.textContent = t("button_clear_all", "清空全部记忆");
    rebuildBtn.textContent = t("button_rebuild", "重建记忆索引");
    dangerCardEl.hidden = !admin;
  }

  function render(data) {
    if (!data || typeof data !== "object") return;
    lastData = data;
    const admin = Boolean(data.admin);
    const allUsers = Boolean(admin && data.all_users);
    const stats = data.stats && typeof data.stats === "object" ? data.stats : {};
    const scopes =
      stats.scopes && typeof stats.scopes === "object" ? stats.scopes : null;

    renderStaticLabels(admin, allUsers);
    totalValueEl.textContent = formatCount(stats.total);
    normalValueEl.textContent = formatCount(stats.normal);
    permanentValueEl.textContent = formatCount(stats.permanent);
    compressedValueEl.textContent = formatCount(stats.compressed);

    scopesCardEl.hidden = !scopes;
    if (scopes) {
      for (const scope of SCOPE_KEYS) {
        document.querySelector(`#scope-${scope}-value`).textContent = formatCount(
          scopes[scope],
        );
      }
    }

    const showAdminStats = Boolean(admin && allUsers);
    adminStatsCardEl.hidden = !showAdminStats;
    if (showAdminStats) {
      const pending = Number(stats.pending) || 0;
      const overflow = Number(stats.overflow) || 0;
      const backlog = Number(stats.inbox_backlog) || 0;
      deprecatedValueEl.textContent = formatCount(stats.deprecated);
      linksValueEl.textContent = formatCount(stats.links);
      pendingValueEl.textContent = formatCount(stats.pending);
      overflowValueEl.textContent = formatCount(stats.overflow);
      inboxBacklogValueEl.textContent = formatCount(stats.inbox_backlog);
      inboxOldestValueEl.textContent =
        String(stats.inbox_oldest_at || "").trim() || t("empty_time", "无");
      pendingValueEl.classList.toggle("warn", pending > 0);
      overflowValueEl.classList.toggle("warn", overflow > 0);
      inboxBacklogValueEl.classList.toggle("warn", backlog > 0);
    }

    stageCardEl.hidden = !admin;
    const locale = bridge.getLocale ? bridge.getLocale() : "";
    if (optionsLocale !== locale || stageSelectEl.options.length === 0) {
      buildStageOptions();
    }
    const incomingStage = STAGES.includes(data.stage) ? data.stage : "";
    if (incomingStage !== lastStageProp) {
      lastStageProp = incomingStage;
      selectedStage = incomingStage;
      stageSelectEl.value = incomingStage;
    }
    updateStageHint();

    noticeEl.textContent = String(data.notice || "");
    errorEl.textContent = String(data.error || "");
    updateControls();
    syncDialog();
  }

  async function submit(actionId, payload) {
    if (busy) return;
    busy = true;
    noticeEl.textContent = "";
    errorEl.textContent = "";
    dialogErrorEl.textContent = "";
    updateControls();
    try {
      await bridge.view.action(actionId, payload || {});
    } catch (failure) {
      const message =
        (failure && failure.message) || t("action_failed", "操作失败，请重试");
      errorEl.textContent = message;
      if (dangerDialog.open) dialogErrorEl.textContent = message;
    } finally {
      busy = false;
      updateControls();
      syncDialog();
    }
  }

  refreshBtn.addEventListener("click", () =>
    submit("memory_stats_refresh", {
      all_users: Boolean(lastData && lastData.all_users),
    }),
  );
  scopePersonalBtn.addEventListener("click", () => {
    if (!busy && lastData && lastData.all_users) {
      submit("memory_stats_refresh", { all_users: false });
    }
  });
  scopeAllBtn.addEventListener("click", () => {
    if (!busy && lastData && lastData.admin && !lastData.all_users) {
      submit("memory_stats_refresh", { all_users: true });
    }
  });

  stageSelectEl.addEventListener("change", () => {
    selectedStage = stageSelectEl.value;
    updateStageHint();
    updateControls();
  });
  runStageBtn.addEventListener("click", () => {
    const stage = stageSelectEl.value;
    if (!busy && STAGES.includes(stage)) {
      submit("memory_run_stage", { stage });
    }
  });

  clearSelfBtn.addEventListener("click", () => {
    if (!busy && lastData && lastData.admin) {
      submit("memory_danger_op", { op: "clear", all_users: false });
    }
  });
  clearAllBtn.addEventListener("click", () => {
    if (!busy && lastData && lastData.admin) {
      submit("memory_danger_op", { op: "clear", all_users: true });
    }
  });
  rebuildBtn.addEventListener("click", () => {
    if (!busy && lastData && lastData.admin) {
      submit("memory_danger_op", { op: "rebuild" });
    }
  });

  dialogCancelBtn.addEventListener("click", () => {
    if (!busy && dialogOp) {
      submit("memory_danger_op", { op: dialogOp, cancel: true });
    }
  });
  dialogConfirmBtn.addEventListener("click", () => {
    if (!busy && dialogOp && dialogCanConfirm) {
      submit("memory_danger_op", { op: dialogOp, confirm: true });
    }
  });
  dangerDialog.addEventListener("cancel", (event) => {
    event.preventDefault();
    if (!busy && dialogOp) {
      submit("memory_danger_op", { op: dialogOp, cancel: true });
    }
  });

  async function start() {
    await bridge.ready();
    buildStageOptions();
    bridge.view.subscribe(({ data }) => render(data));
    bridge.onContext(({ locale }) => {
      if (locale) document.documentElement.lang = locale;
      if (lastData) render(lastData);
    });
  }

  start().catch((failure) => {
    const fallback = bridge
      ? t("action_failed", "操作失败，请重试")
      : "操作失败，请重试";
    errorEl.textContent = (failure && failure.message) || fallback;
  });
})();
