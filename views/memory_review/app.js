// 记忆待审列表卡片：仅通过 window.AstrBotPluginView 官方桥接通信
(function () {
  const bridge = window.AstrBotPluginView;
  const countEl = document.querySelector("#count-badge");
  const overflowEl = document.querySelector("#overflow-badge");
  const openWorkbenchBtn = document.querySelector("#open-workbench");
  const refreshBtn = document.querySelector("#refresh");
  const itemsEl = document.querySelector("#items");
  const noticeEl = document.querySelector("#notice");
  const errorEl = document.querySelector("#error");
  const emptyEl = document.querySelector("#empty");
  const approveAllBtn = document.querySelector("#approve-all");
  const approveAllDialog = document.querySelector("#approve-all-dialog");
  const approveAllTitleEl = document.querySelector("#approve-all-title");
  const approveAllScopeEl = document.querySelector("#approve-all-scope");
  const approveAllWarningEl = document.querySelector("#approve-all-warning");
  const approveAllErrorEl = document.querySelector("#approve-all-error");
  const approveAllCancelBtn = document.querySelector("#approve-all-cancel");
  const approveAllConfirmBtn = document.querySelector("#approve-all-confirm");

  let busy = false;
  let lastData = null;
  let approveAllOpen = false;

  function t(key, fallback) {
    return bridge.t(`views.memory_review.${key}`, fallback);
  }

  function formatTemplate(template, values) {
    let text = String(template || "");
    for (const [key, val] of Object.entries(values)) {
      text = text.replace(`{${key}}`, String(val));
    }
    return text;
  }

  function renderApproveAllDialog() {
    const items = lastData && Array.isArray(lastData.items) ? lastData.items : [];
    const overflowCount = Number((lastData && lastData.overflow_count) || 0);
    approveAllTitleEl.textContent = t("approve_all_title", "批量批准当前待审");
    approveAllScopeEl.textContent = formatTemplate(
      t(
        "approve_all_scope",
        "本次将批准当前列表中的 {count} 条待审操作，不含排队中的 {overflow} 条溢出项。",
      ),
      { count: items.length, overflow: overflowCount },
    );
    approveAllWarningEl.textContent = t(
      "approve_all_warning",
      "批准后会立即逐条执行记忆写入或变更，请确认已了解各条提案内容。",
    );
    approveAllCancelBtn.textContent = t("button_cancel", "取消");
    approveAllConfirmBtn.textContent = t(
      "button_confirm_approve_all",
      "确认批量批准",
    );
    approveAllCancelBtn.disabled = busy;
    approveAllConfirmBtn.disabled = busy || items.length === 0;
  }

  function openApproveAllDialog() {
    if (busy || !lastData) return;
    const items = Array.isArray(lastData.items) ? lastData.items : [];
    if (items.length === 0) return;
    approveAllOpen = true;
    approveAllErrorEl.textContent = "";
    renderApproveAllDialog();
    approveAllDialog.showModal();
  }

  function closeApproveAllDialog() {
    approveAllOpen = false;
    if (approveAllDialog.open) approveAllDialog.close();
  }

  function renderHeader(items, overflowCount) {
    countEl.textContent = formatTemplate(
      t("count_label", "待审争议 {count} 条"),
      { count: items.length },
    );
    if (overflowCount > 0) {
      overflowEl.hidden = false;
      overflowEl.textContent = formatTemplate(
        t("overflow_label", "另有 {count} 条排队中"),
        { count: overflowCount },
      );
    } else {
      overflowEl.hidden = true;
      overflowEl.textContent = "";
    }
    openWorkbenchBtn.textContent = t("button_workbench", "右侧工作台");
    openWorkbenchBtn.hidden = items.length === 0;
    approveAllBtn.textContent = t("button_approve_all", "批量批准当前待审");
    approveAllBtn.hidden = items.length === 0;
    approveAllBtn.disabled = busy || items.length === 0;
    if (approveAllOpen && items.length === 0) {
      closeApproveAllDialog();
    } else if (approveAllOpen) {
      renderApproveAllDialog();
    }
    refreshBtn.textContent = t("button_refresh", "刷新");
  }

  function renderItem(item) {
    const card = document.createElement("div");
    card.className = "item";

    const head = document.createElement("div");
    head.className = "item-head";
    const id = document.createElement("span");
    id.className = "item-id";
    id.textContent = `#${item.id}`;
    const opType = document.createElement("span");
    opType.className = "pill";
    opType.textContent = String(item.op_type || "");
    head.append(id, opType);

    if (item.relation) {
      const rel = document.createElement("span");
      rel.className = "pill";
      rel.textContent = String(item.relation);
      head.append(rel);
    }
    if (typeof item.confidence === "number") {
      const conf = document.createElement("span");
      conf.className = "pill";
      conf.textContent = `${Math.round(item.confidence * 100)}%`;
      head.append(conf);
    }
    if (item.created_at) {
      const createdAt = document.createElement("span");
      createdAt.className = "created-at";
      createdAt.textContent = String(item.created_at);
      head.append(createdAt);
    }
    card.append(head);

    if (item.summary) {
      const summary = document.createElement("p");
      summary.className = "summary";
      summary.textContent = String(item.summary);
      card.append(summary);
    }

    const reasonText = [item.op_reason, item.reason]
      .map((part) => String(part || "").trim())
      .filter(Boolean)
      .join(" · ");
    if (reasonText) {
      const reason = document.createElement("p");
      reason.className = "reason";
      reason.textContent = reasonText;
      card.append(reason);
    }

    const actions = document.createElement("div");
    actions.className = "actions";

    const detailButton = document.createElement("button");
    detailButton.type = "button";
    detailButton.className = "detail";
    detailButton.textContent = t("button_detail", "查看详情");
    detailButton.addEventListener("click", () =>
      submit("inspect", { id: item.id }),
    );

    const approveButton = document.createElement("button");
    approveButton.type = "button";
    approveButton.className = "primary";
    approveButton.textContent = t("button_approve", "通过");
    approveButton.addEventListener("click", () =>
      submit("approve", { id: item.id }),
    );

    const rejectButton = document.createElement("button");
    rejectButton.type = "button";
    rejectButton.textContent = t("button_reject", "废案");
    rejectButton.addEventListener("click", () =>
      submit("reject", { id: item.id }),
    );

    actions.append(detailButton, approveButton, rejectButton);
    card.append(actions);
    return card;
  }

  function renderItems(items) {
    itemsEl.replaceChildren();
    emptyEl.hidden = items.length > 0;
    emptyEl.textContent = t("empty", "无待审争议项");
    for (const item of items) {
      itemsEl.appendChild(renderItem(item));
    }
  }

  function setButtonsDisabled(disabled) {
    for (const button of document.querySelectorAll("button")) {
      button.disabled = disabled;
    }
  }

  function render(data) {
    if (!data || typeof data !== "object") return;
    lastData = data;
    const items = Array.isArray(data.items) ? data.items : [];
    const overflowCount = Number(data.overflow_count || 0);
    renderHeader(items, overflowCount);
    renderItems(items);
    noticeEl.textContent = String(data.notice || "");
    errorEl.textContent = String(data.error || "");
  }

  async function submit(actionId, payload) {
    if (busy) return;
    busy = true;
    noticeEl.textContent = "";
    errorEl.textContent = "";
    approveAllErrorEl.textContent = "";
    setButtonsDisabled(true);
    if (approveAllOpen) renderApproveAllDialog();
    try {
      await bridge.view.action(actionId, payload || {});
      if (actionId === "approve_all") closeApproveAllDialog();
    } catch (failure) {
      const message =
        (failure && failure.message) || t("action_failed", "操作失败，请重试");
      errorEl.textContent = message;
      if (approveAllOpen) approveAllErrorEl.textContent = message;
    } finally {
      busy = false;
      setButtonsDisabled(false);
      if (approveAllOpen) renderApproveAllDialog();
    }
  }

  openWorkbenchBtn.addEventListener("click", () => submit("inspect", {}));
  refreshBtn.addEventListener("click", () => submit("refresh", {}));

  approveAllBtn.addEventListener("click", openApproveAllDialog);
  approveAllCancelBtn.addEventListener("click", () => {
    if (!busy) closeApproveAllDialog();
  });
  approveAllConfirmBtn.addEventListener("click", () => {
    if (!busy && approveAllOpen) submit("approve_all", { confirm: true });
  });
  approveAllDialog.addEventListener("cancel", (event) => {
    event.preventDefault();
    if (!busy) closeApproveAllDialog();
  });

  async function start() {
    await bridge.ready();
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
