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
  let busy = false;
  let lastData = null;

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
    setButtonsDisabled(true);
    try {
      await bridge.view.action(actionId, payload || {});
    } catch (failure) {
      errorEl.textContent =
        (failure && failure.message) || t("action_failed", "操作失败，请重试");
    } finally {
      busy = false;
      setButtonsDisabled(false);
    }
  }

  openWorkbenchBtn.addEventListener("click", () => submit("inspect", {}));
  refreshBtn.addEventListener("click", () => submit("refresh", {}));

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
