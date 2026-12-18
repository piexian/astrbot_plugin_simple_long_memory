// 记忆审核右侧工作台：展示单条待审的完整内容、关联记忆和上下文，并支持同标签切换与裁决
(function () {
  const bridge = window.AstrBotPluginView;
  const positionEl = document.querySelector("#position-badge");
  const overflowEl = document.querySelector("#overflow-badge");
  const selectEl = document.querySelector("#item-select");
  const refreshBtn = document.querySelector("#refresh");
  const noticeEl = document.querySelector("#notice");
  const errorEl = document.querySelector("#error");
  const emptyEl = document.querySelector("#empty");
  const detailEl = document.querySelector("#detail");
  const footerEl = document.querySelector("#footer");
  const prevBtn = document.querySelector("#prev-btn");
  const nextBtn = document.querySelector("#next-btn");
  const approveBtn = document.querySelector("#approve-btn");
  const rejectBtn = document.querySelector("#reject-btn");
  const approveAllBtn = document.querySelector("#approve-all-btn");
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
    return bridge.t(`views.memory_review_detail.${key}`, fallback);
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

  function roleLabel(role) {
    const fallbacks = {
      source: "源记忆",
      target: "目标记忆",
      old: "旧记忆（批准后将被废弃）",
      new: "新记忆（保留）",
      original: "当前原记忆",
      merge_source: "待合并源记忆",
      target_archive: "待归档记忆",
    };
    return t(`role_${role}`, fallbacks[role] || role || "关联记忆");
  }

  function effectText(detail) {
    const opType = detail.op_type || "";
    if (opType === "new_link") {
      return formatTemplate(
        t("effect_new_link", "批准后将在两条记忆间写入 {relation} 关联边。"),
        { relation: detail.relation || "related" },
      );
    }
    if (opType === "contradiction") {
      return t(
        "effect_contradiction",
        "批准后将废弃旧记忆，并保留新记忆。",
      );
    }
    if (opType === "update") {
      return t("effect_update", "批准后将用下方新内容替换原记忆。");
    }
    if (opType === "merge") {
      return t(
        "effect_merge",
        "批准后将写入合并后的记忆，并把所有源记忆标记为已废弃。",
      );
    }
    if (opType === "archive") {
      return t("effect_archive", "批准后将该记忆标记为已废弃。");
    }
    if (opType === "create") {
      return t("effect_create", "批准后将向知识库写入一条新记忆。");
    }
    return "";
  }

  function makePill(text, extraClass) {
    const span = document.createElement("span");
    span.className = extraClass ? `pill ${extraClass}` : "pill";
    span.textContent = text;
    return span;
  }

  function makeMetaChip(label, value) {
    const chip = document.createElement("span");
    chip.className = "meta-chip";
    chip.textContent = `${label}: ${value}`;
    return chip;
  }

  function appendMetaGrid(container, entries) {
    const valid = entries.filter(
      ([, value]) => value !== null && value !== undefined && String(value).trim() !== "",
    );
    if (!valid.length) return;
    const grid = document.createElement("div");
    grid.className = "meta-grid";
    for (const [label, value] of valid) {
      grid.appendChild(makeMetaChip(label, value));
    }
    container.appendChild(grid);
  }

  function renderMemoryCard(mem, detailId) {
    const card = document.createElement("div");
    card.className = "memory-card";
    if (mem.role === "old" || mem.role === "target_archive") {
      card.classList.add("danger-accent");
    } else if (mem.role === "new" || mem.role === "source" || mem.role === "target") {
      card.classList.add("primary-accent");
    }

    const head = document.createElement("div");
    head.className = "memory-card-head";
    const role = document.createElement("span");
    role.className = "memory-role";
    role.textContent = roleLabel(mem.role);
    const uri = document.createElement("span");
    uri.className = "memory-uri";
    uri.textContent = String(mem.uri || "");
    head.append(role, uri);

    if (!mem.found) {
      head.append(makePill(t("status_missing", "未找到"), "danger"));
    } else if (mem.deprecated) {
      head.append(makePill(t("status_deprecated", "已废弃"), "danger"));
    } else {
      head.append(makePill(t("status_active", "活跃"), "accent"));
      if (detailId !== null && detailId !== undefined && mem.uri) {
        const deprecateBtn = document.createElement("button");
        deprecateBtn.type = "button";
        deprecateBtn.className = "danger memory-deprecate-btn";
        deprecateBtn.textContent = t("button_deprecate_memory", "废弃此记忆");
        deprecateBtn.disabled = busy;
        deprecateBtn.addEventListener("click", () =>
          submit("deprecate_memory", { id: detailId, uri: mem.uri }),
        );
        head.append(deprecateBtn);
      }
    }
    card.appendChild(head);

    if (!mem.found) {
      const missing = document.createElement("p");
      missing.className = "memory-missing";
      missing.textContent = t(
        "memory_not_found",
        "知识库中未找到该 URI 对应的记忆，可能已被删除或尚未落库。",
      );
      card.appendChild(missing);
      return card;
    }

    const body = document.createElement("p");
    body.className = "memory-body";
    body.textContent = String(mem.content || "");
    card.appendChild(body);

    const entities = Array.isArray(mem.entities) ? mem.entities.join(", ") : "";
    const topics = Array.isArray(mem.topics) ? mem.topics.join(", ") : "";
    appendMetaGrid(card, [
      [t("meta_domain", "域"), mem.domain],
      [t("meta_scope", "作用域"), mem.scope],
      [t("meta_subject", "主体"), mem.subject],
      [t("meta_importance", "重要性"), mem.importance],
      [t("meta_recall_count", "召回次数"), mem.recall_count],
      [t("meta_disclosure", "触发条件"), mem.disclosure],
      [t("meta_entities", "实体"), entities],
      [t("meta_topics", "主题"), topics],
      [t("meta_created_at", "创建时间"), mem.created_at],
    ]);
    return card;
  }

  function renderDetail(detail) {
    detailEl.replaceChildren();
    if (!detail) return;

    // 头部概览
    const headSection = document.createElement("section");
    headSection.className = "section";
    const headRow = document.createElement("div");
    headRow.className = "detail-head";
    const idEl = document.createElement("span");
    idEl.className = "item-id";
    idEl.textContent = `#${detail.id}`;
    headRow.append(idEl, makePill(String(detail.op_type || ""), "accent"));
    if (detail.relation) {
      headRow.append(makePill(String(detail.relation), ""));
    }
    if (typeof detail.confidence === "number") {
      headRow.append(
        makePill(
          formatTemplate(t("confidence_label", "置信度 {value}%"), {
            value: Math.round(detail.confidence * 100),
          }),
          "",
        ),
      );
    }
    if (detail.controversial) {
      headRow.append(makePill(t("controversial_label", "争议"), "danger"));
    }
    if (detail.created_at) {
      const timeEl = document.createElement("span");
      timeEl.className = "created-at";
      timeEl.textContent = String(detail.created_at);
      headRow.append(timeEl);
    }
    headSection.appendChild(headRow);

    const effect = effectText(detail);
    if (effect) {
      const effectEl = document.createElement("p");
      effectEl.className = "effect-note";
      effectEl.textContent = effect;
      headSection.appendChild(effectEl);
    }
    detailEl.appendChild(headSection);

    // 审核结论与提案理由
    if (detail.verdict_reason || detail.op_reason) {
      const reasonSection = document.createElement("section");
      reasonSection.className = "section";
      const title = document.createElement("h3");
      title.className = "section-title";
      title.textContent = t("section_reasons", "审核与提案理由");
      reasonSection.appendChild(title);

      if (detail.verdict_reason) {
        const group = document.createElement("div");
        group.className = "reason-group";
        const label = document.createElement("span");
        label.className = "reason-label";
        label.textContent = t("label_verdict_reason", "审核员结论");
        const text = document.createElement("p");
        text.className = "text-block";
        text.textContent = String(detail.verdict_reason);
        group.append(label, text);
        reasonSection.appendChild(group);
      }

      if (detail.op_reason) {
        const group = document.createElement("div");
        group.className = "reason-group";
        const label = document.createElement("span");
        label.className = "reason-label";
        label.textContent = t("label_op_reason", "提案理由");
        const text = document.createElement("p");
        text.className = "text-block";
        text.textContent = String(detail.op_reason);
        group.append(label, text);
        reasonSection.appendChild(group);
      }
      detailEl.appendChild(reasonSection);
    }

    // 建议写入/更新/合并的新内容
    if (detail.proposed_content) {
      const proposedSection = document.createElement("section");
      proposedSection.className = "section";
      const title = document.createElement("h3");
      title.className = "section-title";
      if (detail.op_type === "update") {
        title.textContent = t("section_proposed_update", "建议更新为");
      } else if (detail.op_type === "merge") {
        title.textContent = t("section_proposed_merge", "合并后内容");
      } else {
        title.textContent = t("section_proposed_create", "建议写入内容");
      }
      const contentBox = document.createElement("p");
      contentBox.className = "text-block";
      contentBox.textContent = String(detail.proposed_content);
      proposedSection.append(title, contentBox);

      const meta = detail.proposed_meta || {};
      const subjects = Array.isArray(meta.subjects) ? meta.subjects.join(", ") : "";
      const entities = Array.isArray(meta.entities) ? meta.entities.join(", ") : "";
      const topics = Array.isArray(meta.topics) ? meta.topics.join(", ") : "";
      appendMetaGrid(proposedSection, [
        [t("meta_domain", "域"), meta.domain],
        [t("meta_scope", "作用域"), meta.scope],
        [t("meta_subject", "主体"), meta.subject || subjects],
        [t("meta_importance", "重要性"), meta.importance],
        [t("meta_disclosure", "触发条件"), meta.disclosure],
        [t("meta_entities", "实体"), entities],
        [t("meta_topics", "主题"), topics],
        [t("meta_umo", "来源会话"), meta.umo],
      ]);
      detailEl.appendChild(proposedSection);
    }

    // 涉及的存量记忆内容
    const memories = Array.isArray(detail.memories) ? detail.memories : [];
    if (memories.length > 0) {
      const memSection = document.createElement("section");
      memSection.className = "section";
      const title = document.createElement("h3");
      title.className = "section-title";
      title.textContent = t("section_memories", "涉及记忆内容");
      const list = document.createElement("div");
      list.className = "memory-list";
      for (const mem of memories) {
        list.appendChild(renderMemoryCard(mem, detail.id));
      }
      memSection.append(title, list);
      detailEl.appendChild(memSection);
    }

    // 来源对话摘录
    if (detail.source_excerpt) {
      const excerptSection = document.createElement("section");
      excerptSection.className = "section";
      const head = document.createElement("div");
      head.className = "excerpt-head";
      const title = document.createElement("h3");
      title.className = "section-title";
      title.textContent = t("section_excerpt", "来源对话摘录");
      head.appendChild(title);
      if (detail.truncated_block) {
        head.appendChild(
          makePill(t("truncated_block", "原始对话块已截断"), "danger"),
        );
      }
      const box = document.createElement("p");
      box.className = "text-block";
      box.textContent = String(detail.source_excerpt);
      excerptSection.append(head, box);
      detailEl.appendChild(excerptSection);
    }
  }

  function currentNeighbors(items, selectedId) {
    const idx = items.findIndex((item) => item.id === selectedId);
    if (idx < 0) return { index: -1, prevId: null, nextId: null };
    return {
      index: idx,
      prevId: idx > 0 ? items[idx - 1].id : null,
      nextId: idx < items.length - 1 ? items[idx + 1].id : null,
    };
  }

  function setControlsDisabled(disabled) {
    selectEl.disabled = disabled || selectEl.options.length === 0;
    refreshBtn.disabled = disabled;
    for (const btn of detailEl.querySelectorAll(".memory-deprecate-btn")) {
      btn.disabled = disabled;
    }
    if (disabled) {
      prevBtn.disabled = true;
      nextBtn.disabled = true;
      approveBtn.disabled = true;
      rejectBtn.disabled = true;
      approveAllBtn.disabled = true;
      approveAllConfirmBtn.disabled = true;
    } else if (lastData) {
      updateNavAndFooterState(lastData);
    }
  }

  function updateNavAndFooterState(data) {
    const items = Array.isArray(data.items) ? data.items : [];
    const selected = data.selected || null;
    const { prevId, nextId } = currentNeighbors(items, selected ? selected.id : null);
    prevBtn.disabled = busy || prevId === null;
    nextBtn.disabled = busy || nextId === null;
    approveBtn.disabled = busy || !selected;
    rejectBtn.disabled = busy || !selected;
    selectEl.disabled = busy || items.length === 0;
    refreshBtn.disabled = busy;
    approveAllBtn.hidden = items.length === 0;
    approveAllBtn.disabled = busy || items.length === 0;
  }

  function render(data) {
    if (!data || typeof data !== "object") return;
    lastData = data;
    const items = Array.isArray(data.items) ? data.items : [];
    const selected = data.selected || null;
    const overflowCount = Number(data.overflow_count || 0);
    const { index } = currentNeighbors(items, selected ? selected.id : null);

    if (items.length > 0 && index >= 0) {
      positionEl.textContent = `${index + 1} / ${items.length}`;
    } else {
      positionEl.textContent = formatTemplate(
        t("count_empty", "待审 {count} 条"),
        { count: items.length },
      );
    }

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

    selectEl.replaceChildren();
    selectEl.hidden = items.length === 0;
    for (const item of items) {
      const option = document.createElement("option");
      option.value = String(item.id);
      const preview = item.preview ? ` ${item.preview}` : "";
      option.textContent = `#${item.id} [${item.op_type || ""}]${preview}`;
      if (selected && item.id === selected.id) {
        option.selected = true;
      }
      selectEl.appendChild(option);
    }

    refreshBtn.textContent = t("button_refresh", "刷新");
    approveAllBtn.textContent = t("button_approve_all", "批量批准当前待审");
    prevBtn.textContent = t("button_prev", "上一条");
    nextBtn.textContent = t("button_next", "下一条");
    approveBtn.textContent = t("button_approve", "通过并执行");
    rejectBtn.textContent = t("button_reject", "废案");

    noticeEl.textContent = String(data.notice || "");
    errorEl.textContent = String(data.error || "");

    const hasDetail = Boolean(selected);
    emptyEl.hidden = hasDetail;
    emptyEl.textContent = t("empty", "当前无待审争议项");
    footerEl.hidden = !hasDetail;
    renderDetail(selected);
    if (approveAllOpen && items.length === 0) {
      closeApproveAllDialog();
    } else if (approveAllOpen) {
      renderApproveAllDialog();
    }
    updateNavAndFooterState(data);
  }

  async function submit(actionId, payload) {
    if (busy) return;
    busy = true;
    noticeEl.textContent = "";
    errorEl.textContent = "";
    approveAllErrorEl.textContent = "";
    setControlsDisabled(true);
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
      setControlsDisabled(false);
      if (approveAllOpen) renderApproveAllDialog();
    }
  }

  selectEl.addEventListener("change", () => {
    const id = Number(selectEl.value);
    if (Number.isInteger(id)) {
      submit("select", { id });
    }
  });

  refreshBtn.addEventListener("click", () => {
    const currentId = lastData && lastData.selected ? lastData.selected.id : null;
    submit("refresh", currentId !== null ? { id: currentId } : {});
  });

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

  prevBtn.addEventListener("click", () => {
    if (!lastData || !lastData.selected) return;
    const items = Array.isArray(lastData.items) ? lastData.items : [];
    const { prevId } = currentNeighbors(items, lastData.selected.id);
    if (prevId !== null) submit("select", { id: prevId });
  });

  nextBtn.addEventListener("click", () => {
    if (!lastData || !lastData.selected) return;
    const items = Array.isArray(lastData.items) ? lastData.items : [];
    const { nextId } = currentNeighbors(items, lastData.selected.id);
    if (nextId !== null) submit("select", { id: nextId });
  });

  approveBtn.addEventListener("click", () => {
    if (lastData && lastData.selected) {
      submit("approve", { id: lastData.selected.id });
    }
  });

  rejectBtn.addEventListener("click", () => {
    if (lastData && lastData.selected) {
      submit("reject", { id: lastData.selected.id });
    }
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
