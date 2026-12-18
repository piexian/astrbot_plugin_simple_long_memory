// 记忆右侧工作台：新建与编辑记忆、差异保存、废弃/恢复/删除确认及双向关联跳转
(function () {
  const bridge = window.AstrBotPluginView;
  const modeBadgeEl = document.querySelector("#mode-badge");
  const statusPillEl = document.querySelector("#status-pill");
  const versionBadgeEl = document.querySelector("#version-badge");
  const uriTextEl = document.querySelector("#uri-text");
  const noticeEl = document.querySelector("#notice");
  const errorEl = document.querySelector("#error");
  const sectionContentEl = document.querySelector("#section-content");
  const contentLabelEl = document.querySelector("#content-label");
  const contentInput = document.querySelector("#content-input");
  const contentView = document.querySelector("#content-view");
  const disclosureLabelEl = document.querySelector("#disclosure-label");
  const disclosureInput = document.querySelector("#disclosure-input");
  const disclosureView = document.querySelector("#disclosure-view");
  const sectionMetaEl = document.querySelector("#section-meta");
  const importanceLabelEl = document.querySelector("#importance-label");
  const importanceEditEl = document.querySelector("#importance-edit");
  const importanceTicksEl = document.querySelector("#importance-ticks");
  const importanceInput = document.querySelector("#importance-input");
  const importanceValueEl = document.querySelector("#importance-value");
  const importanceView = document.querySelector("#importance-view");
  const scopeLabelEl = document.querySelector("#scope-label");
  const scopeSelect = document.querySelector("#scope-select");
  const scopeView = document.querySelector("#scope-view");
  const domainLabelEl = document.querySelector("#domain-label");
  const domainSelect = document.querySelector("#domain-select");
  const domainView = document.querySelector("#domain-view");
  const ownerIdGroup = document.querySelector("#owner-id-group");
  const ownerIdLabelEl = document.querySelector("#owner-id-label");
  const ownerIdInput = document.querySelector("#owner-id-input");
  const ownerIdHintEl = document.querySelector("#owner-id-hint");
  const ownerLabelEl = document.querySelector("#owner-label");
  const ownerView = document.querySelector("#owner-view");
  const sectionLinksEl = document.querySelector("#section-links");
  const linksEmptyEl = document.querySelector("#links-empty");
  const linksListEl = document.querySelector("#links-list");
  const footerEl = document.querySelector("#footer");
  const dirtyBadgeEl = document.querySelector("#dirty-badge");
  const deleteBtn = document.querySelector("#delete-btn");
  const toggleDeprecatedBtn = document.querySelector("#toggle-deprecated-btn");
  const saveBtn = document.querySelector("#save-btn");
  const confirmDialog = document.querySelector("#confirm-dialog");
  const confirmTitleEl = document.querySelector("#confirm-title");
  const confirmMessageEl = document.querySelector("#confirm-message");
  const confirmCancelBtn = document.querySelector("#confirm-cancel");
  const confirmOkBtn = document.querySelector("#confirm-ok");

  const SCOPES = ["personal", "group", "conversation", "global"];
  const DOMAINS = ["facts", "events", "context", "preferences", "user_profile"];
  const SCOPE_FALLBACKS = {
    personal: "个人",
    group: "群聊",
    conversation: "会话",
    global: "全局",
  };
  const DOMAIN_FALLBACKS = {
    facts: "事实",
    events: "事件",
    context: "上下文",
    preferences: "偏好",
    user_profile: "用户画像",
  };

  let busy = false;
  let lastData = null;
  let currentKey = null;
  let initialFields = null;
  let dirty = false;
  let localHint = "";
  let submitError = "";
  let optionsLocale = null;
  let pendingConfirm = null;

  function t(key, fallback) {
    return bridge.t(`views.memory_editor.${key}`, fallback);
  }

  function formatTemplate(template, values) {
    let text = String(template || "");
    for (const [key, val] of Object.entries(values)) {
      text = text.replace(`{${key}}`, String(val));
    }
    return text;
  }

  function scopeLabelText(value) {
    const key = String(value || "");
    return t(`scope_${key}`, SCOPE_FALLBACKS[key] || key);
  }

  function domainLabelText(value) {
    const key = String(value || "");
    return t(`domain_${key}`, DOMAIN_FALLBACKS[key] || key);
  }

  function isNew(data) {
    return !String((data && data.uri) || "");
  }

  function canEdit(data) {
    return Boolean(data && !data.deleted && data.can_edit);
  }

  function normalizeImportance(value, scope) {
    const num = Number(value);
    if (!Number.isFinite(num) || num < 1) return scope === "global" ? 5 : 3;
    return Math.min(5, Math.max(1, Math.round(num)));
  }

  function fieldsFromData(data) {
    const scope = String((data && data.scope) || "personal");
    return {
      content: String((data && data.content) || ""),
      disclosure: String((data && data.disclosure) || ""),
      importance: normalizeImportance(data && data.importance, scope),
      scope,
      domain: String((data && data.domain) || "facts"),
      owner_id: String((data && data.owner_id) || ""),
    };
  }

  function baselineFromData(data) {
    const fallback = fieldsFromData(data);
    const original = data && data.original;
    if (!original || typeof original !== "object" || isNew(data)) {
      return fallback;
    }
    const scope = String(original.scope || fallback.scope);
    return {
      content:
        original.content === undefined
          ? fallback.content
          : String(original.content || ""),
      disclosure:
        original.disclosure === undefined
          ? fallback.disclosure
          : String(original.disclosure || ""),
      importance:
        original.importance === undefined
          ? fallback.importance
          : normalizeImportance(original.importance, scope),
      scope,
      domain:
        original.domain === undefined
          ? fallback.domain
          : String(original.domain || "facts"),
      owner_id: fallback.owner_id,
    };
  }

  function editableFieldNames(data) {
    if (!canEdit(data)) return [];
    const names = ["content", "disclosure", "importance"];
    if (data.admin) names.push("scope");
    if (data.admin || isNew(data)) names.push("domain");
    if (data.admin && isNew(data)) names.push("owner_id");
    return names;
  }

  function ensureOption(selectEl, value, label) {
    if (!value) return;
    const exists = Array.from(selectEl.options).some(
      (option) => option.value === value,
    );
    if (!exists) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = label;
      selectEl.appendChild(option);
    }
  }

  function buildOptions(selectEl, values, labelFor) {
    const selected = selectEl.value;
    selectEl.replaceChildren();
    for (const value of values) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = labelFor(value);
      selectEl.appendChild(option);
    }
    if (values.includes(selected)) selectEl.value = selected;
  }

  function writeForm(fields) {
    ensureOption(scopeSelect, fields.scope, scopeLabelText(fields.scope));
    ensureOption(domainSelect, fields.domain, domainLabelText(fields.domain));
    contentInput.value = fields.content;
    disclosureInput.value = fields.disclosure;
    importanceInput.value = String(fields.importance);
    scopeSelect.value = fields.scope;
    domainSelect.value = fields.domain;
    ownerIdInput.value = fields.owner_id;
    updateImportanceOutput();
  }

  function readForm() {
    return {
      content: contentInput.value,
      disclosure: disclosureInput.value,
      importance: normalizeImportance(importanceInput.value, scopeSelect.value),
      scope: scopeSelect.value,
      domain: domainSelect.value,
      owner_id: ownerIdInput.value,
    };
  }

  function updateImportanceOutput() {
    importanceValueEl.textContent = `${importanceInput.value} / 5`;
  }

  function setTextWithEmpty(el, value, emptyFallback) {
    const text = String(value || "");
    el.textContent = text || emptyFallback;
    el.classList.toggle("muted", !text);
  }

  function updateDirtyState() {
    if (!lastData) return;
    const editable = editableFieldNames(lastData);
    const current = readForm();
    dirty =
      editable.length > 0 &&
      editable.some((name) => current[name] !== initialFields[name]);
    dirtyBadgeEl.hidden = !dirty || Boolean(lastData.deleted);
    dirtyBadgeEl.textContent = t("dirty_label", "有未保存的修改");
    const hasContent = Boolean(current.content.trim());
    saveBtn.disabled =
      busy ||
      !editable.length ||
      !hasContent ||
      (!isNew(lastData) && !dirty);
    updateImportanceOutput();
  }

  function makePill(text, extraClass) {
    const span = document.createElement("span");
    span.className = extraClass ? `pill ${extraClass}` : "pill";
    span.textContent = text;
    return span;
  }

  function openLinkedMemory(uri) {
    if (busy || !uri) return;
    if (dirty) {
      askConfirm({
        title: t("confirm_discard_title", "放弃未保存的修改？"),
        message: t(
          "confirm_discard_message",
          "当前有未保存的修改，切换关联条目后将丢失这些修改。",
        ),
        okText: t("button_discard", "放弃并切换"),
        danger: true,
        onConfirm: () => submit("memory_detail", { uri }),
      });
      return;
    }
    submit("memory_detail", { uri });
  }

  function renderLinks(links) {
    linksListEl.replaceChildren();
    linksEmptyEl.hidden = links.length > 0;
    linksEmptyEl.textContent = t("links_empty", "暂无关联记忆");
    for (const link of links) {
      const uri = String((link && link.uri) || "");
      if (!uri) continue;
      const button = document.createElement("button");
      button.type = "button";
      button.className = "link-item";
      button.disabled = busy;

      const direction = link.direction === "in" ? "in" : "out";
      button.appendChild(
        makePill(
          direction === "in"
            ? t("link_direction_in", "被引用")
            : t("link_direction_out", "指向"),
          "accent",
        ),
      );
      if (link.relation_type) {
        button.appendChild(makePill(String(link.relation_type)));
      }
      const confidence = Number(link.confidence);
      if (Number.isFinite(confidence) && link.confidence !== null) {
        button.appendChild(
          makePill(
            formatTemplate(t("link_confidence", "置信度 {value}%"), {
              value: Math.round(confidence * 100),
            }),
          ),
        );
      }
      const uriEl = document.createElement("span");
      uriEl.className = "link-uri";
      uriEl.textContent = uri;
      button.appendChild(uriEl);
      button.appendChild(makePill(t("link_open", "查看")));

      button.addEventListener("click", () => openLinkedMemory(uri));
      linksListEl.appendChild(button);
    }
  }

  function updateActionState() {
    if (!lastData) return;
    const editable = canEdit(lastData);
    const deleted = Boolean(lastData.deleted);
    footerEl.hidden = deleted;
    saveBtn.hidden = !editable || deleted;
    deleteBtn.hidden = !lastData.can_manage || deleted;
    toggleDeprecatedBtn.hidden = !lastData.can_manage || deleted;
    toggleDeprecatedBtn.textContent = lastData.deprecated
      ? t("button_restore", "恢复")
      : t("button_deprecate", "废弃");
    deleteBtn.textContent = t("button_delete", "删除");
    saveBtn.textContent = isNew(lastData)
      ? t("button_create", "创建记忆")
      : t("button_save", "保存修改");
    deleteBtn.disabled = busy;
    toggleDeprecatedBtn.disabled = busy;

    for (const button of linksListEl.querySelectorAll("button")) {
      button.disabled = busy;
    }
    scopeSelect.disabled = busy;
    domainSelect.disabled = busy;
    importanceInput.disabled = busy;
    if (confirmDialog.open) {
      confirmCancelBtn.disabled = busy;
      confirmOkBtn.disabled = busy;
    }
  }

  function render(data) {
    if (!data || typeof data !== "object") return;
    const previousVersion = lastData ? lastData.version : null;
    lastData = data;
    const uri = String(data.uri || "");
    const key = uri || "__new__";
    const incoming = fieldsFromData(data);

    const baseline = baselineFromData(data);

    if (key !== currentKey) {
      currentKey = key;
      initialFields = baseline;
      localHint = "";
      writeForm(incoming);
    } else {
      const editable = editableFieldNames(data);
      const current = readForm();
      const savedMatchesForm = editable.every(
        (name) => current[name] === incoming[name],
      );
      if (!dirty || savedMatchesForm) {
        initialFields = baseline;
        writeForm(incoming);
      } else {
        if (
          previousVersion !== null &&
          previousVersion !== undefined &&
          data.version !== previousVersion
        ) {
          localHint = t(
            "external_update",
            "记忆已在其他操作中更新，当前草稿已保留，请核对后再保存。",
          );
        }
        initialFields = baseline;
      }
    }

    const editable = canEdit(data);
    const newEntry = isNew(data);
    const fields = readForm();
    const canEditScope = editable && Boolean(data.admin);
    const canEditDomain = editable && (Boolean(data.admin) || newEntry);
    const canEditOwnerId =
      editable && Boolean(data.admin) && newEntry && fields.scope === "personal";

    document.title = t("title", "记忆编辑");
    modeBadgeEl.textContent = newEntry
      ? t("mode_create", "新建记忆")
      : editable
        ? t("mode_edit", "编辑记忆")
        : t("mode_readonly", "记忆详情");
    if (data.deleted) {
      statusPillEl.textContent = t("status_deleted", "已删除");
      statusPillEl.className = "pill danger";
    } else if (data.deprecated) {
      statusPillEl.textContent = t("status_deprecated", "已废弃");
      statusPillEl.className = "pill danger";
    } else {
      statusPillEl.textContent = t("status_active", "活跃");
      statusPillEl.className = "pill accent";
    }
    versionBadgeEl.hidden =
      newEntry || data.version === null || data.version === undefined;
    versionBadgeEl.textContent = formatTemplate(t("version_label", "版本 {value}"), {
      value: data.version,
    });
    uriTextEl.textContent = uri;

    sectionContentEl.textContent = t("section_content", "记忆内容");
    contentLabelEl.textContent = t("label_content", "正文");
    disclosureLabelEl.textContent = t("label_disclosure", "触发条件");
    disclosureInput.placeholder = t(
      "disclosure_placeholder",
      "在什么场景下应召回这条记忆（可选）",
    );
    contentInput.hidden = !editable;
    contentView.hidden = editable;
    disclosureInput.hidden = !editable;
    disclosureView.hidden = editable;
    if (!editable) {
      setTextWithEmpty(contentView, fields.content, t("empty_content", "（空）"));
      setTextWithEmpty(
        disclosureView,
        fields.disclosure,
        t("empty_disclosure", "（未设置）"),
      );
    }

    sectionMetaEl.textContent = t("section_meta", "属性");
    importanceLabelEl.textContent = t("label_importance", "重要度");
    importanceEditEl.hidden = !editable;
    importanceTicksEl.hidden = !editable;
    importanceView.hidden = editable;
    if (!editable) {
      importanceView.textContent = formatTemplate(
        t("importance_value", "{value} / 5"),
        { value: fields.importance },
      );
    }

    scopeLabelEl.textContent = t("label_scope", "作用域");
    scopeSelect.hidden = !canEditScope;
    scopeView.hidden = canEditScope;
    if (!canEditScope) scopeView.textContent = scopeLabelText(fields.scope);

    domainLabelEl.textContent = t("label_domain", "记忆域");
    domainSelect.hidden = !canEditDomain;
    domainView.hidden = canEditDomain;
    if (!canEditDomain) domainView.textContent = domainLabelText(fields.domain);

    ownerIdGroup.hidden = !canEditOwnerId;
    ownerIdLabelEl.textContent = t("label_owner_id", "代写用户 ID");
    ownerIdInput.placeholder = t("owner_id_placeholder", "留空则归属当前管理员");
    ownerIdHintEl.textContent = t(
      "owner_id_hint",
      "仅新建个人记忆时生效；填写平台原始用户 ID。",
    );

    ownerLabelEl.textContent = t("label_owner", "归属");
    let ownerText = String(data.owner || "").trim();
    if (canEditOwnerId && fields.owner_id.trim()) {
      ownerText = fields.owner_id.trim();
    }
    if (!ownerText) {
      ownerText = fields.scope === "global"
        ? t("owner_global", "全局共享")
        : newEntry
          ? t("owner_self", "当前用户")
          : t("empty_owner", "（未设置）");
    }
    ownerView.textContent = ownerText;

    sectionLinksEl.textContent = t("section_links", "一跳关联");
    const locale = bridge.getLocale ? bridge.getLocale() : "";
    if (optionsLocale !== locale || scopeSelect.options.length === 0) {
      buildOptions(scopeSelect, SCOPES, scopeLabelText);
      buildOptions(domainSelect, DOMAINS, domainLabelText);
      optionsLocale = locale;
    }
    ensureOption(scopeSelect, fields.scope, scopeLabelText(fields.scope));
    ensureOption(domainSelect, fields.domain, domainLabelText(fields.domain));

    noticeEl.textContent = String(data.notice || "") || localHint;
    errorEl.textContent = String(data.error || "") || submitError;
    renderLinks(Array.isArray(data.links) ? data.links : []);
    updateDirtyState();
    updateActionState();
  }

  function askConfirm({ title, message, okText, danger, onConfirm }) {
    if (typeof confirmDialog.showModal !== "function") {
      errorEl.textContent = t(
        "dialog_unsupported",
        "当前环境不支持确认弹窗，操作已取消。",
      );
      return;
    }
    pendingConfirm = onConfirm;
    confirmDialog.returnValue = "";
    confirmTitleEl.textContent = title;
    confirmMessageEl.textContent = message;
    confirmCancelBtn.textContent = t("button_cancel", "取消");
    confirmOkBtn.textContent = okText;
    confirmOkBtn.className = danger ? "danger" : "primary";
    confirmDialog.showModal();
  }

  function buildSavePayload() {
    const current = readForm();
    const uri = String((lastData && lastData.uri) || "");
    const payload = { uri };
    if (isNew(lastData)) {
      payload.content = current.content;
      payload.disclosure = current.disclosure;
      payload.importance = current.importance;
      payload.domain = current.domain;
      if (lastData.admin) {
        payload.scope = current.scope;
        if (current.scope === "personal" && current.owner_id.trim()) {
          payload.owner_id = current.owner_id.trim();
        }
      }
      return payload;
    }
    for (const name of editableFieldNames(lastData)) {
      if (current[name] !== initialFields[name]) {
        payload[name] = current[name];
      }
    }
    return payload;
  }

  async function submit(actionId, payload) {
    if (busy) return;
    busy = true;
    submitError = "";
    updateActionState();
    noticeEl.textContent = "";
    errorEl.textContent = "";
    try {
      await bridge.view.action(actionId, payload);
      if (actionId === "memory_save" && lastData) {
        initialFields = baselineFromData(lastData);
        writeForm(fieldsFromData(lastData));
      }
    } catch (failure) {
      if (failure && failure.code === "REVISION_CONFLICT") {
        localHint = t(
          "revision_conflict",
          "记忆已在其他操作中更新，当前草稿已保留，请核对后重试。",
        );
        submitError = localHint;
      } else {
        submitError =
          (failure && failure.message) ||
          t("action_failed", "操作失败，请重试");
      }
    } finally {
      busy = false;
      if (lastData) render(lastData);
    }
  }

  function onFormChanged() {
    localHint = "";
    updateDirtyState();
    if (lastData && isNew(lastData) && lastData.admin) {
      const fields = readForm();
      ownerIdGroup.hidden = fields.scope !== "personal";
      const typedOwner = fields.owner_id.trim();
      ownerView.textContent =
        typedOwner ||
        (fields.scope === "global"
          ? t("owner_global", "全局共享")
          : t("owner_self", "当前用户"));
    }
  }

  contentInput.addEventListener("input", onFormChanged);
  disclosureInput.addEventListener("input", onFormChanged);
  ownerIdInput.addEventListener("input", onFormChanged);
  domainSelect.addEventListener("change", onFormChanged);
  importanceInput.addEventListener("input", updateDirtyState);
  scopeSelect.addEventListener("change", () => {
    if (scopeSelect.value === "global") importanceInput.value = "5";
    if (scopeSelect.value !== "personal") ownerIdInput.value = "";
    onFormChanged();
  });

  saveBtn.addEventListener("click", () => {
    if (busy || !lastData || !canEdit(lastData) || saveBtn.disabled) return;
    const payload = buildSavePayload();
    if (!isNew(lastData) && Object.keys(payload).length <= 1) return;
    submit("memory_save", payload);
  });

  toggleDeprecatedBtn.addEventListener("click", () => {
    if (busy || !lastData || !lastData.can_manage || lastData.deleted) return;
    const uri = String(lastData.uri || "");
    const target = !Boolean(lastData.deprecated);
    askConfirm({
      title: target
        ? t("confirm_deprecate_title", "废弃这条记忆？")
        : t("confirm_restore_title", "恢复这条记忆？"),
      message: target
        ? t("confirm_deprecate_message", "废弃后将不再参与召回，仍可恢复。")
        : t("confirm_restore_message", "恢复后该记忆将重新参与召回。"),
      okText: target
        ? t("button_deprecate", "确认废弃")
        : t("button_restore", "确认恢复"),
      danger: target,
      onConfirm: () =>
        submit("memory_toggle_deprecated", {
          uri,
          deprecated: target,
          confirm: true,
        }),
    });
  });

  deleteBtn.addEventListener("click", () => {
    if (busy || !lastData || !lastData.can_manage || lastData.deleted) return;
    const uri = String(lastData.uri || "");
    askConfirm({
      title: t("confirm_delete_title", "永久删除这条记忆？"),
      message: t(
        "confirm_delete_message",
        "删除后无法恢复，请确认是否继续。",
      ),
      okText: t("button_delete", "确认删除"),
      danger: true,
      onConfirm: () => submit("memory_delete", { uri, confirm: true }),
    });
  });

  function closeConfirm(result) {
    if (confirmDialog.open) confirmDialog.close(result);
  }

  confirmCancelBtn.addEventListener("click", () => closeConfirm("cancel"));
  confirmOkBtn.addEventListener("click", () => closeConfirm("confirm"));

  confirmDialog.addEventListener("close", () => {
    const action = pendingConfirm;
    const confirmed = confirmDialog.returnValue === "confirm";
    pendingConfirm = null;
    confirmDialog.returnValue = "";
    if (confirmed && typeof action === "function") action();
  });

  document.addEventListener("keydown", (event) => {
    if (
      (event.ctrlKey || event.metaKey) &&
      event.key === "Enter" &&
      !event.isComposing
    ) {
      event.preventDefault();
      if (!saveBtn.hidden && !saveBtn.disabled) saveBtn.click();
    }
  });

  async function start() {
    await bridge.ready();
    bridge.view.subscribe(({ data }) => {
      submitError = "";
      render(data);
    });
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
