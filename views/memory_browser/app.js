// 记忆浏览卡片：关键词检索、管理员筛选、分页，并通过官方桥接打开右侧编辑工作台
(function () {
  const bridge = window.AstrBotPluginView;
  const titleEl = document.querySelector("#view-title");
  const modeBadgeEl = document.querySelector("#mode-badge");
  const countEl = document.querySelector("#count-badge");
  const truncatedEl = document.querySelector("#truncated-badge");
  const refreshBtn = document.querySelector("#refresh-btn");
  const createBtn = document.querySelector("#create-btn");
  const queryLabel = document.querySelector("#query-label");
  const queryInput = document.querySelector("#query-input");
  const searchBtn = document.querySelector("#search-btn");
  const adminFiltersEl = document.querySelector("#admin-filters");
  const allUsersInput = document.querySelector("#all-users-input");
  const allUsersLabel = document.querySelector("#all-users-label");
  const scopeLabel = document.querySelector("#scope-label");
  const scopeSelect = document.querySelector("#scope-select");
  const domainLabel = document.querySelector("#domain-label");
  const domainSelect = document.querySelector("#domain-select");
  const userIdLabel = document.querySelector("#user-id-label");
  const userIdInput = document.querySelector("#user-id-input");
  const deprecatedWrap = document.querySelector("#deprecated-wrap");
  const deprecatedInput = document.querySelector("#deprecated-input");
  const deprecatedLabel = document.querySelector("#deprecated-label");
  const noticeEl = document.querySelector("#notice");
  const errorEl = document.querySelector("#error");
  const emptyEl = document.querySelector("#empty");
  const itemsEl = document.querySelector("#items");
  const pagerEl = document.querySelector("#pager");
  const prevBtn = document.querySelector("#prev-btn");
  const pageInfoEl = document.querySelector("#page-info");
  const nextBtn = document.querySelector("#next-btn");

  const SCOPES = ["", "personal", "group", "conversation", "global"];
  const DOMAINS = ["", "facts", "events", "context", "preferences", "user_profile"];
  const SCOPE_FALLBACKS = {
    "": "全部范围",
    personal: "个人",
    group: "群聊",
    conversation: "会话",
    global: "全局",
  };
  const DOMAIN_FALLBACKS = {
    "": "全部域",
    facts: "事实",
    events: "事件",
    context: "上下文",
    preferences: "偏好",
    user_profile: "用户画像",
  };

  let busy = false;
  let lastData = null;
  let appliedFilters = null;
  let formFilters = null;
  let optionsLocale = null;

  function t(key, fallback) {
    return bridge.t(`views.memory_browser.${key}`, fallback);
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
    const fallback = SCOPE_FALLBACKS[key] || key;
    return key ? t(`scope_${key}`, fallback) : t("scope_all", fallback);
  }

  function domainLabelText(value) {
    const key = String(value || "");
    const fallback = DOMAIN_FALLBACKS[key] || key;
    return key ? t(`domain_${key}`, fallback) : t("domain_all", fallback);
  }

  function normalizeFilters(data) {
    const admin = Boolean(data && data.admin);
    return {
      query: String((data && data.query) || ""),
      all_users: Boolean(admin && data && data.all_users),
      scope: admin ? String((data && data.scope) || "") : "",
      domain: admin ? String((data && data.domain) || "") : "",
      user_id: admin ? String((data && data.user_id) || "") : "",
      deprecated: Boolean(admin && data && data.deprecated),
    };
  }

  function sameFilters(left, right) {
    if (!left || !right) return false;
    return (
      left.query === right.query &&
      left.all_users === right.all_users &&
      left.scope === right.scope &&
      left.domain === right.domain &&
      left.user_id === right.user_id &&
      left.deprecated === right.deprecated
    );
  }

  function syncFilterInputs() {
    if (!formFilters) return;
    queryInput.value = formFilters.query;
    allUsersInput.checked = formFilters.all_users;
    scopeSelect.value = formFilters.scope;
    domainSelect.value = formFilters.domain;
    userIdInput.value = formFilters.user_id;
    deprecatedInput.checked = formFilters.deprecated;
    updateFilterControlState();
  }

  function readFilterInputs() {
    return {
      query: queryInput.value,
      all_users: allUsersInput.checked,
      scope: scopeSelect.value,
      domain: domainSelect.value,
      user_id: userIdInput.value,
      deprecated: deprecatedInput.checked,
    };
  }

  function buildListPayload(page) {
    const admin = Boolean(lastData && lastData.admin);
    const current = readFilterInputs();
    formFilters = current;
    return {
      query: current.query.trim(),
      page: Math.max(1, Number(page) || 1),
      all_users: Boolean(admin && current.all_users),
      scope: admin ? current.scope : "",
      domain: admin ? current.domain : "",
      user_id: admin && current.all_users ? current.user_id.trim() : "",
      deprecated: Boolean(admin && current.deprecated),
    };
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

  function updateFilterControlState() {
    const admin = Boolean(lastData && lastData.admin);
    const allUsers = admin && allUsersInput.checked;
    allUsersInput.disabled = busy || !admin;
    scopeSelect.disabled = busy || !admin;
    domainSelect.disabled = busy || !admin;
    deprecatedInput.disabled = busy || !admin;
    userIdInput.disabled = busy || !allUsers;
    userIdInput.placeholder = allUsers
      ? t("user_id_placeholder", "输入用户 ID")
      : t("user_id_requires_all", "开启全库后可筛选");
    deprecatedWrap.classList.toggle("disabled", busy || !admin);
  }

  function setBusy(nextBusy) {
    busy = nextBusy;
    refreshBtn.disabled = busy;
    createBtn.disabled = busy;
    searchBtn.disabled = busy;
    queryInput.disabled = busy;
    for (const button of itemsEl.querySelectorAll("button")) {
      button.disabled = busy;
    }
    updateNavState();
    updateFilterControlState();
  }

  function updateNavState() {
    if (!lastData) return;
    const page = Math.max(1, Number(lastData.page) || 1);
    const pageSize = Math.max(1, Number(lastData.page_size) || 10);
    const total = Math.max(0, Number(lastData.total) || 0);
    const totalPages = Math.max(1, Math.ceil(total / pageSize));
    const items = Array.isArray(lastData.items) ? lastData.items : [];
    pagerEl.hidden = total === 0 && page <= 1;
    prevBtn.disabled = busy || page <= 1;
    nextBtn.disabled = busy || page >= totalPages || items.length === 0;
    pageInfoEl.textContent = formatTemplate(
      t("page_info", "第 {page} / {pages} 页"),
      { page, pages: totalPages },
    );
  }

  function makePill(text, extraClass) {
    const span = document.createElement("span");
    span.className = extraClass ? `pill ${extraClass}` : "pill";
    span.textContent = text;
    return span;
  }

  function renderItem(item) {
    const uri = String((item && item.uri) || "");
    const deprecated = Boolean(item && item.deprecated);
    const card = document.createElement("button");
    card.type = "button";
    card.className = deprecated ? "item deprecated-item" : "item";
    card.disabled = busy;
    card.setAttribute("aria-label", t("open_item", "打开记忆详情"));

    const top = document.createElement("div");
    top.className = "item-top";
    if (deprecated) {
      top.appendChild(makePill(t("status_deprecated", "已废弃"), "danger"));
    }
    top.appendChild(makePill(scopeLabelText(item && item.scope)));
    top.appendChild(makePill(domainLabelText(item && item.domain)));
    const importance = Number(item && item.importance);
    if (Number.isFinite(importance) && importance > 0) {
      top.appendChild(
        makePill(
          formatTemplate(t("importance_label", "重要度 {value}"), {
            value: Math.min(5, Math.max(1, Math.round(importance))),
          }),
        ),
      );
    }
    const owner = String((item && item.owner) || "").trim();
    if (owner) {
      const ownerEl = document.createElement("span");
      ownerEl.className = "item-owner";
      ownerEl.textContent = formatTemplate(t("owner_label", "归属 {owner}"), {
        owner,
      });
      top.appendChild(ownerEl);
    }
    card.appendChild(top);

    const content = document.createElement("p");
    content.className = "item-content";
    content.textContent = String((item && item.content) || "");
    card.appendChild(content);

    if (uri) {
      const uriEl = document.createElement("div");
      uriEl.className = "item-uri";
      uriEl.textContent = uri;
      card.appendChild(uriEl);
    }

    card.addEventListener("click", () => {
      if (!uri) return;
      submit("memory_detail", { uri });
    });
    return card;
  }

  function render(data) {
    if (!data || typeof data !== "object") return;
    lastData = data;
    const admin = Boolean(data.admin);
    const items = Array.isArray(data.items) ? data.items : [];
    const total = Math.max(0, Number(data.total) || 0);

    document.title = t("title", "记忆浏览");
    titleEl.textContent = t("title", "记忆浏览");
    const hasAdminFilter = Boolean(
      admin &&
        (data.all_users ||
          data.scope ||
          data.domain ||
          data.user_id ||
          data.deprecated),
    );
    modeBadgeEl.textContent = hasAdminFilter
      ? t("mode_all", "全库模式")
      : t("mode_personal", "个人模式");
    countEl.textContent = formatTemplate(t("total_label", "共 {count} 条"), {
      count: total,
    });
    truncatedEl.hidden = !data.truncated;
    truncatedEl.textContent = t("truncated_label", "结果已截断，请缩小范围");

    refreshBtn.textContent = t("button_refresh", "刷新");
    createBtn.textContent = t("button_create", "新建记忆");
    queryLabel.textContent = t("search_label", "搜索记忆关键词");
    queryInput.placeholder = t("search_placeholder", "输入关键词，回车搜索");
    searchBtn.textContent = t("button_search", "搜索");
    allUsersLabel.textContent = t("filter_all_users", "全库");
    scopeLabel.textContent = t("filter_scope", "范围");
    domainLabel.textContent = t("filter_domain", "域");
    userIdLabel.textContent = t("filter_user_id", "用户");
    deprecatedLabel.textContent = t("filter_deprecated", "仅已废弃");
    prevBtn.textContent = t("button_prev", "上一页");
    nextBtn.textContent = t("button_next", "下一页");

    adminFiltersEl.hidden = !admin;
    const locale = bridge.getLocale ? bridge.getLocale() : "";
    if (optionsLocale !== locale || scopeSelect.options.length === 0) {
      buildOptions(scopeSelect, SCOPES, scopeLabelText);
      buildOptions(domainSelect, DOMAINS, domainLabelText);
      optionsLocale = locale;
    }

    const nextApplied = normalizeFilters(data);
    if (!appliedFilters || !sameFilters(appliedFilters, nextApplied)) {
      appliedFilters = nextApplied;
      if (!formFilters || sameFilters(formFilters, appliedFilters)) {
        formFilters = { ...appliedFilters };
        syncFilterInputs();
      } else {
        updateFilterControlState();
      }
    }

    noticeEl.textContent = String(data.notice || "");
    errorEl.textContent = String(data.error || "");

    emptyEl.hidden = items.length > 0;
    emptyEl.textContent = t("empty", "暂无匹配的记忆");
    itemsEl.replaceChildren();
    for (const item of items) {
      itemsEl.appendChild(renderItem(item));
    }
    updateNavState();
    updateFilterControlState();
  }

  async function submit(actionId, payload) {
    if (busy) return;
    setBusy(true);
    noticeEl.textContent = "";
    errorEl.textContent = "";
    try {
      await bridge.view.action(actionId, payload);
    } catch (failure) {
      if (failure && failure.code === "REVISION_CONFLICT") {
        errorEl.textContent = t(
          "revision_conflict",
          "列表已在其他操作中更新，请重试。",
        );
      } else {
        errorEl.textContent =
          (failure && failure.message) ||
          t("action_failed", "操作失败，请重试");
      }
    } finally {
      setBusy(false);
    }
  }

  function runSearch() {
    if (!busy) submit("memory_list_query", buildListPayload(1));
  }

  function onSearchKeydown(event) {
    if (event.key === "Enter" && !event.isComposing) {
      event.preventDefault();
      runSearch();
    }
  }

  searchBtn.addEventListener("click", runSearch);
  queryInput.addEventListener("keydown", onSearchKeydown);
  userIdInput.addEventListener("keydown", onSearchKeydown);

  allUsersInput.addEventListener("change", () => {
    updateFilterControlState();
    if (!busy) submit("memory_list_query", buildListPayload(1));
  });
  scopeSelect.addEventListener("change", () => {
    if (!busy) submit("memory_list_query", buildListPayload(1));
  });
  domainSelect.addEventListener("change", () => {
    if (!busy) submit("memory_list_query", buildListPayload(1));
  });
  deprecatedInput.addEventListener("change", () => {
    if (!busy) submit("memory_list_query", buildListPayload(1));
  });

  refreshBtn.addEventListener("click", () => {
    const page = Math.max(1, Number(lastData && lastData.page) || 1);
    submit("memory_list_query", buildListPayload(page));
  });

  createBtn.addEventListener("click", () => {
    submit("memory_open_editor", {});
  });

  prevBtn.addEventListener("click", () => {
    const page = Math.max(1, Number(lastData && lastData.page) || 1);
    if (page > 1) submit("memory_list_query", buildListPayload(page - 1));
  });

  nextBtn.addEventListener("click", () => {
    if (!lastData) return;
    const page = Math.max(1, Number(lastData.page) || 1);
    const pageSize = Math.max(1, Number(lastData.page_size) || 10);
    const total = Math.max(0, Number(lastData.total) || 0);
    if (page < Math.ceil(total / pageSize)) {
      submit("memory_list_query", buildListPayload(page + 1));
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
