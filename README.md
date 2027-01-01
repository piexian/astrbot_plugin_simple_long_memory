# AstrBot 简单长期记忆插件

为 AstrBot 提供长期记忆能力，基于内置知识库实现用户偏好、历史交互和重要事实的记忆存储与召回。

## 功能特性

- **自动记忆提取**：每隔 N 轮对话自动调用 LLM 从对话中提取值得记忆的信息
- **记忆注入**：在每次 LLM 请求前，自动召回相关记忆并注入到对话上下文
- **用户隔离**：通过 `user_id` 实现用户级记忆隔离，互不干扰
- **跨会话接触记录**：从消息事件记录 Bot 在哪些会话见过用户，辅助跨群聊和私聊巩固印象，不保存消息正文
- **原文证据归档**：在 AstrBot 访问与安全检查后的真实消息事件中独立保存可见消息链，记录会话、生成、发送、取消和错误状态，不依赖知识库或模型成功
- **群聊记忆作用域**：支持群聊场景下的记忆归属区分（个人记忆 vs 群共享记忆）
- **LLM 工具**：5 个普通记忆工具、2 个显式原文证据工具（`memory_source_query`、`memory_source_delete`）与 3 个管理员 action 工具
- **用户命令**：通过 `/memory` 指令组管理记忆
- **知识库管理**：记忆直接存储在 AstrBot 内置知识库中，可在知识库管理界面直接查看、检索、删除记忆

## 安装

> 要求 AstrBot `>=4.30.5`。

**方式一**：AstrBot 插件市场搜索「简单长期记忆」安装。

**方式二**：插件界面右下角加号 → 从链接安装，输入：
```
https://github.com/piexian/astrbot_plugin_simple_long_memory
```

安装后，在知识库管理中创建一个用于存储记忆的知识库（需配置嵌入模型），然后在插件设置中选该知识库。

## 配置说明

配置面板首屏显示 4 个基础项（`kb_name`、`auto_memorize`、`extraction_provider_id`、`decision_provider_id`）和 4 个折叠组（`sharing`、`recall`、`extraction`、`maintenance`）。直接编辑配置文件时，请按组写入嵌套路径，例如 `{"sharing": {"global_memory": false}}`。

> **升级提示**：升级前请先备份插件配置。已经移入分组的旧键不会自动迁移，首次加载新版时 AstrBot 会移除未在新配置结构中声明的键；仍保留在顶层的 `kb_name`、`auto_memorize`、`extraction_provider_id`、`decision_provider_id` 无需调整，未按新路径配置的项加载后会使用默认值。启用前请重点确认以下三项是否已移到新路径：
> - 旧 `global_memory=false` → `sharing.global_memory=false`（否则默认开启按人跨会话共享）
> - 旧 `memory_ttl_days=0` → `extraction.memory_ttl_days=0`（否则恢复为 30 天过期）
> - 旧 `maintenance.auto_purge_enabled=false` → `maintenance.purge.auto_purge_enabled=false`（否则恢复为 `true`）
>
> 本版移除了启动时补齐历史库元数据（`chunk_index` 和 `deprecated_at`）的逻辑，从早期版本升级时，建议先升级到上一版并启动一次，再升级到本版。

**基础项**

| 配置路径 | 说明 | 默认值 |
|---|---|---|
| `kb_name` | 记忆知识库。请先在「知识库管理」中创建知识库并配置嵌入模型，再在此下拉选择 | 未选择 |
| `auto_memorize` | 自动记忆模式：对话后自动提取记忆，并记录跨会话接触索引 | `true` |
| `extraction_provider_id` | 记忆提取模型下拉，用于对话提取、检索优化与 `memory_store`、`memory_update` 的聊天判定，不替代明确的 Decision 提供商 | 留空使用会话主 LLM |
| `decision_provider_id` | Decision 提供商下拉，用于记忆准入与关系判定 | 留空用全局 Decision，未配置时回退聊天模型 |

**`sharing`（共享与权限）**

| 配置路径 | 说明 | 默认值 |
|---|---|---|
| `sharing.global_memory` | 同一平台实例内按人跨会话共享 personal 记忆，并注入当前用户接触摘要 | `true` |
| `sharing.share_group_across_groups` | 跨群聊共用 group 作用域的 `facts` 记忆，同群读取不受影响，不进入私聊 | `false` |
| `sharing.share_contacts_across_bots` | 同一平台实例内跨 Bot 共享接触记录，不改变记忆可见性 | `false` |
| `sharing.enable_admin_tools` | 向管理员提供 3 个 LLM 记忆管理工具（不影响 `/memory` 管理员命令） | `false` |
| `sharing.admin_delete_require_confirm` | 管理工具 `delete` 需先预览并提交确认码；显式关闭才可按精确目标直接删除 | `true` |

**`recall`（召回）**

| 配置路径 | 说明 | 默认值 |
|---|---|---|
| `recall.max_memories_per_inject` | 每次 LLM 请求注入的主记忆条数（关联记忆单独计数） | `5` |
| `recall.use_reranker` | 启用重排序（需知识库已配置重排序模型） | `true` |
| `recall.recall_sparse_fusion` | 启用 FTS5 稀疏检索并与稠密结果做加权 RRF 融合 | `true` |
| `recall.recall_dense_weight` | 稀疏融合开启时稠密通道权重（0–1），稀疏通道为 `1 - w`；Disclosure 通道权重独立为 `1.0` | `0.9` |
| `recall.optimize_recall_query` | 召回前调用提取模型提炼关键词 | `false` |
| `recall.optimize_recall_query_timeout` | 检索优化超时（秒），仅开启检索优化时显示 | `10` |
| `recall.recall_query_max_chars` | 召回查询字符上限（128–2048，优先保留当前提问） | `1200` |
| `recall.recall_timeout_seconds` | 召回总预算（2–30 秒），单通道失败保留其他结果 | `12` |
| `recall.weights.*` | 二次排序权重：重要性 `0.4`、频次 `0.3`、时效 `0.3`、Disclosure 加分 `0.25`、半衰期 `14` 天、扫描上限 `200` | 见组内各项 |
| `recall.links.linked_memories_max` | 关联记忆召回上限（0–3），`0` 表示关闭关联召回 | `2` |
| `recall.links.linked_min_confidence` | 关联边最低置信度（0–1，含边界） | `0.5` |

**`extraction`（提取与存储）**

| 配置路径 | 说明 | 默认值 |
|---|---|---|
| `extraction.archive_enabled` | 显式开启独立原文证据采集；默认关闭，明文保留在插件数据库 | `false` |
| `extraction.archive_unprompted_groups` | 是否采集没有唤醒机器人的群消息 | `false` |
| `extraction.archive_retention_days` | 插件初始化时清理早于此天数的原文证据；时间未知的迁移行保留；`0` 表示不自动清理 | `30` |
| `extraction.extraction_interval` | 同一会话累计 N 个有效轮次后触发实时提取 | `20` |
| `extraction.extraction_min_content_length` | 对话总长度低于此字符数时跳过提取 | `150` |
| `extraction.memory_ttl_days` | 记忆生命周期（天），超期未召回的低频记忆标记过期；`0` 表示永不过期 | `30` |
| `extraction.max_memory_list_scan` / `extraction.memory_delete_scan_page_size` | `/memory list` 扫描上限与删除扫描分页大小 | `200` / `1000` |

**`maintenance`（后台记忆整理）**

组内默认只显示总开关 `maintenance.enabled`（默认 `false`），开启后显示公共参数与 6 个子组。

| 配置路径 | 说明 | 默认值 |
|---|---|---|
| `maintenance.enabled` / `maintenance.model_id` | 后台整理总开关与整理模型 | `false` / 留空 |
| `maintenance.window` / `maintenance.cron` | 执行时间窗口与周期 cron | `02:00-06:00` / `0 3 * * *` |
| `maintenance.max_llm_calls` / `maintenance.llm_timeout` / `maintenance.max_ops_per_cycle` | 每周期 LLM 调用上限、单次超时（秒，后台整理与实时提取共用）与操作数上限 | `50` / `120` / `100` |
| `maintenance.summaries_enabled` | 启用按 UMO + conversation_id 生成 L2 场景摘要；关闭时不调用模型 | `false` |
| `maintenance.summary_max_items` / `maintenance.summary_max_chars` / `maintenance.summary_retention_days` | 每组最多送入的 L1 条数、输入字符上限与摘要保留天数 | `20` / `6000` / `30` |
| `maintenance.persona_summaries_enabled` | 启用按 `owner_user_id` 生成 L3 个人画像；关闭时不调用模型 | `false` |
| `maintenance.persona_summary_max_items` / `maintenance.persona_summary_max_chars` | 每个 owner 最多送入的 personal L1 条数与输入字符上限 | `20` / `6000` |
| `maintenance.extract.*` | 对话提取：开关、提取模型、时间间隙 `30` 分钟、切块配置 `8000` 字符（实际阈值最高 `2000`）、每周期最多 `20` 块、预算占比 `0.6` | 启用 |
| `maintenance.organizer.*` | 整理师：开关、模型、巡检批量 `30`、合并采样上限 `200` | 启用 |
| `maintenance.analyst.*` | 分析师：开关、新建关联 `20`、合并 `5`、矛盾 `20`、采样上限 `200` | 启用 |
| `maintenance.reviewer.*` | 审核与核验：开关、模型、附加提示、每周期核验 `2` 次、阈值 `0.6`、待审队列 `500` | 启用 |
| `maintenance.purge.*` | 自动清理：开关、超期天数 `7`、清理 cron `0 5 * * *` | 启用 |
| `maintenance.notify_and_persona.*` | 待审通知开关 `true`、目标 UMO 留空、人格模式 `auto` 与自定义摘要 | 见组内各项 |

子组内的 `curator_model_id`、`organizer_model_id`、`reviewer_model_id` 留空时使用 `maintenance.model_id`。

## 接触记录

自动记忆开启时，插件记录 Bot 在哪些会话见过用户，每个用户每个 Bot 最多保留 20 个会话，不保存消息正文。`sharing.global_memory` 开启时注入当前发送者的简短接触摘要；`sharing.share_contacts_across_bots` 控制同一平台实例内是否跨 Bot 读取。
`memory_contacts` 支持查询本人、当前群已知联系人，或在管理员全局工具开启后由管理员查询指定用户。结果只表示历史接触，不是完整平台通讯录；全量清空记忆时同步清理对应接触记录。

## 使用方法

### 用户命令

```text
/memory list [--all] [页码] [--user <ID>] [--scope <范围>] [--domain <域>] [--deprecated]
/memory search [--all] <关键词> [--user <ID>] [--scope <范围>] [--domain <域>] [--deprecated]
/memory show <URI>                                          - 查看完整正文、元数据与双向一跳关联
/memory add <内容> [--scope <范围>] [--type <类型>] [--importance 1-5] [--user <ID>] [--disclosure <触发条件>]
/memory edit <URI> [--content <正文>] [--disclosure <触发条件>] [--importance 1-5] [--scope <范围>] [--domain <域>]
/memory restore <URI>                                       - 恢复尚未物理清理的废弃记忆
/memory deprecate <URI>                                     - 废弃本人 personal 记忆（管理员可废弃任意记录）
/memory stats [--all]                                       - 查看记忆统计
/memory run <purge|extract|organizer|analyst|reviewer|summary|cycle> - 真实执行后台阶段（管理员）
/memory test [purge|extract|organizer|analyst|reviewer|summary|cycle] - 无阶段测试存储读写；指定阶段固定 dry-run
/memory forget <URI> [--user <用户ID>]                    - 删除指定记忆
/memory clear [--all|--user <用户ID>]                     - 清空记忆（默认本人；管理员可指定用户或全部）
/memory rebuild [--to <知识库名>]                          - 重建或迁移记忆（管理员）
/memory rebuild --clear-cache                           - 清理重建缓存（管理员）
/memory source query [source_id] [--umo UMO --conversation-id CID --sender-id ID --limit 1-50] - 查询已授权的原文来源摘要
/memory source delete <source_id>                         - 删除本人来源；管理员按精确目标确认删除
/memory review [list|detail [ID]|approve <ID>|reject <ID>|approve-all|clear] - 处理后台待审队列（管理员）
```

- 所有命令前缀跟随 AstrBot 的 `wake_prefix` 配置，下面以 `/` 为例。参数中的 `<...>` 表示必填值，`[...]` 表示可选值。
- 带普通唤醒前缀的对话仍可采集。以 `/` 开头的消息和已识别的命令不进入提取缓冲。
- 未知参数、缺少参数值或禁止的位置参数会直接报错；新增命令（`add`/`edit`/`restore`/`run`/`show`）与管理过滤还会拒绝重复参数。参数值含空格时请使用引号。
- 管理员命令（`add`/`edit`/`restore`/`deprecate` 的管理操作、`run`、`rebuild`、`review`、`stats --all` 及 `list`/`search` 管理过滤）只需管理员身份，不受 `sharing.enable_admin_tools` 开关影响；`/memory source` 的管理员原文查询和删除属于原文管理工具，仍要求开关开启；普通用户仅能在本人权限内操作。
- `--all` 仅管理员可用；`--user` 在 `list`/`search` 中可与 `--all` 及其他过滤条件同用，在 `clear` 中与 `--all` 互斥。
- 后台阶段 `purge`、`extract`、`organizer`、`analyst`、`reviewer`、`cycle` 在 `run` 下真实执行并落库（不受后台总开关与时间窗限制，重建或运行中拒绝并发）；在 `test` 下固定 dry-run，不写入记忆、向量、关联、待审队列或 LLM 磁盘缓存。
- **不带阶段的 `/memory test` 会真实写入、召回并尝试删除测试记忆，不是只读检查。** 生产验证使用明确的维护阶段；真实读写回归应使用隔离测试库。

#### 命令参数
| 命令 | 参数说明 | 默认行为与限制 |
|------|----------|----------------|
| `list` | `[--all]`、`[页码]`、`[--user <ID>]`、`[--scope <范围>]`、`[--domain <域>]`、`[--deprecated]` | 每页 `10` 条；`--user`/`--scope`/`--domain`/`--deprecated` 任一出现即走全库过滤且需管理员；`--deprecated` 只查废弃记录；`--user` 支持当前平台原始 ID 或完整当前前缀。 |
| `search` | `[--all]`、`<关键词>`、`[--user <ID>]`、`[--scope <范围>]`、`[--domain <域>]`、`[--deprecated]` | 无 `--user`/`--scope`/`--domain`/`--deprecated` 时（含单独 `--all`）按语义召回；四项任一出现即按正文字面包含与过滤条件检索，纯文本最多返回 `20` 条（WebChat 浏览卡分页展示）；`--deprecated` 只查废弃记录。 |
| `show` | `<URI>` | 输出完整正文、scope、domain、归属、重要度、召回次数、触发条件、时间与双向一跳关联；普通用户只显示本人可见的活跃记录与端点，也可按 URI 查看本人可恢复的废弃 personal 记录；管理员可看任意废弃记录。 |
| `add` | `<内容>`、`[--scope <范围>]`、`[--type <类型>]`、`[--importance 1-5]`、`[--user <ID>]`、`[--disclosure <触发条件>]` | `--scope` 可选 `global`/`personal`/`group`/`conversation`，`--type` 可选 `fact`/`preference`/`event`/`context`。普通用户仅新增本人 `personal`（默认重要度 `3`）且需过准入闸门；管理员可写任意 scope，`global` 默认永久且重要度 `5`，`--user` 仅用于 personal 代写（群内保留当前群上下文，私聊写入目标对象私聊）。 |
| `edit` | `<URI>`、`[--content <正文>]`、`[--disclosure <触发条件>]`、`[--importance 1-5]`、`[--scope <范围>]`、`[--domain <域>]` | 原地编辑保留 URI 与关联边；普通用户限本人主归属 `personal`（`sharing.global_memory=false` 时要求原 UMO），不可改 scope/domain，所有修改均需过准入闸门；管理员可切换 scope/domain。切入或切出 `global` 时使用管理员当前会话；原会话不是群聊而目标为 `group` 时，使用管理员当前群聊。其他切换保留原用户和会话。 |
| `restore` | `<URI>` | 仅恢复尚未物理清理的废弃记忆，不重嵌入；普通用户限本人主归属 `personal`（`sharing.global_memory=false` 时要求原 UMO），管理员可恢复任意记录。 |
| `deprecate` | `<URI>` | 废弃活跃记忆，保留记录与关联；权限与 `restore` 一致：普通用户限本人主归属 `personal`（`sharing.global_memory=false` 时要求原 UMO），管理员可废弃任意记录。 |
| `stats` | `[--all]` | 无参数时统计当前用户；`--all`（管理员）另显示已废弃数、关联边数、待审（含溢出）和溢出条数、待提取积压及最老时间，以及缓冲表中待处理、失败、已处理、已跳过、拒答隔离和仅实时的行数。 |
| `run` | `<purge\|extract\|organizer\|analyst\|reviewer\|cycle>` | 管理员真实执行；`purge` 仅物理清理，不触碰提取日志与待审队列；`extract`/`organizer`/`analyst` 只跑指定提案来源并按审核开关审核落库；`reviewer` 用 organizer+analyst 生成提案并强制真实审核执行，不自动批准人工待审。 |
| `test` | `[purge\|extract\|organizer\|analyst\|reviewer\|cycle]` | 无子参数执行真实存储读写、召回、删除测试；指定后台阶段时固定 dry-run；管理员专用。 |
| `forget` | `<URI>`、`[--user <用户ID>]` | URI 必填；普通用户只能删除自己的记录；管理员不带 `--user` 按 URI 删除全部匹配记录，带 `--user` 只删除指定用户记录。 |
| `clear` | `[--all\|--user <用户ID>]` | 默认清空当前用户；`--all` 与 `--user` 指定他人仅管理员可用且互斥；确认规则见「会话内确认」。全量清空会同步删除对应接触记录。 |
| `rebuild` / `rebuild --clear-cache` | `[--to <知识库名>]` / 无 | 不带 `--to` 原地重建；带 `--to` 迁移到目标知识库，目标已有记忆时拒绝；`--clear-cache` 清理中断重建的 KV 缓存，不能与 `--to` 同用，重建中禁止清理。管理员专用。 |
| `review` | `[list\|detail [ID]\|approve <ID>\|reject <ID>\|approve-all\|clear]` | 不带参数等同 `list`；ChatUI 下可通过列表卡片打开详情或右侧工作台查看完整内容与关联，并可直接废弃涉及记忆；`detail` 输出指定条目详情；`approve`/`reject` 逐条批准或废案；`clear` 清空待审队列与溢出。`approve-all` 预览显示 pending 总数与最多前 10 个 ID（不含溢出），内部核对全部 ID 与操作指纹（不展示指纹），新增条目、重复 ID 或操作变化都会拒绝执行，失败保留待审。 |

> `list`/`search`/`add` 的 `--user` 仅按当前平台实例解析：接受原始 ID 或完整的当前平台前缀（`platform_<ID>`），其他含 `_` 的字符串按当前平台原始 ID 处理（如 `qq_bot` 平台的 `a_b` 解析为 `qq_bot_a_b`），不跨实例路由；旧 `clear`/`forget` 的 `--user` 不适用此规则。

管理员可先用 `/memory stats --all` 查看积压，再用 `/memory test extract` 试跑一批。试跑可能调用模型，但不改变缓冲状态。用 `/memory run extract` 真实处理一批，按报告中的剩余行数、最老时间、块数上限和预算延期决定是否继续。积压只统计仍可提取的行，不含已隔离或重试耗尽的行。

#### 命令示例
```text
/memory list --user u1 --scope personal --domain facts
/memory search --deprecated 旧项目
/memory add "偏好手冲咖啡" --type preference --disclosure "提到饮品时"
/memory edit facts://abcd1234 --importance 5
/memory restore facts://abcd1234
/memory run purge
/memory review approve-all
/memory stats --all
```

#### 交互视图与按钮

- **WebChat**：`/memory`、`list` 和 `search` 打开浏览卡。点选条目或使用 `show`、`add`、`edit` 打开右侧工作台，保存后才写入。`stats` 和 `run` 打开控制台，选择阶段后点击执行。审核卡和详情页均可批量批准，不附加 IM 按钮。
- **原生按钮**：Telegram、QQ 官方机器人、飞书、钉钉、Discord、Slack、LINE、KOOK、企业微信等支持翻页（300 秒）和废弃或恢复记忆（120 秒）。管理员可从审核列表或待审通知连续处理条目。
- **文字回退**：OneBot v11、个人微信、微信公众号、Misskey 等平台会自动显示 `fallback_text` 中的操作指令。

#### 会话内确认

在 WebChat 中，管理员在控制台弹窗确认清空和原地重建，在审核视图确认批量批准。迁移与清理重建缓存仍按提示回复文字。控制台操作和批量审批超过 15 秒时会在后台继续，完成后向原会话发送结果。

在外部 IM 中，`clear`、`rebuild` 和 `review approve-all` 先显示预览。原发送者可在原会话中点击按钮，或回复“确认”或“取消”。确认时会重新核对权限和操作目标；如果数量、知识库状态或待审内容有变化，就需要重新预览。取消或超过 60 秒均不执行。

### 群聊场景

记忆分为以下四种作用域，记忆的两个共享开关只改变读取范围，不改变记录归属：

| 作用域 | 说明 | 日常例子 |
|--------|------|----------|
| `global` | 全局记忆，所有会话可召回（仅管理员工具可写入） | "机器人回答某项目问题时优先使用内部术语表" |
| `personal` | 个人记忆，仅自己可见 | "我比较喜欢喝拿铁"、"下周要出差" |
| `group` | 群共享记忆，群友都可见 | "群里约了每周五打游戏"、"这个群的固定梗" |
| `conversation` | 当前会话临时上下文 | "刚才说的那个 bug 还没修完" |

私聊可召回 global、本人的 personal 和当前私聊的 conversation；group 记忆不进入私聊。`sharing.share_group_across_groups` 仅将 group 作用域的 `facts` 记忆共享给同一平台实例的其他群聊，同群记忆读取不受影响，其他 domain 不跨群。

个人记忆与群公共记忆的共享开关独立，两个开关只改变读取范围，不改变记录归属：

| 按人共享 | 跨群共用 | 可见范围（global 始终保持管理员显式共享语义） |
|---|---|---|
| 开 | 关 | personal 跟随本人跨群/私聊，group 仅本群 |
| 开 | 开 | personal 跟随本人，group 的 facts 记忆另在同一平台实例各群共用 |
| 关 | 关 | personal 和 conversation 留在原会话，group 仅本群 |
| 关 | 开 | personal 留在原会话，仅 group 的 facts 记忆跨群共用 |

- personal 只对所属用户可见，多主体记忆只对列出的成员可见；`visibility=group` 不代表全群公开。成员候选先做 SQL 精确筛选，再按扫描预算选取；共享读取不授予修改或删除权限。
- conversation 永不跨会话；平台实例不同的个人 ID 不自动合并，昵称相同也不关联。
- 提取只接受事件快照和对话缓冲中的结构化发送者身份，不从 `User ID:` 文本或昵称猜人；群聊无可靠身份时不写入 personal，也不把未知个人事实改成群公共记忆，私聊可用有效 UMO 的对端 ID 校验明确主体。无效 UMO 保留提取进度待处理。
- 自动构建查询和公共召回入口均限长；明确长度错误全轮最多缩短重试一次。dense 失败仍尝试本地稀疏/触发条件检索，单通道失败不丢弃其他结果；网络、认证、限流错误不重试整轮。查询优化最多占总预算的 40%，并受自身超时配置限制。
- 本次升级不回填历史 owner、不删疑似孤儿记录；旧错误归属需独立核验。回滚代码前关闭跨群共用，旧版本不能正确读取新产生的 group 记忆，不能以取消归属校验作为回滚办法。

> 从旧版本升级到 v0.3 后，请执行 `/memory rebuild`。运行时召回和列表只认新 metadata 结构；旧格式记录需要通过重建补齐 `memory_scope`、owner、visibility 等字段后才会进入新作用域模型。
> 重建只处理当前知识库 `kb_id` 下的记忆记录，避免误迁移其它知识库或无法可靠归属的数据。

### 记忆重建与迁移

`/memory rebuild` 提供两个能力：

- **原地重建**：将所有记忆重新嵌入写入当前知识库，适用于修复损坏的向量数据
- **迁移**：将所有记忆迁移到目标知识库，适用于切换知识库或更换嵌入模型（目标知识库需配置好新的嵌入模型）

```
/memory rebuild                        # 原地重建（重新嵌入）
/memory rebuild --to <知识库名>        # 迁移到目标知识库
/memory rebuild --clear-cache          # 清理重建缓存
```

**工作流程**：
1. 拉取所有记忆到本地并持久化到 KV 数据库（防崩溃丢失）
2. 原地重建：清空当前 KB → 重新嵌入写入；迁移：写入目标 KB → 清空源 KB
3. 重建期间新产生的记忆会被缓冲，完成后批量语义去重写入
4. 自动进行完整性校验，对比预期与实际记忆数量
5. 确认数据无误后，手动执行 `--clear-cache` 清理缓存

**安全机制**：
- 本地优先：先拉全量数据再执行破坏性操作
- 进程崩溃恢复：中间状态通过 KV 持久化，重启后自动恢复
- 迁移安全保护：写入失败时不清空源知识库，防止数据丢失
- 手动缓存清理：需用户确认数据无误后才清理缓存

### LLM 工具

AI 可以通过以下工具主动操作记忆。

**普通工具（5 个）**：
- `memory_recall(query, domain, scope)` — 搜索长期记忆；不会自动读取原文来源
- `memory_store(content, memory_type, disclosure, importance, scope)` — 存储记忆（普通用户限 personal/group/conversation，重要度 `1–5`，默认 `3`；正文和触发条件一起通过准入审核后才写入）
- `memory_update(uri, content, disclosure, importance)` — 按 URI 换版更新本人合法记忆（保留域、作用域与关联；`importance` 为 `0.0–1.0` 权重，按 `1 + int(w*4 + 0.5)` 映射到 `1–5`，省略不改，支持仅调重要度；每次更新均过准入闸门）
- `memory_forget(uri)` — 删除本人合法记忆
- `memory_contacts(user_id, scope, limit)` — 查询已知接触会话或当前群联系人（`scope=self/current_group/user`，跨用户仅管理员）

**显式原文证据工具**：
- `memory_source_query(source_id, umo, conversation_id, sender_id, limit)` — 查询有界的 `SourceTurn` 摘要；普通用户只能查当前 UMO，群聊必须指定当前 `conversation_id`，私聊只接受当前用户或可信对端。管理员必须显式指定目标 UMO，管理员群聊目标还必须指定 `conversation_id`。
- `memory_source_delete(source_id, umo, conversation_id, sender_id, confirm)` — 普通用户只能按精确 `source_id` 删除自己的当前 UMO 来源；管理员必须精确指定 UMO、`conversation_id` 和 `sender_id`，先取得确认码再删除。

管理员调用这两个原文工具时同样需要 `sharing.enable_admin_tools=true`；关闭时返回管理员工具关闭错误。普通长期记忆的共享可见性不会授予原文来源读取权限。来源删除会清理来源链接、对应 Inbox 行和关联 KB 记忆，`memory_recall` 不会恢复已删除来源原文。

普通 `memory_update` 与 `memory_forget` 可操作本人由普通工具存入的 personal、group、conversation 记录：personal 限本人主归属（`sharing.global_memory=false` 时要求原 UMO），group 限原群，conversation 始终限原会话；global 记录和管理员工具写入的 group/conversation 记录不能通过普通工具修改或删除。

**管理员工具（3 个，需 `sharing.enable_admin_tools=true` 且调用者为管理员）**：
- `memory_admin_query(action, query, uri, user_id, domain, scope, deprecated, page, page_size, top_k)` — `action` 为 `search | list | detail | stats | review_list`：`search` 必填 `query`，仅 `user_id` 非空或 `deprecated=true` 时按正文字面匹配（`top_k` 1–20），否则语义召回；`detail` 必填 `uri`；`list` 分页返回总数（`page_size` 1–50）；`stats` 查看全局统计；`review_list` 只读列出待审 ID 与溢出数。`scope` 可选 `global`/`personal`/`group`/`conversation`，`domain` 可选 `user_profile`/`preferences`/`facts`/`events`/`context`；`deprecated=true` 只查废弃记录；`user_id` 仅接受当前平台原始 ID 或完整当前前缀（`platform_<ID>`），其他含 `_` 的字符串视为当前平台原始 ID，不跨实例路由。
- `memory_admin_mutate(action, uri, content, scope, owner_id, domain, memory_type, importance, disclosure, confirm)` — `action` 为 `store | update | delete | restore`：`store` 必填 `content`，支持任意 scope（global 默认永久且重要度 `5`）；`update`/`delete`/`restore` 必填 `uri`（`update` 原地保留 URI 与关联，传 `owner_id` 需同时指定 `scope`，personal/group 仅接受当前平台原始 ID 或完整当前前缀，conversation 填完整 UMO；切换为 `global` 时省略 `owner_id`，使用管理员当前会话，不继承原共享成员）；`delete` 按原样精确匹配 `scope` 与归属（global 省略 `owner_id`，personal 填 `owner_user_id`、group 填 `owner_session_id`、conversation 填完整 UMO，可直接取 `memory_admin_query` 返回值，不转换前缀，可跨实例精确匹配）。
- `memory_admin_ops(action, review_id, stage)` — `action` 为 `review_approve | review_reject | run_stage`：前两者按 `review_id` 逐条批准或废案；`run_stage` 按 `stage` 真实执行后台阶段。

管理工具 `delete` 默认只预览不删除：最多展示前 10 条记录的 12 位 SHA-256 内容短指纹与最多 80 字符正文，末尾给出由完整目标指纹（含 `version`）生成的确认码 `remove-admin-<8位十六进制值>`；记录编辑后旧确认码失效。仅将 `sharing.admin_delete_require_confirm` 显式设为 `false` 时才允许免确认码直接精确删除，删除前仍会复查指纹。

### 记忆类型

| memory_type | 说明 |
|-------------|------|
| `fact` | 用户主动告知的客观信息 |
| `preference` | 用户表达的喜好、习惯、风格 |
| `event` | 计划、纪念日、里程碑等事件 |
| `context` | 正在进行的项目或当前状况 |

## 工作原理

1. **记忆注入**：在每次 LLM 请求前，根据用户输入检索相关记忆并注入本轮临时用户内容区（不占用 system prompt，不覆盖当前输入）。
2. **实时提取**：按 `extraction.extraction_interval` 轮次将缓冲对话发送给提取模型，自动存储值得记忆的信息。
3. **用户隔离**：通过 metadata 中的 scope、owner 和 UMO 过滤读写范围，确保用户间记忆隔离。
4. **记忆存储**：记忆以向量形式存储在知识库中，支持语义检索。
5. **L2 场景摘要**：只读取带可信 `source_conversation_id` 的活动 L1 记忆，按 `UMO + conversation_id` 隔离，每组最多 20 条、输入最多 6000 字符，输出最多 1000 字符，并保存 URI、版本和原文来源 ID。摘要过期或来源失效后，在下一次摘要阶段清除；摘要暂不自动进入 `memory_recall`。
6. **L3 个人画像**：只读取活动 `personal` L1 记忆，按非空 `owner_user_id` 隔离，不按 UMO 合并不同用户；每个用户最多 20 条、输入最多 6000 字符、输出最多 1000 字符，并保存 URI、版本和原文来源 ID。来源失效后，在下一次摘要阶段删除该用户画像；画像暂不自动进入 `memory_recall`。
7. **原文证据**：`archive_enabled` 默认关闭，显式开启后，且 `auto_memorize` 或 `maintenance.enabled` 开启时，插件把通过安全检查的真实入站消息独立写入插件数据目录的 `memory.db`。命令、后台唤醒、维护内部事件、按钮/UI、系统、工具和临时内容不采集；未唤醒群消息还需要显式开启 `archive_unprompted_groups`。主 Agent 使用本次 LLM 请求的会话 `cid`，发送状态由 `after_message_sent` 实际确认；保留期清理独立于采集开关。
8. **后台整理**（可选）：开启 `maintenance.enabled` 后，按 cron 定时执行对话提取、去重合并、关联发现、矛盾检测、审核和清理。开启 `maintenance.summaries_enabled` 后，周期结束阶段会生成 L2 场景摘要；开启 `maintenance.persona_summaries_enabled` 后，随后按 owner_user_id 生成 L3 个人画像。两类摘要都只落在插件存储中，不自动进入 `memory_recall`。

### 后台记忆整理

**整理团队角色**：

| 角色 | 职责 | 默认状态 |
|------|------|----------|
| 📋 整理师 | 去重合并相似记忆、精炼措辞、归档无价值条目 | 启用 |
| 🔍 分析师 | 对同作用域记忆对做语义分类，发现隐含关联并检测矛盾 | 启用 |
| ✅ 审核员 | 复核整理师和分析师的操作建议，防止误删误改 | 启用 |

**整理流程**：

1. **物理清理**：删除废弃超期的记忆（FAISS + SQLite + KB 文档记录）
2. **整理师**：余弦 ≥0.9 预筛候选对，LLM 裁决 merge/none，merge 走 supersede 语义（不物理删除）
3. **分析师**：余弦 ≥0.7 预筛候选对，排除已连边，发现关联和矛盾
4. **审核员**：复核操作建议，approve 执行 / reject 跳过 / controversial 待人工审核

**核验来源**：实时和夜间提取的新记忆记录来源会话。自动核验只读取与来源 `UMO + conversation_id` 一致的对话和缓冲行。来源缺失或冲突时不读取对话上下文。

**夜间对话提取**：自动记忆开启或缓冲采集激活时，对话写入插件的 MaintenanceInbox，不读取平台消息历史或 ConversationV2。插件按 `UMO + conversation_id` 分开切块，相邻轮次间隔超过 `maintenance.extract.segment_time_gap_minutes`（默认 30 分钟）就另起一块。`maintenance.extract.segment_max_chars` 默认 8000，实际切块阈值限制在 64–2000 字符；单轮不拆分，闸门最多读取 2000 字符正文。

最近 10 分钟仍有新消息且未达到切块阈值的尾块暂留。用户文本不足 `extraction.extraction_min_content_length`（默认 150 字符）的短块跳过，因字符上限拆开的块仍送闸门判定。

每轮按会话轮转，默认最多选 20 块（`maintenance.extract.extract_max_blocks_per_cycle`）。闸门和提取共用每周期模型调用额度的 60%（`maintenance.extract.extract_llm_budget_ratio` 默认值）。只有长期价值概率 ≥ 0.7，且人格或行为控制、情绪或积怨、临时或系统噪声三项风险概率均 < 0.5，闸门才放行。积压不会降低阈值。

真实执行时，低价值或高风险块标为跳过。上游拒绝闸门请求时隔离该批所有块，整理师拒答时隔离当前块，均不自动重试。整理师技术故障或输出无效时，本轮推迟同一会话分支的后续提取，其他分支可继续。

已产出操作的对话块在操作写入成功、审核明确拒绝或进入人工待审队列后才标记完成；写入失败、操作超限或预算不足时保留待处理，重启后继续。可用 `maintenance.extract.extract_enabled` 整体关闭。

**安全机制**：

- 两级预筛：候选先经向量余弦预筛，再交 LLM 裁决，不全量喂记忆池
- 裁决缓存：候选对按内容 hash 磁盘缓存，同对同模型永不重判
- 三态裁决：LLM 不可用/解析失败返回"不确定"，保持现状
- 保守原则：不确定时选择 reject，保持现状永远比误删安全
- 关联召回：只注入 related/supports/context，排除 contradicts/supersedes

**配置建议**：

- `maintenance.model_id`：建议使用廉价模型（如 gpt-4o-mini）
- `maintenance.cron`：建议设置在低峰期（如凌晨 2 点）
- `maintenance.max_llm_calls`：根据记忆数量调整，默认 50 次/周期

## 注意事项
### DEBUG 诊断日志

将 AstrBot 日志级别设为 DEBUG 后，可按 `trace_id` 串联一次召回：过滤器、dense/sparse/disclosure 通道、权限过滤、去重、重排、反馈更新、关联补充及最终结果。自动注入额外记录实际注入目标、格式化长度和每条记忆摘要。

每条召回或注入记忆摘要包含 `uri`、scope、是否关联、`content_len`、内容 SHA-256 短指纹及压缩后的前 80 个字符 `preview`；注入上下文还会显示 AstrBot 时区下的 `created`/`updated`/`curated` 状态，以及共享记忆的 `current user`、`associated users` 或 `current group` 身份标签。写入、替换和删除记录其存储阶段和统计；自动提取记录快照、解析、LLM 耗时与写入统计。日志不记录完整记忆正文、原始对话或 LLM prompt。

- 请确保先创建知识库并配置嵌入模型
- 记忆数据存储在知识库中，删除知识库将丢失所有记忆
- **请勿将记忆知识库挂载到 AstrBot 全局知识库配置中**。本插件通过 `user_id` 实现用户级记忆隔离，而 AstrBot 原生知识库检索不支持用户隔离，挂载后会导致所有用户共享彼此的记忆。仅个人独占使用时可忽略此限制
- **后台定时任务为插件自管的 asyncio 循环，不写入 AstrBot 的 cron_jobs 数据库表**，插件重启后自动恢复。若之前使用过旧版本（v0.4.1 及以下）将任务注册到了 cron_jobs 表，重启后会残留无效条目，需手动清理：
  ```sql
  DELETE FROM cron_jobs WHERE name IN ('memory_purge', 'memory_maintenance_cycle');
  ```




<div align="center">

**如果这个插件对你有帮助，请给个 Star 支持一下！**

</div>
