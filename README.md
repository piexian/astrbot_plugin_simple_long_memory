# AstrBot 简单长期记忆插件

为 AstrBot 提供长期记忆能力，基于内置知识库实现用户偏好、历史交互和重要事实的记忆存储与召回。

## 功能特性

- **自动记忆提取**：每隔 N 轮对话自动调用 LLM 从对话中提取值得记忆的信息
- **记忆注入**：在每次 LLM 请求前，自动召回相关记忆并注入到对话上下文
- **用户隔离**：通过 `user_id` 实现用户级记忆隔离，互不干扰
- **跨会话接触记录**：从消息事件记录 Bot 在哪些会话见过用户，辅助跨群聊和私聊巩固印象，不保存消息正文
- **群聊记忆作用域**：支持群聊场景下的记忆归属区分（个人记忆 vs 群共享记忆）
- **LLM 工具**：提供 `memory_recall`、`memory_store`、`memory_update`、`memory_forget`、`memory_contacts` 工具供 AI 主动操作
- **用户命令**：通过 `/memory` 指令组管理记忆
- **知识库管理**：记忆直接存储在 AstrBot 内置知识库中，可在知识库管理界面直接查看、检索、删除记忆

## 安装

> 要求 AstrBot `>=4.30.0`。

**方式一**：AstrBot 插件市场搜索「简单长期记忆」安装。

**方式二**：插件界面右下角加号 → 从链接安装，输入：
```
https://github.com/piexian/astrbot_plugin_simple_long_memory
```

安装后，在知识库管理中创建一个用于存储记忆的知识库（需配置嵌入模型），然后在插件设置中选该知识库。

## 配置说明

配置面板默认只显示标为基础设置的项；打开「显示高级配置」后展开调优项。「后台记忆整理」是独立折叠组，展开后才显示组内设置，配置文件中以 `maintenance` 对象保存。

| 配置项 | 说明 | 默认值 | 显示 |
|--------|------|--------|------|
| kb_name | 记忆知识库（必填） | — | 基础 |
| auto_memorize | 自动记忆模式开关 | `true` | 基础 |
| extraction_interval | 每 N 轮对话触发一次记忆提取 | `20` | 基础 |
| extraction_provider_id | 记忆提取 LLM 模型，检索优化与 `memory_store` 准入闸门共用 | 留空使用会话主 LLM | 基础 |
| summarization_provider_id | 记忆巩固使用的 LLM 模型 | 留空使用会话主 LLM | 基础 |
| global_memory | 按人跨会话共享 personal 记忆与当前用户接触摘要 | `true` | 基础 |
| share_contacts_across_bots | 同一平台实例内跨 Bot 共享接触记录 | `false` | 基础 |
| share_group_across_groups | 同一平台实例内跨群共用 group 记忆，不进入私聊 | `false` | 基础 |
| enable_admin_global_memory_tool | 管理员全 scope 精确搜索与确认删除工具 | `false` | 基础 |
| max_memories_per_inject | 每次 LLM 请求注入的最大记忆条数 | `5` | 基础 |
| show_advanced | 显示高级配置，只影响面板显示，不改动已保存的值 | `false` | 基础 |
| extraction_min_content_length | 对话总长度低于此值时跳过提取 | `150` | 高级 |
| max_memory_list_scan | 记忆列表扫描上限 | `200` | 高级 |
| memory_delete_scan_page_size | 记忆删除扫描分页大小 | `1000` | 高级 |
| recall_query_max_chars | 召回查询字符上限（128–2048，当前提问优先） | `1200` | 高级 |
| recall_timeout_seconds | 召回总预算，含自动注入的查询优化（2–30 秒） | `12` | 高级 |
| use_reranker | 记忆召回时启用重排序（需知识库已配置重排序模型） | `true` | 高级 |
| recall_sparse_fusion | 稀疏检索与稠密结果融合 | `true` | 高级 |
| optimize_recall_query | 启用检索优化（LLM 提炼关键词） | `false` | 高级 |
| optimize_recall_query_timeout | 检索优化超时（秒），仅开启检索优化时显示 | `10` | 高级 |
| recall_weight_importance | 重要性权重 | `0.4` | 高级 |
| recall_weight_frequency | 召回频率权重 | `0.3` | 高级 |
| recall_weight_recency | 时间新近度权重 | `0.3` | 高级 |
| recall_recency_halflife_days | 时间衰减半衰期（天） | `14` | 高级 |
| memory_ttl_days | 记忆生命周期（天） | `30` | 高级 |
| memory_consolidation_enabled | 记忆巩固总开关 | `true` | 高级 |
| consolidation_min_age_days | 超过多少天未召回才进入巩固 | `14` | 高级 |
| consolidation_max_recall | 召回次数低于此值才进入巩固 | `1` | 高级 |
| consolidation_batch_size | 单次巩固处理的记忆条数 | `30` | 高级 |

### 后台记忆整理

组内只有总开关常驻，开启后其余设置才显示；关闭总开关时自动清理同样不会运行。

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| enabled | 后台记忆整理总开关，开启后按定时周期整理记忆 | `false` |
| model_id | 整理模型，建议使用廉价模型 | 留空 |
| window | 整理执行时间窗口，cron 命中窗口外时跳过并记 DEBUG | `02:00-06:00` |
| cron | 整理周期 cron 表达式 | `0 3 * * *` |
| max_llm_calls | 每周期 LLM 调用上限 | `50` |
| llm_timeout | 单次 LLM 调用超时（秒） | `120` |
| max_ops_per_cycle | 每周期操作数硬上限 | `100` |
| extract_enabled | 启用对话提取 | `true` |
| curator_model_id | 提取模型 | 留空 |
| segment_time_gap_minutes | 对话块时间间隙（分钟） | `30` |
| segment_max_chars | 对话块最大字符数 | `8000` |
| extract_max_blocks_per_cycle | 每周期最大对话块数 | `20` |
| extract_llm_budget_ratio | 提取预算占每周期 LLM 上限的比例 | `0.6` |
| organizer_enabled | 启用整理师（单条巡检与去重合并） | `true` |
| organizer_model_id | 整理师模型 | 留空 |
| organizer_batch_size | 单次巡检条数 | `30` |
| organizer_merge_batch_size | 合并候选采样上限 | `200` |
| analyst_enabled | 启用分析师（关联与矛盾检测） | `true` |
| analyst_max_new_links | 每周期最多新建关联数 | `20` |
| analyst_max_merges | 每周期最多合并数 | `5` |
| analyst_max_contradictions | 每周期最多报告矛盾数 | `20` |
| analyst_batch_size | 分析师单次处理条数 | `200` |
| reviewer_enabled | 启用审核员 | `true` |
| reviewer_model_id | 审核模型 | 留空 |
| reviewer_prompt_extra | 审核提示词附加要求 | 留空 |
| verification_max_per_cycle | 每周期最多核验次数 | `2` |
| verification_confidence_threshold | 需要人工核验的置信度阈值 | `0.6` |
| pending_queue_max | 待审队列容量上限 | `500` |
| auto_purge_enabled | 自动清理废弃记忆 | `true` |
| auto_purge_after_days | 清理超期天数 | `7` |
| auto_purge_cron | 清理 cron 表达式 | `0 5 * * *` |
| review_notify_enabled | 待审通知开关 | `true` |
| review_notify_umo | 待审通知目标会话 | 留空 |
| persona_mode | 人格加载模式 | `auto` |
| persona_summary | 自定义人格摘要，manual 模式下填写 | 留空 |
## 接触记录

自动记忆开启时，插件记录 Bot 在哪些会话见过用户，每个用户每个 Bot 最多保留 20 个会话，不保存消息正文。`global_memory` 开启时注入当前发送者的简短接触摘要；`share_contacts_across_bots` 控制同一平台实例内是否跨 Bot 读取。

`memory_contacts` 支持查询本人、当前群已知联系人，或在管理员全局工具开启后由管理员查询指定用户。结果只表示历史接触，不是完整平台通讯录；全量清空记忆时同步清理对应接触记录。

## 使用方法

### 用户命令

```
/memory list [--all] [页码]                                  - 列出记忆（默认第 1 页）
/memory search [--all] <关键词>                            - 搜索记忆
/memory stats [--all]                                      - 查看记忆统计
/memory test [purge|extract|organizer|analyst|reviewer|cycle]     - 管理员测试（后台项固定 dry-run）
/memory forget <URI> [--user <用户ID>]                    - 删除指定记忆
/memory clear [--all|--user <用户ID>]                     - 清空记忆（默认本人；管理员可指定用户或全部）
/memory rebuild [--to <知识库名>]                          - 重建或迁移记忆（管理员）
/memory rebuild --clear-cache                           - 清理重建缓存（管理员）
/memory review [list|detail [ID]|approve <ID>|reject <ID>|clear] - 处理后台待审队列（管理员）
```

- 所有命令前缀跟随 AstrBot 的 `wake_prefix` 配置，下面以 `/` 为例。参数中的 `<...>` 表示必填值，`[...]` 表示可选值。
- 未知参数、缺少参数值、禁止的位置参数都会直接报错；参数值含空格时请使用引号。
- `test`、`rebuild`、`review` 需要管理员权限；`clear` 普通用户仅能清空自己的记忆；`list`、`search`、`stats` 默认只操作当前用户可见范围。
- `--all` 仅管理员可用；`--all` 与 `--user` 不能同时使用。
- 后台测试项 `purge`、`extract`、`organizer`、`analyst`、`reviewer`、`cycle` 调用真实分析链路但固定 dry-run，不写入记忆、向量、关联、待审队列或 LLM 磁盘缓存。
- **不带阶段的 `/memory test` 会真实写入、召回并尝试删除测试记忆，不是只读检查。** 生产验证使用明确的维护阶段；真实读写回归应使用隔离测试库。

#### 命令参数
| 命令 | 参数说明 | 默认行为与限制 |
|------|----------|----------------|
| `list` | `[--all]`、`[页码]` | 页码必须是正整数，默认 `1`，每页 `10` 条；`--all` 查看全部用户，管理员专用。 |
| `search` | `[--all]`、`<关键词>` | 关键词必填；多个词会作为一个搜索短语；`--all` 查看全部用户，管理员专用。 |
| `stats` | `[--all]` | 无参数时统计当前用户；`--all` 统计全部用户，管理员专用；不接受位置参数。 |
| `test` | `[purge\|extract\|organizer\|analyst\|reviewer\|cycle]` | 无子参数执行真实记忆写入、召回、删除测试；指定后台阶段时固定 dry-run；管理员专用。 |
| `forget` | `<URI>`、`[--user <用户ID>]` | URI 必填；普通用户只能删除自己的 URI；管理员不带 `--user` 按 URI 删除全部匹配记录，带 `--user` 只删除指定用户记录。 |
| `clear` | `[--all\|--user <用户ID>]` | 默认清空当前用户；普通用户仅能清空自己的记忆（`--user` 只能填本人 ID）；`--all` 清空全部用户、`--user` 指定他人仅管理员可用；两者互斥。执行后先预览影响数量，在本会话回复“确认”执行、“取消”放弃，60 秒内有效；确认时复核数量，变化则需重新预览。全量清空会同步删除对应接触记录。 |
| `rebuild` | `[--to <知识库名>]` | 不带 `--to` 原地重建当前知识库；带 `--to` 迁移到目标知识库；目标已有记忆时直接拒绝。执行前预览，在本会话回复“确认”执行；确认时复核知识库状态，变化则需重新预览。 |
| `rebuild --clear-cache` | 无 | 清理中断重建的 KV 缓存；不能与 `--to` 同时使用；重建进行中禁止清理。 |
| `review` | `[list\|detail [ID]\|approve <ID>\|reject <ID>\|clear]` | 不带参数等同 `list`；ChatUI 下列表卡片支持点「查看详情」或「右侧工作台」在右侧工作台视图查看完整内容与关联记忆正文（含 `new_link`、`contradiction`、`update`、`merge`、`archive` 涉及的记忆），并可直接对涉及的活跃记忆执行「废弃此记忆」；`detail` 可直接打开或输出指定条目详情；`approve` 执行对应操作后标记已批准；`reject` 标记废案；`clear` 清空待审队列；管理员专用。 |

#### 命令示例
```text
/memory list
/memory list 2
/memory list --all 3
/memory search "咖啡 偏好"
/memory stats --all
/memory test organizer
/memory forget facts://abcd1234
/memory forget facts://abcd1234 --user user_123
/memory clear --user user_123
/memory rebuild --to 新知识库
/memory review
/memory review detail 12
/memory review approve 12
/memory review reject 12
/memory review clear
```

#### 会话内确认
`clear`、`rebuild` 和 `rebuild --clear-cache` 执行前先输出预览，随后在原会话等待原发送者回复：60 秒内发送“确认”执行，发送“取消”放弃，其他输入会收到重发提示；超时或取消均不执行。预览到确认之间目标数量或知识库状态变化时，需重新预览。同一会话同一时间只保留一个待确认操作。


### 群聊场景

记忆分为以下四种作用域，记忆的两个共享开关只改变读取范围，不改变记录归属：

| 作用域 | 说明 | 日常例子 |
|--------|------|----------|
| `global` | 全局记忆，所有会话可召回（仅管理员工具可写入） | "机器人回答某项目问题时优先使用内部术语表" |
| `personal` | 个人记忆，仅自己可见 | "我比较喜欢喝拿铁"、"下周要出差" |
| `group` | 群共享记忆，群友都可见 | "群里约了每周五打游戏"、"这个群的固定梗" |
| `conversation` | 当前会话临时上下文 | "刚才说的那个 bug 还没修完" |

私聊可召回 global、本人的 personal 和当前私聊的 conversation；group 记忆不进入私聊。

个人记忆与群公共记忆的共享开关独立，旧 `global_memory=false` 不会因升级被改成开启：

| 按人共享 | 跨群共用 | 可见范围（global 始终保持管理员显式共享语义） |
|---|---|---|
| 开 | 关 | personal 跟随本人跨群/私聊，group 仅本群 |
| 开 | 开 | personal 跟随本人，group 另在同一平台实例各群共用 |
| 关 | 关 | personal 和 conversation 留在原会话，group 仅本群 |
| 关 | 开 | personal 留在原会话，仅 group 跨群共用 |

- personal 只对所属用户可见，多主体记忆只对列出的成员可见；`visibility=group` 不代表全群公开。成员候选先做 SQL 精确筛选，再按扫描预算选取；共享读取不授予修改或删除权限。
- conversation 永不跨会话；平台实例不同的个人 ID 不自动合并，昵称相同也不关联。
- 提取只接受事件快照/平台历史中的结构化身份。群聊 ConversationV2 无可靠发送者时，不从 `User ID:` 文本猜人、不把未知个人事实改成群公共记忆；私聊可用有效 UMO 的对端 ID 校验明确主体。无效 UMO 保留提取进度待处理。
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

AI 可以通过以下工具主动操作记忆：

- `memory_recall(query)` — 搜索长期记忆
- `memory_store(content, memory_type, disclosure)` — 存储记忆
- `memory_contacts(user_id, scope, limit)` — 查询已知接触会话或当前群联系人（`scope=self/current_group/user`，跨用户仅管理员）
- `memory_update(uri, content, disclosure)` — 按 URI 更新记忆内容与触发条件（普通用户仅限自己的记忆；global 记忆仅管理员可改，管理员可跨用户更新）
- `memory_store_global(content, memory_type, disclosure)` — 存储全局记忆（需开启 `enable_admin_global_memory_tool`，仅管理员可用）
- `memory_search_admin(query, domain, scope, top_k)` — 搜索所有活跃记忆并返回精确管理目标（需开启 `enable_admin_global_memory_tool`，仅管理员；`domain`、`scope` 可选，`top_k` 为 1-20）
- `memory_remove_admin(uri, scope, owner_id, confirm)` — 预览后按 URI、scope 和归属确认删除（同一开关、仅管理员；global 不传 `owner_id`，personal 使用 `owner_user_id`，group 使用 `owner_session_id`，conversation 使用完整 `umo`）
- `memory_forget(uri)` — 删除当前用户有权限的记忆（管理员可按 URI 删除全部匹配记录）

`memory_remove_admin` 首次调用只返回 URI、scope、归属、计数、正文长度、SHA-256 短指纹、80 字符预览和确认码，不会删除。确认调用会再次核对当前记录指纹；管理员可管理 global、personal、group 和 conversation 记忆，但必须指定精确 scope，非 global 还必须指定对应归属。
### 记忆类型

| memory_type | 说明 |
|-------------|------|
| `fact` | 用户主动告知的客观信息 |
| `preference` | 用户表达的喜好、习惯、风格 |
| `event` | 计划、纪念日、里程碑等事件 |
| `context` | 正在进行的项目或当前状况 |

## 工作原理

1. **记忆注入**：在每次 LLM 请求前，根据用户输入通过 embedding 检索召回相关记忆；AstrBot v4.24+ 优先注入到临时用户内容区（仅本轮请求生效），旧版回退到最早的 `user` 上下文位置（不占用 system prompt，不覆盖当前输入）
2. **自动提取**：每隔 `extraction_interval` 轮对话，将累积的对话内容发送给 LLM 提取值得记忆的信息并自动存储
3. **用户隔离**：所有记忆操作通过 metadata 中的 `user_id` 字段过滤，确保用户间记忆完全隔离
4. **记忆存储**：记忆以向量形式存储在知识库中，支持语义检索
4. **记忆存储**：记忆以向量形式存储在知识库中，支持语义检索
5. **后台整理**（可选）：开启 `maintenance_enabled` 后，定时执行记忆去重合并、关联发现、矛盾检测和质量精炼，保持记忆池长期健康
### 后台记忆整理

开启 `maintenance_enabled` 后，系统会在后台定时执行记忆整理任务，保持记忆池长期健康：

**整理团队角色**：

| 角色 | 职责 | 默认状态 |
|------|------|----------|
| 📋 整理师 | 去重合并相似记忆、精炼措辞、归档无价值条目 | 启用 |
| 🔍 分析师 | 拉取对话历史，发现记忆间隐含关联，检测矛盾 | 启用 |
| ✅ 审核员 | 复核整理师和分析师的操作建议，防止误删误改 | 启用 |

**整理流程**：
1. **物理清理**：删除废弃超期的记忆（FAISS + SQLite + KB 文档记录）
2. **整理师**：余弦 ≥0.9 预筛候选对，LLM 裁决 merge/none，merge 走 supersede 语义（不物理删除）
3. **分析师**：余弦 ≥0.7 预筛候选对，排除已连边，发现关联和矛盾
4. **审核员**：复核操作建议，approve 执行 / reject 跳过 / controversial 待人工审核

**夜间对话提取**：整理周期先从平台消息历史按会话游标滚动切出闭环对话块，再由整理师对照同会话旧记忆提取新增或更新建议，闲聊可零产出。提取预算默认占每周期 LLM 上限的 60%（`maintenance_extract_llm_budget_ratio`），其中分段最多使用一半，保留其余调用用于提取。

提案先保存到本地，写入成功、审核明确拒绝或可靠进入人工待审队列后才推进对应块的游标。写入失败、操作超限或队列满时会保留原提案，重启后继续处理；LLM 失败会重试，不算作“无需记忆”。未处理完的会话即使没有新消息也会继续扫描。可用 `maintenance_extract_enabled` 整体关闭。

平台消息历史无数据的会话由 ConversationV2 对话记录兜底：按 `maintenance_extract_conv2_chunk_messages` 条预切，游标用内容锚点续跑，锚点丢失或首见会话只处理最新一段，可用 `maintenance_extract_conv2_enabled` 关闭。两种来源均遵守 `maintenance_segment_max_chars`；单条超长消息会拆分，并记录消息内位置以便续跑。分段字符上限至少为 64，ConversationV2 分段消息数至少为 1，低于下限的配置按下限处理。

**安全机制**：
- 两级预筛：候选先经向量余弦预筛，再交 LLM 裁决，不全量喂记忆池
- 裁决缓存：候选对按内容 hash 磁盘缓存，同对同模型永不重判
- 三态裁决：LLM 不可用/解析失败返回"不确定"，保持现状
- 保守原则：不确定时选择 reject，保持现状永远比误删安全
- 关联召回：只注入 related/supports/context，排除 contradicts/supersedes

**配置建议**：
- `maintenance_model_id`：建议使用廉价模型（如 gpt-4o-mini）
- `maintenance_cron`：建议设置在低峰期（如凌晨 2 点）
- `maintenance_max_llm_calls`：根据记忆数量调整，默认 50 次/周期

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


### 启用方法

1. 在「使用电脑能力」中将运行环境设置为 `local` 或 `sandbox`
2. 在本插件配置中开启 **安装记忆 Skill**
3. 重启或重载插件，Skill 将自动安装到 AstrBot 的 skills 目录并激活


<div align="center">

**如果这个插件对你有帮助，请给个 Star 支持一下！**

</div>
