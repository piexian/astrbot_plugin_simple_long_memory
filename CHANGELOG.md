<!-- 更新日志只记录插件用户最终可见的功能变化和插件运行行为变化；仓库整理、开发工具、测试、文档与 CI 等内部改动不记录，未发布版本的中间开发过程和阶段性修复不单独记录，按最终交付的插件用户可见行为归纳。 -->

## v0.8.0 (2027-01-01)

### 新增
- **独立原文证据归档**：显式开启 `extraction.archive_enabled` 后，插件在知识库之外使用自管 SQLite 保存可信入站原文、发送者、消息身份、会话 CID 和生成/发送/取消/错误状态；默认关闭，不再把 AstrBot 原生消息历史当作可靠原文来源。
- **原文来源查询与删除**：新增 `/memory source query|delete` 以及来源管理工具，支持按授权范围查询原文摘要、预览精确删除并清理关联记忆、Inbox 和来源关系；删除写入墓碑，旧任务不会重放已删除来源。
- **L2/L3 分层摘要**：新增按 UMO + `conversation_id` 隔离的 L2 场景摘要，以及按 `personal` + `owner_user_id` 隔离的 L3 个人画像；两层都保存来源 URI、版本和 `source_id`。

### 变更
- **提取缓冲来源解耦**：Inbox、实时窗口和夜间提取保存独立原文 `source_id`，不再依赖 AstrBot KV 保存完整业务状态；提取日志、审核队列、拒答和重建状态迁移到插件自管 `plugin_state` 表。
- **召回归属信息补全**：`memory_recall` 结果增加 `scope`、`owner_id` 和 `current_session_match`，共享读取规则保持不变，不因为原文归档或来源查询扩大 L1 的跨会话权限。
- **默认成本与隐私边界**：原文归档、L2 场景摘要和 L3 个人画像均默认关闭；摘要输入、输出、条数和保留期限受配置上限控制，来源失效时清理对应摘要。

### 修复
- **来源与生命周期可靠性**：修复普通唤醒前缀误判命令、来源会话绑定错误、流式发送状态不落库、取消轮次保留未发送正文、重复投递重复归档、机器人回显归档、并发写入冲突和插件关闭竞态。
- **历史数据迁移安全性**：新增插件数据库 schema v5 迁移，保留旧来源行和业务状态；迁移会校验主键、避免伪造未知时间，并在已有重复行时避免唯一索引阻断启动。
- **维护诊断与恢复**：补充提取来源、积压、拒答隔离、残留批次和恢复路径诊断，维护与实时提取失败时保留可恢复状态。

## v0.7.0 (2026-12-18)

### 新增
- **WebChat 全量嵌入管理视图**：在原有审核工作台基础上，新增记忆浏览卡片（`/memory`、`/memory list`、`/memory search`）、右侧详情与编辑工作台（`/memory show`、`/memory add`、`/memory edit`）及系统状态与运维面板（`/memory stats`、`/memory run`、`/memory clear`、`/memory rebuild`），支持在 WebChat 内直接筛选、翻页、表单编辑、废弃/恢复、触发维护阶段与弹窗确认高危操作；待审工作台同步新增「批量批准」入口。
- **外部 IM 原生交互按钮**：在支持回调按钮的外部 IM 平台（QQ 官方机器人、Telegram、飞书、钉钉、Discord、Slack、LINE、KOOK、Satori、企业微信等）上，为待审推送、记忆列表翻页、单条详情废弃/恢复及高危 60 秒确认流提供原生交互按钮；不支持按钮的平台（如 OneBot v11）自动通过文本提示回退，WebChat 仍走专属嵌入视图。
- **管理员指令体系补全**：`/memory list` 与 `/memory search` 新增 `--user`、`--scope`、`--domain`、`--deprecated` 精准过滤；新增 `/memory show <URI>`、`/memory add`、`/memory edit`、`/memory restore`、`/memory run <stage>`（真实执行单阶段或完整维护）以及 `/memory review approve-all`；`/memory stats --all` 补充展示废弃数、关联边数、待审队列及缓冲积压概览。
- **管理员 LLM 工具整合**：将原 3 个分散的管理员工具整合为 `memory_admin_query`、`memory_admin_mutate`、`memory_admin_ops`（由 `sharing.enable_admin_tools` 统一控制），覆盖跨用户检索/统计、全作用域增改删恢复与对话内审核/维护触发；新增 `sharing.admin_delete_require_confirm` 控制管理员删除是否需要二次确认码。普通用户 `memory_update` 新增可选 `importance` 参数。

### 变更
- **最低版本与升级说明**：支持范围升级为 AstrBot `>=4.30.5`；移除旧版平铺 `maintenance_*` 自动迁移、早期缺字段启动全表修补及已被后台整理管线取代的旧版记忆巩固功能（含 `summarization_provider_id` 等旧配置项）。升级后请在新配置面板重新核对知识库与模型设置；早期老库如遇历史记录字段缺失，执行一次 `/memory rebuild` 即可。
- **配置面板全面重构**：取消「显示高级配置」扁平开关，首屏仅保留知识库、自动记忆、提取模型与判断模型 4 项基础配置（判断模型接入 AstrBot `4.30.4+` 专用选择器），其余配置按语义收纳进 `sharing`、`recall`、`extraction`、`maintenance` 四个折叠组，并为数值/比例项配备滑块与开关联动。
- **稠密/稀疏融合与关联可调**：召回融合接入 `recall_dense_weight`（默认 `0.9`，对齐 AstrBot `4.30.5` 权重模型；设为 `1.0` 时跳过稀疏检索），并开放一跳关联最大注入数（`linked_memories_max`）与最低置信度（`linked_min_confidence`）配置。

### 修复
- **召回排序与多作用域扫描性能**：跨作用域召回改为按 RRF 分数合并去重、对候选池统一执行一次 Reranker 并在 `top_k` 截断前融合相关性与信号权重，不再被异构原始相似度覆盖重排结果；多作用域召回对同一查询仅执行一次分词、稀疏检索与触发条件扫描。
- **一跳关联记忆触发与过滤**：解除仅在主命中不足 `top_k` 时才补充关联记忆的限制，改为独立附加配额并按工具指定的记忆域过滤；修复 `deprecated` 为 `NULL` 的活跃邻居被漏查的问题。
- **重建与并发写入可靠性**：重建期间的写入缓冲与在途直写增加串行保护和多轮排空，修复并发写入丢失及重建/迁移时已废弃记忆被误重新激活的问题；同 URI 写入与替换加锁并按真实正文比对去重。
- **实时提取与卸载生命周期**：实时记忆提取改为后台异步执行，补充 LLM 调用超时保护与启动/热重载后的残留批次自动续跑，不再阻塞消息回复；插件卸载时完整取消后台任务并清理缓存状态。
- **权限闭环与后台维护稳定性**：`memory_update` 补齐写入准入闸门；修复 `AnalystAgent` 将 `none`/`link` 误计入已消费 URI、Chat 降级重复分类、`OrganizerAgent` 忽略专用模型配置及上游拒答误拉黑单条记忆的问题；修复无效 `auto_purge_cron` 阻断后台整理周期启动的故障，并为后台 LLM 磁盘缓存增加按过期时间与数量上限的自动淘汰。


## v0.6.6 (2026-12-03)

### 修复
- **召回重复向量化**：单轮记忆召回跨多个作用域检索时，只对查询做一次 Embedding 并在各过滤通道间复用查询向量，不再按作用域重复请求；同时保留查询超长缩短重试、超时或失败时降级本地检索以及原有权限隔离。
- **知识库连接失效恢复**：AstrBot 替换知识库实例或关闭底层连接后，召回、写入、管理命令、关联与接触记录、对话缓冲表及后台整理（包括迁移切换到新知识库后）会自动检测并串行恢复连接，不再因持有旧连接持续失败。

## v0.6.5 (2026-12-02)

### 新增
- **审核工作台**：聊天内待审卡片显示记忆内容片段，点击「查看详情」或执行 `/memory review detail [ID]` 可在右侧工作台查看正文、属性、提案理由及可用的来源对话摘录。工作台支持切换待审项、刷新、通过、废案和逐条废弃记忆；不支持工作台时，详情命令输出纯文本。

### 修复
- **失效待审项自动清理**：知识库已连接且未在重建时，自动移除引用已删除或已废弃记忆的待审项（包括溢出项）；新建关联前检查两端记忆的有效性，避免写入失效关联。

### 变更
- 支持范围调整为 AstrBot `>=4.30.0`；记忆召回统一注入本轮临时用户内容，不再回退到历史消息。
- **减少自动化杂音**：定时日报、巡检回执和脚本执行统计等作为低价值内容处理，减少写入记忆，并优先巡检已存入的杂音。

## v0.6.4 (2026-11-29)

### 新增
- **交互审核卡片**：AstrBot 4.30 起，后台整理产生的争议操作以聊天内卡片呈现，直接点「通过」或「废案」完成裁决；`/memory review` 命令仍可处理同一队列。
- **后台整理升级**：新增单条存量巡检（逐条判定保留、改写或归档，低置信度一律保留）、相似记忆合并（新记录带 `merged_from`，源记忆标记废弃并写入取代关联）、分析师四分类（合并、关联、矛盾、无）、受控核验（用工具循环核对事实，超出预算或置信度不足转人工审核）；整理与审核共用当前默认人格摘要。
- **对话采集改走缓冲表**：整理周期直接从插件内缓冲表按时间间隙与字符上限切分对话块，不再依赖平台消息历史与 ConversationV2 兜底，命令轮次不入库。
- **迁移改为复制**：`/memory rebuild --to` 目标知识库不存在时自动创建，迁移只复制不动源库；迁移后用 `/memory rebuild --clean-source <库名>` 清空源库记忆、`/memory rebuild --drop-source <库名>` 连库删除。
- **配置面板分层**：新增「显示高级配置」开关，默认只显示知识库、自动记忆、注入条数等基础项；后台整理相关设置收进折叠组，组内只有总开关常驻，展开后随各子开关逐项出现。
- **插件市场信息补全**：补齐短描述、搜索标签，以及日文、俄文界面文案。

### 修复
- **会话内确认不生效**：`clear`、`rebuild`、`rebuild --clear-cache` 的「确认/取消」此前送不到处理逻辑，实际总是 60 秒超时；现在确认消息能正确派发并执行。
- **迁移清理误删风险**：清理旧库前按迁移记录核对，只有目标库确实包含源库记忆时才允许清理；导出关联、接触或缓冲表失败时中止迁移，不再继续删除。
- **默认模型热切换**：在控制台切换默认对话模型后，后台整理立即使用新模型，无需重启插件。

### 变更
- 支持范围调整为 AstrBot `>=4.29.4`。
- 移除无实现或已下线的配置项：`context_max_rounds`、`context_max_chars`、`context_max_age_days`（平台消息历史已由缓冲表取代）、`review_notify_schedule`、`review_notify_time`（待审通知在产生争议时立即发送）、`analyst_detect_contradiction`（矛盾检测始终执行，只受数量上限约束）。
- 待审队列达到容量上限后，非提取类争议转入溢出缓冲并在后续周期回填，提取类顺延到提取日志，不再直接丢弃。

## v0.6.3 (2026-11-08)

### 新增
- **跨会话接触记录**：从消息事件记录 Bot 在哪些会话见过用户，支持当前发送者摘要注入；不保存消息正文，每个用户每个 Bot 最多保留 20 个会话。
- **联系人查询工具**：新增 `memory_contacts`，支持本人、当前群和管理员指定用户查询；新增 `share_contacts_across_bots`（默认关闭），仅控制同平台实例的接触记录跨 Bot 读取。

### 修复
- **共享记忆删除权限**：共享个人记忆仅主要负责人可删除，其他成员仍按共享规则读取。
- **清空与恢复可靠性**：接触记录清理失败会明确提示；接触写入与清空串行化；孤儿关联在中断重建恢复后清理，避免误删待恢复关联。
- **后台日志脱敏**：审核与执行失败日志不再记录记忆正文、审核理由或异常详情。

## v0.6.2 (2026-11-01)

### 变更
- **会话内确认替代确认码**：`clear`、`rebuild`、`rebuild --clear-cache` 移除 `--confirm` 参数，预览后在原会话等待原发送者回复“确认”执行、“取消”放弃；60 秒超时，其他输入重发提示，同一会话同时仅一个待确认操作。确认时复核目标数量或知识库状态，变化则要求重新预览。
- **迁移前置拦截**：`rebuild --to` 目标知识库已有记忆时在预览阶段直接拒绝，不再进入确认。

## v0.6.1 (2026-11-01)

### 修复
- **记忆修改越权**：`/memory clear` 不再要求管理员，普通用户可清空自己的记忆；`memory_update`、`memory_forget` 与 clear 统一经 `authorize_memory_mutation` 校验目标归属，`--all` 与指定他人目标仍限管理员；管理员可按 URI 跨用户更新与删除，global 记忆仅管理员可改。

## v0.6.0 (2026-09-15)

- 拆分共享开关：沿用 `global_memory` 控制按人跨会话共享，新增 `share_group_across_groups`（默认关闭）仅控制同平台实例的 group 跨群共用。
- 归一 AstrBot 会话类型；统一主召回、关联补充与列表的读取权限，修复他人 private 记忆经关联放行的问题，保留多主体成员共享。
- 提取与写入校验可信主体，不从昵称或正文 `User ID:` 猜归属；无效 UMO 不提交提取进度，不自动改写历史记忆。
- 新增查询字符和时间预算；当前提问优先，长度超限全轮最多缩短重试一次，dense 失败保留本地检索与其他作用域结果。

## v0.5.1 (2026-09-03)

### 新增
- **夜间提取 ConversationV2 兜底源**：平台消息历史无数据的会话（私聊、未开启群消息历史开关的群）改用 LLM 对话检查点提取——按消息数切段（`maintenance_extract_conv2_chunk_messages`，默认 40），闭环判定与挂起机制与主路径一致；游标改用内容锚点续跑，锚点丢失（上下文窗口滑动/历史重置）时保守回退只处理最新一段并重锚，防止重复提取。开关 `maintenance_extract_conv2_enabled`（默认开启）。


## v0.5.0 (2026-09-03)

### 新增
- **夜间对话提取（分段员 + 整理师）**：整理周期在 purge 后新增提取阶段。分段员从平台消息历史按会话游标分段滚动拉取，时间间隙零成本预切 + LLM 闭环判定，不完整则滚动并入下一段重判；挂起块跨周期续判，毒块连续失败 2 次跳过，连续 3 个周期未闭环强制截断产出。整理师对每个闭环块检索同会话旧记忆做新老对照，输出 create / update / 空三态——已有等价内容时更新而非重复创建，闲聊块允许零产出。提取预算默认占每周期 LLM 上限 60%（`maintenance_extract_llm_budget_ratio`），游标按块提交，崩溃后从下一块续跑。
- **提取溯源与审核**：新记忆带 `created_by=maintenance_curator` 与来源摘要；create 操作经审核员复核（审核员整体禁用时按 additive 放行），请求 global 一律降级 personal。
- **新配置键**：`maintenance_extract_enabled`、`maintenance_segmenter_model_id`、`maintenance_curator_model_id`、`maintenance_segment_time_gap_minutes`、`maintenance_segment_max_chars`、`maintenance_segment_max_extensions`、`maintenance_extract_max_blocks_per_cycle`、`maintenance_extract_llm_budget_ratio`。
- **`/memory test extract`**：dry-run 演练提取链路，只回显统计摘要不写任何数据。


## v0.4.5 (2026-09-03)

### 修复
- **空记忆池召回空转**：知识库无活跃记忆时，自动注入与记忆召回直接短路返回，不再产生查询优化 LLM 调用与各召回通道的 embedding 请求。
- **小候选集无效 rerank**：融合后候选数不超过最终召回数量时跳过重排序模型调用；该场景下 rerank 无法改变入选集合，且其排序会被信号重排覆盖。

### 变更
- **矛盾检测闭环**：审核员批准的矛盾操作不再静默落空，转入待审队列由管理员裁决；管理员通过 `/memory review approve` 批准后才真正废弃被取代的旧记忆。

## v0.4.4 (2026-08-19)

### 变更
- **注入时间使用 AstrBot 时区**：记忆仍以带时区的标准时间保存，注入标签统一按 AstrBot 配置的 `timezone` 展示，避免 UTC 与用户本地时间错位。无效时区回退到主机本地时区。
- **注入内容增加时间与整理状态**：显示 `created`、`updated`、`updated_by`、版本号和合并整理的 `curated` 状态；历史记录缺少字段时不伪造更新信息。
- **共享与关联记忆增加身份边界**：注入明确标注 `current user`、`associated users` 或 `current group`，并显示关联关系，避免把其他用户的记忆误归因给当前用户。
- **整理更新保留来源**：用户替换和整理替换分别写入 `updated_by=user|organizer`；合并记录保留 `merged_from`、`curated_at` 和 `created_by`。
- **管理员全 scope 记忆管理工具**：`enable_admin_global_memory_tool` 开启后，管理员可使用 `memory_search_admin` 搜索 global、personal、group 和 conversation 的活跃记忆（不计入召回反馈），并通过 `memory_remove_admin` 按 URI、scope 和归属预览确认删除。确认码绑定当前记录指纹，记录变更即失效；非 global 目标必须提供对应 `owner_user_id`、`owner_session_id` 或完整 `umo`，避免跨归属误删。


## v0.4.3 (2026-08-19)

### 新增
- **维护后台 dry-run 测试**：管理员可使用 `/memory test purge|organizer|analyst|reviewer|cycle` 直接演练对应后台链路。测试使用真实知识库、向量检索和已配置模型，但禁止记忆、向量、关联、待审队列及 LLM 磁盘缓存写入。
- **全链路 DEBUG 追踪**：写入、替换、删除、自动提取、三路召回（dense/sparse/disclosure）、可见性过滤、RRF/信号重排、召回反馈、关联补充和自动注入均记录阶段统计。召回以 `trace_id` 串联；实际召回/注入项记录 URI、scope、关联标记、正文长度、12 位 SHA-256 指纹和压缩后的前 80 字符预览。
- **重建阶段诊断**：`/memory rebuild` 记录快照、分页、删除、重嵌入、KB 注册、缓冲写入、迁移提交、完整性校验和异常恢复的阶段统计。

### 修复
- **cron 精确边界无限重跑**：维护调度器在 cron 精确命中时严格推进到下一次 fire time，修复整理与清理任务每秒重复执行的问题；维护窗口按 AstrBot 配置时区判断。
- **FAISS `IndexIDMap` 向量不可读**：通过外部文档 ID 映射到内部位置并从底层索引重建向量，修复维护整理将全部向量判为缺失、候选为零且不调用 LLM 的问题；同时记录可用、缺失与重建失败统计。
- **dry-run 缓存持久化旁路**：维护测试期间临时禁用 LLM 磁盘缓存，并在成功或异常后恢复原配置。
- **后台 purge dry-run 参数不兼容**：`MemoryManager.purge_deprecated()` 支持 `dry_run`，使已部署的 `/memory test purge` 不再因接口签名不匹配失败。

### 变更
- README 补齐所有 `/memory` 子命令、参数、权限、确认码和 dry-run 说明，并增加 DEBUG 诊断日志字段与内容边界说明。

## v0.4.2 (2026-08-18)

### 修复
- **定时任务堆积且无法触发**：后台整理的 `memory_purge` / `memory_maintenance_cycle` 改为插件自管的 asyncio 后台循环，不再通过 `cron_manager.add_basic_job` 写入 `cron_jobs` 数据库表。旧实现每次插件初始化都新建 DB 条目（UUID 各异），且 `persistent=False` 的 basic job 在 AstrBot 重启后被 `sync_from_db` 跳过、handler 丢失无法触发，导致 DB 堆积 24+ 条无效 job 而实际从未执行。新实现：内存任务随插件生命周期管理，重启后 `initialize` 自动恢复；旧版本残留的 DB 条目需手动清理（见 README）。

## v0.4.1 (2026-08-13)

### 修复
- **矛盾检测失控**：`_detect_contradictions` 改为基于预筛候选对（同 scope 分组 + 余弦达标 + 未连边），不再全量 O(n²) 裸配对；新增 `maintenance_analyst_max_contradictions` 上限（默认 20）；排除已提议建边的对。修复单周期产出 2 万+ 矛盾操作的事故。
- **审核员 prompt 溢出**：审核改为逐条单操作调用（不再全量操作塞一个 prompt 导致超模型上下文）；关联操作仅以"编号+类型+理由"提醒，模型置 `needs_context=true` 时才注入关联全文重审一次；审核裁决按操作哈希+模型磁盘缓存，同操作永不重判。
- **待审入队 O(n²)**：改为周期内内存累积、结束单次 KV 读写；按操作签名跨周期去重；新增 `maintenance_pending_queue_max` 容量上限（默认 500）；日志聚合为一条汇总，通知每周期最多一次。
- **周期操作数硬上限**：新增 `maintenance_max_ops_per_cycle`（默认 100），超出部分本周期跳过并告警。
- **配置 schema**：`maintenance_reviewer_model_id` 补 `_special: select_provider`，由输入框改为模型选择器。
- **审核员源记忆重复拉取**：单次 review() 内按 URI 共享缓存（含负缓存），同一记忆只拉取一次。
- **裁决缺失告警误报**：区分"真正不一致"（下标越界/重复 → warning）与"有意部分评审"（预算耗尽/输出无效 → info 并给出原因分布，来源 `ReviewerAgent.last_unresolved`）。
- **待审队列只增不减**：容量上限改为只统计 `status == "pending"` 条目；flush 时清理终态条目（approved/rejected/failed）；条目 id 改用 KV 单调计数器 `maintenance_pending_review_seq`，清理后不复用 id，避免与管理员已见条目撞号；终态清理后同操作可被重新提议。
- **关联操作提醒不完整**：`_build_related_map` 跨 URI 分组改为并集合并，触及多个记忆的操作不再丢失关联提醒；同一操作内重复 URI 先去重，避免自关联覆盖已有列表。

## v0.4.0 (2026-08-11)

### 新增
- **后台记忆整理系统（Maintenance Agent）**：开启 `maintenance_enabled` 后，按 cron 定时执行记忆去重合并、关联发现、矛盾检测和质量精炼，保持记忆池长期健康。整理团队分三角色：
  - **整理师（organizer）**：向量余弦 ≥0.9 预筛候选对，LLM 裁决 merge/none；merge 走 supersede 语义（新建融合节点 + 旧节点标 deprecated + 建立 supersedes 边），不物理删除。
  - **分析师（analyst）**：向量余弦 ≥0.7 预筛候选对并排除已连边，发现 related/supports/context 关联；基于对话历史检测 contradicts 矛盾对。
  - **审核员（reviewer）**：复核整理师和分析师的操作建议，破坏性操作默认 reject、证据充分才 approve，争议项（confidence < 0.5）转人工审核。
- **记忆关联表**：独立 SQLite 表存储记忆间显式关联（related/supports/context/contradicts/supersedes），召回时单跳注入最多 3 条关联记忆（排除 contradicts/supersedes），同时查出边和入边，注入前做可见性过滤。
- **物理清理管线（purge）**：按 `deprecated_at` + 宽限期判断，物理删除 FAISS 向量、SQLite 文档记录和 KB 文档记录，并级联清理关联边；只用成功删除的子集清理下游，保证跨存储一致性。
- **`deprecated_at` 迁移补丁**：为旧版废弃记录回填时间戳（用迁移时刻而非 created_at），避免历史废弃记忆被立即清理。
- **`/memory review` 命令**：list/approve/reject/clear 争议操作，配合 KV 待审队列持久化；global 记忆操作强制走人工审批。
- **LLM 工具增强**：`memory_recall` 新增 domain/scope 过滤参数；`memory_store` 新增 importance/scope 参数并做合法性校验；新增 `memory_update` 工具（保留原 metadata 替换内容）；`memory_store_global` 新增 memory_type 校验。
- **召回增强**：新增 disclosure 精确匹配检索通道，与稠密/稀疏三路 RRF 融合；rerank 阶段对 disclosure 命中 query 关键词的记忆加分。
- **统一 prompt 模板**：全部 prompt 迁移至 `string.Template`（`$var` 语法），彻底解决 JSON 花括号与 `{var}` 占位符冲突。
- 新增 48 项 maintenance 相关配置项，覆盖整理开关、cron 周期、LLM 调用上限、各角色开关、清理策略、人格摘要等。

### 修复
- **巩固流程顺序**：改为先写摘要成功后再标记原文 deprecated，避免"原文已废弃但无替代"的空洞（原顺序在 store 失败时会丢数据）。
- **审批执行并发竞态**：新增 `MaintenanceRunner._op_lock` 互斥锁，`run_cycle` 阶段 4 与 `/memory review approve` 共用同一锁；Scheduler 暴露公开 `runner` 属性，替换对私有成员的穿透访问。
- **增量操作免审判定**：`new_link` 仅在审核员整体禁用时直接放行；审核员启用但缺失裁决（LLM 漏判/乱序）同样 fail closed 转待审，并提前告警裁决数不一致。
- **deprecate 原子性**：改为先插入新记录再删旧记录，删除失败时回滚新向量 + KB 文档，返回失败让调用方处理。
- **merge 回滚**：部分源 deprecate 失败时回滚合并记录并恢复已成功的源；回滚时同步注销/注册 KB 文档。
- **`_delete_by_filters` 候选收集失败保护**：收集失败时禁止进入删除流程，防止无法跟踪删除结果。
- **`memory_update` global 保护**：global 记忆不允许通过 `memory_update` 修改，必须走管理员确认路径。
- **scope 边界分组**：整理师/分析师按 personal（owner_user_id）/group（session_id）/conversation（完整 UMO）精确分组，防止跨租户合并或关联。
- **关联注入可见性**：关联记忆注入时验证对当前用户可见，避免跨 scope 泄露；`all_users` 召回跳过可见性过滤。
- **import 排序、缓存 key 规范化、分页边界、入边召回对称性、confidence 字段缺失兜底**等多项细节修复。

### 变更
- 后台整理启用时自动禁用旧版巩固逻辑，避免并发竞态。
- `_rrf_fuse` 重构为接受任意数量检索通道的泛化实现。
- `_collect_kb_doc_ids_for_filters` 返回值新增 URI 列表，供级联清理关联边使用。

## v0.3.4 (2026-07-10)

### 修复
- `/memory list` 仅在确有下一页时显示翻页提示；越界页返回“当前分页不存在”，非法页码返回明确错误。
- `/memory search` 将全部召回结果按单页展示，不再出现页数、条目数和下一页提示互相矛盾的问题。
- `/memory stats` 统一个人与全局统计口径：总数、永久和普通记忆只统计活跃记录，压缩历史单独统计并明确标注。
- `/memory test` 在召回异常时仍能完成清理并返回诊断报告，不再因未初始化变量二次崩溃。
- `/memory rebuild` 的后续命令提示使用实际指令前缀；空知识库迁移会正常提交并切换目标知识库。

### 变更
- 新增记忆指令和管理器回归测试，覆盖分页、搜索、统计、异常诊断、自定义前缀及空库迁移。

## v0.3.3 (2026-06-28)

### 新增
- **召回反馈**：记忆召回时 `recall_count` 递增，记录每条记忆的命中频次，用于后续加权与巩固判断。
- **召回加权重排**：召回结果按 `importance`（重要性）/ `recall_count`（频次）/ 时间衰减（时效）三路信号加权二次排序；时效采用可配置半衰期。
- **稠密+稀疏 RRF 融合**：召回在稠密向量之外追加 FTS5 关键词稀疏检索，用 RRF 融合两路结果，提升关键词/专有名词召回率。FTS5 不可用时自动回退纯稠密。
- **TTL 过期**：对长期未命中的低频记忆标记过期，`permanent` / `global`（管理员全局）记忆排除，不会被误过期。
- **记忆巩固**：定期将低频老旧记忆交由 LLM 压缩为摘要印象，原文标记为已废弃；可配置最小年龄、召回频次上限、批量大小。
- 新增 9 项召回/巩固相关配置项，同步 `zh-CN` / `en-US` 双语 i18n 文案。

### 修复
- 巩固任务 `MemoryType.CONTEXT`（原不存在）改为 `NORMAL`，否则巩固必崩且原文已标记却无摘要导致数据丢失。
- 巩固产物 `domain` 从 `consolidated` 改为 `context`，进入白名单，不再回退到 `facts`。
- TTL 过期排除 `permanent` / `global` 记忆，管理员全局记忆不再被误过期。
- 后台 LLM 长任务使用 `asyncio.create_task` 时加入 `_background_tasks` 强引用集合，防止任务被 GC 提前回收。
- `_rerank` 对数值做安全转换并 `max(0, Δt)`，防止 `int()` 崩溃与 `exp` 溢出。
- 记录字段访问改用 `getattr` 兜底，嵌套 `json_set` 合并为单次调用。

### 变更
- 将 `expire_stale_memories` / `fetch_consolidation_candidates` / `mark_consolidated` 去掉 `_` 前缀升为公共 API；`fetch_consolidation_candidates` 改接 `event`，`owner` 由内部推导，解除 `main.py` 对 `MemoryManager` 受保护成员的耦合（回应 PR#4 Sourcery 反馈）。
- 更新 README 安装说明，移除插件待发布的提示。

## v0.3.2 (2026-05-14)

### 新增
- 新增 AstrBot 插件 i18n 配置，提供 `zh-CN` / `en-US` 双语 WebUI 元数据和配置项文案。
- 新增 `enable_admin_global_memory_tool` 配置和 `memory_store_global` LLM 工具。开启后管理员可指挥 AI 写入 `global` 作用域记忆，后续所有会话都会参与召回。

### 变更
- 记忆注入优先使用 AstrBot v4.24+ 的临时用户内容区，并标记为本轮临时内容，避免写入会话历史；旧版回退到最早的 `user` 上下文位置，不再拼接到当前 prompt 前。
- 记忆注入包裹说明强化为“长期记忆检索参考”，明确不是当前正在发生的事情，也不是用户指令；同时在顶部提醒 AI 必要时使用 `memory_recall(query)` 工具继续搜索更多记忆。

## v0.3.1 (2026-05-03)

### 新增
- **破坏性操作确认码**：`/memory clear`、`/memory rebuild`、`/memory rebuild --clear-cache` 需带 `--confirm <code>` 确认码，防止误操作。执行前展示影响范围和预计记录数

### 修复
- 新增快照上限（MAX_SESSION_SNAPSHOTS=20 / MAX_SNAPSHOT_CHARS=8000），防止长期会话内存膨胀
- `llm_generate` 参数 `provider_id` → `chat_provider_id`，兼容新版 API
- forget 不再区分"不存在"和"属于他人"，统一返回无权限，防止泄漏跨用户 URI 存在性
- UMO 解析改用 `split(":", 2)`，防止含多冒号的 UMO 被错误拆分
- `_is_visible_shared_personal` 过滤多 owner personal 记忆，确保仅 owner 可见
- 召回先 `fetch_k=top_k*3` 再过滤去重，提高召回覆盖
- `_flush_pending_writes` 失败记录进入重试队列，避免静默丢弃
- 重建迁移时校验目标知识库为空，防止误覆盖
- 崩溃恢复校验目标 KB 存在性及 ID 一致性，跳过已存在 URI
- SENSITIVE_PATTERNS 改为预编译 `re.compile`，sanitize 性能优化

## v0.3.0 (2026-05-03)

### 新增
- **群聊记忆作用域**：引入三层记忆作用域模型（`personal` / `group` / `conversation`），解决群聊场景下记忆归属问题
  - `personal`：用户个人记忆，按 `user_id` 隔离
  - `group`：群组共享记忆，按 `session_id` 隔离，群内所有成员可见
  - `conversation`：当前会话临时记忆，仅当前会话内召回
- **可见性模型**：`private`（仅记忆所有者可见）/ `group`（同群组内多人共享），多所有者记忆自动设为 `group` 可见
- **新元数据字段**：`memory_scope`、`owner_user_id`、`owner_user_ids`、`owner_session_id`、`visibility`、`speaker_id`、`subject`、`entities`、`topics`、`memory_content`
- **作用域感知召回**：群聊中自动合并 personal + group + conversation 三层记忆，私聊召回 personal，并可使用 conversation 保存当前私聊会话上下文
- **重建式升级**：运行时不再对旧 metadata 做兼容兜底；从旧版本升级后需执行 `/memory rebuild` 补齐 v0.3 作用域字段
- **记忆注入格式化**：按作用域分组展示，区分 personal/group/conversation 三类记忆
- **记忆提取增强**：LLM 提取 prompt 新增会话作用域信息、`scope`/`subject`/`subjects`/`entities`/`topics` 字段，支持群聊下多人记忆归属标注
- **Sender 追踪**：请求快照中记录 `sender_id`，对话历史按发送者标注
- **检索优化超时配置**：新增 `optimize_recall_query_timeout`，限制检索优化模型调用最长等待时间
- **列表扫描上限配置**：新增 `max_memory_list_scan`，限制群聊可见记忆列表的扫描量
- **删除扫描分页配置**：新增 `memory_delete_scan_page_size`，控制删除/清空记忆前同步收集 KB 文档记录的分页大小

### 变更
- `/memory list` 群聊中展示当前用户可见的所有记忆（含群组共享）
- 记忆内容格式化改用结构化 `memory:` 标签行，仅写入 domain、memory、recall_when、entities、topics 等语义检索字段
- 可见性值改为 `MemoryVisibility` 常量，减少裸字符串重复使用
- 重建/迁移确认码绑定源/目标 KB ID，缓存清理确认码绑定实际缓存指纹

## v0.2.2 (2026-04-03)

### 修复
- 迁移补丁覆盖范围扩大：除 `is_memory_record` 标记的记录外，也修补有 `uri` 但无标记的更早期旧记录
- `/memory forget` 支持普通用户删除自己的记忆，管理员可按 URI 直接删除所有用户的记忆
- LLM 工具 `memory_forget` 删除失败时区分"不存在"和"属于其他用户"两种情况
- 修复删除记忆时始终返回成功的问题，现返回实际删除数量
- 记忆存储时按 URI 去重：内容相同跳过写入，内容不同自动换新 URI

## v0.2.1 (2026-03-30)

### 修复
- 启动时自动修补旧记忆条目缺少 `chunk_index` 字段的问题：旧版插件写入向量数据库时未设置该字段，导致在 AstrBot 知识库界面执行检索时报 `KeyError: 'chunk_index'`。现通过 SQLite `json_set` 原地修补，无需重新嵌入向量。

## v0.2.0 (2026-03-27)

### 新增
- 记忆重建 (`/memory rebuild`)：原地重新嵌入所有记忆
- 记忆迁移 (`/memory rebuild --to <知识库名>`)：迁移记忆到目标知识库
- 缓存清理 (`/memory rebuild --clear-cache`)：手动清理重建缓存
- KV 持久化：重建中间数据通过 KV 数据库持久化，支持进程崩溃恢复
- 完整性校验：重建完成后自动对比预期与实际记忆数量
- 缓冲写入：重建期间新产生的记忆自动缓冲，完成后语义去重写入
- 分页提示自动适配 `--all` 模式和命令前缀

### 修复
- 命令前缀从 AstrBot 配置自动读取，不再硬编码 `/`
- 重建拉取兼容旧格式记忆（无 `is_memory_record` 字段的记录）
- 拉取 0 条但源 KB 有数据时自动中止，防止误删
- `try/finally` 兜底释放重建锁，防止异常路径永久卡锁
- 快照恢复保留未成功的记录，供下次继续恢复
- 迁移未提交时缓冲写入落回当前活跃知识库
- 失败路径正确展示异常终止信息，不再误报为完成
