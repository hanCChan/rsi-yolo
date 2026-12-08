# Stage-2A 当前验收状态

验收以实际落盘代码和实际命令结果为准，不将先前失败补丁算作已完成。

## 已确认

- 文件写入恢复：一次性探针 create/read/update/read/delete 全部通过。
- 独立 `ducc` 模型调用适配器、Python 客户端、本机认证 HTTP API、启动命令已落盘。
- 参考项目使用的模型值与本机模型目录均包含 `gpt-6.2-astra`；
  本机 `ducc 2.1.76.46` 明确支持 `--effort max`。
- 不读取、复制或输出公司凭据；调用只通过自己的显式账号。
- 客户端关闭 CLI 内置工具、MCP、技能及浏览器，不自动换模型。
- 调用前预扣预算、失败不退款、重复请求回放、不确定状态不自动重发。
- 原始权重 SHA-256：
  `7ceea62dfe159baab6236e41e004295380408afc5397542c7b93d98553682ce2`。
- Stage-1 评价器 SHA-256：
  `1a5834232c08221dc4e73af1308c66f4d8d1a038efe4cf2ead563b5416635432`。
  两者本轮复核未变。

## 测试状态

当前完整回归 **111 项通过**（约 20 秒）：

- API 契约/HTTP/账本/CLI/会话恢复/紧凑上下文：53 项
- 通用权重 kernel：38 项（scalar/empty/bf16、版本恢复、并发预扣、哈希链故障注入）
- 适配器张量辅助：5 项
- 研究工具/完整 action-observation 接线：7 项
- 真实 namespace/chroot 沙箱：4 项（降权、断网、只读、隐藏路径、超时清理、符号链接拒绝）
- 分组 split 提案/冻结保护：3 项
- 真实 YOLO26 适配器/导出/评价由 `verify_model_pipeline.py` 单独验收

移除了未使用的上游 HTTP 草稿及其 6 项测试，只保留已证实的 `ducc` 后端。

真实 CLI 连通性探针：通过，返回 `ASTRA_API_OK`；
回包报告 `gpt-6.2-astra`、1 turn、355 input / 8 output tokens、
CLI 报告费用 0.001975 USD。该调用请求 `--effort max`。
真实 HTTP 包装：通过，请求和相同 request id 重放均为 HTTP 200，
响应逐字段一致，预算只增加 1 次调用，CLI 报告费用 0.00198 USD。
验收后临时 HTTP 服务已停止。
结构化动作及观测反馈：`verify_live_actions.py --live` 通过，调用预先声明的
`inspect_synthetic_record`，接收合成工具观测后返回 `ACTION_API_OK`，
两次回包报告 `gpt-6.2-astra`，账本增加 2 次调用；未读/编辑模型或 GT。
模拟测试始终标记 `mock` / `upstream_verified=false`，不冒充 Astra。

模型目录查询时，一次按 `ducc --username ... models` 的参数顺序被 CLI 解释为
普通提示词并返回澄清，不是模型目录查询，也不是本项目研究实验。
后改为 `ducc models --username ...`，正确获取模型目录。
该额外 CLI 行为不计入本 API 的实验预算，未冒充为 Astra Max 验收。

独立边界检查后修正：业务消息、工具定义和业务 schema 全部走 stdin，
不再出现在 argv；增加 15 秒请求头/请求体绝对截止，配置大小上限传到 HTTP 层。
修正后的真实 HTTP 与动作/观测接口再次通过。
第二次动作探针输出的全局预算差 3 包含并行 HTTP 的 1 次调用；
随后只读 SQL 按 request id 核对，动作两个 request id 各 1 次，共 2 次。
验收脚本现按 request id 统计，不用易混淆的全局差值。

API 账本累计 23 次真实模型调用：早期连通性/动作探针、两轮研究冒烟决策，
以及最终 HTTP 幂等复核。全部 request id 在账本中各计 1 次；
HTTP 同 request id 重放没有新增调用。具体数值以
`.runtime/api/ducc_cli/requests.sqlite3` 为准，不把预留额度当成公司账单。

## 通用权重基础模块

`kernel/common.py`、`budget.py`、`state.py`、`registry.py` 已落盘并测试。
W000 与 exact replacement 版本分离，active pointer 独立；
组合显式选择冲突 tensor，不自动叠加浮点 delta。
参数与 buffer 分别记录，版本源证据/哈希与失败预算保留。

## 真实 YOLO26 适配器验收

`verify_model_pipeline.py --limit 2` 通过（31.8 秒）：

- 规范编辑域：未融合 DetectionModel，`end2end=true`，完整 one2many + one2one。
- W000：1,092 个张量（558 参数、534 buffer），状态 SHA
  `5d332956418d59a3533002e1480135b3cc50b46b989c01a87d43684feafb5b68`。
  从 registry 读回后哈希一致。
- `forward` 捕获 `model.10` 为 `[1,512,17,29]`、`model.23` 为 `[1,300,6]`；
  输入 `[1,3,544,928]` 与 Stage-1 rect 预处理一致。
- `scale=1.0` 恒等干预预测逐位一致；`zero` 干预确实改变预测。
- 导出 checkpoint 1,092 个张量逐位一致，SHA
  `1246d78aee2b075259c5a45ce6d0839dc51c17001ee34f4e5b35092b1ab571a1`，
  仍为未融合 end2end。
- 原权重与导出权重在 2 张真实图上检测摘要
  `f4cbb00000a2bf4d2475109836e1ab584c2bbaae79e3497da8562c5c0dffb5cd`
  和全部指标完全相同。

## 真实研究结果（子集证据，非全量结论）

两次冒烟均未自动激活候选，active 保持 W000。

**结构化工具冒烟**（5 个决策，session `smoke-db5b190adbe3`）：

- W000 基线：P=0.882883、R=0.837607、TP=98、FP=13、FN=19。
- Astra 自主提出 W001：`model.23.one2one_cv3.0.2.bias × 0.98`。
- W001：P=0.875、R=0.837607、TP=98、FP=14、FN=19、mAP50=0.865437。
  精度下降 0.007883，召回不变；**不是改进**。

**自主 Python 冒烟**（7 个决策，session `smoke-567df6e3894d`）：

- Astra 在隔离沙箱中写了两段真实程序：先检查状态/输入/模型格式，
  再加载模型跑 3 张真实输入，捕获 stride-8 分类输出，按峰值 logit 与
  0.2 阈值计算数据相关因子 `1.2081806121673209`；临时修改后原 bias 逐位恢复。
- 自主提交 W003：只改同一 bias，最大绝对变化 2.197282。
- W003：P=0.924731、R=0.735043、TP=86、FP=7、FN=31、mAP50=0.833734。
  精度显著上升、召回显著下降；是真实 P/R 权衡点，不是联合提升或 Champion。
- 128 张图复核（同一排序前缀）：
  W000 P=0.822650、R=0.813953、TP=385、FP=83、FN=88、mAP50=0.829692；
  W003 P=0.884712、R=0.746300、TP=353、FP=46、FN=120、mAP50=0.823977。
  精度 +0.062062、召回 -0.067653、F1 -0.008645、mAP50 -0.005715。
  权衡在更大子集上稳定存在，仍不是联合提升。
- 研究程序会打印 Torch 的 `Error in cpuinfo` 警告；这是沙箱未挂 `/proc/cpuinfo`
  的非致命回退，不影响计算结果。

公开的 `run_research_program` / `submit_replacements` 工具已在
`lab/workspace.py` 接通；Astra 可以用任意 Torch/NumPy 数学写出精确替换。

## 隔离实验室验收

`lab/sandbox.py` 已用真实程序验证：

- 运行 UID 为 61xxx 的非零独立用户，非 root。
- 无网络：连接外部地址得到 `NETWORK_BLOCKED`。
- 看不到 Stage-1、`/etc/shadow` 或项目根目录。
- `/usr` 只读，写入被拒绝。
- 程序可在 chroot 内 import Torch 2.1.2、读取精确状态、写出
  `/out/replacements.npz`；宿主校验后提交 W002。
- 超时会杀死 PID namespace；符号链接输出被拒绝；程序大小受限。
- 挂载或隔离失败即中止，没有直接执行回退。

边界限制：未启用 seccomp/cgroup；依赖 Linux namespace、chroot 和 UID 权限。
不宣称抵御内核漏洞、恶意宿主 root 或全部侧信道；宿主机自身仍是信任前提。


## 本轮代码审查后修复

审查 `rsi-yolo` 现有代码时发现并修复了以下真实缺陷（均新增回归测试）：

- 会话在 `request_uncertain` 后把 `pending` 永久保留，导致后续 `advance()` 永远失败。
  现改为记录 `decision_abandoned` 并关闭该决策，request id 永不复用。
- 模型返回未注册工具或非法参数时抛出异常，会话永久复用同一条错误消息。
  现作为 `repair_required` 观测回传，返回 `rejected`，模型可自我纠正。
- 宿主工具执行中崩溃后无任何恢复入口。现提供显式 `resolve_uncertain()`，
  仍禁止自动重放。
- 子进程成功 `wait()` 后仍发送 `SIGKILL` 到可能被复用的进程组号，
  有误杀无关任务的风险。现仅在该子进程仍在运行时才发信号。
- 预算拒绝扣款后请求永久 `request_uncertain`，实际从未调用模型。
  现仅在确有已预扣尝试时才判定为不确定，可安全复用该 id。
- `Store.finish()` 竞态：并发完成时抛错而非保留首个终态。
  现返回 `False` 且不覆盖终态。
- `schema_version: true` 因 `True == 1` 通过配置版本校验。现要求严格 `int`。
- 会话上下文无上限，持续增长后 API 永远拒绝。现预扣前以 `context_full` 拒绝，
  且校验失败信息带精确 JSON 路径。
- 模拟后端对结构化/工具请求返回伪造对象，可能被真实 schema 校验后误认。
  现明确拒绝并报 `mock_unsupported`。
- 会话 id 以 `-`/`_` 开头会生成非法 request id。现要求首字符为字母数字。
- 响应发送时才停止输入计时器，15 秒截止可能在慢响应时误触发。现于 `reply()` 起始即停止。
- `apply_tensors` 把拆分后的 `"param"` 与常量 `"param:"` 比较，导致所有参数被当成
  buffer 查找并 `KeyError`；真实模型验收捕获并修复。
- `compare_versions` 对 0 维 int64 buffer 直接 `view(uint8)` 崩溃；改为先 `reshape(-1)`。
- 输入缓存用 `np.save` 写 `.tmp` 时被 NumPy 自动追加 `.npy`，替换失败；改为文件流写入。
- 沙箱提交工具假定固定沙箱根，自定义根时找不到作业；改为从沙箱实例取 jobs 根。
- 沙箱重跑前未清理旧 chroot 树，`mknod` 可能因残留失败；现每次重建。
- `ensure_baseline` 把 registry 损坏误当成“尚未初始化”，可能二次初始化失败；
  现只对 `FileNotFoundError` 初始化，损坏必须显式报错。
- 真实适配器缺少 `input_tensor` 公共入口；已补并用于实验室输入暂存。

修复后全量测试 **106 项通过**；真实 CLI/HTTP 幂等与动作协议、
真实模型 no-op 导出/评价、真实沙箱程序/替换提交均复验通过。

## Stage-2B Preparation 修改验收

- **紧凑上下文**：12 轮模拟会话中，发送窗口被限制为初始任务 + 研究状态 + 6 条
  最近交换；完整 25 条消息仍保留在会话文件，`read_transcript` 可按页读取。
  这直接针对旧实现单次 5 万输入 token 的重复历史成本。
- **Prompt 去限制**：`prompts/research_system.md` 与 `task_context.md`
  已移除 “one candidate”“scaled-tensor candidate” 和固定研究顺序；
  实际哈希写入会话 metadata。旧 W001/W003 是旧 Prompt 产物。
- **父版本绑定**：真实沙箱程序测试中，读 W000 的作业提交到另一版本会被拒绝；
  `run_research_program` 现在要求显式 `version`，返回
  `analysis_version/state_sha256`；`submit_replacements` 校验 job.json 与父版本。
- **真实证据**：对 2 张真实图生成 3 个逐目标 case（1 TP、1 localization FP、
  1 localization FN），evidence manifest 绑定 W000 状态哈希
  `5d332956...`。候选差异工具在同一 2 图上对 W001/W003 均返回
  recovered/broken/removed/new = 0；2 图不足以观察 32/128 图中的变化，
  但链路和逐目标匹配已真实跑通。
- **激活观测**：真实模型上验证了 2 图分别 capture、`model.0[input]`、
  `model.12[input][0/1]`、raw 模式的 `model.0.bn` 与
  `model.23.cv3.0.2`（one2many）；融合模式仍保持正式推理路径。
- **Split 提案**：`splits/proposal.json` 生成 13,356 图、394 组，
  research/development/holdout = 2,250/8,381/2,725；
  `make_split.py` 未自动冻结，`--freeze` 需要显式 operator。
  尚未计算各 split 的 W000 基线，也没有用于正式候选评价。

## 未验收 / 未启动

- split 的 operator freeze 与各 split W000 基线；当前 32/128 图子集不是正式 split。
- 全量 13,356 图上的候选评价与全量 W000 对照。
- 交互式单步/暂停/恢复控制器；当前只有有限循环脚本。
- 结构化研究经验检索、Pareto/Champion 代码化与跨版本组合工具。
- 网络结构（G）版本化与独立构造程序；当前只做参数/buffer 精确编辑。
- seccomp/cgroup 加固、跨机器可移植性与恶意宿主防护。
- 沙箱内逐 forward/逐图片预算；当前 program 只扣 1 个 program 配额。
- Harness 演化有效性、同预算 RSI 对照与跨模型迁移。
- Astra 尚未产生 P/R 联合提升的候选；两次真实候选均为负结果或权衡点。
- 新 Prompt/紧凑上下文尚未跑真实 Astra；本轮只做了离线接线与真实证据/沙箱验收。

`run_api.sh status` 是新进程的本地检查，初始 `upstream_verified=false` 并不否定
上述已记录的真实连通性验收；它不会为了查询状态额外调用模型。
API 账本在探针之外还记录了研究决策调用；实际数值以
`.runtime/api/ducc_cli/requests.sqlite3` 为准，不把预留额度当成公司账单。
API 账本权限经核验为 0600，8765 端口未留常驻服务；使用时按 README 启动。
CLI 请求 `effort=max` 有参数证据，但没有独立后端 Max 档位回执。

