# Stage-2A：通用 WSP 底座与 Astra 调用入口

> 当前主线（2026-12-07）：单主体 Astra → 真实错误与多尺度内部观察 →
> 功能干预与权重实验 → 逐目标反馈 → 可执行方法修订与新问题检验。
> 聚焦两小时轮入口为 `run_traffic_twohour.py --single-round ...`；
> 当前原始W000与已完成8381基线保持不变。
> 清理/验收记录见项目外 `rsi-yolo-cleanup-20261206/`。
> 本页以下为历史API/底座说明，不代表当前科研状态；旧DM/RSI/Pilot shell默认停用，
> 源码仅因共享工具和回归依赖原位保留，不执行旧专家/能力考试流程。

## 第14轮阻塞修复与 Astra 恢复

主入口默认使用 `configs/api_traffic_learning_09.yaml`：`gpt-6.2-astra`、`effort=max`、
别名 `astra-max`；主科研入口拒绝Sol/DeepSeek及非max配置，不自动回退。
`run_traffic_twohour.py`的新单轮默认继承`traffic-sol-14`，使用
`prompts/traffic_astra_round15.md`。旧轮、权重、程序和费用账本不迁移、不重放。
只有显式`--live --single-round <全新ID>`才启动付费研究；不带授权参数只报错，不自动续跑旧轮。

第15轮已获用户明确授权：120次API、$240最坏费用预留，120分钟/15分钟收尾，
120次决策、160组Forward、200次CPU程序、候选及评价各48次。历史账本不清零；
`--authorize-new-round`在原账本登记一次固定轮次额度，同轮恢复不能再次领额度。
实时入口读取账本中的授权上限，配置中的旧累计数字仅是历史初始值，不再是程序正确性条件。
从700次/$1017历史基线，本轮累计准入为820次/$1257；预留不是实际收费。
真实Astra服务恢复情况由本轮首个科研请求确认，不单独付费冒烟。
修复和接口验收不能证明科研方法改善或P/R提升。

系统Prompt追加失败驱动的计算路径追踪原则，鼓励从真实失败研究上游特征与下游竞争；
不强制编辑层或算法。第14轮W085–W088、P93/P94源码与数值证据直接继承。
零付费入口验收可使用`diagnostics/verify_round14_entry.py --session-id <全新验收ID>`，
只核对真实入口、逐目标反馈与历史源码检索，不重跑数学程序或模型评价。
详细修复结果见`diagnostics/STAGE2_ROUND14_REPAIR.md`。
真实GPU激活恢复/抑制、调用回滚和逐目标反馈已在一张历史研究图验收；
保存的仿射残差由TF32复现，严格FP32误差低于原1e-4标准。新科研捕获可显式
指定`math_mode="fp32"`，历史`runtime`评价口径保持不变。

本轮启动（只运行这一轮，不自动续轮）：

```bash
RSI_DUCC_USERNAME=hanchengcheng01 ../yolo1/bin/python -I -B -u run_traffic_twohour.py \
  --live --authorize-new-round --single-round traffic-astra-15 \
  --inherit-from traffic-sol-14 --decisions 120 \
  --round-api-calls 120 --round-max-reserved-usd 240
```

完整资源、授权基线及固定累计边界保存到
`.runtime/traffic-twohour/traffic-astra-15/round-authorization.json`；
历史账本同时保存`round_authorizations`和授权审计记录。多图多模块捕获按一次反馈组计数，
CPU-only数学程序仅扣程序额度；实际GPU前向数独立报告。既有轮次入口不盲目重放，
需要安全恢复时使用原会话、原契约及原时钟，不更换ID绕过本轮额度。

## 当前机制证据协议（2026-12-07）

层与算法自主，不再默认冻结Head或要求每轮改Backbone/Neck。新问题默认有适用内部观察，
可复用已有证据；热力图、局部梯度或响应界不等于因果机制/任务修复。失败应改变假设或程序，
小样本定位后扩大相关独立样本检验规律，不用候选数代替学习。

`prediction_status(version)`直接返回business/object_feedback/change_groups，
`list_cases(version,change)`分页、`read_case(version,case_id)`读取before/after；
新轮继承09等真实配对产物。`view_case_image`可用已有capture_ids生成同图同模块共同色标特征对照，
保留原始通道数组、能量图和数值；没有新增模型推理。`inspect_model`从当前计算图返回实际尺度源节点。

新版系统和轮次任务分别在`prompts/traffic_research_system.md`、`prompts/traffic_mechanism_round.md`，
实际会话文本SHA记录在`prompt-manifest.json`。CLI私有诊断留存，未知非零退出不再默认判作权限；
只对明确瞬时传输故障有界恢复。09原stderr缺失，不能事后确定根因。

新协议仅准备，不调用Astra：`traffic-research/traffic-mechanism-10-ready/`。
验收与限制见`diagnostics/MECHANISM_PROTOCOL_V2.md`。以下2026-12-06广度门槛是旧显式协议，
不适用于当前focused/open-layer轮次；旧入口仅作历史兼容，不用于自动续跑已结束09。

## 当前研究行为修复（2026-12-06）

Stage2 的修复面向实际学习，不以候选数量、开放的数据量或工程测试作为科研成果。
冻结 Research/Validation 任务默认启用多样本多层要求：

- 数学求解至少64张不同图片、32个图像组；FN/TP/FP分别涉及32/32/16张，允许同图多角色。
- 内部数值分析至少3个 Backbone 块和3个 Neck 块；至少4个不同块的 Conv.weight真实改变并GPU评价。
- 先完成本轮 W000 父版本的 Backbone-only / Neck-only 独立实验，Detect保持冻结；然后探索联合层。
- 在未参与历史/本轮拟合或选模的新研究图像组上，真正调用登记源码重新求解，并对对应候选做GPU验证。

这些默认下限可在**新轮次**显式配置，不固定算法、具体层、类别或损失函数，也不是科学充分性证明。
重复已评层四次且尚未完成探索广度时，宿主要求补新层分析或提交不同层实验；
未满足完成条件不能以纯文字提前结束。预算到限仍停，状态报告列出未完成项。

程序通过现有 sandbox SDK 的 `track_modules`、`record_research_use` 保留实际模块计算与逐case数值证据；
仅暂存/读取/捕获不计求解，状态中分开统计。`run_data_method`执行你登记的参数化方法，核对源码、
新输出archive、候选state和GPU新样本，挂载源码或复制旧ΔW不能替代复用。
数学程序仍为CPU-only；真实宿主前向、激活和候选评价为GPU。宿主只验证证据，不替Astra研究。

已有 W000/W037 Research1024 缓存已按冻结业务规则结算：修复19个FN、破坏4个TP；
同图同类 IoU≥0.5、一对一FP配对得到新增12、消除6（几何身份关联，不是内部anchor证明）。
真实逐目标、置信度、GT和预测变化保存在
`traffic-research/traffic-research-04/paired-research1024-v1/`，进入新轮紧凑反馈及只读程序输入。

启动前先做不消耗API、也不修改账本的检查：

```bash
./../yolo1/bin/python -B run_traffic_continuous.py --preflight-only
```

当前原授权只剩10次调用；严格排除历史拟合/捕获/选模后，仅6个新Research图像组可供迁移，
达不到默认8组。**不要用这些余额强开完整新轮，不自动放宽标准，也不挪用Validation。**
新付费科研预算及合适的新问题数据范围须经用户确认；旧 W000–W037、源码、失败反馈和全局账本保留。
修复与离线测试不能证明P/R提升或有效RSI，方法提升仍须真实新轮实验和对照。

当前核验结果：

- 核心离线回归294项通过；2项旧业务fixture缺少现行缓存身份字段，未通过且单独排除，不能称全套通过。
- 真实 `cuda:3` 前向、原始卷积捕获、业务逐GT反馈和CPU沙箱读取/数值证据链检查通过。
  记录在 `.runtime/stage2-learning-interface-check/report.json`，源权重/W000记录/授权文件hash不变。
- 本次修复没有Astra调用、没有新权重候选，也没有新科研性能提升结果。

本目录接入公司支持的 `ducc` 调用链，为项目提供 Python 接口和本机 HTTP API。
YOLO26 是首个目标模型，不是核心 API 的依赖。
**接通模型、保存权重或保存工具，都不等于已证明有效 RSI。当前不启动正式自主研究。**

## 实际调用链

```text
你的项目 → AstraClient / 本地 HTTP API → ducc -p → 公司模型服务
```

只读参考了 `yangkun/opt_infer_agent/agents/runners.py:149` 的 stdin/stdout 调用，
未复制整个优化项目、账号凭据或原 Harness。该目录没有给出公司 HTTP 网关契约。
本项目不假装直接暴露当前 Comate 对话，也不猜测 OpenAI-compatible 上游地址。

本机 `ducc --help` 和账号模型目录确认：

- 模型选择值为 `gpt-6.2-astra`。
- `--effort` 接受 `low, medium, high, max`，本配置使用 `max`。
- “Astra Max”本地别名是 `astra-max`，不是杜撰的 `gpt-6.2-astra-max`。
- 回包必须报告配置中的模型，否则报错，不自动换模型或回退规则结果。
- effort 只验证了 CLI 参数，回包未提供独立的后端 Max 档位证明。

账号通过支持的 `ducc --username` 登录机制使用，项目不读取或复制 token 文件。
同机存在多个账号时不能依赖默认账号；必须设置自己的 `RSI_DUCC_USERNAME`。

## 启动与调用

在服务器终端执行：

```bash
export RSI_DUCC_USERNAME=hanchengcheng01
# 本地网关 token 自行生成；不要把公司 API key 用作此 token。
export RSI_API_TOKEN="$(/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/yolo1/bin/python -I -B -c 'import secrets; print(secrets.token_hex(32))')"

bash /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-2-base/run_api.sh status
bash /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-2-base/run_api.sh serve
```

`hanchengcheng01` 是本机登录列表中与当前工作区匹配、且模型目录查询已成功的账号。
如果你要使用其他自己的账号，请改环境变量；不要使用参考项目作者的账号。

服务地址：`http://127.0.0.1:8765`。服务前台运行，Ctrl+C 停止。
默认仅本机可访问，不监听 `0.0.0.0`，也未发布到公网。
其他终端/进程应安全继承同一个 `RSI_API_TOKEN`，不要在聊天、命令历史或日志中粘贴它。
若要跨机器访问，应另外配置经过认证的网关或 SSH 隧道，不直接开放此开发服务。

接口：

- `GET /healthz`：配置、预算和本进程验证状态；健康检查本身不调用模型。
- `GET /v1/models`：本地固定模型别名。
- `POST /v1/chat/completions`：带 `Authorization: Bearer <RSI_API_TOKEN>`。
- 支持文本 messages、`stream=false`、`n=1`。
- 支持函数 tools 和 `tool_choice=auto|none|required`，**只返回宿主动作声明，不执行工具**。
- 支持 `response_format.type=json_schema` 的有界子集。
- 不支持图片/URL输入、流式、任意模型覆盖、`temperature`、`max_tokens` 或 reasoning 参数覆盖。
  公司 CLI 没有经过核验的等价参数，不静默忽略这些字段。

其他 Python 项目可直接使用 `examples/call_astra.py`。最小调用：

```python
import os
import requests

response = requests.post(
    "http://127.0.0.1:8765/v1/chat/completions",
    headers={
        "Authorization": "Bearer " + os.environ["RSI_API_TOKEN"],
        "X-Request-Id": "my-experiment-decision-0001",
    },
    json={
        "model": "astra-max",
        "messages": [{"role": "user", "content": "分析下面这份实验记录……"}],
        "stream": False,
    },
    timeout=(5, 200),
)
response.raise_for_status()
result = response.json()
print(result["choices"][0]["message"])
```

同一个 request id、请求内容、模型与账号配置，返回已保存结果，不再次调用模型。
不同内容不能复用 request id。超时/崩溃留下的不确定执行不会自动重发；
不要仅因客户端断线就更换 id 无限重试，否则仍可能重复消耗调用额度。
业务/适配器契约版本改变也不能沿用旧 request id；旧证据保留，新决策使用新 id。

若与本目录在同一 Python 导入路径，可使用：

```python
from astra_api import AstraClient

client = AstraClient()
result = client.chat(
    [{"role": "user", "content": "分析这份观测，但不要假装执行实验。"}],
    request_id="research-decision-0001",
)
```

## 测试、预算和状态

```bash
# 离线测试，不调用 Astra。
env -u PYTHONPATH -u LD_LIBRARY_PATH -u LD_PRELOAD \
  /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/yolo1/bin/python -I -B \
  /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-2-base/run_tests.py --pattern 'test_*.py'

# 明确标记的模拟接口，不冒充 Astra。
bash /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-2-base/run_api.sh --mock probe

# 一次真实最小连通性调用，会消耗公司调用额度；不是权重研究。
bash /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-2-base/run_api.sh probe
```

上述 API 与 kernel 合并回归结果见 `ACCEPTANCE.md`。真实 CLI 与本机 HTTP 调用已经通过；
最终动作协议与验收详情以 `ACCEPTANCE.md` 为准。

配置在 `configs/api.yaml`。默认 100 次调用、每次 CLI 预算上限 1 USD、
总预留 100 USD，都是**工程默认，不是已经冻结的正式实验预算**。
账本在 `.runtime/api/ducc_cli/requests.sqlite3`；模拟使用独立账本。
每次调用在启动前预扣次数和单次费用额度，失败也不退款。
`--max-budget-usd` 依赖 CLI 自身的费用计量，不能保证公司实际账单严格按这个数字结算。
**没有声称硬限制生成 token 数**，因为 CLI 公开参数没有可核验的输出 token 上限。

原始提示词不写请求账本，仅保存请求摘要和经过校验的模型结果用于回放。
结果仍可能包含研究数据，应按项目数据敏感级别管理。
会话轨迹会保留显式提供的研究消息；不要向模型提供密钥。
CLI stderr 和原始错误不回传、不写 API 日志；本地 token 不传给 CLI。
服务最多 16 个处理连接、2 个模型调用并发，输入/输出和时长都有上限。
请求头和请求体合计有 15 秒绝对读取截止时间；慢连接不能只靠持续滴喂刷新空闲超时。
业务 messages、system/developer 文本、工具定义和业务 schema 全部经 stdin，
不会把业务内容放入可查看的进程 argv；CLI argv 仅含固定宿主提示词、固定输出结构及配置。
本服务是本机开发入口，不宣称能抵御恶意宿主 root、内核漏洞或全部侧信道。
HTTP 开发服务尚非生产网关；生产部署应另行配置 TLS、审计、限流和运维。

## 通用权重基础模块

`kernel/` 已提供模型无关的 CPU 张量归档、版本、预算和证据日志：

- `state.save_archive/load_archive`：raw uint8 NPZ，无 pickle，精确保留 dtype/shape/字节。
- `Registry.initialize/commit/resolve/activate/combine`：W000、精确替换、分支/恢复、
  显式组合冲突选择，不把浮点差分重新相加当作精确恢复。
- `Budget.precharge`：执行前原子预扣多维预算，失败不退款。
- `Journal.append`：哈希链记录；残缺/损坏时拒绝继续，不悄悄丢弃失败证据。

38 项 CPU 合成单测通过，并已与真实 YOLO26 适配器打通：
完整 W000 状态为 1,092 个张量（558 个参数、534 个 buffer，约 105 MB），
原始权重与导出权重的检测结果和 P/R 逐位一致。完整回归共 111 项通过。

## 最小研究会话接口

`agent/session.py` 提供 `ResearchSession.advance()`，每次至多一个模型决策：
保存消息 → 预扣决策 → 调用模型 → 保存动作 → 执行明确注册的宿主工具 → 保存观测。
工具必须由宿主显式注册，模型没有内置 Read/Write/Bash、搜索或 MCP。

失败与恢复的语义（已由测试覆盖）：

- 已计费但结果不确定的调用：记入 `decision_abandoned`，关闭该决策，
  request id 永不复用，后续 `advance()` 可用新 id 继续，不会永久卡死。
- 模型给出未注册工具或非法参数：作为 `repair_required` 观测回传并返回 `rejected`，
  模型能看到具体错误路径后自我纠正，而不是让会话反复抛错。
- 宿主工具执行中崩溃：`tool_uncertain`，绝不自动重放。
  必须由操作者显式调用 `resolve_uncertain(call_id, observation=...)` 裁决后才能继续。
- 上下文超过 `context_limit_bytes`：检查的是**实际发送的紧凑上下文**，
  不因磁盘上的完整轨迹增长而停止；超限时在预扣决策前拒绝。
- 紧凑上下文默认只保留初始任务、宿主研究状态摘要和最近 12 条消息交换；
  完整轨迹保留在会话文件中，模型可用 `read_transcript(offset, limit)` 读取旧轮次。
  旧实现每轮重发完整历史，两次冒烟已出现单次 5 万输入 token；这是本轮修复的重点。
- request id 内含单调决策号，被放弃的 id 不会再次计费。
- 研究 Prompt 放在 `prompts/`，不再写死在脚本里；会话 metadata 记录实际 Prompt SHA-256。

JSON Schema 子集：`type`（含类型数组）、`properties`、`required`、
布尔 `additionalProperties`、`items`、`enum`、`const`、长度与数值上下界、
`description`、`title`。不支持 `$ref`、`oneOf` 等时明确拒绝，不跳过验证。
校验失败会给出精确 JSON 路径（如 `$.version: 需要类型 string`）。

## 真实 YOLO26 适配器

`adapters/yolo26.py` 的规范编辑域是**未融合**的 DetectionModel：
完整保留 one2many + one2one 分支、BN 与全部参数/buffer，按 Ultralytics
加载语义转为 FP32。正式推理才在深拷贝上融合，因此研究 Hook 不会污染
导出或评价实例。

已验证：

- 原始 checkpoint SHA-256 与冻结值一致；规范状态 1,092 个张量。
- `forward` 捕获真实中间激活，如 `model.10` 为 `[1,512,17,29]`，
  输入为 Stage-1 同款 auto-letterbox（示例 `[1,3,544,928]`）。
- `forward` 支持 1–8 张图分别保存 capture；`capture_inputs` 读取模块输入；
  `fused=False` 的 raw 模式可观察 BN 和 one2many（融合模式会删除它们）。
- `inspect_model` 返回模块树、连接 `f`、直接参数量；不再只有计数。
- 恒等干预（scale=1.0）预测逐位不变；将 `model.10` 置零后预测改变。
- `export` 直接 `torch.save(model=state, ema=None)`，不经 `YOLO.save()` 的
  FP16 转换；重载后 1,092 个张量逐位一致，结构仍为未融合 end2end。
- 原权重与导出权重在相同真实图片上检测摘要和全部 P/R/mAP 完全一致。

派生缓存 `stride/anchors/strides/shape` 不作为可编辑状态；它们由结构决定。

## 隔离的开放数学实验室

`lab/sandbox.py` 提供真实操作系统边界，不是 prompt 或 AST 过滤：

- mount + net + PID namespace，`chroot` 到仅含
  `/usr,/lib,/lib64,/yolo1,/research,/work,/out,/tmp` 的根；
- 只读挂载运行时、研究状态与模型；只有 `/work,/out,/tmp` 可写；
- 降权到每次作业独立的非零 UID，清空 root 组；
- 无网络、看不到项目根目录、Stage-1、原始标注、`/etc/shadow` 或凭据；
- CPU/内存/文件/进程数 rlimit，宿主超时后杀进程组并按 UID 清扫；
- 输出只收集普通文件，拒绝符号链接与超限文件；
- 任何挂载或隔离失败都中止作业，**不回退到直接执行**。

研究程序可读取精确 `/research/state.npz`、预处理的
`/research/inputs/*.npy` 和 `/research/model.pt`，用任意 Torch/NumPy 数学
计算，并通过 `lab_api.save_replacements()` 写出精确替换。宿主先用
`kernel.state.load_archive` 校验 keyset/shape/dtype/finite，再提交到版本 DAG。

`run_research_program(version, code)` 现在必须显式指定分析版本；
`submit_replacements` 读取作业的 `job.json`，要求
`parent == analysis_version` 且 `state_sha256` 与父版本一致，
拒绝“读 W000、提交到 W003”的状态不一致。

研究集可生成只读证据：GT、逐图预测、TP/FP/FN、类别混淆、定位误差和重复检测，
通过 `/research/evidence/` 与研究工具 `list_cases`/`read_case` 访问；
`compare_candidate_errors` 返回相对父版本的 recovered FN、broken TP、
removed/new FP、分类与定位变化。证据只来自已批准 research 图片，不暴露 holdout。

这不是针对内核漏洞或恶意宿主 root 的证明；这些仍是部署信任前提。

## 真实研究冒烟结果

两次有限预算冒烟均使用真实权重、真实图片和固定 Stage-1 评价器，
没有合成观测，也没有自动激活候选。

**A**（结构化工具，5 个决策）：Astra 自行定位 stride-8 分类头，
在 32 张图上测得 W000 基线 P=0.882883、R=0.837607；提出将分类 bias
乘 0.98 的候选 W001。实测 W001：P=0.875、R=0.837607、FP 13→14，
**精度下降、召回不变**，不是改进。

**B**（自主 Python，7 个决策）：Astra 在隔离沙箱里加载模型、跑 3 张真实输入、
捕获 stride-8 分类输出，从峰值 logit 与 0.2 阈值算出数据相关因子 1.20818，
并验证临时修改后原 bias 逐位恢复。提交 W003 后在 32 张图上
P=0.924731、R=0.735043、mAP50=0.833734：**精度上升但召回明显下降**。
128 张图复核仍为 P=0.884712、R=0.746300，而 W000 为
P=0.822650、R=0.813953：这是稳定的真实 P/R 权衡点，不是联合提升，
也不是 Champion。Astra 尚未产生双目标同时不退化的候选。

这两次结果证明研究主体已经能观察、计算、修改和评价真实网络；
尚未证明它能稳定找到联合提升。失败候选和原始证据均保留，未删除。

复现验收（真实模型/沙箱，均不自动激活候选）：

```bash
cd /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-2-base

# 1) 真实 W000 注册、捕获、恒等干预、FP32 导出、no-op 评价（约 30 秒）
env -u PYTHONPATH -u LD_LIBRARY_PATH -u LD_PRELOAD \
  ../yolo1/bin/python -I -B verify_model_pipeline.py --limit 2

# 2) 真实沙箱 Python 数学程序 -> 精确替换 -> 真实评价（约 50 秒）
env -u PYTHONPATH -u LD_LIBRARY_PATH -u LD_PRELOAD \
  ../yolo1/bin/python -I -B verify_lab_pipeline.py

# 3) 有限预算真实 Astra 研究（会调用公司模型；默认 12 个决策）
export RSI_DUCC_USERNAME=<自己的公司账号>
env -u PYTHONPATH -u LD_LIBRARY_PATH -u LD_PRELOAD \
  ../yolo1/bin/python -I -B run_research_smoke.py --live \
  --decisions 12 --images 12 --evidence 12 --limit 32
```

`run_research_smoke.py` 只做有限决策，不启动长程搜索；候选不会自动激活。
`verify_lab_pipeline.py` 的程序由宿主提供，用于验收沙箱与提交链路；
`run_research_smoke.py` 才允许 Astra 自主编写程序。

注意：W001/W003 是在**旧 Prompt** 下产生的（单候选、单 Tensor 缩放），
不代表新 Prompt 下的研究行为。

## Stage-2B Preparation 改造

本轮针对审计发现的问题做了以下实际修改：

- **上下文成本**：`ResearchSession` 默认 `context_mode="compact"`，
  只发送初始任务、宿主研究状态摘要和最近 12 条消息交换；完整轨迹保留在
  会话文件中，可调用 `read_transcript` 读取旧轮次。`context_full` 现在检查
  实际发送的上下文，而不是磁盘全量历史。
- **Prompt**：新增 `prompts/research_system.md` 与 `prompts/task_context.md`，
  删除 “At most one candidate”“scaled-tensor candidate” 和预设研究顺序；
  会话 metadata 记录 Prompt SHA-256。
- **版本化 Lab**：`run_research_program` 必须传入 `version`，暂存该版本的
  state/model/证据；返回 `analysis_version`/`state_sha256`。
  `submit_replacements` 校验父版本与分析版本、状态哈希一致。
- **GT / Bad Case**：`lab/evidence.py` 生成逐图预测、GT、TP/FP/FN、
  类别混淆、定位误差、重复检测；沙箱只读挂载 `/research/evidence/`；
  新增 `list_cases`/`read_case`，以及 `compare_candidate_errors`
  返回 recovered FN、broken TP、removed/new FP、分类与定位变化。
- **激活观测**：`forward_capture` 支持 1–4 张图、`capture_inputs`、
  `mode=raw`（未融合，可观察 BN/one2many）；多图 capture 不再互相覆盖；
  `inspect_model` 返回模块树/连接/直接参数量。
- **Split 提案**：`make_split.py` 按 `ra` 前缀分组生成
  `splits/proposal.json`（13,356 图、394 组，research/development/holdout
  = 2,250/8,381/2,725）；**尚未冻结**，正式研究前需要 operator 显式
  `--freeze --operator`，并补各 split 的 W000 基线。

完整回归目前 **111 项通过**。

## 研究边界与尚未完成项

`configs/experiment.yaml` 保留 Stage-1 的权重/评价器指纹和推理参数。
Precision、Recall 是联合主目标；F1/mAP/耗时是诊断。
分组 split、提升阈值和预算尚未 operator freeze，不能据此启动正式搜索。
内部 holdout 是编辑阶段隔离集合，不声称此前从未看过。

当前已完成：真实权重读取/干预/精确导出/重载、真实 P/R 评价、
隔离 Python 数学环境、候选提交与父版本校验、GT/逐目标 Bad Case、
紧凑上下文与完整轨迹读取、有限预算真实 Astra 闭环、split 提案。

尚未完成：split 的 operator freeze 与各 split W000 基线；全量 13,356 图上的
候选评价；交互式单步/暂停/恢复控制器；结构化研究经验检索与 Pareto/Champion 代码化；
网络结构（G）版本化；seccomp/cgroup 级加固；跨模型迁移实验。

**未 freeze 前不启动正式长程搜索。**
不预设 rank-1、SVD 等权重编辑算法，不替研究主体选择层或修复 badcase。
禁传统梯度训练、网络结构改变、外部搜索和后处理改变；
开放数学/解析求解的科学协议不冒充不可绕过的 OS 禁训练保证。
沙箱不宣称抵御内核漏洞、恶意宿主 root 或全部侧信道。

实际测试与真实结果见 `ACCEPTANCE.md`。

## RSI V1（新增）

- 4 路真实 Astra 并发、共享全局预算、独立 session/workspace/sandbox：`scheduler/parallel_research.py`
- 实验前预测冻结与 gate：`experience/prediction_records.py`，`freeze_prediction`
- Mechanism Episode：`experience/episode_store.py`
- MechanismBank：`learning/mechanism_bank.py`
- 研究 claim 登记：`scheduler/research_claims.py`
- 入口：`rsi_v1.py`、`configs/rsi_v1.yaml`
- 完整说明与命令：`RSI_V1.md`
- Pilot-01 全量验证：`pilot-01/FULL_VALIDATION.md`

快速启动：

```bash
export RSI_DUCC_USERNAME=hanchengcheng01
./run_rsi_v1.sh prepare
./run_rsi_v1.sh run --steps-per-worker 12
./run_rsi_v1.sh status
```

## RSI V2（动态继承）

- `rsi_v1.py plan --generation N`：Astra 根据真实 population 自主选择下一代 parents/tracks/data view；宿主校验后写入 `rsi-v1/plans/`。
- 每个研究者绑定独立 `working_version` 和该版本的 GT/错误证据；全局 `activate` 在 RSI workspace 中禁用。
- `evaluate_candidate` 同时报告相对 W000 与相对实际父版本的 delta，并记录 mAP50-95。
- 新增 `trace_case` / `case_intervention`：从真实 GT/FP/FN case 追到中间模块捕获与反事实干预。
- `DataViewStore`：版本化证据选择/分组，可由 plan 绑定到下一代。
- 详见 `RSI_V2.md`。

## DM-RSI V2（能力解耦，而非岗位解耦）

- `dm_rsi.py`：D/U/E/V 四个拥有完整研究权限的 Astra；Astra 自己提交多 track 代际计划。
- `run_dm_rsi.sh run|promote|plan|learn|audit|status`：DM-RSI V2 入口。
- `configs/dm_rsi.yaml`：generation 1 bootstrap；generation > 1 使用 `dm-rsi/plans/generation-N.json`。
- 模型管理：Champion Archive、Research Population、Failed Experiment Archive 分离；允许 `no_improvement`。
- 预测：主预测与 V 的独立预测按 `(version, author)` 分开存储，记录 `before_actual`。
- 工具：核心工具 + `research_action` 路由，保持 ≤32 工具上限，不按岗位剥夺能力。
- 数据程序：lineage、validation 状态、按需挂载、沙箱内直接 `load_data_program()`。
- 追踪：`trace_case` / `case_intervention` 返回解码前 anchor/level/cell；Top-K 重排时标记歧义。
- 详见 `DM_RSI_V2.md`；旧 generation 2 审计见 `dm-rsi/DM_RSI_FAILURE_AUDIT.md`。
