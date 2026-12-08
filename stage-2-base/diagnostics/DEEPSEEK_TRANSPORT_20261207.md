# DeepSeek-V4-Pro 真实科研传输修复

2026-12-07。本文是工程修复记录，不是检测性能或学习能力结果。

## 已确认的失败

- `traffic-mechanism-11`、`traffic-mechanism-12` 各消耗一次项目调用，均未取得模型响应，没有程序、候选、GPU捕获或评价。
- faithful backend 对照保留的 CLI 输出为 `error_max_structured_output_retries`，`is_error=true`，退出码1。stderr 为空。原 subprocess 层把这个合法错误 envelope 隐藏为 `cli_failed/unknown`，费用也未入 accounting。
- 先前简化测试中某些 schema/SYSTEM 组合成功，只能说明这些请求可以成功；不能独立证明“additionalProperties”“嵌套 schema”或某句话是唯一根因。

## 当前最小修复

1. 仅当请求模型是 `DeepSeek-V4-Pro` 且需要结构化结果时，不使用 ducc 的 `--json-schema` 内部工具；在 stdin 明确要求完整 JSON 动作。
2. 仍关闭 CLI 工具/MCP；宿主恢复精确字段集、工具白名单、每个工具参数 schema 校验、最多32动作、模型回包身份校验。不是放宽科研执行权限。
3. 非零退出若 stdout 含唯一合法错误 result envelope，将其交给 backend 分类并将 reported fees/tokens 交给共享账本。未知非零退出仍明确失败，不静默重试。
4. 真实入口在首请求前保存 backend SYSTEM、ACTION_SCHEMA、模型及 transport 到 Prompt manifest；绑定 backend/process/client 源码。每轮保留 private CLI stdout/stderr 以定位实际问题。

相关测试：36 passed、1 skipped，覆盖文本 JSON 传输、额外字段拒绝、非零错误费用及 native image 原路径。测试不证明真实研究有效。

## 正在验证的真实轮次

`traffic-mechanism-13`，`DeepSeek-V4-Pro`，账号 `hanchengcheng01`。

- 完整原入口 `run_traffic_twohour.py → run_research_smoke.py → ResearchWorkspace/ResearchSession`。
- 继承正确 `traffic-learning-09` 及共享 `traffic-w000-01`，不是恢复11/12的失败轨迹。
- 最多7200秒，900秒收尾；原账本、不增加额度、不自动激活、不暴露 Validation、不评价8381。
- 启动前账本645 attempts / $907最坏预留；原上限713 / $1043，剩68 / $136最坏预留。
- 本次修复后不再绕开项目账本执行付费探针。之前直连诊断有实际费用但没有完整汇总记录，不能说项目 reservation 等于实际总收费或零费用。

启动进程不代表科研运行成功。必须见到真实模型响应、通过宿主校验的动作和实际工具反馈后，才报告链路已运行；模型返回成功也不等于算法有效。最终结论以该会话 status/journal/round-report 为准。
