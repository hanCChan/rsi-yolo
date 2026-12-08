# Sol 满血版：实际入口修复与验收

2026-12-07，按用户要求停止 DeepSeek，切换单主体 Sol。本文不是科研成果报告。

## 模型与一次真实验收

CLI `models --username hanchengcheng01` 实际列出 `gpt-6.1-sol-满血版`。
配置 `configs/api_traffic_sol_full.yaml` 指定该模型、`effort=max`；无 fallback。
唯一一次真实身份/动作协议验收：

- request_id `sol-full-identity-20261207-01`，使用原共享 RequestStore，未绕账本。
- 回包模型身份完全一致；请求max，仅证明CLI参数，未独立证明服务端内部推理档位。
- 回包contextWindow=200000、maxOutputTokens=32000。
- 实际费用$0.007425；单次最坏预扣$2是原授权cap，不是模型单价假设。
- 保存完整回包及配置SHA于 `.runtime/sol-identity-check/report.json`。
- 验收前652 attempts/$921最坏预留，后653/$923；余60/$120，上限713/$1043不变。

## 第13轮实际失败及最小修改

- `load_state()`在真实SDK中存在；原程序没正确导入`/research/lab_api.py`。正确导入需要`sys.path.insert(0,'/research')`。该函数无版本参数，版本由宿主`run_research_program(version=...)`绑定。
- 第7次真实回包在完整合法JSON前带英文解释，原文本JSON解析器因此拒绝，程序没有执行。回包本身报告收费$0.62566；失败也不代表零费用。
- 安全解析支持完整JSON、fence及解释文字中的唯一完整JSON。逐字符处理转义和嵌套，拒绝歧义多对象、重复键、NaN/Infinity/overflow和截断内容；不eval、不运行提取的代码。
- 原工具白名单、精确字段集、每工具参数schema及权限/预算继续校验。第13轮原第7次动作已离线解析并通过该轮实际工具schema；其SDK用法仍不能当有效科研。
- 已完成格式异常可有界恢复：总最多3次，同错误至多2次恢复；每次保留费用和调用，用新请求ID，不重放已执行操作。未知结果、权限、费用cap及证据完整性问题不盲重试。普通程序失败返回exit_code/stdout及真实SDK提示。
- 接口说明由真实 `_LAB_API` AST签名生成，随task和沙箱`/research/API.md`、`api_example.py`提供，不另造API、不预设权重优化算法。

## 真实入口零付费验收

从 `run_traffic_twohour.py → run_research_smoke.py → ResearchWorkspace(...) → ResearchSession.advance`，仅替换付费模型响应为确定性序列。

- `traffic-sol-entry-check-01` 真实新建与第二进程恢复成功。两真实SDK程序均exit_code=0；最终检查被cpuinfo警告前缀干扰，程序没有失败。原轨迹保留。
- `traffic-sol-entry-check-02` 用统一安全解析器完成全部13步，`acceptance-report.json`为passed=true。
- 交替W037/W078/W084/W074查询各自对应集及四项变化，错误请求明确拒绝、不串版本。
- W000/W078各一真实沙箱任务，读取`param:model.23.one2one_cv3.0.2.weight`，shape `[20,256,1,1]`、float32，两版本tensor hash不同。
- 授权图片`20260814600546ra00000075.jpg`输入 `[1,3,544,928]`；GT原像素xyxy。
- 读取既有W000/model.19激活 `[1,512,34,58]`，即便W078 bound job也不改标capture版本。
- 程序61完整源码可读，123行，SHA `5296bc96c3ef8b7b50e67b7e0eb53f33f875320104a580e3764d1235332cc5d9`。
- `save_replacements`精确归档成功，但接口示例不提交候选，不运行模型前向，不计科学学习。
- 全部工程检查零付费，原账本652/$921未变；真实Sol身份验收仅1次。

## 已启动轮次

```bash
RSI_DUCC_USERNAME=hanchengcheng01 \
/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/yolo1/bin/python \
run_traffic_twohour.py --single-round traffic-sol-14 \
--inherit-from traffic-learning-09 --api-config configs/api_traffic_sol_full.yaml \
--goal-file prompts/traffic_sol_round.md --decisions 120
```

监督入口将实际决策上限压到余量60，不新授权。墙钟7200秒，900秒收尾；独立远端进程。继续Research1024/Fast128、全层自主、Validation封闭、不评价8381、不自动激活。
Prompt含13轮反向置信度变化作为未验证线索，但不把失败程序/未执行回包当成果。正式科研是否有效须看新真实程序、GPU捕获/干预/评价及逐目标反馈，不由启动成功或工程测试数量推定。
