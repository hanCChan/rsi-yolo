# Stage2 第14轮阻塞修复与 Astra Max 恢复

## 已核实的运行状态

- 第14轮`traffic-sol-14`使用47次请求，最后请求`traffic-sol-14-d0046`（全局attempt700）触发300秒CLI超时；约3527.7秒停止，并非7200秒墙钟到限。
- 最后stdout/stderr为空，不能确定上游服务故障、过大上下文或响应丢失中的具体原因。历史超时的实际费用未知，不能记作零或退回预留。
- 原账本`.runtime/api-rsi-v1/ducc_cli/requests.sqlite3`为700/713次、$1017/$1043最坏费用预留，剩13次/$26；没有pending请求。账本不清零、不扩容。
- 历史完成的Astra响应为`gpt-6.2-astra`，请求档位max；档位证据是实际CLI参数，不是独立后端证明。

## 主入口和科研思想

`run_traffic_twohour.py`及交通研究入口默认采用`configs/api_traffic_learning_09.yaml`，
模型`gpt-6.2-astra`、别名`astra-max`、`effort=max`，拒绝Sol/DeepSeek或非max主科研配置。
单轮默认继承`traffic-sol-14`并载入`prompts/traffic_astra_round15.md`。
原轮次、源checkpoint、W000、已完成Stage1与费用账本保留。

`prompts/traffic_research_system.md`追加“失败驱动的计算路径追踪与自主学习”，
要求失败修订假设、比较输入/上游/下游/候选竞争，优先有区分力的真实干预；
不规定层、通道、算法，也不要求机械追溯到Backbone。
实际系统文本、任务、工具schema、模型/请求档位和源文件hash写入新会话`prompt-manifest.json`。
旧会话不迁移到新Prompt。

## 运行恢复与计算接口修复

- 付费启动必须显式`--live --single-round <全新ID>`；默认不再进入05–08历史恢复链。
  配置必须绑定原账本、713次/$1043预留、$2单次和每request最多一次执行，不能换空账本绕过授权。
- API错误区分`not_sent`、`completed`、`unknown`。已持久化响应直接恢复，不发起后端调用；
  确认未发或已完成的格式拒绝才能有界准入新决策，最多3次、同错误最多2次，并检查全局账本、
  决策预算、熔断、待裁决工具和原始截止时间。第14轮末次超时仍是unknown，不重发、不退预留。
- `round-clock.json`固定原始开始时间与收尾预留；恢复不重置两小时。
  pending故障照样保存round-report，但不生成可继承handoff，等待裁决。
- 捕获现在按真实共享模块别名/调用位置记录，在pre-hook快照输入，避免SiLU原位修改；
  重复调用不覆盖，`module[call=N]`或`case_intervention(invocation=N)`指定调用。
- 显式`math_mode="fp32"`关闭TF32，退出/异常后恢复原标志。`runtime`保持原评价数值口径，
  不改变已存候选评价或容差。已存1×1分类读出CPU/GPU残差由TF32解释，其他层一致性不能据此推定。
- 候选身份取真实postprocess概率TopK的索引，不用logit重排或返回行号推断anchor。
  CPU解码调用当前Detect完整`_inference`/`postprocess`路径，恢复其缓存，不猜旧源码结构。
- GPU替换/恢复要求已登记capture_id、同图、明确source_version、相同mode/精度、准确输出调用，
  校验输入预处理分辨率及输出形状/dtype/有限性。可选channels和feature-space region，
  scale/add/clamp/抑制/恢复均遵守范围，自动移除钩子。
  `case_intervention`复用前后两次GPU预测做冻结业务逐目标匹配，不新增候选评价。
- 使用完整真实模块目录校验科研使用登记；只对安全`/out/<单文件名>`规范化。
  不放松模块实际读取、样本角色或有限标量要求。`recollect_usage`只生成独立只读视图，
  不改历史日志或把P94缺少父模块读取证据的部分升级为有效覆盖。

## 第14轮证据继承

Fast128同口径，相对W000的修复FN/破坏TP/新增FP/消除FP：

- W085尺度0分类Head：13/3/6/0。
- W086尺度1分类Head：0/4/0/0。
- W087双尺度分类Head：13/7/6/0。
- W088有效Neck-only：6/0/4/2。登记父版本是W079，不混淆父版本差分与W000参考差分。

W/D/K/P仍在`traffic-research/traffic-w000-01/`共享资产和第14轮workspace。
P93/P94保留完整源码与数值报告；其CPU恢复结论不升级成GPU干预或跨样本规律。
P94已保存anchor9268/class2的native坐标绑定及阈值响应。
程序成功退出、数值有效、模块使用登记和知识有效性分别判断，不以条目数量证明学习。
第14轮21个程序执行19次exit0、2次exit1；20个登记程序P75–P94的213个产物和20份源码哈希完整，
没有成功孤儿程序需要补登记或重跑。没有submit_knowledge/revise_knowledge请求，
K1–K8为历史知识，新增发现保存为observation 59–70；通过`history(observation_id)`读取完整数值。
紧凑交接现在携带实际程序、observation引用与逐目标变化，而非重复旧长对话。

## 验收与下一步边界

零付费真实入口检查脚本为`diagnostics/verify_round14_entry.py`，只用脚本化响应驱动现有
Session/Workspace工具链，核验W085–W088逐目标反馈、P94源码/报告及历史知识检索。
不执行历史数学程序、不做候选评价、不调用真实Astra。
实际通过记录：
`traffic-research/traffic-astra14-entry-check-v5/round14-entry-acceptance.json`。
同时验证W088版本限定case、observation 70完整读取、全部保护文件hash与账本不变；
新会话实际系统文本及工具声明保存在该目录的`prompt-manifest.json`。

真实GPU验收位于`.runtime/round14-gpu-check-v2/`：

- `test_historical_gpu_capture_re0/gpu-intervention-acceptance.json`：
  一张授权历史研究图的6次前向（含失败调用），同版本恢复预测逐位一致，
  旧版本恢复和抑制改变下游预测，成功/失败钩子移除，原资产未改变。
- `test_saved_affine_residual_is_0/affine-parity-acceptance.json`：
  CPU/旧捕获最大误差0.0167694092；TF32/旧捕获0；
  严格FP32 GPU/CPU为0.0000648499，原1e-4标准未放宽。只验证一个已保存仿射计算。
- `test_real_case_intervention_re0/case-intervention-acceptance.json`：
  公开工具额外5次单图前向，同版本恢复逐对象0/0/0/0，
  抑制为0/2/0/0，真实anchor/class追踪及冻结业务匹配生效。

以上3项实测通过，合计11次单图GPU前向，无候选提交/评价、无付费API；
这证明科研工具可用，不证明权重方法提升或完整网络因果根因。
末次分辨率绑定修复后，公开GPU工具另做5次单图前向重验通过，记录在
`.runtime/round14-gpu-final-v1/test_real_case_intervention_re0/case-intervention-acceptance.json`；
总计16次少量单图接口前向，仍无候选评价。最终入口v5验收也通过且保护资产hash不变。

最终全部离线pytest：389 passed、4 skipped（跳过3项需显式GPU授权测试及1项旧入口测试；
上述3项GPU测试已单独实际通过）。原来2个CPU合成缓存测试缺少现行inference/names身份字段，
仅补齐测试夹具，没有改生产校验或重跑Stage1。

下一轮入口（本次未执行；先明确授权预算）：

```bash
./../yolo1/bin/python -I -B run_traffic_twohour.py \
  --live --single-round traffic-astra-15 --inherit-from traffic-sol-14 \
  --api-config configs/api_traffic_learning_09.yaml \
  --goal-file prompts/traffic_astra_round15.md --decisions 13
```

此命令最多使用现有13次调用，并不代表足够完整科研。若需完整新轮，先经用户明确授权修改原账本
上限及相应配置/准入边界，保留已使用次数和费用；不得换空账本、清零或复用旧轮ID。

实时API可用性、本次修复后的科研改进和P/R收益尚未验证。剩余额度不足以承诺完整研究轮，
本次不启动新付费科研。下一轮在明确授权预算后用全新session，继承上述证据；不重放第14轮。
