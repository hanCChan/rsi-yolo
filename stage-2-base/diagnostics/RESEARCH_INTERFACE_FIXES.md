# 真实科研接口修复

本次只修复宿主接口，不调用Astra，不提交新权重，不重复Fast128/Research1024模型评价。

## 捕获失败根因

原07轮W000/W074请求：
`trace_case(case_id="20260814601156ra00000017.jpg:low_confidence_fn:g1:pNone",
modules=["model.19","model.23"],mode="raw")`。

原环境实际报错为`GET was unable to find an engine to execute this computation`。
进一步核验：PyTorch 2.1.2+cu118编译需要cuDNN 8.7.0，外部动态库环境加载了8.1.1。
清除冲突的LD_LIBRARY_PATH/LD_PRELOAD后，实际加载8700并通过相同GPU请求。
科研入口只在检测到该版本冲突时重新执行一次，保留其他环境和调用参数；不使用CPU回退。

原请求复现和修复后证据：

- `.runtime/capture-failure-before/report.json`
- `.runtime/capture-failure-after/report.json`

## 捕获与异常反馈

真实验证raw/fused的Backbone model.10、Neck model.19、
one2one分类卷积、one2one定位分支，以及Detect三尺度输入。
结构化模块输出支持按张量叶子保存；结构化输出干预仍应选择明确的张量模块。
捕获异常返回类型、模块、输入/输出槽、shape、dtype、设备、显存和堆栈，保留failure.json。
故意触发容量限制后，后续GPU捕获成功；hooks在finally移除。

证据：`.runtime/capture-paths-verified/report.json`。

## CPU/GPU对应

W074同状态、同预处理输入`[1,3,544,928]`、max_det=300、raw路径。
按anchor_index+class_id对齐，不按返回行号。该图300个候选全对应。
最大框坐标差约0.01358像素，最大分数差约0.000473；源候选CPU/GPU分数
0.740234/0.740091，均超过0.73。FP32/TF32数值差异已报告，不声称逐位相等。
仅一图核验，不能推断所有图排序一致。

旧case_intervention的优先“相同行号”关联改成明确anchor+class关联；
没有唯一内部身份时，几何关联明确标为身份不确定。

## 记录、导出与逐目标反馈

record_research_use支持独立metadata对象；误放到measurements的字符串/结构上下文单独保留。
数值覆盖仍要求非空有限数值及绑定源码、样本和真实数值产物。
NumPy导出在SDK边界无dtype/shape静默转换地转成CPU Tensor，
原生archive和宿主提交验证继续生效。

真实GPU+CPU sandbox验证：
`.runtime/research-export-metadata-after/report.json`，passed=true，保护资产不变。

后续候选评价直接用W000同名缓存子集与候选缓存计算object_feedback，
完整逐目标记录独立落盘，不另做模型推理。

Fast128已有缓存结果（GPU IoU复核一致）：

- W070：修复10，破坏1，新增FP3，消除FP0。
- W074：修复6，破坏0，新增FP4，消除FP2。
- 源图GT g1在W074已有GPU评价缓存中已从FN变为TP，不再是“无法确定是否修复”。

完整证据：`.runtime/paired-fast128-20261207/report.json`及对应changes.jsonl。
这些是现有候选的实测结算，不是本次修接口产生的模型收益或RSI证明。

相关回归90项通过。项目调用/费用授权已耗尽并安全停止，本次不追加预算或启动新科研。
