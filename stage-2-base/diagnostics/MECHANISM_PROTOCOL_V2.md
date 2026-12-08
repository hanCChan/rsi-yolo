# 机制证据型研究协议调整

针对09轮实际问题修改现有单主体ResearchSession，没有建立新Harness或指定科研算法。

## 核心变化

- 主系统prompt去除默认Detect冻结、强制Backbone/Neck编辑以及候选优先要求。明确先有适用内部观察，利用功能干预区分解释，验证权重功能和实际目标变化；允许复用证据和探索性失败，不设固定算法或层。
- 新问题默认观察真实模型依赖中的Backbone分支、Neck及Head各尺度。inspect_model.research_graph从当前model.f导出边和输入槽，不猜测层号语义。
- 原有view_case_image增加capture_ids/feature_modules/feature_channels，不增加工具名。对已有、哈希核验的同图捕获生成GT叠加、同模块共同色标能量图、数值/ROI统计及原始能量数组；原始通道数组仍通过load_capture访问。能量不是类别或因果证明。
- prediction_status返回business、object_feedback和change_groups；list_cases(version,change)分页，read_case读取before/after真实对象。同样支持新轮继承，复制哈希核验的宿主配对产物，禁止猜路径/重新推理。
- 修正traffic_research旧W037 wrapper吞掉指定version配对的问题；新paired引用可直接用于真实图片/trace_case，不要求自己找源对象。
- coverage统计按真实改动包括Head，09重算edited_layers=[19,23]。coverage_requirements_satisfied与research_validated分开，complete不再代表科研成功。CPU真实前向未知记null，不用程序预扣冒充计数。
- 实际session首条system文本使用effective_prompt SHA256，保留源prompt SHA及旧09system哈希。prompt-manifest记录准备文本，不声称付费模型已经执行新协议。
- 私有CLI stdout/stderr后续按调用留存；只向模型提供退出码、原因类别和诊断位置，不回显秘密。只有明确瞬时传输类故障进入现有有界恢复，未知/权限错误安全停止。09当时未留stderr，根因无法事后确定。
- 非法图片列表在程序预算扣除前拒绝；精确load_state、metadata、NumPy导出等已修接口继续复用。
- 聚焦新轮仍最多2小时、预留15分钟；保留足够决策容量与200次程序容量，但真实执行受时间与授权限制，不强迫跑满。

## 科研组织

从真实修复/破坏/新增FP及稳定对照组织样本；小样本诊断后扩大相关独立样本寻找反例。
重要结果应该促使假设或方法修订，不能只换步长。继承最近科研笔记、完整程序和失败，
保留09未完成消融作为可选问题，算法与实验设计由Astra自主选择。
Research1024/Fast128不变，Validation仍封闭，不重新做Stage1或全8381候选推理。

## 验收

新协议仅prepare：
traffic-research/traffic-mechanism-10-ready/status.json = prepared_no_astra_call。
早期traffic-mechanism-10准备记录仅作为修改过程证据，最终工具合同以-ready为准。
实际session系统文本SHA与prompt-manifest一致；无旧默认强制层正文。
继承工具直接返回W078 19/4/5/2、W084 6/0/4/2、W074独立配对6/0/4/2，
支持具体对象分页和读取，未用W084计数推断W074。

真实已有GPU激活的同图版本图像原生附件验证通过，无新模型推理：
.runtime/mechanism-protocol-ready-check/report.json。
相关82项回归通过（包括反馈读取、CLI诊断秘密不回显、共享色标及旧接口）。

本次零Astra调用，零新增推理，预算保持639/713次调用、895/1043美元最坏预留。
剩余74次调用、148美元最坏预留不是新增授权或实际费用。
未启动新科研，尚不能证明此协议打破了坏循环；需后续真实机制干预、方法修订和迁移实测。
