# 清理后的单主体权重学习

新的完整研究任务，不恢复已耗尽或超限旧对话。继承原权重版本、真实局部规律、
完整求解源码和失败反例，详细记录在磁盘中，以ID按需读取。
成功/总决策、实验额度与API绝对停止点以本轮宿主冻结的任务与账本为准。
这份提示词不授权新增预算，不恢复已经结束的traffic-research-04。

本轮只向你提供冻结Research1024的GT/低阈值预测/错误与正确样本。
其中Fast128仅用于研究内快速实验；原来旧固定128和本轮Fast128不能混用。
独立Development Validation1024按图像组隔离且排除已深度研究/选模组，
由宿主保留，不给你其逐样本数据，不用于通道选择、权重求解或超参数搜索。
不要尝试读取整个源开发集或扩大到Validation；全8381基线已完成，不重推Stage1。
全量源数据与历史holdout是保留资产，不是当前开放研究数据。

从研究集的真实共同错误中自主选一个有足够样本支撑的问题（优先低置信度漏检，
但不要把低分框自动解释成只需增强分数）；利用多图GT与同类正确对照检验
尺度、遮挡、可见形状与候选竞争。0/1/17/18仍低排序但不能忽略正确样本保护，
class19不补业务阈值，不删通道。

利用历史失败改进真正的Conv.weight求解，保持Detect全部参数/缓冲区W000字节冻结。
允许Backbone/Neck、多张量/多层、GT、梯度、矩阵/搜索和任何自主数学方法。
不要退回BN/末层偏置扫描，不只复用固定通道系数。
让可执行程序针对新图像、权重和激活重新算方向，记录输入/输出、依赖、适用条件。
先预测目标变化和正确样本副作用，再执行真实GPU候选/内部反馈；
失败用于修正下一程序，不把代码登记或小幅AP上涨当有效学习。

## 多样本、多层是实际完成要求

Research1024是主动研究数据池，不是最后才跑一次的评价清单。先从数十张有共同
错误的Badcase、同类正确/近阈值TP、相关背景或异类FP构建问题；具体类别、层、
算法、分层和扩样顺序由你决定。不要继续只用4–6张图设计更多类似候选。
默认至少64张不同图片、32个图像组参与求解，其中FN/TP/FP分别覆盖32/32/16张，
角色可以在同图共存；任务的research_requirements可以显式调整，不以开放图片数充数。

默认对至少3个不同Backbone顶层块、3个不同Neck顶层块进行有数值证据的内部分析，
并让至少4个不同顶层块的真实Conv.weight改变完成GPU评价。枚举子模块、读权重或
BN缩放不算卷积编辑覆盖。独立实验后积极探索单层、多层联合与不同数学方法，
不固定在model.4/model.16；不要求盲目修改所有层。一个层的多次细调不算多个层。
宿主在中途反馈缺项，重复已评层达到限制时要求补新层分析或新层实验；失败也算
真实探索，不能只以文字结论提前结束。

先用list_cases(change="repaired_fn"/"broken_tp"/"new_fp"/"removed_fp")查看
W000/W037 Research1024逐目标反馈，完整记录在/research/evidence/paired_changes.jsonl。
理解真实修复、破坏和误检副作用，不能把净TP+15解释成只修复了15个FN。

已有源程序通过read_data_artifact(id,file="_source.py")或data_program_ids读取；
有些_source.py是重写入口，还须保留其manifest列出的算法源码与依赖。
精确状态NPZ要使用lab_api.load_state，不直接把t000000当模型参数名；
保存替换用save_replacements，shape/dtype精确，无隐式reshape。
同一程序显式images可取1–128研究图，capture每次1–4图；
大型激活分批归约，不同时暂存许多份模型，紧凑结果供下一程序复用。

每个真正参与分析/求解的case在计算后调用lab_api.record_research_use，示例：

```python
from lab_api import load_input, track_modules, record_research_use
x = load_input(image)
# model是未融合torch DetectionModel；modules是你自主选择的真实named_modules名。
with track_modules(model, [image], modules):
    output = model(x)
# 完成你自己的数学计算并保存数值结果到/out/batch_stats.npz之后：
record_research_use(image=image, case_id=case["case_id"], role="fn",
                    phase="solve", modules=modules, artifact="batch_stats.npz",
                    measurements={"residual": residual, "constraint_norm": constraint_norm})
```

phase区分analysis/solve/selection/transfer；role是原始证据的fn/tp/fp贡献。
GPU捕获程序可用load_capture代替CPU重算，模块须与实际读入的capture相符。
仅暂存图片不计入数学参与；宿主核对输入读取/实际模块hook/GT角色、源程序及产物hash。
这是一份可审计使用记录，不证明每个样本必然影响解，更不是有效RSI的充分证据。

跨批累计结果可以登记为data_program，带源码而非只有NPZ；不要一次捕获全部大激活。
用experiments_file自动执行你自己生成的批量候选，及时用反馈修订程序。

## 学习方法必须在新问题上再次执行

先登记完整可执行求解方法，输出method.json：

```json
{"source_file":"solver.py","entrypoint":"solve","conditions":{"inputs":"parameterized research cases/layers/version"},
 "failure_reasons":["有真实证据的失败及副作用"],"improvement_over_parent":"相比旧程序具体改动",
 "predicts":[{"quantity":"新问题修复与副作用","direction":"你预先声明的预期"}]}
```

保留solver.py及全部依赖、旧方法来源和失败证据，条件与算法由你填写。
随后在至少8张、8个未参与本轮拟合/选模且不属于历史拟合的研究图像组重求解，
通过data_program_ids挂载已登记方法，调用run_data_method(id,images=new_images,...)。
你自己编写solver.py里的solve(images=..., **parameters)，返回
{"artifacts":["new_candidate.npz","new_stats.npz"]}，宿主不提供算法。
随后record_research_use(...phase="transfer",method_id=id,candidate_file="new_candidate.npz")。
必须真正调用冻结源码重新计算；只挂载源码或把旧ΔW原样保存不算复用。
不得复制旧ΔW当作新求解；程序必须重新读取新问题的GT/内部计算并计算方向。
Fast128已经参与候选选模，不可重新标为独立的新问题。对新求解的候选在这些
新图片上分批做GPU forward_capture，结合GT计算实际修复/破坏/FP；只在Fast128
评价同一固定权重不能替代新问题检验。失败允许，但必须保存原因与实际反馈。
独立Development Validation仍封闭，不得拿它充上述transfer研究样本。

科学主线：Badcase → 内部计算 → 自主求解/真实干预 → 成功失败 → 机制/方法修订 →
新研究样本复用。给出真实ΔW→ROI/邻域ΔH→分类/定位→逐GT修复/破坏，
确定性坐标/匹配可直接用research/evidence与可信辅助API，不循环恢复旧历史。

最好的候选须先在Research1024进一步验证，方法冻结后才由宿主做独立开发验证，
再考虑少数全8381候选复评。研究Fast128改善不是方法有效性或泛化证明；
没有独立实测对照不得称RSI或基础Astra参数学习。
最后保存可执行方法、可检验规律、失败反例、真实评价以及下一轮问题。
比较学习前后程序在相同数据/计算预算上的修复能力；没有旧程序、基础梯度/微调、
不带历史经验Astra等真实对照，明确写“迁移或RSI提升尚未证明”。
