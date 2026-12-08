# IR-ODWSP 论文与本地代码阅读记录

原始材料：`yolorsi.pdf`（29 页），`ODWSP-main.zip`（归档 commit `fe7a0bf553ae190dfa94c5b928284779ece2b431`）。
论文题目 *Reparameterizing Your Object Detectors for Weight Space Programming*，Chien-Yao Wang，arXiv:2611.29882v1。
`yolorsi.txt` 是本地 PDF 全文解析，带 PDF 页码；已覆盖正文和 A–E 附录。

## 1. 方法具体做什么

目标不是用 SGD 重新训练，而是从已收敛检测器出发，前向采集足够统计量，
在可解释的扩展参数化中求解一次局部更新，再折叠到原始层。

检测不能把所有 IoU≥0.5 的锚点都标成正例，否则同一物体产生多个高分框，增加 FP。
论文以 `p^0.5 × IoU^6` 为匹配分数，每个 GT 选择唯一赢家；
IoU≥0.40 的非赢家同类候选忽略，背景保留负例，赢家目标为 `IoU^0.85`。
固定 focal 调制项后，从分类特征 `h`、原始 logits 和目标累计每类 Hessian `H`、残差 `g`。
这不调用 autograd，但使用解析的一阶/二阶统计；“无反向传播”不等于没有数学梯度。

分类层扩展为：

`z(h) = W_core h + b + W_pca(P h) + B_proc(Q h)`。

新增分支零初始化，编辑前函数不变；`P` 来自特征二阶矩的主方向，
缩放为 `sqrt(λ_i / median(λ) + ε)`，不是通常的逆平方根 whitening。
`Q` 是同一 checkpoint 的辅助 one-to-many 分类层经 Procrustes 对齐后的正交基。
求解 `Δθ = η (Jᵀ H J + Λ)⁻¹ Jᵀ g`，
再折叠为 `W* = W_core* + W_pca* P + B_proc* Q`。
其等价形式是在原空间采用非各向同性惩罚 `G=(JJᵀ)⁻¹`。
这个等价性证明不保证任意新数据集 AP 必然提升。

其他算子包括 AdaNorm 矩校准、DCT 频带编辑和 BoxAffine；附录给出了恒等展开/折叠证明。
论文还研究外部 O365 权重对齐、无标签天气适应、零图像损坏修复，以及增加/减少计算预算的部署图。
本次不混用外部 80 类 COCO 权重、不模拟天气/损坏，不引入 TTA 或改分辨率。

## 2. 代码真实生效范围与差异

- `calibrate.py` 的检测路径固定 80 类、640 方形预处理、COCO 标注和 YOLO 固定层号；
  不能直接加载本地 20 类 Ultralytics 对象 checkpoint。
- 实际调用链只修改三个尺度的 one-to-one 终端分类 `weight/bias`，共六个张量。
  AdaNorm、DCT、BoxAffine 虽有实现，但该入口没有应用；Box 统计采集后没有使用。
- JS 需要 supercategory groups；入口仅传 counts，没有 groups，因此 JS 不生效。
  本地没有依据将 20 类强行映射到 COCO 的 12 个超类，本次也明确关闭 JS。
- 代码每个尺度独立选赢家，可能对同一 GT 产生三个正赢家；
  论文正文定义的是整张图跨 P3–P5 的唯一赢家。
- `assign_winner_exclusive_targets` 中后续同类重叠 GT 的 sibling mask 会把之前赢家重新屏蔽。
  `run_wsp.py` 保留未修改的 upstream 模式，同时提供 global 模式：
  全尺度匹配、分尺度累计，并在所有 GT 匹配后恢复全部赢家 mask。
- detector CLI 默认为 `η=.20, λ=2800, PCA rank=64`，没有论文描述的 LOSO 搜索、
  独立选择集验证或原权重 fallback。论文 grid 则为 `η={.08,.16,.24,.32}`、
  `λ={1800,2800,4200}`、`γ={.75,.85}`、`κ={.20,.30}`。
  本次先做固定默认值迁移，不能称为论文完整搜索复现。
- 论文 Table S4 的 YOLO26l 选定范围为 head-only IR-PCA/DCT，12 张量 / 62,460 参数；
  本地六张量分类校准不能冒称复现该特定 checkpoint 或表格数值。
- 默认校准 checkpoint 还附带活动门控：
  `beta_box=.30, gamma_dn=.08, gamma_up=.20, tau_iou=.55, tau_dom=.35`。
  `YOLOGated1xModule` 的实际公式是同锚点 o2o/o2m 框一致度、峰值置信度及几何概率融合，
  并包含辅助框混合；它不等于正文式(10)的跨候选碰撞 IoU + 3×3 局部峰 + logits 校正。
  本地分别实现 shipped 和 paper 门控，实验命名区分，默认主对照不得把两者混称。
- 原生 readout 折叠不增加层和参数；门控需要辅助头及计算，不能说“零参数所以零耗时”。
  当前 Ultralytics `fuse()` 会删除 one-to-many，本地门控保留它的独立副本；
  baseline/readout-only 仍使用 stage-1 原生融合推理路径。
- `continuum.py` 依赖发布的子空间/桥接资产，分类校准不生成它们；
  默认预算选择读取捆绑 holdout AP，不代表本地效果。无需为本次分类校准引入这些部署资产。

## 3. 实验标准

基线：原始 `../checkpoint/last.pt`，SHA256
`7ceea62dfe159baab6236e41e004295380408afc5397542c7b93d98553682ce2`。
stage-1 顶层 README 会被后续权重实验覆写，不能据其名称识别 W000。

- interpreter：`../yolo1/bin/python`，Torch 2.1.2+cu118，Ultralytics 8.4.48。
- 与 stage-1 一致的 `[608,928]` envelope、`rect=True`、batch=1、FP32、
  `conf=.001`、`max_det=300`、`iou=.7`，不增强、不额外 NMS。
- auto stride padding 后每图实际 tensor shape 可不同，不能换固定矩形 padding。
- 类别 ID 和 checkpoint names 原样保持，包括 17=biaopai、18=solo_biaopai。
- 标注严格复用 stage-1 loader，在内存删除完全重复行，不改原标注。
- 匹配/AP 直接只读导入已固定的 stage-1 函数；
  IoU=0.50:0.05:0.95，另报 conf≥.2、IoU≥.5 的 micro P/R/F1，过滤后重新匹配。
- 四卡原始统计合并后全局算 AP，不平均单卡 AP。GPU 执行模型前向、IoU、统计、
  PCA/SVD 和线性求解；文件读取和 NumPy 匹配/AP 汇总在 CPU，和 stage-1 一致。

校准只使用已有 `splits/proposal.json` 的 research 2250 图，
development 8381 和 historical holdout 2725 不参与求解。
既有 split manifest 写明 proposal，本次复用其成员、验证互斥，不修改原分区；
历史 holdout 已被过去实验评价，不能称为全新盲测。
全量 13356 图含校准 research，因此仅作同口径汇总；分开报告 development/holdout 才能
看出权重编辑向未参与本次求解数据的迁移。使用 dev128 进行入口自检和固定配置观察，
不能把 dev128 当完全未被选择过程使用的测试集。

## 4. 论文结果的适用边界

论文 COCO YOLO26l：Official AP50–95=54.35，Pure IR=54.37，含门控 IR=54.51，
提升分别为 0.02、0.16 个百分点；不是所有设置都有大幅提升。
不能把 COCO 数字直接当本地道路场景收益，也不能把 repair/OOD/TTA 结果混为纯权重收益。
Appendix B.1 排除 3000 选择图，B.3 又写统计覆盖 118287 全训练图，描述有歧义；
这里仅记录复现信息不足，不断言原作者实际泄漏。
论文和附录也有 OOD 下降、单模型预算非单调的例子，不能泛化“必然改善”。
正式结果见后续本地实测报告；本文仅记录方法和实现，不把自检当实验结论。
