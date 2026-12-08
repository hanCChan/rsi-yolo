# IR-ODWSP：本地道路数据集实验

本目录保留原始论文和 ZIP，配套源码解包到 `ODWSP-main/`，上游源码未修改。
所有新增脚本、运行缓存、权重和报告仅写入 `fuxian`；
原始 `checkpoint/last.pt`、数据集及 stage-1 均只读。

先读：

- `PAPER_NOTES.md`：29 页论文及核心实现的细读、论文/发布代码差异和实验边界。
- `SELF_CHECK.md`：已实际执行的 GPU 自检和 stage-1 128 图完全一致性核验。
- `RESULTS.md`：正式全量结果（由实验逐项更新，需看完成状态）。
- `EXPERIMENT_REPORT.md`：包含默认对照、保守参数及同目标原空间消融的最终结论。
- `runs/fixed_default_suite/summary.json`：机器可读状态、全部已完成方法指标。

实验固定使用原始 W000、20 类、stage-1 `[608,928]` rect batch1 FP32 标准。
仅在 research2250 上做无反向传播分类校准，development8381 / historical holdout2725
不参与本次求解；全量13356包含校准图，因此单独报告分区。
没有调用 LLM/API，没有下载外部权重，没有进行训练或收费搜索。

机制诊断后的追加：论文网格保守参数 η=.08、λ=4200（全尺度赢家），
以及同目标同参数的原空间 OD-WSP 消融；都与默认六对照分开，未用历史holdout选参。

六个固定对照（η=.20，ridge=2800）：

1. `wsp_upstream`：发布代码逐尺度赢家 + PCA/Procrustes 分类编辑。
2. `wsp_global`：论文跨尺度唯一赢家 + 同类赢家 mask 修正。
3. `shipped_gate_only`：代码默认门控，含辅助框融合。
4. `wsp_upstream_shipped_gate`：最接近发布代码默认校准/验证路径。
5. `paper_gate_only`：论文式(10)的碰撞/峰值 logits 门控。
6. `wsp_global_paper_gate`：论文赢家规则分类编辑 + 论文门控。

默认配置迁移实验不是论文全部算子/LOSO/部署预算的完整复现；
纯权重与门控的收益、计算开销分别解释，不宣称门控零 FLOPs。
已有历史 stage-1 基线直接复用，入口在128图上验证一致，不重复原始全量基线。

## 运行

```bash
bash /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/fuxian/run_local.sh collect \
  --out /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/fuxian/runs/calibration_research2250

env -u LD_LIBRARY_PATH -u LD_PRELOAD -u PYTHONPATH \
  /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/yolo1/bin/python -I -B -u \
  /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/fuxian/experiment.py
```

两条命令依次运行，第二条需要第一条完整结束。单独执行评估：

```bash
bash /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/fuxian/run_local.sh eval \
  --scope val_coco_part_4 \
  --overlay /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/fuxian/runs/overlays_research2250/upstream_eta0.2_ridge2800.pt \
  --gate none \
  --out /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/fuxian/runs/my_recheck
```

`*_eta0.2_ridge2800.pt` 为可验证的六张量 overlay；
同目录 `*_eta0.2_ridge2800_yolo.pt` 为可直接通过 Ultralytics `YOLO(path)` 加载的原生权重，
仅用于纯分类编辑；门控是另加推理算子，不嵌入原生 checkpoint。
`experiment.py` 可重用已成功完成的步骤，不会将失败/半成品当完整结果。
