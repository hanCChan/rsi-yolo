# IR-ODWSP 本地固定默认值实验

全量完成状态：6/6 个固定方法。全部完成。

## 结论与实际指标

数字均为百分数；差值均为百分点。P/R/F1 为 conf≥0.2、IoU≥0.5 的 micro 指标。
W000 采用已完成 stage-1 原始权重运行；本入口先做 128 图一致性核验，不重复全量基线。

| 方法 | 分区 | 图数 | AP50 | AP50–95 | ΔAP50–95 | P | R | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| W000（stage-1） | evaluated | 13356 | 82.2086 | 59.5529 | 0 | 74.9549 | 86.2844 | 80.2216 |
| wsp_upstream | evaluated | 13356 | 0.0000 | 0.0000 | -59.5529 | 0.0000 | 0.0000 | 0.0000 |
| wsp_global | evaluated | 13356 | 61.3482 | 47.3586 | -12.1944 | 0.7824 | 71.3054 | 1.5478 |
| shipped_gate_only | evaluated | 13356 | 82.1214 | 59.6085 | +0.0556 | 75.1019 | 86.2060 | 80.2718 |
| wsp_upstream_shipped_gate | evaluated | 13356 | 31.4355 | 23.8871 | -35.6658 | 1.0395 | 96.0276 | 2.0568 |
| paper_gate_only | evaluated | 13356 | 82.1707 | 59.6543 | +0.1014 | 75.1841 | 86.1392 | 80.2897 |
| wsp_global_paper_gate | evaluated | 13356 | 78.2689 | 57.6688 | -1.8841 | 6.7326 | 87.2297 | 12.5003 |
| W000（stage-1） | development | 8381 | 83.0455 | 60.3751 | 0 | 75.2336 | 86.7163 | 80.5679 |
| wsp_upstream | development | 8381 | 0.0000 | 0.0000 | -60.3751 | 0.0000 | 0.0000 | 0.0000 |
| wsp_global | development | 8381 | 62.0211 | 47.8654 | -12.5097 | 0.7985 | 72.1985 | 1.5796 |
| shipped_gate_only | development | 8381 | 83.0241 | 60.4248 | +0.0497 | 75.3550 | 86.6141 | 80.5932 |
| wsp_upstream_shipped_gate | development | 8381 | 31.5448 | 23.9609 | -36.4142 | 1.0481 | 96.2208 | 2.0736 |
| paper_gate_only | development | 8381 | 83.0796 | 60.4643 | +0.0892 | 75.4424 | 86.5520 | 80.6163 |
| wsp_global_paper_gate | development | 8381 | 79.2706 | 58.4730 | -1.9021 | 6.8096 | 87.6401 | 12.6372 |
| W000（stage-1） | holdout | 2725 | 79.3212 | 58.2184 | 0 | 74.7555 | 84.1508 | 79.1754 |
| wsp_upstream | holdout | 2725 | 0.0000 | 0.0000 | -58.2184 | 0.0000 | 0.0000 | 0.0000 |
| wsp_global | holdout | 2725 | 60.4607 | 47.2170 | -11.0014 | 0.7637 | 68.6687 | 1.5106 |
| shipped_gate_only | holdout | 2725 | 79.3029 | 58.2415 | +0.0231 | 74.9504 | 84.0952 | 79.2599 |
| wsp_upstream_shipped_gate | holdout | 2725 | 30.3066 | 23.3634 | -34.8550 | 1.0451 | 95.0284 | 2.0675 |
| paper_gate_only | holdout | 2725 | 79.4187 | 58.3035 | +0.0851 | 75.0248 | 83.9951 | 79.2570 |
| wsp_global_paper_gate | holdout | 2725 | 74.9513 | 56.0604 | -2.1580 | 6.6250 | 85.2074 | 12.2942 |

## 类别变化（development，按 AP50–95 差值排序）

下表帮助识别平均数背后的受益/受损类别；不是显著性检验。

### wsp_upstream

| 类别 | GT | ΔAP50–95 | ΔTP@.2 | ΔFP@.2 | ΔFN@.2 |
|---|---:|---:|---:|---:|---:|
| 11:straight_or_right_turn | 3034 | -80.3183 | -2907 | +225999 | +2907 |
| 13:straight_or_left_or_right_turn | 5 | -78.4091 | -4 | -4 | +4 |
| 12:straight_or_left_turn | 846 | -77.7060 | -800 | +226291 | +800 |
| 16:vehicle_occlusion | 2720 | -30.2344 | -1701 | +225260 | +1701 |
| 18:solo_biaopai | 108 | -27.9324 | -79 | -136 | +79 |
| 0:other | 1176 | -10.2093 | -214 | +234482 | +214 |

### wsp_global

| 类别 | GT | ΔAP50–95 | ΔTP@.2 | ΔFP@.2 | ΔFN@.2 |
|---|---:|---:|---:|---:|---:|
| 9:u_turn_or_right_turn | 4 | -50.6929 | -2 | +0 | +2 |
| 16:vehicle_occlusion | 2720 | -30.2321 | -1109 | +2452428 | +1109 |
| 1:windshield_occlusion | 1509 | -18.5356 | -260 | -110 | +260 |
| 13:straight_or_left_or_right_turn | 5 | -6.9091 | +0 | -4 | +0 |
| 11:straight_or_right_turn | 3034 | -6.2652 | -231 | -271 | +231 |
| 12:straight_or_left_turn | 846 | -5.3769 | -58 | -88 | +58 |

### shipped_gate_only

| 类别 | GT | ΔAP50–95 | ΔTP@.2 | ΔFP@.2 | ΔFN@.2 |
|---|---:|---:|---:|---:|---:|
| 9:u_turn_or_right_turn | 4 | -0.3500 | +0 | +0 | +0 |
| 0:other | 1176 | -0.0599 | -2 | -5 | +2 |
| 16:vehicle_occlusion | 2720 | -0.0276 | -10 | -10 | +10 |
| 3:right_turn | 2332 | +0.1485 | -1 | -1 | +1 |
| 12:straight_or_left_turn | 846 | +0.1568 | +0 | +1 | +0 |
| 7:left_or_right_turn | 63 | +0.2606 | +1 | +0 | -1 |

### wsp_upstream_shipped_gate

| 类别 | GT | ΔAP50–95 | ΔTP@.2 | ΔFP@.2 | ΔFN@.2 |
|---|---:|---:|---:|---:|---:|
| 11:straight_or_right_turn | 3034 | -64.8880 | +114 | +246076 | -114 |
| 6:left_turn | 2449 | -61.1289 | +117 | +256139 | -117 |
| 10:straight | 10662 | -60.9364 | +473 | +586873 | -473 |
| 7:left_or_right_turn | 63 | -7.1010 | -2 | +1373 | +2 |
| 0:other | 1176 | -6.9547 | +614 | +309197 | -614 |
| 13:straight_or_left_or_right_turn | 5 | -6.9091 | +0 | -3 | +0 |

### paper_gate_only

| 类别 | GT | ΔAP50–95 | ΔTP@.2 | ΔFP@.2 | ΔFN@.2 |
|---|---:|---:|---:|---:|---:|
| 0:other | 1176 | -0.1082 | -8 | -8 | +8 |
| 1:windshield_occlusion | 1509 | -0.0551 | -14 | -7 | +14 |
| 9:u_turn_or_right_turn | 4 | +0.0000 | +0 | +0 | +0 |
| 7:left_or_right_turn | 63 | +0.1908 | +0 | +0 | +0 |
| 15:straight_or_u_turn | 188 | +0.2353 | +1 | +1 | -1 |
| 4:forward_left_arrow | 317 | +0.2581 | -1 | -1 | +1 |

### wsp_global_paper_gate

| 类别 | GT | ΔAP50–95 | ΔTP@.2 | ΔFP@.2 | ΔFN@.2 |
|---|---:|---:|---:|---:|---:|
| 16:vehicle_occlusion | 2720 | -29.5830 | +137 | +320783 | -137 |
| 2:forward_right_arrow | 152 | -0.8410 | +0 | +6 | +0 |
| 15:straight_or_u_turn | 188 | -0.6912 | +1 | +1 | -1 |
| 13:straight_or_left_or_right_turn | 5 | +0.0000 | +0 | +1 | +0 |
| 18:solo_biaopai | 108 | +0.1901 | -1 | -1 | +1 |
| 0:other | 1176 | +0.5179 | +54 | +113 | -54 |

## 解释边界

- `wsp_upstream`：保留发布代码的逐尺度赢家规则，仅适配 20 类 checkpoint、数据和 stage-1 预处理。
- `wsp_global`：正文全尺度唯一赢家，并恢复被后续同类 GT 屏蔽的赢家 mask；是明确披露的修正版。
- `shipped_gate_only`：W000 加代码默认框/分数门控，含 beta_box=.30；不是纯分类编辑。
- `wsp_upstream_shipped_gate`：最接近代码默认校准后评估路径。
- `paper_gate_only` / `wsp_global_paper_gate`：按式(10)实现的跨候选碰撞/3×3 峰值 logits 门控。
- 固定 η=.20、λ=2800、quality γ=.85、PCA rank=64；没有调参搜索，没有选择或丢弃差结果。
- 只做分类 readout 的 PCA+Procrustes 校准；未应用 AdaNorm/DCT/BoxAffine/JS。
- 原生分类折叠不改网络参数量和拓扑；门控保留 o2m，增加实际运算，不宣称零耗时。
- 全量 evaluated 含 research 2250 校准图；development/holdout 不参与本次权重求解。
- 历史 holdout 已在过往实验评价，不是全新盲测；本实验固定配置，没有用其结果调参。
- 同机其他任务占用 GPU，运行时间只代表此次共享负载，不是论文独占 GPU 的延迟 benchmark。

## 可复现性与产物

- 原权重 SHA256：`7ceea62dfe159baab6236e41e004295380408afc5397542c7b93d98553682ce2`。
- 冻结指标实现 SHA256：`1a5834232c08221dc4e73af1308c66f4d8d1a038efe4cf2ead563b5416635432`。
- 完整数据指纹：`b03e29e82aa7cb3085251624a0f780d0efc35759f851aa392b9557ed54d732de`，和原始 stage-1 比较。
- `PAPER_NOTES.md`：完整论文/代码差异和本次适配范围。
- `run_wsp.py`：采集、闭式求解、门控、四卡评估与按分区汇总。
- `test_local_wsp.py`：GPU 数学一致性/赢家/预处理/门控回归测试。
- `runs/calibration_research2250`：四卡足够统计、样本清单、赢家统计和日志。
- `runs/overlays_research2250`：原生六张量权重 overlay 及折叠误差和编辑范数。
- `runs/fixed_default_suite/<scope>/<variant>`：全部逐图低阈值预测、原始匹配统计和分区指标。
- `experiment.py`：固定实验顺序；成功完成的步骤可恢复，不覆盖已完成结果。
- `runs/fixed_default_suite/summary.json`：机器可读汇总；包含成功或失败状态。

## 执行示例

```bash
bash "/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/fuxian/run_local.sh" collect --out "/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/fuxian/runs/calibration_research2250"
env -u LD_LIBRARY_PATH -u LD_PRELOAD -u PYTHONPATH "/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/yolo1/bin/python" -I -B -u "/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/fuxian/experiment.py"
```

默认版 overlay 直接用于 `run_local.sh eval --overlay ... --gate none`；门控选 `--gate shipped` 或 `--gate paper`。全部输出仅位于 fuxian。
