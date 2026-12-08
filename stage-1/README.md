# Stage-1 原始权重四卡基线推理与指标报告

- 状态：**全量推理与评估成功完成**
- 更新：2026-12-04T19:54:23+08:00
- 本次运行目录：`/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-1/runs/20261204_195019_418993`

## 目标与输入

- 只使用原始权重推理，不训练、不微调、不更换权重。
- 权重：`/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-2-base/dm-rsi/exports/W011-72983146103f74fe.pt`
- 权重 SHA-256：`129754f200d23f26a6b916d86199492519570f0fe34ae91e11a0d42b4cbbdc01`
- 图片：`/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/datasets/images/val_coco_part_4`
- 标注：`/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/datasets/labels/val_coco_part_4`
- 图片数：13356；真值框：43374；空标注图：638。
- 内存中去掉完全重复的标注行：34 行，涉及 34 张图；与 YOLO 默认规则一致，原标注文件未修改。
- 缺失标注：0（允许按背景处理：False）。
- 数据清单指纹：`b03e29e82aa7cb3085251624a0f780d0efc35759f851aa392b9557ed54d732de`（文件名、图片大小及标注内容，不含图片像素哈希）。

## 实际配置与评估口径

- Python：`/root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-2-base/../yolo1/bin/python`；Ultralytics 8.4.48；Torch 2.1.2+cu118。
- 四个独立进程，物理 GPU：['0', '1', '2', '3']；每卡 batch=1；FP16=False。
- imgsz=[608, 928]，rect=True，NMS IoU=0.7，max_det=300。
- AP 预测最低置信度：0.001；另报告 conf≥0.2、匹配 IoU≥0.5 的微平均 P/R/F1。
- mAP 为本地 Ultralytics AP 实现，IoU=0.50:0.05:0.95、101 点插值；只平均有真值的类别，不等同完整 COCO 官方 AP（不含 crowd/area 等规则）。
- 类别相同且 IoU 达标才能匹配，采用 Ultralytics 默认一对一贪心匹配。合并四卡原始 TP/置信度/类别统计后全局算 AP，不平均四卡 mAP。
- 固定置信度的 P/R/F1 在过滤低分框后重新一对一匹配，避免低分框占用真值导致高分框被错算成误报；标注框按原归一化数值还原，不隐式修正。
- 采用 predict 的单类别/框输出与原脚本相同；不启用 validator 的 multi_label=True。P/R 的 best-F1 口径与固定 conf 口径分开。
- 类别名称采用 checkpoint 的 model.names；17=biaopai、18=solo_biaopai。旧 datasets/readme.txt 的这两类描述可能过时，名称差异不自动重映射类别 ID。
- batch=1 最接近原脚本逐图、rect=True 的预处理；调大 batch 遇到不同图片形状可能改用统一 padding，需记录并谨慎比较。
- 所有配置、预测、日志、统计与报告写到 stage-1；输入数据/标注/权重保持只读。

## 做了什么 / 运行记录

- 2026-12-04T19:50:19+08:00 CPU 加载原权重、核对类别、审计图片/标注并计算指纹；未训练。
- 2026-12-04T19:50:19+08:00 按 YOLO 默认规则在内存去掉 34 行完全重复标注，原始标注不变。
- 2026-12-04T19:50:19+08:00 分为四份，数量为 [3339, 3339, 3339, 3339]，无重复或遗漏。
- 2026-12-04T19:50:26+08:00 启动四个 GPU 进程，PID 为 [160812, 160813, 160814, 160815]；未干预其他任务。
- 2026-12-04T19:54:23+08:00 四卡全部成功结束；复核权重/标注指纹和每卡处理清单。
- 2026-12-04T19:54:23+08:00 合并全量检测统计并计算总体/分类别指标，耗时 244.3 秒。

## 最终指标

| 指标 | 结果 |
|---|---:|
| mAP@0.5 | 82.84% |
| mAP@0.5:0.95 | 54.13% |
| P（类别宏平均，best-F1） | 77.23% |
| R（类别宏平均，best-F1） | 77.60% |
| F1（类别宏平均，best-F1） | 75.35% |
| P（conf≥0.2，微平均） | 75.49% |
| R（conf≥0.2，微平均） | 86.87% |
| F1（conf≥0.2，微平均） | 80.78% |
| TP / FP / FN（固定阈值） | 37678 / 12231 / 5696 |
| 实际评估图片 | 13356 |
| 推理与评估总耗时 | 244.3 秒 |

### 分类别结果

| ID | 类别（权重名称） | 真值框 | AP50 | AP50-95 | P@固定阈值 | R@固定阈值 | F1@固定阈值 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | other | 1883 | 22.13% | 9.25% | 44.32% | 16.99% | 24.57% |
| 1 | windshield_occlusion | 2599 | 80.63% | 56.32% | 78.28% | 72.10% | 75.07% |
| 2 | forward_right_arrow | 281 | 80.32% | 44.81% | 67.57% | 80.07% | 73.29% |
| 3 | right_turn | 3633 | 95.37% | 64.57% | 80.80% | 95.35% | 87.47% |
| 4 | forward_left_arrow | 504 | 80.73% | 44.31% | 63.81% | 84.33% | 72.65% |
| 5 | left_u_turn | 493 | 91.93% | 62.50% | 69.79% | 92.29% | 79.48% |
| 6 | left_turn | 3836 | 95.00% | 64.02% | 77.27% | 95.07% | 85.25% |
| 7 | left_or_right_turn | 96 | 89.97% | 64.63% | 83.67% | 85.42% | 84.54% |
| 8 | left_turn_or_u_turn | 919 | 96.11% | 69.48% | 83.29% | 95.97% | 89.18% |
| 9 | u_turn_or_right_turn | 6 | 88.24% | 55.89% | 100.00% | 66.67% | 80.00% |
| 10 | straight | 16886 | 94.53% | 61.82% | 76.17% | 95.23% | 84.64% |
| 11 | straight_or_right_turn | 4701 | 96.77% | 69.33% | 84.39% | 96.51% | 90.05% |
| 12 | straight_or_left_turn | 1315 | 94.94% | 69.34% | 81.97% | 94.75% | 87.90% |
| 13 | straight_or_left_or_right_turn | 7 | 76.44% | 66.55% | 38.46% | 71.43% | 50.00% |
| 14 | straight_or_left_turn_or_u_turn | 0 | N/A | N/A | 0.00% | N/A | N/A |
| 15 | straight_or_u_turn | 252 | 94.11% | 67.82% | 85.29% | 92.06% | 88.55% |
| 16 | vehicle_occlusion | 4377 | 62.25% | 27.99% | 60.23% | 63.22% | 61.69% |
| 17 | biaopai | 1359 | 93.26% | 50.78% | 75.47% | 93.97% | 83.71% |
| 18 | solo_biaopai | 227 | 58.42% | 24.94% | 39.29% | 68.72% | 50.00% |
| 19 | u_turn | 0 | N/A | N/A | 0.00% | N/A | N/A |

无真值类别的 AP/Recall 标为 N/A，其误报仍计入固定阈值的全局 FP。

## 产物与查看方法

- `config.json`：输入指纹、参数、软件版本和启动命令。
- `shards/shard_*.json`：四份互不重叠的图片清单。
- `logs/gpu_*.log`、`shards/gpu_*/progress.json`：每卡日志和进度。
- `shards/gpu_*/predictions.jsonl`：原始像素 xywh 检测，conf 达到报告阈值的结果；未四舍五入。
- `shards/gpu_*/stats.npz`：低阈值 AP 匹配统计，不含图片像素。
- `predictions.jsonl`、`metrics.json`、`per_class.csv`：全量合并预测和最终指标，只有成功完成才生成。
- `README.md`：本次过程和指标快照；stage-1/README.md 同时更新为最近一次运行报告。
- `test_baseline.py`：CPU 单图和指标边界自检，不代表正式全量指标。
- 已做 CPU 单图与匹配/去重/空预测/全局误报等测试；具体测试结论见 `SELF_CHECK.md`。

## 复现命令

```bash
cd /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-1
bash run_stage1.sh
```

当前四张卡已有其他高负载任务；本脚本不会终止或清理他人进程。显存不足时减小 batch（默认已为 1）或等待空闲后再执行。
