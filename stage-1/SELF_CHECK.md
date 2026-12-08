# Stage-1 准备与自检记录

## 已做的工作

- 2026-12-02：创建 `run_stage1.sh` 和 `run_baseline.py`。仅准备命令，未启动四卡全量推理。
- 确认环境已移动到 `rsi-yolo/yolo1`；显式使用该目录的 Python，不依赖旧 `pip/yolo` 入口路径。
- CPU 成功加载 `checkpoint/last.pt`；模型任务为检测，20 类，权重 SHA-256：
  `7ceea62dfe159baab6236e41e004295380408afc5397542c7b93d98553682ce2`。
- 核对 `val_coco_part_4`：13,356 张图片，43,374 个去重后的真值框，
  638 张空标注图片，0 张缺失标注图片。34 张图各有一行完全重复标注；
  按 YOLO 默认规则仅在评估内存中去重，原标注不改。
- 生成四份互不重叠清单，每份 3,339 张。将原脚本 `[608,928]`、
  `rect=True`、报告阈值 `conf=0.2` 作为基线，另用 `conf=0.001` 的预测计算 AP。
- 当前 GPU 0/1/2/3 均为 A100 40 GB，准备时每卡显存约占用 31 GB、
  利用率 93%–98%。没有终止任何既有 GPU 任务。

## 测试结果

`test_baseline.py` 的六项 CPU 测试已通过：

1. 类别一致性、IoU 阈值与一对一匹配。
2. 固定置信度过滤后重新匹配，避免低分框占用真值。
3. 无预测、有真值和无真值类别的指标处理。
4. 完美匹配、无真值类别误报纳入全局 FP。
5. 标注格式/范围检查及完全重复行去重。
6. 选一张真实验证图片，在 CPU 以 `[96,96]` 完成原权重推理、预测写入、
   TP/置信度统计、真值计数和结果数量检查。

单图测试采用小尺寸且只在 CPU 执行，**不能作为正式指标**。
初版测试夹具的置信度/框顺序假设与 YOLO 匹配实现不一致，已修正测试夹具；
复验六项全部通过。

复验命令（不会使用 GPU）：

```bash
cd /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/stage-1
env -u PYTHONPATH -u LD_LIBRARY_PATH -u LD_PRELOAD CUDA_VISIBLE_DEVICES='' \
  ../yolo1/bin/python -I -B test_baseline.py
```

## 评估说明与边界

- 原脚本采用 `predict`，本次沿用其单类别/框推理输出；不把 `model.val`
  的 `multi_label=True` 当作相同口径。
- AP 用 Ultralytics 的 AP 积分实现与默认匹配规则，但不声称是包含
  crowd/area 等规则的完整 COCO 官方评测。
- 17/18 类在权重里是 `biaopai`/`solo_biaopai`；旧数据说明的名称可能过时，
  本次不凭名称自动改类别 ID。
- 14/19 类在该验证集没有真值，不纳入 mAP 类别均值；固定阈值误报仍计入全局 FP。
- 默认 `batch=1`、FP32。更改 batch 或 FP16 后应按新配置单独比较。
- 各 GPU 的匹配统计会全局拼接后统一算 AP，不能简单平均四张卡各自的 mAP。
- 数据清单指纹覆盖相对图片名、图片字节大小和标注全文，不是所有图片像素的完整哈希。
- 最终指标由完整四卡运行成功后生成；当前 `README.md` 仅有预检查结果。
- 所有运行产物存放在 `stage-1/runs/<时间戳>/`，不会覆盖原数据或原始权重。
- 运行锁阻止重复启动 Stage-1 四卡任务；运行失败或 Ctrl+C 只终止本脚本启动的子进程。
