# 本地 GPU 自检

已执行，不是待办：

- `test_local_wsp.py`：7/7 GPU 测试通过（2026-12-07，30.8 秒）。
  覆盖同类重叠 GT 赢家被屏蔽的代码缺陷及修正、同目标统计与 upstream 完全一致、
  分片统计可加性、PCA 扩展/闭式求解/折叠、反向传播禁用、预处理 tensor 一致、
  shipped 门控与原包装器公式一致、paper 门控与稠密式(10)一致。
- 修正融合顺序后，`runs/parity_w000_128_cpu_fuse/metrics.json`
  与历史 stage-1 dev128 完全一致：
  AP50=0.77000788347828，AP50–95=0.5709195450056692；
  TP/FP/FN=360/121/69，micro F1=0.7912087912087912。
- 初次 GPU 融合版 AP 漂移：
  AP50=0.7700851686305545，AP50–95=0.5709820958706419。
  原因是 CPU vs GPU Conv+BN 融合的舍入不同；正式评估改为
  原始 CPU 模型融合后再移至 CUDA，与 stage-1 一致。
  保留 `runs/parity_w000_128`，不能将其当正式基线。
- 初次单进程测试遇到环境 `LD_LIBRARY_PATH` 污染而出现 cuDNN `GET` 错误。
  清除 `LD_LIBRARY_PATH/LD_PRELOAD/PYTHONPATH` 后全部通过；
  四卡子进程本来就清除这些变量，`run_local.sh` 也统一清理。
- 8 图 smoke calibration 已跑通；观察到每尺度各选赢家，而全局仅一个赢家。
  这只是实现诊断，不代表 AP 收益。
- 同一组校准统计下已增加 `--native-readout` 消融：与 IR 使用相同 targets/H/g/η/λ，
  仅移除 PCA 和 Procrustes 分支。默认完整 IR 路径不受影响。
- 全量分区汇总按对应独立分区的四卡排序重排逐图统计，避免仅因置信度相等的
  不稳定排序产生 AP 差异；固定 P/R/F1 同时复用过滤后匹配规则。
- 恢复运行会校验完成分片图像清单并直接复用，未完成预测移为
  `predictions_*.interrupted_*.jsonl` 后重跑该分片；失败日志和原有结果保留。

复现：

```bash
env -u LD_LIBRARY_PATH -u LD_PRELOAD -u PYTHONPATH \
  /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/yolo1/bin/python -I -B -u \
  /root/paddlejob/workspace/env_run/hanchengcheng/rsi-yolo/fuxian/test_local_wsp.py
```

实际数据集效果必须以正式 `RESULTS.md` 和对应成功完成的指标文件为准。
