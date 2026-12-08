# RSI-YOLO：Task-Driven Model Evolution

当前主线：全量缓存错误统计 → Astra 自主真实权重编辑 → fast/screen/full GPU评价 → 保留全量 P/R 更优的候选 → 更新错误库。

已冻结W000/8381开发数据，不重跑Stage1、不更改业务阈值、IoU和匹配器。已有完整服务端权重与W/D/K/P资产不随Git源码搬迁。旧多代理DM、RSI能力考试与对应Prompt从此分支删除，历史证据仍在原提交 7c24c27c08259978ceec6386f109b412a38c6696，共享工具原样移入 lab/asset_tools.py。历史机制回归与入口测试暂保留，避免破坏原可复现路径。

## 服务器执行

在原有 rsi-yolo 工作区使用已验证的完整 Stage1 缓存、checkpoint、数据和 runtime，合并源码改动，勿用GitHub的占位/截断数据覆盖服务器资产。先运行：

```bash
cd stage-2-base
../yolo1/bin/python -I -B -m unittest discover -s tests -p 'test_task_evolution.py'
../yolo1/bin/python -B -m lab.error_atlas
```

已有error-atlas有效时，主入口自动复用；上面的显式重建只读取缓存和报告、不执行GPU推理。按需运行既有 lab workspace、state layout 和 adapter tensor 回归测试。

实际付费运行必须由用户明确授权。本轮使用新的ID，示例（资源额度按实际授权调整；下面不是已发起的运行）：

```bash
../yolo1/bin/python -I -B -u run_traffic_twohour.py \
  --live --authorize-new-round --single-round traffic-task-16 \
  --inherit-from traffic-astra-15 --decisions 120 \
  --round-api-calls 120 --round-max-reserved-usd 240 \
  --max-seconds 7200 --closing-reserve 2400
```

默认 live 为任务驱动；离线历史验收或显式 --legacy-research 保留原机制入口。现有Astra Max、API账本、共享registry、显式候选版本和安全回滚机制不变。新工具 query_error_atlas、evaluate_candidate(scope=fast/screen/full) 和已有批量提交工具配合使用。512屏幕集固定且与Fast128不交叉；全部是开发集，不属于独立泛化。全量评价结果和新错误库位于 traffic-research/<round>/task-evolution/，champion.json 仅由全量 P/R 决定。若没有全量合格候选，W000仍是基线。自动收尾可对有潜力的候选做一次真实全量评价，不额外调用Astra。不会自动替换生产权重。

## 删除的跟踪文件

- .DS_Store
- stage-1/__pycache__/run_baseline.cpython-310.pyc
- stage-2-base/__pycache__/dm_rsi.cpython-310.pyc
- stage-2-base/__pycache__/rsi_cap.cpython-310.pyc
- stage-2-base/__pycache__/rsi_v1.cpython-310.pyc
- stage-2-base/__pycache__/run_traffic_continuous.cpython-310.pyc
- stage-2-base/__pycache__/run_traffic_twohour.cpython-310.pyc
- stage-2-base/dm_rsi.py
- stage-2-base/rsi_v1.py
- stage-2-base/rsi_cap.py
- stage-2-base/run_dm_rsi.sh
- stage-2-base/run_rsi_v1.sh
- stage-2-base/configs/dm_rsi.yaml
- stage-2-base/configs/rsi_v1.yaml
- stage-2-base/prompts/dm_critic.md
- stage-2-base/prompts/dm_data.md
- stage-2-base/prompts/dm_editor.md
- stage-2-base/prompts/dm_learning.md
- stage-2-base/prompts/dm_mechanism.md
- stage-2-base/prompts/dm_plan.md
- stage-2-base/prompts/rsi_research_system.md
- stage-2-base/prompts/rsi_select_parents.md
- stage-2-base/prompts/rsi_task.md
- stage-2-base/tests/test_dm_rsi_v2.py
- stage-2-base/tests/test_rsi_v1.py
- stage-2-base/tests/test_rsi_cap.py

## 验证边界

此分支是基于真实源码制作的改动，不是已经运行的真实GPU实验。GitHub快照缺少真实完整开发图像、标签、权重和部分运行资产；必须在原服务器执行后才能报告新P/R。
