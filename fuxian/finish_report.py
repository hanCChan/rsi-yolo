"""Summarize actual completed primary and diagnostic experiments."""
from pathlib import Path
import json
import sys
sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent

BASELINE_RUNS = {
    "evaluated": "20261202_190950_670359",
    "development": "20261203_182029_667469",
    "holdout": "20261203_182742_972003",
}
EXTRAS = {
    "IR-global η=.08 λ=4200": "global_full13356",
    "IR-global保守+论文门控": "global_paper_gate_full13356",
    "OD-WSP原空间保守消融": "native_control_full13356",
}


def main():
    baseline = {scope: json.loads((BASE.parent / "stage-1/runs" / run / "metrics.json").read_text())
                for scope, run in BASELINE_RUNS.items()}
    suite = json.loads((BASE / "runs/fixed_default_suite/summary.json").read_text())
    if suite["status"] != "completed":
        raise RuntimeError("Wait until all six fixed-default full evaluations complete")
    results = {name: suite["results"][f"val_coco_part_4/{name}"] for name, _, _ in suite["fixed_variants"]}
    extras = {}
    for name, directory in EXTRAS.items():
        out = BASE / "runs/paper_conservative" / directory
        if (out / "metrics.json").is_file() and (out / "run.json").is_file():
            extras[name] = json.loads((out / "metrics.json").read_text())
    if "IR-global η=.08 λ=4200" not in extras:
        raise RuntimeError("Conservative pure WSP full evaluation is required")
    results.update(extras)
    lines = ["# IR-ODWSP 实验最终汇总", "",
             "所有下表均是完成推理后的实测值；P/R/F1 是 stage-1 conf≥.2 的 micro 指标。",
             "原始基线入口在128图上与 stage-1 完全一致；没有重跑或替换全量原始基线。", ""]
    pure = extras["IR-global η=.08 λ=4200"]
    bd, pd = baseline["development"], pure["development"]
    bh, ph = baseline["holdout"], pure["holdout"]
    lines += ["## 主要结论", "",
              "- 发布代码默认校准无法直接稳定迁移到本地模型：逐尺度强选低概率正赢家，默认权重编辑出现分数饱和。",
              f"- 按论文全尺度赢家规则 + 论文网格保守参数（η=.08、λ=4200），"
              f"开发集 AP50–95 变化 {(pd['map50_95']-bd['map50_95'])*100:+.4f} 个百分点，"
              f"F1 变化 {(pd['fixed_confidence']['f1_micro']-bd['fixed_confidence']['f1_micro'])*100:+.4f} 个百分点；"
              f"历史 holdout AP50–95 变化 {(ph['map50_95']-bh['map50_95'])*100:+.4f} 个百分点，"
              f"F1 变化 {(ph['fixed_confidence']['f1_micro']-bh['fixed_confidence']['f1_micro'])*100:+.4f} 个百分点。",
              "- 追加保守配置来自机制诊断和 dev128 观察，不是预注册固定默认六对照的一部分；没有使用 holdout 选参数。",
              "- 不能由单次、单 checkpoint 的微小增益宣称统计显著或完整复现论文全部方法。"]
    paper_gate_key = "paper_gate_only"
    if paper_gate_key in results and "IR-global保守+论文门控" in extras:
        lines += ["", "### 权重编辑与门控的贡献分离", "",
                  "| 分区 | 保守IR+论文门控 相对 仅论文门控 的 ΔAP50–95(pp) | ΔF1(pp) |",
                  "|---|---:|---:|"]
        for scope in BASELINE_RUNS:
            combination = extras["IR-global保守+论文门控"][scope]
            only_gate = results[paper_gate_key][scope]
            da = (combination["map50_95"] - only_gate["map50_95"]) * 100
            df = (combination["fixed_confidence"]["f1_micro"] -
                  only_gate["fixed_confidence"]["f1_micro"]) * 100
            lines.append(f"| {scope} | {da:+.4f} | {df:+.4f} |")
        lines += ["", "组合相对门控-only的额外AP收益很小，并不带来一致F1改善。"
                  "当前不建议用默认校准权重替换W000；若继续研究，应保留门控-only作为必要对照，"
                  "以未接触的数据和明确的业务指标验证，而非只追求单个AP数值。"]
    for scope, title in (("evaluated", "全量13356（包含校准图）"),
                         ("development", "开发集8381（不参与权重求解）"),
                         ("holdout", "历史holdout2725（不参与本次求解/选参）")):
        b = baseline[scope]
        f = b["fixed_confidence"]
        lines += ["", f"## {title}", "",
                  "| 方法 | AP50 | AP50–95 | ΔAP50–95(pp) | P | R | F1 | TP/FP/FN |",
                  "|---|---:|---:|---:|---:|---:|---:|---|",
                  f"| W000 | {b['map50']*100:.4f} | {b['map50_95']*100:.4f} | 0 | "
                  f"{f['precision_micro']*100:.4f} | {f['recall_micro']*100:.4f} | {f['f1_micro']*100:.4f} | "
                  f"{f['tp']}/{f['fp']}/{f['fn']} |"]
        for name, values in results.items():
            m = values[scope]
            f = m["fixed_confidence"]
            lines.append(f"| {name} | {m['map50']*100:.4f} | {m['map50_95']*100:.4f} | "
                         f"{(m['map50_95']-b['map50_95'])*100:+.4f} | {f['precision_micro']*100:.4f} | "
                         f"{f['recall_micro']*100:.4f} | {f['f1_micro']*100:.4f} | "
                         f"{f['tp']}/{f['fp']}/{f['fn']} |")
    lines += ["", "## 失败机制证据", "",
              "`runs/fixed_default_suite/update_diagnostics.json` 在64张 research 图的200个GT上记录：",
              "", "- 逐尺度赢家数量：200/200/137；全尺度唯一赢家分布：123/77/0。",
              "- 粗尺度逐尺度赢家137个全部概率<.001，p中位数1.92e-15，"
              "默认编辑后赢家logit增量中位数979.73，全部候选max概率饱和到1。",
              "- 全尺度规则消除了冗余粗尺度正例，粗尺度权重保持不变；"
              "但η=.20时细尺度背景概率仍被显著抬高，不能仅靠修正赢家规则保证稳定。",
              "- η=.08、λ=4200降低了更新幅度，在dev128恢复正常误报范围后才扩验证。",
              "- `OD-WSP原空间保守消融` 与保守IR使用完全相同的赢家、统计和η/λ，"
              "只移除PCA/Procrustes扩展，帮助判断扩展几何是否有额外贡献。未完成时不列入结果。",
              "", "## 适配范围与产物", "",
              "- 沿用 stage-1：原始 W000，20类，608×928 envelope/rect，batch1、FP32、"
              "conf=.001/max_det300；同一匹配、AP和固定阈值口径。四卡合并原始统计后全局算指标。",
              "- GPU运行前向、IoU、FP64统计、PCA/SVD与线性求解；CPU仅负责文件和既有匹配/AP汇总。",
              "- 校准仅2250 research；development/holdout互斥。全量含research，"
              "历史holdout已被以往实验评价，不是全新盲测。",
              "- 本次readout校准只改终端分类张量，不含AdaNorm/DCT/BoxAffine/JS、外部O365、"
              "TTA、TensorRT预算图；门控为单独推理算子，增加计算。",
              "- `shipped_gate` 包含代码默认辅助框融合，不是正文式(10)门控；名称已区分。",
              "- 所有上游源码、原始权重、stage-1、原数据只读；改动和产物全部位于fuxian。",
              "- 中断恢复仅复用完成分片，未完成分片保留interrupted预测文件再重跑，"
              "运行时间受其他GPU任务及恢复影响，不当作独占延迟benchmark。",
              "", "文件：", "",
              "- `PAPER_NOTES.md`：论文29页和代码细读。",
              "- `SELF_CHECK.md`：7项GPU测试、基线完全一致核验。",
              "- `RESULTS.md`：默认六对照全量/分类别结果。",
              "- `runs/fixed_default_suite/verification.json`：原生权重、源码、样本覆盖和AP复算核验。",
              "- `runs/overlays_paper_conservative/global_eta0.08_ridge4200_yolo.pt`：保守纯WSP原生权重。",
              "- `runs/overlays_paper_conservative/global_eta0.08_ridge4200.pt`：同权重六张量overlay。",
              "- `runs/paper_conservative/*/metrics.json`：保守配置与消融完整指标。",
              "- `run_local.sh`、`experiment.py`、`finish_report.py`：可复现入口。"]
    boot_path = BASE / "runs/f1_bootstrap.json"
    if boot_path.is_file():
        boot = json.loads(boot_path.read_text())
        lines += ["", "## 固定阈值 F1 的配对分组 bootstrap", "",
                  "按文件名前缀 before ra 聚合相邻图，GPU执行10,000次配对重采样。"
                  "下列95%区间仅针对固定配置的F1差值，不是AP显著性或多seed训练结果；"
                  "development含dev128选参暴露，历史holdout也不是全新盲测。",
                  "", "| 分区 | 方法 | ΔF1(pp) | 95%配对分组区间(pp) |",
                  "|---|---|---:|---|"]
        for scope, item in boot["scopes"].items():
            for name, value in item["candidates"].items():
                low, high = value["paired_group_bootstrap_95pct_ci_pp"]
                lines.append(f"| {scope} | {name} | {value['delta_f1_percentage_points']:+.4f} | "
                             f"[{low:+.4f}, {high:+.4f}] |")
    device_audit = BASE / "runs/matching_device_audit.json"
    if device_audit.is_file():
        audit = json.loads(device_audit.read_text())
        passed = all(item["images"] == 13356 and item["ap_match_differences"] == 0
                     and item["fixed_match_differences"] == 0 for item in audit.values())
        if not passed:
            raise RuntimeError("CPU vs actual GPU matching differs; resolve before final report")
        lines += ["", "## 匹配设备复核", "",
                  f"对{len(audit)}个完整方法的已保存13356张逐图预测，按历史stage-1的CPU IoU重算匹配，"
                  "与实际保存的GPU匹配逐元素比较：AP十个IoU阈值与固定conf匹配差异均为0。"
                  "没有重跑网络，结果见 `runs/matching_device_audit.json`。"]
    (BASE / "EXPERIMENT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    output = {"baseline": baseline, "results": results,
              "conservative_eta": .08, "conservative_ridge": 4200,
              "default_suite_status": suite["status"]}
    (BASE / "runs/combined_summary.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(f"Written {BASE / 'EXPERIMENT_REPORT.md'} ({len(results)} completed full methods)")


if __name__ == "__main__":
    main()
