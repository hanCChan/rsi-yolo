"""Run the fixed, preregistered local experiment after GPU calibration completes."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import run_wsp as r

PYTHON = str(r.ROOT / "yolo1/bin/python")
CAL = BASE / "runs/calibration_research2250"
OVERLAYS = BASE / "runs/overlays_research2250"
SUITE = BASE / "runs/fixed_default_suite"
VARIANTS = [
    ("wsp_upstream", "upstream", "none"),
    ("wsp_global", "global", "none"),
    ("shipped_gate_only", None, "shipped"),
    ("wsp_upstream_shipped_gate", "upstream", "shipped"),
    ("paper_gate_only", None, "paper"),
    ("wsp_global_paper_gate", "global", "paper"),
]
HISTORICAL = {
    "evaluated": "20261202_190950_670359",
    "development": "20261203_182029_667469",
    "holdout": "20261203_182742_972003",
}


def launch(arguments, log):
    env = dict(os.environ)
    for key in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH"):
        env.pop(key, None)
    cmd = [PYTHON, "-I", "-B", "-u", str(BASE / "run_wsp.py")] + arguments
    print("RUN " + " ".join(cmd), flush=True)
    with log.open("a") as stream:
        subprocess.run(cmd, cwd=BASE, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def make_report(results, references, audit):
    rows = [
        "# IR-ODWSP 本地固定默认值实验", "",
        f"全量完成状态：{len(results)}/{len(VARIANTS)} 个固定方法。"
        + ("全部完成。" if len(results) == len(VARIANTS) else "当前为部分结果，实验仍在继续。"), "",
        "## 结论与实际指标", "",
        "数字均为百分数；差值均为百分点。P/R/F1 为 conf≥0.2、IoU≥0.5 的 micro 指标。",
        "W000 采用已完成 stage-1 原始权重运行；本入口先做 128 图一致性核验，不重复全量基线。",
        "", "| 方法 | 分区 | 图数 | AP50 | AP50–95 | ΔAP50–95 | P | R | F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scope, baseline in references.items():
        f = baseline["fixed_confidence"]
        rows.append(f"| W000（stage-1） | {scope} | {baseline['images']} | {baseline['map50']*100:.4f} | "
                    f"{baseline['map50_95']*100:.4f} | 0 | {f['precision_micro']*100:.4f} | "
                    f"{f['recall_micro']*100:.4f} | {f['f1_micro']*100:.4f} |")
        for name, metrics in results.items():
            if scope not in metrics:
                continue
            m = metrics[scope]
            f = m["fixed_confidence"]
            rows.append(f"| {name} | {scope} | {m['images']} | {m['map50']*100:.4f} | "
                        f"{m['map50_95']*100:.4f} | {(m['map50_95']-baseline['map50_95'])*100:+.4f} | "
                        f"{f['precision_micro']*100:.4f} | {f['recall_micro']*100:.4f} | {f['f1_micro']*100:.4f} |")
    rows += ["", "## 类别变化（development，按 AP50–95 差值排序）", "",
             "下表帮助识别平均数背后的受益/受损类别；不是显著性检验。"]
    base_classes = references["development"]["per_class"]
    for name, metrics in results.items():
        rows += ["", f"### {name}", "",
                 "| 类别 | GT | ΔAP50–95 | ΔTP@.2 | ΔFP@.2 | ΔFN@.2 |",
                 "|---|---:|---:|---:|---:|---:|"]
        differences = []
        for b, c in zip(base_classes, metrics["development"]["per_class"]):
            if b["ap50_95"] is None or c["ap50_95"] is None:
                continue
            differences.append(((c["ap50_95"] - b["ap50_95"]) * 100, b, c))
        differences.sort(key=lambda x: x[0])
        extremes = differences[:3] + differences[-3:]
        for delta, b, c in extremes:
            rows.append(f"| {b['class_id']}:{b['class_name']} | {b['instances']} | {delta:+.4f} | "
                        f"{c['tp_fixed']-b['tp_fixed']:+d} | {c['fp_fixed']-b['fp_fixed']:+d} | "
                        f"{c['fn_fixed']-b['fn_fixed']:+d} |")
    rows += ["", "## 解释边界", "",
             "- `wsp_upstream`：保留发布代码的逐尺度赢家规则，仅适配 20 类 checkpoint、数据和 stage-1 预处理。",
             "- `wsp_global`：正文全尺度唯一赢家，并恢复被后续同类 GT 屏蔽的赢家 mask；是明确披露的修正版。",
             "- `shipped_gate_only`：W000 加代码默认框/分数门控，含 beta_box=.30；不是纯分类编辑。",
             "- `wsp_upstream_shipped_gate`：最接近代码默认校准后评估路径。",
             "- `paper_gate_only` / `wsp_global_paper_gate`：按式(10)实现的跨候选碰撞/3×3 峰值 logits 门控。",
             "- 固定 η=.20、λ=2800、quality γ=.85、PCA rank=64；没有调参搜索，没有选择或丢弃差结果。",
             "- 只做分类 readout 的 PCA+Procrustes 校准；未应用 AdaNorm/DCT/BoxAffine/JS。",
             "- 原生分类折叠不改网络参数量和拓扑；门控保留 o2m，增加实际运算，不宣称零耗时。",
             "- 全量 evaluated 含 research 2250 校准图；development/holdout 不参与本次权重求解。",
             "- 历史 holdout 已在过往实验评价，不是全新盲测；本实验固定配置，没有用其结果调参。",
             "- 同机其他任务占用 GPU，运行时间只代表此次共享负载，不是论文独占 GPU 的延迟 benchmark。",
             "", "## 可复现性与产物", "",
             f"- 原权重 SHA256：`{r.WEIGHTS_SHA}`。",
             f"- 冻结指标实现 SHA256：`{r.EVALUATOR_SHA}`。",
             f"- 完整数据指纹：`{audit['dataset_manifest_sha256']}`，和原始 stage-1 比较。",
             "- `PAPER_NOTES.md`：完整论文/代码差异和本次适配范围。",
             "- `run_wsp.py`：采集、闭式求解、门控、四卡评估与按分区汇总。",
             "- `test_local_wsp.py`：GPU 数学一致性/赢家/预处理/门控回归测试。",
             "- `runs/calibration_research2250`：四卡足够统计、样本清单、赢家统计和日志。",
             "- `runs/overlays_research2250`：原生六张量权重 overlay 及折叠误差和编辑范数。",
             "- `runs/fixed_default_suite/<scope>/<variant>`：全部逐图低阈值预测、原始匹配统计和分区指标。",
             "- `experiment.py`：固定实验顺序；成功完成的步骤可恢复，不覆盖已完成结果。",
             "- `runs/fixed_default_suite/summary.json`：机器可读汇总；包含成功或失败状态。",
             "", "## 执行示例", "", "```bash",
             f'bash "{BASE}/run_local.sh" collect --out "{CAL}"',
             f'env -u LD_LIBRARY_PATH -u LD_PRELOAD -u PYTHONPATH "{PYTHON}" -I -B -u "{BASE}/experiment.py"',
             "```", "",
             "默认版 overlay 直接用于 `run_local.sh eval --overlay ... --gate none`；"
             "门控选 `--gate shipped` 或 `--gate paper`。全部输出仅位于 fuxian。"]
    (BASE / "RESULTS.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    SUITE.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    summary = {"status": "running", "started_at": r.stage1.timestamp(), "fixed_variants": VARIANTS,
               "eta": .20, "ridge": 2800, "calibration_images": 2250, "results": {}}
    if (SUITE / "summary.json").is_file():
        previous = json.loads((SUITE / "summary.json").read_text())
        summary["started_at"] = previous["started_at"]
        summary["results"] = previous.get("results", {})
        summary["previous_attempts"] = previous.get("previous_attempts", []) + [
            {"status": previous["status"], "error": previous.get("error"),
             "stopped_at": previous.get("stopped_at"), "resumed_at": r.stage1.timestamp()}]
    r.dump(SUITE / "summary.json", summary)
    try:
        # Gate and baseline must pass before costly evaluations. Exact operating
        # point equality and AP tolerance protect against preprocessing/fusion drift.
        old = json.loads((r.ROOT / "stage-1/runs/20261203_181822_898956/metrics.json").read_text())
        parity = json.loads((BASE / "runs/parity_w000_128_cpu_fuse/metrics.json").read_text())["evaluated"]
        for metric in ("map50", "map50_95"):
            if abs(old[metric] - parity[metric]) > 1e-7:
                raise RuntimeError(f"Baseline parity failed: {metric} {old[metric]} != {parity[metric]}")
        if old["fixed_confidence"] != parity["fixed_confidence"]:
            raise RuntimeError("Baseline fixed operating point mismatch")
        packages = [r.torch.load(CAL / f"stats_{s}.pt", map_location="cpu", weights_only=True) for s in range(4)]
        calibrated = sum([p["names"] for p in packages], [])
        if set(calibrated) != set(r.splits()["research"]) or len(calibrated) != 2250:
            raise RuntimeError("Calibration must cover exactly the existing research2250")
        references = {k: json.loads((r.ROOT / "stage-1/runs" / v / "metrics.json").read_text())
                      for k, v in HISTORICAL.items()}
        names, audit = r.stage1.audit_inputs(r.ROOT / "datasets/images/val_coco_part_4",
                                            r.ROOT / "datasets/labels/val_coco_part_4",
                                            r.checked_model(device="cpu").names, False)
        if audit["dataset_manifest_sha256"] != references["evaluated"]["dataset_manifest_sha256"]:
            raise RuntimeError("Current data differs from historical W000 full evaluation")
        r.dump(SUITE / "input_audit.json", audit)
        r.dump(SUITE / "calibration_diagnostics.json", [p["diagnostics"] for p in packages])
        overlay_files = [OVERLAYS / f"{mode}_eta0.2_ridge2800.pt" for mode in ("upstream", "global")]
        if not all(p.is_file() for p in overlay_files):
            launch(["solve", "--stats", str(CAL), "--out", str(OVERLAYS)], SUITE / "solve.log")
        for scope in ("dev_128", "val_coco_part_4"):
            for variant, mode, gate in VARIANTS:
                out = SUITE / scope / variant
                if (out / "metrics.json").is_file() and (out / "run.json").is_file():
                    print(f"REUSE complete {scope}/{variant}", flush=True)
                else:
                    arguments = ["eval", "--out", str(out), "--scope", scope, "--gate", gate]
                    if mode:
                        arguments += ["--overlay", str(OVERLAYS / f"{mode}_eta0.2_ridge2800.pt")]
                    launch(arguments, SUITE / f"{scope}_{variant}.log")
                metrics = json.loads((out / "metrics.json").read_text())
                summary["results"][f"{scope}/{variant}"] = metrics
                summary["last_completed"] = f"{scope}/{variant}"
                r.dump(SUITE / "summary.json", summary)
                if scope == "val_coco_part_4":
                    completed = {name: summary["results"][f"{scope}/{name}"]
                                 for name, _, _ in VARIANTS if f"{scope}/{name}" in summary["results"]}
                    make_report(completed, references, audit)
        summary.update(status="completed", completed_at=r.stage1.timestamp(), wall_seconds=time.monotonic() - start)
    except BaseException as error:
        summary.update(status="failed", error=repr(error), stopped_at=r.stage1.timestamp())
        r.dump(SUITE / "summary.json", summary)
        raise
    r.dump(SUITE / "summary.json", summary)
    print(f"All fixed experiments completed: {BASE / 'RESULTS.md'}", flush=True)


if __name__ == "__main__":
    main()
