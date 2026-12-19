"""Build the required compute report from recorded timings. No model calls."""
import hashlib
import json
from accounting import LEDGER, MODEL, ROOT


def main():
    ledger = [json.loads(s) for s in LEDGER.read_text().splitlines()]
    for arm in ("off", "on", "full"):
        name = "maya-" + arm
        summary = json.loads((ROOT / "runs" / name / "summary.json").read_text())
        ledger.insert(0, dict(stage="eval", run=name, gpu=summary["gpu"], gpu_hours=summary["gpu_hours"],
                              calls=0, first_tokens=0, completed=True))
    official = next(r for r in reversed(ledger) if r["run"] == "first-shift-full" and r["completed"])
    summary = json.loads((ROOT / "runs/first-shift-full/summary.json").read_text())
    approved = round(summary["tasks"] * summary["right_first_time"])
    hidden = next((r for r in ledger if r["run"] == "hidden" and r["completed"]), None)
    report = dict(model=MODEL, licence="Apache-2.0", params_b=0.494032768, adapter_parameters=884736,
                  gpu="Apple M4 Pro", primary_run="first-shift-full",
                  tokens_per_plan=round(official["first_tokens"] / approved, 4),
                  adapter_sha256=hashlib.sha256((ROOT / "adapter/adapter_model.safetensors").read_bytes()).hexdigest(),
                  tokens_per_model_call=round(official["first_tokens"] / official["first_calls"], 4),
                  token_basis="Full dev, first-pass input plus generated tokens divided by approvals including escalations",
                  timing="All training experiments include setup and validation. Evaluation excludes server startup unless model_loads_included is true.",
                  runs=ledger)
    if hidden:
        report["hidden_tokens_per_task"] = round(hidden["first_tokens"] / hidden["tasks"], 4)
    for stage in ("train", "eval"):
        report[stage + "_gpu_hours"] = round(sum(r["gpu_hours"] for r in ledger if r["stage"] == stage), 7)
    (ROOT / "compute.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "runs"})


if __name__ == "__main__":
    main()
