"""CPU child used to verify experiment 9 dependencies and GPU slot ownership."""

from pathlib import Path as _LayoutPath
import sys as _layout_sys
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1] / "scripts"))
from artifact_paths import artifact_path, artifact_scope, writable, task_seed_root, task_artifacts


import json
import os
import sys
import time
from pathlib import Path


def progress(stage, completed, total):
    print("CE_PROBE_PROGRESS " + json.dumps(dict(stage=stage, completed=completed, total=total)), flush=True)


def wait_for(predicate, message):
    deadline = time.monotonic() + 15
    while not predicate():
        if time.monotonic() > deadline:
            raise RuntimeError(message)
        time.sleep(0.01)


def main():
    spec = json.loads(Path(sys.argv[2]).read_text())
    root = Path(spec["task_root"])
    run_root = Path(spec["args"]["output_root"])
    slot = run_root / spec["device_name"].replace(":", "_")
    slot.mkdir()  # Fails if any two children overlap on the same device.
    started = time.monotonic()
    try:
        (writable(artifact_path(root / "started.json"))).write_text(json.dumps(dict(
            device=spec["device_name"], visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
            runtime_device=spec["runtime_device_name"], started=started,
            kind=spec["kind"], method=spec["method"],
        )))
        if spec["kind"] == "probe":
            earlier_dataset = spec["args"].get("fixture_probe_wait_for_dataset")
            if earlier_dataset and earlier_dataset != spec["dataset_name"]:
                wait_for(lambda: any(run_root.glob(f"*__dataset_{earlier_dataset}__*__method_*/seed_*/metrics/finished.json")),
                         "Earlier dataset did not start its methods")
            progress("CE probe", 0, 2)
            time.sleep(0.05)
            progress("CE probe", 1, 2)
            if (spec["seed"] == spec["args"].get("fixture_fail_probe_seed")
                    or spec["dataset_name"] == spec["args"].get("fixture_fail_probe_dataset")):
                raise RuntimeError("intentional probe failure")
            (writable(artifact_path(root / "probe_state.pt"))).write_text(json.dumps(dict(seed=spec["seed"], dataset=spec["dataset_name"])))
            progress("CE probe", 2, 2)
            return
        probe = Path(spec["probe_root"])
        if not (artifact_path(probe / "COMPLETED.json")).is_file():
            raise RuntimeError("Method started before shared probe completed")
        state = json.loads((artifact_path(probe / "probe_state.pt")).read_text())
        if state != dict(seed=spec["seed"], dataset=spec["dataset_name"]):
            raise RuntimeError("Method received the wrong shared probe")
        (writable(artifact_path(root / "probe_used.json"))).write_text(json.dumps(dict(probe_root=str(probe), state=state)))
        slots = spec["args"].get("fixture_slots", 0)
        wait_for(lambda: len(list(run_root.glob("*__method_*/seed_*/metrics/started.json"))) >= slots,
                 "Method workers did not start concurrently")
        earlier_dataset = spec["args"].get("fixture_wait_for_dataset")
        if earlier_dataset and earlier_dataset != spec["dataset_name"]:
            marker = artifact_path(run_root / "summary/by_dataset" / earlier_dataset / "COMPLETED.json")
            wait_for(marker.is_file, "Earlier dataset was not finalized before later tasks finished")
            (writable(artifact_path(root / "saw_earlier_dataset_complete.json"))).write_text(marker.read_text())
        progress("target TTA", 0, 1)
        time.sleep(0.05)
        if spec["seed"] == spec["args"].get("fixture_fail_seed"):
            raise RuntimeError("intentional fixture failure")
        progress("target TTA", 1, 1)
        (writable(artifact_path(root / "target_summary.json"))).write_text(json.dumps([dict(
            model=spec["model_name"], dataset=spec["dataset_name"], seed=spec["seed"],
            learning_rate=spec["learning_rate"], method=spec["method"], group="all",
            samples=2, initial_accuracy=0.5, final_accuracy=0.5,
            mean_delta_ce=-0.1, mean_delta_em=-0.2, wrong_to_correct=0, correct_to_wrong=0,
        )]))
    finally:
        (writable(artifact_path(root / "finished.json"))).write_text(json.dumps(dict(finished=time.monotonic())))
        slot.rmdir()


if __name__ == "__main__":
    main()
