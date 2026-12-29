"""Run the same experiments as train.ipynb on a local CUDA GPU."""

import argparse
import json
import os
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Test six iterations, then evaluate the checkpoint.")
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--output", type=Path, default=Path("logs/local"))
    parser.add_argument("--resume", type=Path, help="Resume an interrupted run from one of its checkpoints.")
    args = parser.parse_args()
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if args.smoke and args.resume:
        parser.error("--smoke and --resume are mutually exclusive")

    notebook = Path(__file__).with_name("train.ipynb")
    notebook_data = json.loads(notebook.read_text(encoding="utf-8"))
    cells = {cell["id"]: "".join(cell["source"]) for cell in notebook_data["cells"]}
    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).splitlines()[0].strip()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault(
        "JAX_COMPILATION_CACHE_DIR", str(Path.home() / ".cache" / "physicalai-practice2" / "jax")
    )
    os.environ["PRACTICE2_NUM_ENVS"] = str(args.num_envs)
    output = args.output.resolve()
    namespace = {
        "Path": Path,
        "root": output / "smoke" if args.smoke else output,
        "gpu_name": gpu_name,
        "execution_mode": "WSL2",
    }
    for cell_id in ("practice2-03", "practice2-04"):
        exec(compile(cells[cell_id], f"{notebook.name}/{cell_id}", "exec"), namespace)

    experiments = namespace["experiments"]
    run = namespace["run"]
    if args.smoke:
        experiments["smoke"] = {"max_iters": 6}
        run("smoke")
        return

    checkpoint = args.resume.resolve() if args.resume else None
    resume_name = checkpoint.parent.parent.name if checkpoint else None
    if checkpoint and (
        resume_name not in experiments
        or checkpoint.parent.parent.parent != output / "logs"
        or not checkpoint.is_file()
    ):
        parser.error("--resume must reference a checkpoint in the selected output directory")

    for name in experiments:
        run(name, resume=checkpoint if name == resume_name else None)
    report_cell = "practice2-16"
    exec(compile(cells[report_cell], f"{notebook.name}/{report_cell}", "exec"), namespace)


if __name__ == "__main__":
    main()
