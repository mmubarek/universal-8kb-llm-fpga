"""Local Colab GPU orchestrator for Workstream 4 (P0 8 KB Codebook + Dialect SFT).

Reuses the proven ``colab`` CLI transport, GPU provisioning/adoption, kernel-ready polling,
and chunked (>16 MB) upload machinery from ``data_pipeline.dialect_kit.colab_grpo_runner``.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.dialect_kit.colab_grpo_runner import (
    _probe_targets,
    _run_colab,
    _upload_file,
    _wait_for_kernel_ready,
    parse_typed_targets,
)
from data_pipeline.dialect_kit.eval_benchmark import export_prompts
from data_pipeline.dialect_kit.schema import ALL_ROLES

SCRIPT_DIR = Path(__file__).resolve().parent


def _setup_remote_deps(session: str) -> None:
    setup_src = (
        "import importlib.util, subprocess, sys\n"
        "pkgs = {'transformers': 'transformers', 'datasets': 'datasets', 'accelerate': 'accelerate', 'safetensors': 'safetensors'}\n"
        "missing = [pip_n for mod_n, pip_n in pkgs.items() if importlib.util.find_spec(mod_n) is None]\n"
        "print('Missing packages:', missing, flush=True)\n"
        "if missing:\n"
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q'] + missing)\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(setup_src)
        setup_path = tf.name
    try:
        _run_colab(["exec", "--timeout", "300", "-s", session, "-f", setup_path], timeout=360)
    finally:
        Path(setup_path).unlink(missing_ok=True)


def _build_gpu_targets(gpu: str, fallback_gpus: str) -> List[tuple[str, str]]:
    raw = [gpu.strip()] + [g.strip() for g in (fallback_gpus or "").split(",") if g.strip()]
    spec = ",".join(f"gpu:{g}" for g in raw if g)
    return parse_typed_targets(spec)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Paper 1 Workstream 4 (P0 + Dialect SFT) on Google Colab.")
    parser.add_argument("--session", default="paper1-p0-sft")
    parser.add_argument("--gpu", default="L4", help="Preferred Colab GPU: L4, A100, T4")
    parser.add_argument("--fallback-gpus", default="A100,T4", help="Comma-separated fallback GPUs")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--roles", default="rtl", help="Comma-separated subset of rtl,tb,fix")
    parser.add_argument("--mode", default="both", choices=("codebook_scale", "p0_lora", "both", "joint_cb_lora"))
    parser.add_argument("--quant-method", default="vgptq", choices=("vgptq", "rtn"))
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data_pipeline" / "data" / "cleaned_v5")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=SCRIPT_DIR / "results" / "qwen25_coder_3b_p0",
    )
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--cb-steps", type=int, default=160)
    parser.add_argument("--lora-steps", type=int, default=200)
    parser.add_argument("--cb-lr", type=float, default=5e-4)
    parser.add_argument("--lora-lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--calib-samples", type=int, default=64)
    parser.add_argument("--calib-seq-len", type=int, default=512)
    parser.add_argument("--calib-source", default="mixed", choices=("mixed", "wikitext", "sft"))
    parser.add_argument("--eval-wikitext", action="store_true", default=True)
    parser.add_argument("--no-eval-wikitext", action="store_false", dest="eval_wikitext")
    parser.add_argument("--chain-lora-after-cb", action="store_true")
    parser.add_argument("--silence-timeout", type=int, default=600)
    parser.add_argument("--exec-timeout", type=int, default=5400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print plan without starting Colab.")
    args = parser.parse_args(argv)

    roles = [r.strip() for r in args.roles.split(",") if r.strip()]
    for role in roles:
        if role not in ALL_ROLES:
            raise ValueError(f"Unknown role '{role}', expected subset of {ALL_ROLES}")
        for split in ("train", "val"):
            f = args.data_dir / f"{role}_{split}.jsonl"
            if not f.is_file():
                raise FileNotFoundError(f"Missing dataset file: {f}")

    p0_quant_py = SCRIPT_DIR / "p0_quant.py"
    train_py = SCRIPT_DIR / "train_p0_sft.py"
    if not p0_quant_py.is_file() or not train_py.is_file():
        raise FileNotFoundError("Missing p0_quant.py or train_p0_sft.py next to colab_p0_runner.py")

    targets = _build_gpu_targets(args.gpu, args.fallback_gpus)

    with tempfile.TemporaryDirectory(prefix="p0_eval_prompts_") as prompt_tmp:
        prompt_dir = Path(prompt_tmp)
        export_prompts(prompt_dir)

        if args.dry_run:
            print(
                f"[DRY-RUN] session={args.session} targets={targets} "
                f"model={args.model} roles={roles} mode={args.mode} quant={args.quant_method} "
                f"data_dir={args.data_dir} out_dir={args.out_dir}",
                flush=True,
            )
            for role in roles:
                print(
                    f"[DRY-RUN] role={role} train={args.data_dir / f'{role}_train.jsonl'} "
                    f"prompts={prompt_dir / f'eval_prompts_{role}.json'}",
                    flush=True,
                )
            return 0

        session_started = False
        try:
            kind, name = _probe_targets(
                targets,
                session=args.session,
                rounds=2,
                base_wait=15.0,
                gpu_timeout=180,
                tpu_timeout=300,
                tier_label="P0-SFT",
            )
            if not kind:
                raise RuntimeError(f"Failed to provision Colab session '{args.session}' with targets {targets}")
            session_started = True
            print(f"[Colab] Provisioned {kind.upper()} {name} for session '{args.session}'", flush=True)
            _wait_for_kernel_ready(args.session)
            _setup_remote_deps(args.session)
            _upload_file(args.session, p0_quant_py, "/content/p0_quant.py")

            for role in roles:
                role_out = args.out_dir / role
                role_out.mkdir(parents=True, exist_ok=True)
                remote_train = f"/content/{role}_train.jsonl"
                remote_val = f"/content/{role}_val.jsonl"
                remote_prompts = f"/content/eval_prompts_{role}.json"
                remote_out = f"/content/out_p0_{role}"

                _upload_file(args.session, args.data_dir / f"{role}_train.jsonl", remote_train)
                _upload_file(args.session, args.data_dir / f"{role}_val.jsonl", remote_val)
                _upload_file(args.session, prompt_dir / f"eval_prompts_{role}.json", remote_prompts)

                exec_cmd = [
                    "exec",
                    "--timeout",
                    str(args.silence_timeout),
                    "-s",
                    args.session,
                    "--env",
                    "PYTHONPATH=/content",
                    "--env",
                    f"P0_ROLE={role}",
                    "--env",
                    f"P0_MODEL={args.model}",
                    "--env",
                    f"P0_MODE={args.mode}",
                    "--env",
                    f"P0_QUANT_METHOD={args.quant_method}",
                    "--env",
                    f"P0_TRAIN_FILE={remote_train}",
                    "--env",
                    f"P0_VAL_FILE={remote_val}",
                    "--env",
                    f"P0_EVAL_PROMPTS={remote_prompts}",
                    "--env",
                    f"P0_OUT_DIR={remote_out}",
                    "--env",
                    f"P0_MAX_SEQ_LEN={args.max_seq_length}",
                    "--env",
                    f"P0_CB_STEPS={args.cb_steps}",
                    "--env",
                    f"P0_LORA_STEPS={args.lora_steps}",
                    "--env",
                    f"P0_CB_LR={args.cb_lr}",
                    "--env",
                    f"P0_LORA_LR={args.lora_lr}",
                    "--env",
                    f"P0_LORA_R={args.lora_r}",
                    "--env",
                    f"P0_LORA_ALPHA={args.lora_alpha}",
                    "--env",
                    f"P0_BATCH_SIZE={args.batch_size}",
                    "--env",
                    f"P0_GRAD_ACCUM={args.grad_accum}",
                    "--env",
                    f"P0_CALIB_SAMPLES={args.calib_samples}",
                    "--env",
                    f"P0_CALIB_SEQ_LEN={args.calib_seq_len}",
                    "--env",
                    f"P0_CALIB_SOURCE={args.calib_source}",
                    "--env",
                    f"P0_EVAL_WIKITEXT={'1' if args.eval_wikitext else '0'}",
                    "--env",
                    f"P0_CHAIN_LORA={'1' if args.chain_lora_after_cb else '0'}",
                    "--env",
                    f"P0_SEED={args.seed}",
                    "-f",
                    str(train_py),
                ]
                run_ok = True
                try:
                    _run_colab(exec_cmd, timeout=args.exec_timeout + 300)
                except Exception as exc:
                    run_ok = False
                    print(f"[WARN] Remote execution interrupted ({exc}); downloading any flushed outputs...", flush=True)

                for fname, required in [
                    (f"eval_predictions_{role}.json", True),
                    (f"eval_predictions_{role}_p0_zero_shot.json", True),
                    (f"eval_predictions_{role}_p0_cb_tuned.json", False),
                    (f"p0_sft_metrics_{role}.json", True),
                    ("p0_cb_tuned_state.pt", False),
                    ("p0_lora_adapter.pt", False),
                ]:
                    _run_colab(
                        ["download", "-s", args.session, f"{remote_out}/{fname}", str(role_out / fname)],
                        check=required and run_ok,
                    )
                if not run_ok:
                    raise RuntimeError(f"Remote P0 training failed for role '{role}' (partial outputs downloaded if present).")
        finally:
            if session_started:
                _run_colab(["stop", "-s", args.session], check=False)
                _run_colab(["sessions"], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
