"""Colab GPU worker for Workstream 4: P0 8 KB Codebook Quantization + Dialect SFT.

Runs on a single Colab L4 or A100 VM via ``colab_p0_runner.py`` (or standalone on CUDA):
  1. Evaluates FP16 baseline (optional WikiText-2 PPL + deterministic eval prompt generations).
  2. Quantizes the full Transformer into P0 (3.006 b/W, shared 8 KB INT8 codebook + Block-64 FWHT).
  3. Option A (``codebook_scale``): Freezes 12-bit DRAM indices and fine-tunes ONLY the shared
     8 KB codebook (STE) + per-row FP16 scales (<500K params, 0 RTL changes, 0 extra DRAM).
  4. Option B (``p0_lora``): Freezes the P0 base weights and fine-tunes rsLoRA adapters on top.
  5. Exports predictions in ``data_pipeline.dialect_kit.eval_benchmark --score-run`` format.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from p0_quant import DEFAULT_TARGET_MODULES, HAS_TORCH

if HAS_TORCH:
    from p0_quant import (
        cache_p0_weights,
        clear_p0_weight_cache,
        configure_p0_trainable,
        quantize_model_to_p0,
        restore_cb_and_scales,
        save_p0_cb_state,
        save_p0_lora_state,
        snapshot_cb_and_scales,
    )


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Workstream 4 P0 8 KB Codebook + Dialect SFT Trainer")
    p.add_argument("--role", default=os.environ.get("P0_ROLE", "rtl"))
    p.add_argument("--model", default=os.environ.get("P0_MODEL", "Qwen/Qwen2.5-Coder-3B-Instruct"))
    p.add_argument("--mode", default=os.environ.get("P0_MODE", "both"), choices=("codebook_scale", "p0_lora", "both", "joint_cb_lora"))
    p.add_argument("--quant-method", default=os.environ.get("P0_QUANT_METHOD", "vgptq"), choices=("vgptq", "rtn"))
    p.add_argument("--train-file", default=os.environ.get("P0_TRAIN_FILE", "/content/train.jsonl"))
    p.add_argument("--val-file", default=os.environ.get("P0_VAL_FILE", "/content/val.jsonl"))
    p.add_argument("--eval-prompts", default=os.environ.get("P0_EVAL_PROMPTS", "/content/eval_prompts.json"))
    p.add_argument("--out-dir", default=os.environ.get("P0_OUT_DIR", "/content/out"))
    p.add_argument("--max-seq-length", type=int, default=int(os.environ.get("P0_MAX_SEQ_LEN", "2048")))
    p.add_argument("--cb-steps", type=int, default=int(os.environ.get("P0_CB_STEPS", "160")))
    p.add_argument("--lora-steps", type=int, default=int(os.environ.get("P0_LORA_STEPS", "200")))
    p.add_argument("--cb-lr", type=float, default=float(os.environ.get("P0_CB_LR", "5e-4")))
    p.add_argument("--lora-lr", type=float, default=float(os.environ.get("P0_LORA_LR", "1.5e-4")))
    p.add_argument("--lora-r", type=int, default=int(os.environ.get("P0_LORA_R", "32")))
    p.add_argument("--lora-alpha", type=int, default=int(os.environ.get("P0_LORA_ALPHA", "64")))
    p.add_argument("--batch-size", type=int, default=int(os.environ.get("P0_BATCH_SIZE", "2")))
    p.add_argument("--grad-accum", type=int, default=int(os.environ.get("P0_GRAD_ACCUM", "8")))
    p.add_argument("--calib-samples", type=int, default=int(os.environ.get("P0_CALIB_SAMPLES", "64")))
    p.add_argument("--calib-seq-len", type=int, default=int(os.environ.get("P0_CALIB_SEQ_LEN", "512")))
    p.add_argument("--calib-source", default=os.environ.get("P0_CALIB_SOURCE", "mixed"), choices=("mixed", "wikitext", "sft"))
    p.add_argument("--eval-wikitext", action="store_true", default=os.environ.get("P0_EVAL_WIKITEXT", "1") == "1")
    p.add_argument("--no-eval-wikitext", action="store_false", dest="eval_wikitext")
    p.add_argument("--chain-lora-after-cb", action="store_true", default=os.environ.get("P0_CHAIN_LORA", "0") == "1")
    p.add_argument("--eval-max-new-tokens", type=int, default=int(os.environ.get("P0_EVAL_MAX_NEW_TOKENS", "1024")))
    p.add_argument("--seed", type=int, default=int(os.environ.get("P0_SEED", "42")))
    args, _unknown = p.parse_known_args(argv)
    return args


def _to_id_list(tok_out: Any) -> List[int]:
    if isinstance(tok_out, dict) or hasattr(tok_out, "input_ids"):
        ids = tok_out["input_ids"] if isinstance(tok_out, dict) else tok_out.input_ids
    else:
        ids = tok_out
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def build_sft_example(
    messages: List[Dict[str, str]],
    tokenizer: Any,
    max_seq_len: int,
) -> Optional[Dict[str, List[int]]]:
    """Tokenize ChatML conversation and mask non-assistant tokens with -100."""
    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        return None
    full_ids = _to_id_list(
        tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    )
    prompt_ids = _to_id_list(
        tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
    )
    if len(full_ids) <= len(prompt_ids):
        return None
    prompt_len = len(prompt_ids)
    if len(full_ids) > max_seq_len:
        full_ids = full_ids[:max_seq_len]
    if prompt_len >= len(full_ids):
        return None
    labels = [-100] * prompt_len + list(full_ids[prompt_len:])
    return {"input_ids": full_ids, "labels": labels}


def _load_jsonl_messages(path: Path) -> List[List[Dict[str, str]]]:
    rows: List[List[Dict[str, str]]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            msgs = obj.get("messages")
            if isinstance(msgs, list) and msgs:
                rows.append(msgs)
    return rows


def _build_dataset(
    jsonl_path: Path, tokenizer: Any, max_seq_len: int, limit: Optional[int] = None, seed: int = 42
) -> List[Dict[str, List[int]]]:
    convos = _load_jsonl_messages(jsonl_path)
    rng = random.Random(seed)
    rng.shuffle(convos)
    examples: List[Dict[str, List[int]]] = []
    for msgs in convos:
        ex = build_sft_example(msgs, tokenizer, max_seq_len=max_seq_len)
        if ex is not None:
            examples.append(ex)
            if limit is not None and len(examples) >= limit:
                break
    return examples


if HAS_TORCH:
    import torch
    import torch.nn.functional as F

    def _collate_batch(batch: Sequence[Dict[str, List[int]]], pad_id: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for i, ex in enumerate(batch):
            seq = ex["input_ids"]
            lbl = ex["labels"]
            n = len(seq)
            input_ids[i, :n] = torch.tensor(seq, dtype=torch.long, device=device)
            labels[i, :n] = torch.tensor(lbl, dtype=torch.long, device=device)
            attn_mask[i, :n] = 1
        return input_ids, attn_mask, labels

    @torch.no_grad()
    def eval_wikitext2_ppl(
        model: Any,
        tokenizer: Any,
        max_tokens: int = 16384,
        seq_len: int = 2048,
        stride: int = 256,
        device: str = "cuda",
    ) -> Optional[float]:
        """Compute Paper 1 sliding-window WikiText-2 PPL (16,384 tokens, stride 256)."""
        try:
            from datasets import load_dataset

            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
            text = "\n\n".join(ds["text"])
            enc = tokenizer(text, return_tensors="pt")
            input_ids = enc["input_ids"][0, :max_tokens]
        except Exception as exc:
            print(f"[WARN] Skipping WikiText-2 PPL eval ({exc})", flush=True)
            return None

        was_training = model.training
        model.eval()
        nlls = []
        total_scored = 0
        prev_end = 0
        n_total = int(input_ids.numel())
        for begin in range(0, n_total, stride):
            end = min(begin + seq_len, n_total)
            trg_len = end - prev_end
            chunk = input_ids[begin:end].unsqueeze(0).to(device)
            target = chunk.clone()
            target[:, :-trg_len] = -100
            out = model(chunk, labels=target)
            # Loss is mean NLL over valid (non -100) shifted targets (~trg_len - 1 or trg_len)
            valid_tok = max(1, trg_len - (1 if begin == 0 else 0))
            nlls.append(float(out.loss.detach().float().item()) * valid_tok)
            total_scored += valid_tok
            prev_end = end
            if end == n_total:
                break
        if was_training:
            model.train()
        ppl = math.exp(sum(nlls) / max(1, total_scored))
        return round(float(ppl), 4)

    def load_calibration_tokens(
        tokenizer: Any,
        train_file: Path,
        n_samples: int = 64,
        seq_len: int = 512,
        source: str = "mixed",
        seed: int = 42,
    ) -> List[torch.Tensor]:
        """Build fixed-length calibration batches from WikiText-2, Dialect SFT, or mixed."""
        seqs: List[torch.Tensor] = []
        want_wt = n_samples // 2 if source == "mixed" else (n_samples if source == "wikitext" else 0)
        want_sft = n_samples - want_wt

        if want_wt > 0:
            try:
                from datasets import load_dataset

                ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
                chunks = [t for t in ds["text"][:4000] if t.strip()]
                toks = tokenizer("\n\n".join(chunks), return_tensors="pt")["input_ids"][0]
                max_start = max(1, toks.numel() - seq_len - 1)
                rng = random.Random(seed)
                for _ in range(want_wt):
                    st = rng.randint(0, max_start)
                    seqs.append(toks[st : st + seq_len].unsqueeze(0).clone())
            except Exception as exc:
                print(f"[WARN] WikiText calibration unavailable ({exc}); falling back to SFT corpus", flush=True)
                want_sft = n_samples

        if want_sft > 0 and train_file.is_file():
            convos = _load_jsonl_messages(train_file)
            rng = random.Random(seed + 1)
            rng.shuffle(convos)
            for msgs in convos:
                ids = _to_id_list(tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False))
                if len(ids) >= 64:
                    seqs.append(torch.tensor(ids[:seq_len], dtype=torch.long).unsqueeze(0))
                if len(seqs) >= n_samples:
                    break
        return seqs[:n_samples]

    @torch.no_grad()
    def _generate_predictions(
        model: Any,
        tokenizer: Any,
        eval_items: List[Dict[str, Any]],
        max_new_tokens: int,
        device: str,
        label: str,
    ) -> Dict[str, str]:
        model.eval()
        orig_cache = getattr(model.config, "use_cache", True)
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = True
        preds: Dict[str, str] = {}
        for idx, item in enumerate(eval_items, 1):
            tid = item["task_id"]
            t_g = time.perf_counter()
            prompt_ids = _to_id_list(
                tokenizer.apply_chat_template(item["messages"], tokenize=True, add_generation_prompt=True)
            )
            inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            gen = model.generate(
                input_ids=inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
            new_tok = int(gen.shape[1] - inp.shape[1])
            preds[tid] = tokenizer.decode(gen[0][inp.shape[1] :], skip_special_tokens=True)
            print(
                f"[{label}] Eval {idx}/{len(eval_items)}: {tid} ({new_tok} tok in {time.perf_counter() - t_g:.1f}s)",
                flush=True,
            )
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = orig_cache
        return preds

    @torch.no_grad()
    def _chunked_lm_loss_eval(
        model: Any,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        amp_dtype: torch.dtype,
        device: torch.device,
        chunk_size: int = 256,
    ) -> float:
        if hasattr(model, "model") and hasattr(model, "lm_head"):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                out = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            h_shift = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
            y_shift = labels[:, 1:].reshape(-1)
            mask = y_shift != -100
            h_valid = h_shift[mask]
            y_valid = y_shift[mask]
            n_valid = int(y_valid.numel())
            if n_valid == 0:
                return 0.0
            total_nll = 0.0
            for s in range(0, n_valid, chunk_size):
                e = min(n_valid, s + chunk_size)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                    logits_c = model.lm_head(h_valid[s:e])
                total_nll += float(F.cross_entropy(logits_c.float(), y_valid[s:e], reduction="sum").item())
            return total_nll / float(n_valid)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        return float(out.loss.detach().float().item())

    def _chunked_lm_loss_and_backward(
        model: Any,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        grad_accum: int,
        amp_dtype: torch.dtype,
        device: torch.device,
        scaler: Optional[Any] = None,
        chunk_size: int = 256,
    ) -> float:
        """Compute exact CausalLM assistant-token CE in chunks over frozen lm_head to avoid ~15 GB logits spike."""
        if not (hasattr(model, "model") and hasattr(model, "lm_head")):
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = out.loss / float(grad_accum)
            val = float(loss.detach().float().item())
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            return val

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            out = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        h_shift = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
        y_shift = labels[:, 1:].reshape(-1)
        mask = y_shift != -100
        h_valid = h_shift[mask]
        y_valid = y_shift[mask]
        n_valid = int(y_valid.numel())
        if n_valid == 0:
            return 0.0

        h_det = h_valid.detach().requires_grad_(True)
        total_nll = 0.0
        denom = float(n_valid * grad_accum)
        for s in range(0, n_valid, chunk_size):
            e = min(n_valid, s + chunk_size)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                logits_c = model.lm_head(h_det[s:e])
            ce_sum = F.cross_entropy(logits_c.float(), y_valid[s:e], reduction="sum")
            total_nll += float(ce_sum.detach().item())
            loss_c = ce_sum / denom
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss_c).backward()
            else:
                loss_c.backward()
        if h_valid.requires_grad and h_det.grad is not None:
            h_valid.backward(h_det.grad)
        return total_nll / denom

    @torch.no_grad()
    def _eval_sft_loss(
        model: Any,
        val_examples: Sequence[Dict[str, List[int]]],
        pad_id: int,
        device: torch.device,
        use_bf16: bool,
    ) -> float:
        if not val_examples:
            return -1.0
        was_training = model.training
        model.eval()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        losses: List[float] = []
        for ex in val_examples:
            inp, mask, lbl = _collate_batch([ex], pad_id=pad_id, device=device)
            losses.append(_chunked_lm_loss_eval(model, inp, mask, lbl, amp_dtype=amp_dtype, device=device))
        if was_training:
            model.train()
        return round(sum(losses) / max(1, len(losses)), 5)

    def run_sft_stage(
        model: Any,
        train_examples: List[Dict[str, List[int]]],
        val_examples: List[Dict[str, List[int]]],
        pad_id: int,
        steps: int,
        lr: float,
        batch_size: int,
        grad_accum: int,
        device: torch.device,
        use_bf16: bool,
        stage_name: str,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Fine-tune currently unfrozen parameters with gradient checkpointing + cosine LR."""
        t0 = time.perf_counter()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        # Deduplicate shared UniversalP0Codebook parameter across modules
        seen_ids = set()
        params = []
        for p in model.parameters():
            if p.requires_grad and id(p) not in seen_ids:
                seen_ids.add(id(p))
                params.append(p)
        if not params:
            raise ValueError(f"No trainable parameters enabled for stage {stage_name}")

        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        warmup = max(5, steps // 12)

        def _lr_lambda(step_idx: int) -> float:
            s = step_idx + 1
            if s < warmup:
                return float(s) / float(max(1, warmup))
            prog = float(s - warmup) / float(max(1, steps - warmup))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

        rng = random.Random(seed)
        n_ex = len(train_examples)
        cursor = n_ex
        order = list(range(n_ex))

        def _next_batch() -> List[Dict[str, List[int]]]:
            nonlocal cursor
            picked: List[Dict[str, List[int]]] = []
            while len(picked) < batch_size:
                if cursor >= n_ex:
                    rng.shuffle(order)
                    cursor = 0
                picked.append(train_examples[order[cursor]])
                cursor += 1
            return picked

        model.train()
        loss_history: List[Dict[str, Any]] = []
        running_loss = 0.0
        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(grad_accum):
                batch = _next_batch()
                inp, mask, lbl = _collate_batch(batch, pad_id=pad_id, device=device)
                step_loss += _chunked_lm_loss_and_backward(
                    model,
                    inp,
                    mask,
                    lbl,
                    grad_accum=grad_accum,
                    amp_dtype=amp_dtype,
                    device=device,
                    scaler=scaler,
                )
            if scaler.is_enabled():
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            if scaler.is_enabled():
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            sched.step()
            running_loss += step_loss
            if step == 1 or step % 5 == 0 or step == steps:
                denom = 1.0 if step == 1 else (5.0 if step % 5 == 0 else float(step % 5))
                avg_l = running_loss / max(1.0, denom)
                cur_lr = float(sched.get_last_lr()[0])
                print(
                    f"[{stage_name}] step {step}/{steps} train_loss={avg_l:.4f} lr={cur_lr:.2e} "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
                loss_history.append({"step": step, "loss": round(avg_l, 5), "lr": cur_lr})
                running_loss = 0.0

        val_loss = _eval_sft_loss(model, val_examples, pad_id=pad_id, device=device, use_bf16=use_bf16)
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = True
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        return {
            "stage": stage_name,
            "steps": steps,
            "lr": lr,
            "val_loss": val_loss,
            "runtime_s": round(time.perf_counter() - t0, 2),
            "loss_history": loss_history,
        }


def _write_variant_outputs(
    out_dir: Path,
    role: str,
    eval_items: List[Dict[str, Any]],
    preds_by_variant: Dict[str, Dict[str, str]],
) -> None:
    """Write predictions in exact eval_benchmark.py --score-run schema."""
    out_dir.mkdir(parents=True, exist_ok=True)
    primary_lora_key = "p0_lora" if "p0_lora" in preds_by_variant else (
        "p0_cb_tuned" if "p0_cb_tuned" in preds_by_variant else "p0_zero_shot"
    )
    paired_rows = []
    for item in eval_items:
        tid = item["task_id"]
        paired_rows.append(
            {
                "task_id": tid,
                "role": role,
                "component_name": item["component_name"],
                "base_output": preds_by_variant.get("fp16_base", {}).get(tid, ""),
                "lora_output": preds_by_variant.get(primary_lora_key, {}).get(tid, ""),
            }
        )
    (out_dir / f"eval_predictions_{role}.json").write_text(
        json.dumps(paired_rows, indent=2) + "\n", encoding="utf-8"
    )

    for variant in ("p0_zero_shot", "p0_cb_tuned"):
        if variant not in preds_by_variant:
            continue
        extra_rows = [
            {
                "task_id": item["task_id"],
                "role": role,
                "component_name": item["component_name"],
                "output": preds_by_variant[variant].get(item["task_id"], ""),
            }
            for item in eval_items
        ]
        (out_dir / f"eval_predictions_{role}_{variant}.json").write_text(
            json.dumps(extra_rows, indent=2) + "\n", encoding="utf-8"
        )


def main(argv: Optional[List[str]] = None) -> int:
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to run train_p0_sft.py")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = _parse_args(argv)
    t_wall = time.perf_counter()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    load_dtype = torch.bfloat16 if use_bf16 else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== Workstream 4 P0 SFT [{args.role}] mode={args.mode} model={args.model} on {gpu_name} ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=load_dtype, device_map=None)
    model = model.to(device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_path = Path(args.eval_prompts)
    eval_items: List[Dict[str, Any]] = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.is_file() else []

    train_examples = _build_dataset(Path(args.train_file), tokenizer, args.max_seq_length, seed=args.seed)
    val_examples = _build_dataset(Path(args.val_file), tokenizer, args.max_seq_length, limit=32, seed=args.seed)
    print(f"[{args.role}] SFT examples: train={len(train_examples)}, val={len(val_examples)}", flush=True)

    wikitext_ppl: Dict[str, Optional[float]] = {}
    preds_by_variant: Dict[str, Dict[str, str]] = {}
    stage_stats: Dict[str, Any] = {}

    quant_stats: Dict[str, Any] = {}

    def _flush_checkpoint() -> None:
        if eval_items and preds_by_variant:
            _write_variant_outputs(out_dir, args.role, eval_items, preds_by_variant)
        peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if device.type == "cuda" else 0.0
        metrics_snap = {
            "role": args.role,
            "model": args.model,
            "mode": args.mode,
            "gpu_name": gpu_name,
            "bf16": use_bf16,
            "peak_vram_gb": peak_vram_gb,
            "total_wall_s": round(time.perf_counter() - t_wall, 2),
            "quant_stats": quant_stats,
            "wikitext2_ppl": wikitext_ppl,
            "stages": stage_stats,
        }
        (out_dir / f"p0_sft_metrics_{args.role}.json").write_text(
            json.dumps(metrics_snap, indent=2) + "\n", encoding="utf-8"
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Stage 0: FP16 Baseline
    if args.eval_wikitext:
        wikitext_ppl["fp16_base"] = eval_wikitext2_ppl(model, tokenizer, device=str(device))
        print(f"[fp16_base] WikiText-2 PPL = {wikitext_ppl['fp16_base']}", flush=True)
    if eval_items:
        preds_by_variant["fp16_base"] = _generate_predictions(
            model, tokenizer, eval_items, args.eval_max_new_tokens, str(device), "fp16_base"
        )
    _flush_checkpoint()

    # Stage 1: Quantize to P0 Universal 8 KB INT8 Codebook
    calib_tokens = load_calibration_tokens(
        tokenizer,
        Path(args.train_file),
        n_samples=args.calib_samples,
        seq_len=args.calib_seq_len,
        source=args.calib_source,
        seed=args.seed,
    )
    t_q = time.perf_counter()
    quant_stats = quantize_model_to_p0(
        model,
        calib_input_ids=calib_tokens if args.quant_method == "vgptq" else None,
        method=args.quant_method,
        target_modules=DEFAULT_TARGET_MODULES,
        seed=args.seed,
    )
    quant_stats["quantize_wall_s"] = round(time.perf_counter() - t_q, 2)
    print(f"[P0 Quant] {quant_stats}", flush=True)

    configure_p0_trainable(model, "frozen")
    p0_snap = snapshot_cb_and_scales(model)
    cache_p0_weights(model, load_dtype)
    stage_stats["p0_zero_shot_val_loss"] = _eval_sft_loss(model, val_examples, pad_id=pad_id, device=device, use_bf16=use_bf16)
    if args.eval_wikitext:
        wikitext_ppl["p0_zero_shot"] = eval_wikitext2_ppl(model, tokenizer, device=str(device))
        print(f"[p0_zero_shot] WikiText-2 PPL = {wikitext_ppl['p0_zero_shot']}", flush=True)
    if eval_items:
        preds_by_variant["p0_zero_shot"] = _generate_predictions(
            model, tokenizer, eval_items, args.eval_max_new_tokens, str(device), "p0_zero_shot"
        )
    _flush_checkpoint()

    # Stage 2: Option A — Index-Frozen Codebook + Row-Scale SFT (0 RTL changes, ~1M params)
    if args.mode in ("codebook_scale", "both"):
        clear_p0_weight_cache(model)
        cb_pinfo = configure_p0_trainable(model, "codebook_scale")
        print(f"[Option A: codebook_scale] trainable_params={cb_pinfo['trainable_params']:,}", flush=True)
        cb_res = run_sft_stage(
            model,
            train_examples,
            val_examples,
            pad_id=pad_id,
            steps=args.cb_steps,
            lr=args.cb_lr,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            device=device,
            use_bf16=use_bf16,
            stage_name="p0_cb_tuned",
            seed=args.seed,
        )
        cb_res.update(cb_pinfo)
        stage_stats["option_a_codebook_scale"] = cb_res
        save_p0_cb_state(model, out_dir / "p0_cb_tuned_state.pt")
        configure_p0_trainable(model, "frozen")
        cache_p0_weights(model, load_dtype)
        if args.eval_wikitext:
            wikitext_ppl["p0_cb_tuned"] = eval_wikitext2_ppl(model, tokenizer, device=str(device))
            print(f"[p0_cb_tuned] WikiText-2 PPL = {wikitext_ppl['p0_cb_tuned']}", flush=True)
        if eval_items:
            preds_by_variant["p0_cb_tuned"] = _generate_predictions(
                model, tokenizer, eval_items, args.eval_max_new_tokens, str(device), "p0_cb_tuned"
            )
        _flush_checkpoint()

    # Stage 3: Option B — Frozen P0 Base + rsLoRA SFT
    if args.mode in ("p0_lora", "both", "joint_cb_lora"):
        clear_p0_weight_cache(model)
        if args.mode == "both" and not args.chain_lora_after_cb:
            restore_cb_and_scales(model, p0_snap)
        lora_mode = "joint_cb_lora" if args.mode == "joint_cb_lora" else "p0_lora"
        lora_pinfo = configure_p0_trainable(
            model, lora_mode, lora_r=args.lora_r, lora_alpha=args.lora_alpha, use_rslora=True
        )
        if lora_mode == "p0_lora":
            cache_p0_weights(model, load_dtype)
        print(f"[Option B: {lora_mode}] trainable_params={lora_pinfo['trainable_params']:,}", flush=True)
        lora_res = run_sft_stage(
            model,
            train_examples,
            val_examples,
            pad_id=pad_id,
            steps=args.lora_steps,
            lr=args.lora_lr,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            device=device,
            use_bf16=use_bf16,
            stage_name="p0_lora",
            seed=args.seed + 7,
        )
        lora_res.update(lora_pinfo)
        stage_stats["option_b_p0_lora"] = lora_res
        save_p0_lora_state(model, out_dir / "p0_lora_adapter.pt")
        if lora_mode == "joint_cb_lora":
            configure_p0_trainable(model, "frozen")
            cache_p0_weights(model, load_dtype)
        if args.eval_wikitext:
            wikitext_ppl["p0_lora"] = eval_wikitext2_ppl(model, tokenizer, device=str(device))
            print(f"[p0_lora] WikiText-2 PPL = {wikitext_ppl['p0_lora']}", flush=True)
        if eval_items:
            preds_by_variant["p0_lora"] = _generate_predictions(
                model, tokenizer, eval_items, args.eval_max_new_tokens, str(device), "p0_lora"
            )

    _flush_checkpoint()
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if device.type == "cuda" else 0.0
    wall_s = round(time.perf_counter() - t_wall, 2)
    print(f"=== Workstream 4 DONE [{args.role}] wall={wall_s}s vram={peak_vram_gb}GB ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
