"""Unit tests for Paper 1 Workstream 4 (P0 8 KB Codebook + Dialect SFT Co-Design)."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from typing import Dict, List
from unittest.mock import patch

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
for p in (str(THIS_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import colab_p0_runner
    from data_pipeline.dialect_kit.eval_benchmark import _extra_variant_key

    HAS_REPO_DEPS = True
except ImportError:
    colab_p0_runner = None  # type: ignore[assignment]
    _extra_variant_key = None  # type: ignore[assignment]
    HAS_REPO_DEPS = False

E4_GOLDEN_PATH = THIS_DIR.parents[1] / "host" / "e4_golden_vectors.py"
if not E4_GOLDEN_PATH.is_file():
    E4_GOLDEN_PATH = REPO_ROOT / "paper" / "paper1" / "de10_lite_e4_fpga_emulation_kit_v2" / "host" / "e4_golden_vectors.py"
if not E4_GOLDEN_PATH.is_file() and (THIS_DIR / "e4_golden_vectors.py").is_file():
    E4_GOLDEN_PATH = THIS_DIR / "e4_golden_vectors.py"
HAS_E4_GOLDEN = E4_GOLDEN_PATH.is_file()
HAS_CLEANED_V5 = bool(
    HAS_REPO_DEPS
    and colab_p0_runner is not None
    and (colab_p0_runner.REPO_ROOT / "data_pipeline" / "data" / "cleaned_v5" / "rtl_train.jsonl").is_file()
)
from p0_quant import (
    CODEBOOK_ENTRIES,
    GROUP_DIM,
    HAS_TORCH,
    deterministic_sign_vector_np,
    fwht64_numpy,
    pack_indices_12bit_np,
    unpack_indices_12bit_np,
)
from train_p0_sft import build_sft_example

if HAS_TORCH:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from p0_quant import (
        P0Linear,
        UniversalP0Codebook,
        cache_p0_weights,
        clear_p0_weight_cache,
        configure_p0_trainable,
        fwht64_torch,
        quantize_linear_vgptq,
        quantize_model_to_p0,
        restore_cb_and_scales,
        snapshot_cb_and_scales,
    )
    from train_p0_sft import _chunked_lm_loss_and_backward, _chunked_lm_loss_eval


def _load_e4_golden_vectors():
    spec = importlib.util.spec_from_file_location("e4_golden_vectors", E4_GOLDEN_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _MockTokenizer:
    """Minimal ChatML-like mock tokenizer to test assistant-only label masking on CPU."""

    def apply_chat_template(
        self, messages: List[Dict[str, str]], tokenize: bool = True, add_generation_prompt: bool = False
    ) -> List[int]:
        ids: List[int] = []
        for idx, msg in enumerate(messages):
            role_id = 900 + idx
            content_ids = [100 + (ord(c) % 80) for c in msg["content"]]
            ids.extend([role_id] + content_ids + [999])
        if add_generation_prompt:
            ids.append(950)
        return ids


class P0HostHelpersTests(unittest.TestCase):
    @unittest.skipUnless(HAS_E4_GOLDEN, "e4_golden_vectors.py required")
    def test_fwht64_numpy_orthogonality_and_hardware_parity(self) -> None:
        e4 = _load_e4_golden_vectors()
        rng = np.random.default_rng(7)
        x = rng.integers(-600, 600, size=(64,), dtype=np.int16)
        mask = 0xA5A5_5A5A_1234_5678
        s = np.array([-1.0 if ((mask >> i) & 1) else 1.0 for i in range(64)], dtype=np.float32)

        y_np = fwht64_numpy(x.astype(np.float32) * s)
        y_hw = e4.fwht64_fixed(x, sign_mask=mask, pre_sign=True).astype(np.float32)
        self.assertLessEqual(float(np.abs(y_np - y_hw).max()), 1.0)

        x_rec = fwht64_numpy(y_np) * s
        self.assertLess(float(np.abs(x_rec - x.astype(np.float32)).max()), 1e-4)

    @unittest.skipUnless(HAS_E4_GOLDEN, "e4_golden_vectors.py required")
    def test_12bit_pack_unpack_matches_fpga_driver(self) -> None:
        e4 = _load_e4_golden_vectors()
        rng = np.random.default_rng(123)
        indices = rng.integers(0, CODEBOOK_ENTRIES, size=(128,), dtype=np.int32)
        signs = rng.integers(0, 2, size=(128,), dtype=np.int32)

        blob_p0 = pack_indices_12bit_np(indices, signs)
        blob_hw = e4.pack_indices_12bit(indices, signs)
        self.assertEqual(blob_p0, blob_hw)

        u_idx, u_sgn = unpack_indices_12bit_np(blob_p0)
        self.assertTrue(np.array_equal(u_idx, indices))
        self.assertTrue(np.array_equal(u_sgn, signs))

    @unittest.skipUnless(HAS_REPO_DEPS, "Repo dialect_kit dependencies required")
    def test_eval_benchmark_variant_key_naming(self) -> None:
        self.assertEqual(_extra_variant_key("p0_zero_shot"), "p0_zero_shot")
        self.assertEqual(_extra_variant_key("p0_cb_tuned"), "p0_cb_tuned")
        self.assertEqual(_extra_variant_key("fp16_base"), "fp16_base")
        self.assertEqual(_extra_variant_key("q6_k"), "gguf:q6_k")

    @unittest.skipUnless(HAS_CLEANED_V5, "Local cleaned_v5 dataset required")
    def test_colab_p0_runner_dry_run(self) -> None:
        rc = colab_p0_runner.main(["--dry-run", "--roles", "rtl"])
        self.assertEqual(rc, 0)

    @unittest.skipUnless(HAS_REPO_DEPS, "Repo dialect_kit dependencies required")
    def test_setup_remote_deps_uses_file_flag(self) -> None:
        captured: List[List[str]] = []

        def _fake_run(args, check=True, timeout=None):
            captured.append(list(args))
            f_idx = args.index("-f")
            script_path = Path(args[f_idx + 1])
            self.assertTrue(script_path.is_file())
            self.assertEqual(script_path.suffix, ".py")
            self.assertIn("transformers", script_path.read_text(encoding="utf-8"))
            return None

        with patch.object(colab_p0_runner, "_run_colab", side_effect=_fake_run):
            colab_p0_runner._setup_remote_deps("test-sess")

        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0][0], "exec")
        self.assertIn("-f", captured[0])
        script_after = Path(captured[0][captured[0].index("-f") + 1])
        self.assertFalse(script_after.exists())

    def test_assistant_loss_masking(self) -> None:
        tok = _MockTokenizer()
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "write rtl"},
            {"role": "assistant", "content": "module foo; endmodule"},
        ]
        ex = build_sft_example(msgs, tok, max_seq_len=256)
        self.assertIsNotNone(ex)
        assert ex is not None
        prompt_len = len(tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True))
        self.assertTrue(all(v == -100 for v in ex["labels"][:prompt_len]))
        self.assertEqual(ex["labels"][prompt_len:], ex["input_ids"][prompt_len:])
        self.assertEqual(len(ex["labels"]), len(ex["input_ids"]))


@unittest.skipUnless(HAS_TORCH, "PyTorch is required for P0 GPU/autograd unit tests")
class P0TorchCoDesignTests(unittest.TestCase):
    def test_fwht64_torch_orthogonality_and_autograd(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(4, 128, dtype=torch.float32, requires_grad=True)
        y = fwht64_torch(fwht64_torch(x))
        self.assertLess(float((x - y).abs().max().item()), 1e-5)
        loss = (y * y).sum()
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertLess(float((x.grad - 2.0 * x.detach()).abs().max().item()), 1e-4)

    def test_universal_codebook_ste_int8_forward_and_grad(self) -> None:
        torch.manual_seed(1)
        init_cb = torch.randn(CODEBOOK_ENTRIES, GROUP_DIM) * 0.5
        cb = UniversalP0Codebook(init_cb)
        eff = cb.effective_codebook(torch.float32)
        cb_i8, scale = cb.export_int8()
        recon = torch.from_numpy(cb_i8.astype(np.float32)) * scale
        self.assertLess(float((eff.detach() - recon).abs().max().item()), 1e-6)
        loss = (eff * eff).sum()
        loss.backward()
        self.assertIsNotNone(cb.cb_fp.grad)
        self.assertGreater(float(cb.cb_fp.grad.abs().sum().item()), 0.0)

    def test_p0_linear_quantize_vgptq_and_rtn_accuracy(self) -> None:
        torch.manual_seed(2)
        lin = nn.Linear(128, 64, bias=True)
        x = torch.randn(16, 128) * torch.linspace(0.5, 4.0, 128)
        H = (x.T @ x) / x.shape[0]
        s_r = torch.from_numpy(deterministic_sign_vector_np("test.sr", 64, 42))
        s_c = torch.from_numpy(deterministic_sign_vector_np("test.sc", 128, 42))
        cb = UniversalP0Codebook(torch.randn(CODEBOOK_ENTRIES, GROUP_DIM) * 0.7)

        idx_r, sgn_r, sig_r, err_rtn = quantize_linear_vgptq(lin.weight.data, cb, s_r, s_c, H=None)
        idx_g, sgn_g, sig_g, err_gptq = quantize_linear_vgptq(lin.weight.data, cb, s_r, s_c, H=H)

        self.assertEqual(idx_g.shape, (64, 32))
        self.assertTrue(int(idx_g.min()) >= 0 and int(idx_g.max()) < CODEBOOK_ENTRIES)
        self.assertEqual(set(torch.unique(sgn_g).tolist()) - {-1, 1}, set())

        mod_rtn = P0Linear(128, 64, cb, idx_r, sgn_r, sig_r, s_r, s_c, bias=lin.bias)
        mod_gptq = P0Linear(128, 64, cb, idx_g, sgn_g, sig_g, s_r, s_c, bias=lin.bias)
        with torch.no_grad():
            y_ref = lin(x)
            y_rtn = mod_rtn(x)
            y_gptq = mod_gptq(x)
        mse_rtn = float(((y_ref - y_rtn) ** 2).mean().item())
        mse_gptq = float(((y_ref - y_gptq) ** 2).mean().item())
        self.assertLessEqual(mse_gptq, mse_rtn * 1.05 + 1e-5)

    def _make_tiny_model(self) -> nn.Module:
        class TinyBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(64, 64, bias=True)
                self.o_proj = nn.Linear(64, 64, bias=False)
                self.gate_proj = nn.Linear(64, 128, bias=False)
                self.up_proj = nn.Linear(64, 128, bias=False)
                self.down_proj = nn.Linear(128, 64, bias=False)
                self.norm = nn.LayerNorm(64)

            def forward(self, x):
                q = self.o_proj(torch.relu(self.q_proj(x)))
                m = self.down_proj(torch.relu(self.gate_proj(q)) * self.up_proj(q))
                return self.norm(q + m)

        return TinyBlock()

    def test_option_a_codebook_scale_only_grad_and_option_b_lora_only_grad(self) -> None:
        torch.manual_seed(3)
        model = self._make_tiny_model()
        stats = quantize_model_to_p0(model, method="rtn", n_kmeans_samples=1024, n_kmeans_iters=6)
        self.assertEqual(stats["layers_quantized"], 5)
        self.assertEqual(stats["codebook_bytes"], 8192)

        snap = snapshot_cb_and_scales(model)
        x = torch.randn(2, 64)

        # Option A: only codebook (8 KB) + row_scales are trainable
        info_a = configure_p0_trainable(model, "codebook_scale")
        expected_a = 2048 * 4 + 64 + 64 + 128 + 128 + 64
        self.assertEqual(info_a["trainable_params"], expected_a)

        out_a = model(x)
        (out_a ** 2).mean().backward()
        self.assertIsNotNone(model.p0_universal_codebook.cb_fp.grad)
        self.assertIsNotNone(model.q_proj.row_scales.grad)
        self.assertIsNone(model.norm.weight.grad)

        # Mutate cb_fp and restore snapshot cleanly
        with torch.no_grad():
            model.p0_universal_codebook.cb_fp.add_(0.25)
        restore_cb_and_scales(model, snap)
        self.assertLess(
            float((model.p0_universal_codebook.cb_fp.detach().cpu() - snap["__codebook__"]).abs().max().item()),
            1e-6,
        )

        # Option B: only lora_A / lora_B are trainable; lora_B=0 starts identical to frozen P0
        with torch.no_grad():
            configure_p0_trainable(model, "frozen")
            y_frozen = model(x)

        info_b = configure_p0_trainable(model, "p0_lora", lora_r=8, lora_alpha=16.0, use_rslora=True)
        self.assertGreater(info_b["trainable_params"], 0)
        with torch.no_grad():
            y_lora_init = model(x)
        self.assertLess(float((y_frozen - y_lora_init).abs().max().item()), 1e-6)

        model.zero_grad(set_to_none=True)
        out_b = model(x)
        (out_b ** 2).mean().backward()
        self.assertIsNone(model.p0_universal_codebook.cb_fp.grad)
        self.assertIsNone(model.q_proj.row_scales.grad)
        self.assertIsNotNone(model.q_proj.lora_B.grad)
        self.assertGreater(float(model.q_proj.lora_B.grad.abs().sum().item()), 0.0)

    def test_cached_w_eff_matches_streaming_p0_forward(self) -> None:
        torch.manual_seed(11)
        model = self._make_tiny_model()
        quantize_model_to_p0(model, method="rtn", n_kmeans_samples=1024, n_kmeans_iters=6)
        x = torch.randn(3, 64)

        configure_p0_trainable(model, "frozen")
        with torch.no_grad():
            y_stream = model(x)
        cache_p0_weights(model, torch.float32)
        with torch.no_grad():
            y_cached = model(x)
        self.assertLess(float((y_stream - y_cached).abs().max().item()), 1e-4)

        # With non-zero LoRA adapter, cached W_eff + LoRA must still match streaming + LoRA
        clear_p0_weight_cache(model)
        configure_p0_trainable(model, "p0_lora", lora_r=8, lora_alpha=16.0, use_rslora=True)
        with torch.no_grad():
            model.q_proj.lora_B.normal_(std=0.05)
            y_lora_stream = model(x)
        cache_p0_weights(model, torch.float32)
        with torch.no_grad():
            y_lora_cached = model(x)
        self.assertLess(float((y_lora_stream - y_lora_cached).abs().max().item()), 1e-4)

        # Clearing cache and re-enabling Option A restores gradients cleanly
        clear_p0_weight_cache(model)
        configure_p0_trainable(model, "codebook_scale")
        model.zero_grad(set_to_none=True)
        (model(x) ** 2).mean().backward()
        self.assertIsNotNone(model.p0_universal_codebook.cb_fp.grad)
        self.assertIsNotNone(model.q_proj.row_scales.grad)

    def test_chunked_lm_loss_matches_full_ce(self) -> None:
        torch.manual_seed(17)

        class _FakeInner(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(32, 64)
                self.q_proj = nn.Linear(64, 64, bias=True)

            def forward(self, input_ids, attention_mask=None, use_cache=False):
                h = torch.tanh(self.q_proj(self.embed(input_ids)))
                return (h,)

        class _FakeCausalLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = _FakeInner()
                self.lm_head = nn.Linear(64, 32, bias=False)

        lm = _FakeCausalLM()
        quantize_model_to_p0(lm, method="rtn", n_kmeans_samples=512, n_kmeans_iters=4)
        configure_p0_trainable(lm, "codebook_scale")

        input_ids = torch.randint(0, 32, (2, 8))
        attention_mask = torch.ones_like(input_ids)
        labels = input_ids.clone()
        labels[:, :3] = -100

        # Reference full-tensor cross entropy + backward
        lm.zero_grad(set_to_none=True)
        h_ref = lm.model(input_ids)[0]
        logits_ref = lm.lm_head(h_ref[:, :-1, :])
        loss_ref = F.cross_entropy(logits_ref.reshape(-1, 32), labels[:, 1:].reshape(-1), ignore_index=-100) / 2.0
        loss_ref.backward()
        ref_cb_grad = lm.p0_universal_codebook.cb_fp.grad.detach().clone()
        ref_scl_grad = lm.model.q_proj.row_scales.grad.detach().clone()

        # Chunked CE (chunk_size=3 across 10 valid tokens)
        lm.zero_grad(set_to_none=True)
        loss_chunk = _chunked_lm_loss_and_backward(
            lm,
            input_ids,
            attention_mask,
            labels,
            grad_accum=2,
            amp_dtype=torch.float32,
            device=torch.device("cpu"),
            scaler=None,
            chunk_size=3,
        )
        self.assertLess(abs(float(loss_ref.item()) - loss_chunk), 1e-6)
        self.assertLess(float((ref_cb_grad - lm.p0_universal_codebook.cb_fp.grad).abs().max().item()), 1e-5)
        self.assertLess(float((ref_scl_grad - lm.model.q_proj.row_scales.grad).abs().max().item()), 1e-5)

        eval_loss = _chunked_lm_loss_eval(lm, input_ids, attention_mask, labels, torch.float32, torch.device("cpu"), chunk_size=3)
        self.assertLess(abs(float(loss_ref.item() * 2.0) - eval_loss), 1e-6)


if __name__ == "__main__":
    unittest.main()
