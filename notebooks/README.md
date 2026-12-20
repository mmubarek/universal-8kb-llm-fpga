# Google Colab Reproduction Notebooks

Colab notebooks referenced in Section 1 and Section 4 of the preprint in this directory:

1. **`qwen25_weight_synthesis_experiments.ipynb`**
   - Qwen2.5-0.5B MLP ablation: cross-layer regression failure (Linear SVD, Chebyshev, PWL LUT, Tile-Affine, RAFT overfitting) vs. Block-64 Hadamard rotation and Vector-GPTQ (Table 1 of the preprint).
2. **`qwen25_3b_fpga_vq_experiments.ipynb`**
   - Full-Transformer `Qwen2.5-3B-Instruct` scaling (36 layers × 7 projections) comparing per-family FP16 vs. Universal 8 KB INT8 Vector-GPTQ (`P0`) on WikiText-2 PPL, Top-64 KL, and 200-question ARC-Easy (Table 2 of the preprint).
3. **`qwen25_3b_e4_int8_entropy_bonsai.ipynb`**
   - 12-bit index Shannon entropy / Huffman optimality verification (2.986 b/W), INT8 codebook precision validation, and zero-shot Bonsai structured pruning comparison.
