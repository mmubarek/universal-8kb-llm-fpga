# Dialect Multi-LoRA Quantitative Eval Scorecard (`qwen25_coder_3b_p0_lora_rtl`)

| Role | Variant | Passed (`sim + format`) | Format / Hygiene | Verilator / Golden Pass | Sim / Mutant Kill | Easy \| Med \| Hard | Median LOC |
|---|---|---:|---:|---:|---:|---:|---:|
| `rtl` | `base` | **`4/15`** | `14/15` | `12/15` | `4/15` | `4/5 | 0/5 | 0/5` | `28` |
| `rtl` | `lora` | **`6/15`** | `15/15` | `10/15` | `6/15` | `3/5 | 2/5 | 1/5` | `21` |
| `rtl` | `p0_zero_shot` | **`4/15`** | `15/15` | `9/15` | `4/15` | `3/5 | 1/5 | 0/5` | `29` |
