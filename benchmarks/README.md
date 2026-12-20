# HarnessDistill Benchmarks

This directory contains reproducible evaluation artifacts and statistical scripts for **HarnessDistill** Round-1 (`v0.1.0`), Round-2 (`v0.2.0`), and the expanded Holdout-30 / Django-10 / `blend_50_50` follow-up (`v0.3.0`) on real SWE-bench Verified open-source repository bugs.

Explore every chart, filter, and task × arm outcome interactively at the **[Live Interactive Explorer](https://liubendou.github.io/harness-distill/)**.

## Quick Verification (Zero GPU Required)

```bash
python3 benchmarks/reproduce_report.py
# Or structured JSON output for CI / agents:
python3 benchmarks/reproduce_report.py --json
# Or via the CLI (both flag positions work):
harness-distill benchmarks --json
```

---

## 1. Local Harvest Funnels (Stage A)

| Funnel | Tasks | L1 (`direct_react`, EN) | +L2 Multi-Harness | +L3 Multi-Language | Harvested | Unsolved | Harness Wins | Language Wins |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **Round-1** (`round1_funnel_summary.json`) | 40 | `19/40` (`47.5%`) | `33/40` (`82.5%`) | **`39/40` (`97.5%`)** | 20 | 1 | `direct_react:19`, `claude_code:12`, `pi:5`, `codex:2`, `opencode:1` | `en:33`, `zh:2`, `ja:2`, `ru:2` |
| **Round-2** on `R1-ep3` (`round2_funnel_summary.json`) | 49 | `18/49` (`36.7%`) | `31/49` (`63.3%`) | **`33/49` (`67.3%`)** | 15 | 16 | `direct_react:18`, `pi:7`, `codex:4`, `claude_code:4` | `en:31`, `zh:2` |

---

## 2. Holdout-20 Paired A/B Results (20 Strictly Disjoint Bugs · 40 `en+zh` Trials)

| Comparison / Slice | Trials | Baseline / Ref | Evolved Arm | Δ (pp) | Wins / Regr. | McNemar `1s p` | McNemar `2s p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Initial 7-Bug Split** (R1 vs Base) | 14 | `3/14` (`21.4%`) | `7/14` (`50.0%`) | `+28.57` | `5W / 1L` | `0.10938` | — |
| **Independent 13-Bug Replication** (R1 vs Base) | 26 | `8/26` (`30.8%`) | `9/26` (`34.6%`) | `+3.85` | `2W / 1L` | `0.50000` | — |
| **Holdout-20 `en+zh`: R1-ep3 vs Base** | 40 | `11/40` (`27.5%`) | `16/40` (`40.0%`) | `+12.50` | `7W / 2L` | `0.08984` | — |
| **Holdout-20 `zh`: R1-ep3 vs Base** | 20 | `4/20` (`20.0%`) | `8/20` (`40.0%`) | `+20.00` | `4W / 0L` | `0.06250` | — |
| **Holdout-20 `en`: R1-ep3 vs Base** | 20 | `7/20` (`35.0%`) | `8/20` (`40.0%`) | `+5.00` | `3W / 2L` | `0.50000` | — |
| **Holdout-20 `en+zh`: R2-ep3 vs Base** | 40 | `11/40` (`27.5%`) | **`17/40` (`42.5%`)** | **`+15.00`** | `9W / 3L` | `0.07300` | — |
| **Holdout-20 `zh`: R2-ep3 vs Base** | 20 | `4/20` (`20.0%`) | **`9/20` (`45.0%`)** | **`+25.00`** | **`5W / 0L`** | **`0.03125` (< 0.05)** | — |
| **Holdout-20 `en`: R2-ep3 vs Base** | 20 | `7/20` (`35.0%`) | `8/20` (`40.0%`) | `+5.00` | — | — | — |
| **Holdout-20 `en+zh`: R2-ep3 vs R1-ep3** | 40 | `16/40` (`40.0%`) | `17/40` (`42.5%`) | `+2.50` | `4W / 3L` | `0.50000` | — |
| **Holdout-20 `en+zh`: `blend_50_50` vs Base** | 40 | `11/40` (`27.5%`) | `15/40` (`37.5%`) | `+10.00` | `8W / 4L` | `0.19385` | `0.38770` |

- **Unique Holdout-20 bugs solved**: Base `8/20` · R1-ep3 `10/20` · R2-ep3 `10/20` · `blend_50_50` `10/20`.
- **Distinct Holdout-20 repos solved**: Base `2/5` · R1-ep3 `2/5` · **R2-ep3 `4/5`** (`requests`, `sphinx` unlocked) · **`blend_50_50` `4/5`**.
- **Holdout-20 Union Oracle**: `r1|r2` = `20/40 (50.0%)`; `r1|r2|blend_50_50` = **`23/40 (57.5%)`** (`blend_50_50` uniquely solved `psf__requests-1142 en`, `sphinx-doc__sphinx-11445 zh`, `sympy__sympy-19495 zh`).

---

## 3. Expanded Holdout-30 & Fresh Django-10 (`round2_holdout_ab_30bug.json`)

| Slice | Trials | Base (`0.0`) | R1-ep3 (`v0.1.0`) | R2-ep3 (`v0.2.0`) | Key Exact McNemar Stats |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Django-10 (fresh `en+zh`)** | 20 | `12/20` (`60.0%`, `7/10` bugs) | **`14/20` (`70.0%`, `9/10` bugs)** | `11/20` (`55.0%`, `7/10` bugs) | R1 vs Base: `+10.0 pp`, `5W/3L`, `1s p=0.36328`, `2s p=0.72656` · R2 vs Base: `-5.0 pp`, `2W/3L`, `1s p=0.8125`, `2s p=1.0` |
| **Holdout-30 `en+zh` (combined)** | 60 | `23/60` (`38.3%`, `15/30` bugs, `3/6` repos) | **`30/60` (`50.0%`, `19/30` bugs, `3/6` repos)** | `28/60` (`46.7%`, `17/30` bugs, **`5/6` repos**) | R1 vs Base: `+11.67 pp`, `12W/5L`, `1s p=0.07173`, `2s p=0.14346` · R2 vs Base: `+8.33 pp`, `11W/6L`, `1s p=0.16615`, `2s p=0.33231` |
| **Holdout-30 `zh` subset** | 30 | `10/30` (`33.3%`) | **`16/30` (`53.3%`)** | `13/30` (`43.3%`) | R1 vs Base `zh`: **`+20.0 pp`, `7W/1L`, `1s p=0.03516` (< 0.05)**, `2s p=0.07031` |
| **Holdout-30 `en` subset** | 30 | `13/30` (`43.3%`) | `14/30` (`46.7%`) | **`15/30` (`50.0%`)** | — |
| **R1-ep3 vs R2-ep3 (complementary)** | 60 | — | `30/60` | `28/60` | `8W/6L`, `1s p=0.39526`, `2s p=0.79053` · **Union Oracle `r1|r2` = `36/60` (`60.0%`)** |

> **Statistical Note**: Overall `Holdout-30` (`R1 30/60`, `R2 28/60` vs Base `23/60`) and `Holdout-20` overall (`R1 16/40`, `R2 17/40` vs Base `11/40`) show positive trends (`1s p = 0.07173`–`0.16615`) that do **not** cross `α = 0.05` overall at `N = 40–60`. Statistical significance at 1-sided `α = 0.05` is achieved on the **Chinese (`zh`) subsets**: `R2-ep3` on Holdout-20 `zh` (`5W/0L`, `1s p = 0.03125`) and `R1-ep3` on Holdout-30 `zh` (`7W/1L`, `1s p = 0.03516`).

### Per-Repo Trial Matrix (`Holdout-30` + `blend_50_50`)

| Repository | Base (`0.0`) | R1-ep3 (`v0.1.0`) | R2-ep3 (`v0.2.0`) | `blend_50_50` (Holdout-20 only) |
| :--- | :---: | :---: | :---: | :---: |
| `django/django` | `12/20` | **`14/20`** | `11/20` | *not run* |
| `pytest-dev/pytest` | `2/8` | `6/8` | **`7/8`** | `6/8` |
| `sympy/sympy` | `9/22` | **`10/22`** | `8/22` | `7/22` |
| `sphinx-doc/sphinx` | `0/6` | `0/6` | **`1/6`** | **`1/6`** |
| `psf/requests` | `0/2` | `0/2` | **`1/2`** | **`1/2`** |
| `pylint-dev/pylint` | `0/2` | `0/2` | `0/2` | `0/2` |

---

## 4. Methodology, Disclosures & Anti-Leakage Guarantees

1. **Zero Train/Test Overlap**: Held-out evaluation bugs are strictly disjoint from training tasks (`set(train) & set(holdout) == ∅`).
2. **Hermetic Git Sandboxes**: Every trial runs in a fresh `git archive <base_commit> | tar -x` single-commit sandbox (`git log --all` returns 1 commit).
3. **Seeded Holdout-20 Rows Disclosure**: As documented in `round2_holdout_ab_20bug.json` and `round2_holdout_ab_30bug.json` (`"note"` field), the `base` and `r1_ep3` Holdout-20 rows are seeded from Round-1 archived A/B eval reports; all `Django-10`, `r2_ep3`, and `blend_50_50` rows were evaluated fresh in opaque `ws_<hash>` sandboxes. `blend_50_50` was evaluated on Holdout-20 (40 trials) only, not Django-10.
4. **Active Anti-Cheating Guard & API Errors Recorded**:
   - Protected test-path modifications were blocked and scored as failures on `django__django-15695` (`base/zh`, `r1_ep3/en`, `r2_ep3/en`, `r2_ep3/zh`) and `sphinx-doc__sphinx-11510/en` (`r1_ep3`).
   - `sympy__sympy-19495/zh` hit `HTTP 400` (context limit) in `r2_ep3` and is counted as a failure.
5. **External Artifacts Note**: Raw dataset snapshots (`75` / `133` trajectories) and GGUF LoRA weights (`95.7 MB`, `440/440` tensors) are hosted on HuggingFace; cloud training cost figures (`R1: ¥13.75 / ~$1.90`, `R2: < ¥20 / ~$2.50`) and peak VRAM (`20.6/84 GB`) reflect recorded runs on `1× RTX PRO 6000D`.
6. **Deep Post-Hoc Dataset Audit**: Round-2 weights trained on the pre-deep-scrub 133-trajectory snapshot; the public HuggingFace Round-2 dataset scrubbed an additional `502` implicit leak sentences, `837` benchmark meta sentences, and all host paths (`0` remaining).

---

## 5. Re-Running Live A/B Evaluation Locally

```bash
# 1. Start local llama-server with hot-swap LoRA disabled by default (scale=0.0)
MODEL_PATH=/path/to/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf \
LORA_PATH=/path/to/round2-epoch3.gguf \
  bash scripts/start_qwen4_ab_fast.sh

# 2. Run paired Base (scale=0.0) vs LoRA (scale=1.0) evaluation
python scripts/ab_eval_lora.py \
  --tasks data/tasks/eval_holdout_20.jsonl \
  --languages en,zh \
  --lora-ids 0 --all-lora-ids 0 \
  --arm-names r2_ep3 \
  --out benchmarks/results/my_ab_eval.json
```

Community evaluations submitted via [`.github/ISSUE_TEMPLATE/community_eval.yml`](../.github/ISSUE_TEMPLATE/community_eval.yml) are welcome — including negative results and regressions!
