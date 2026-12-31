# T09 / S9 — V2 Training and Evaluation Report

Status: t4 implementation self-check complete; independent verification (t5) and
review (t6) are still required. This is the author report, not self-approval.

## 1. Executive decision

Default v2 mode: **free_aa**. The v2 model is **clearly non-inferior** to the
existing v1 checkpoint on the same clean 5-CV folds under the stated margin.
All four primary metrics are substantially better than the optimistic v1
reference, and leakage controls pass.

| Model | Accuracy | MCC | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|
| v1 checkpoint (contaminated/optimistic) | 0.6770 ± 0.0098 | 0.3374 ± 0.0295 | 0.7150 ± 0.0205 | 0.7374 ± 0.0160 |
| v2 free_aa (default) | 0.8125 ± 0.0233 | 0.6106 ± 0.0495 | 0.8250 ± 0.0262 | 0.8696 ± 0.0154 |
| v2 peptide_bond | 0.8092 ± 0.0197 | 0.6029 ± 0.0428 | 0.8230 ± 0.0315 | 0.8696 ± 0.0157 |

Values are mean ± sample std across the five identity-grouped folds; 95% CI
and per-fold values are in `results/cv_metrics.json` and `results/cv_summary.csv`.

The conditional CoreAdapter proposal is included because the non-inferiority
gate passed: `reports/coreadapter_dual_track_proposal.md`. It is a proposal
only; no `app/`, `predict/`, `final_model/`, `tests/`, `render.yaml`, or
`docker/` file was changed.

## 2. What was trained and how

- Architecture: the v1 `CombinedModel` (xLSTM + MPNN + hierarchical fusion),
  with identical 84 state_dict keys. Parameter shapes match except the two
  sLSTM `_recurrent_kernel_` tensors: v1 stores `(4, 32, 128)` and v2 stores
  `(4, 128, 32)`; §4 documents the CUDA-to-vanilla backend-layout conversion.
  A CPU-compatible copy is in `reproduce/v2/model_def.py`. The only runtime
  difference is the xLSTM sLSTM backend: v1 hardcodes `"cpu"`, which
  `xlstm 2.0.2` rejects on this host; v2 uses the supported `"vanilla"`
  backend.
- v2 training data: `data/v2/combined_v2_clean.csv`, 3,093 rows
  (1,262 positive / 1,831 negative), all 156 conflict sequences excluded.
- 5-CV: the t3 identity-grouped folds, zero cluster overlap in every fold.
- Training config: 4 fixed epochs, batch size 128, Adam lr 5e-4, weight decay
  3e-3, seed 221316, CPU, threshold 0.5. No early stopping or model selection
  on test folds or external data.
- v2 final artifact: trained on all 3,093 clean rows with the same fixed
  configuration. CV metrics come from the five fold models; the final
  all-data artifact is not itself CV-evaluated.
- Reproducible commands:
  - `cd Multi_AOP_FastAPI && .venv311/bin/python -m reproduce.v2.train_v2 --mode <free_aa|peptide_bond> --fold <0..4> --epochs 4 --threads 5`
  - `cd Multi_AOP_FastAPI && .venv311/bin/python -m reproduce.v2.train_final --mode free_aa --stem v2_default --epochs 4 --threads 10`
  - `cd Multi_AOP_FastAPI && .venv311/bin/python -m reproduce.v2.evaluate_v2`
  - `cd Multi_AOP_FastAPI && .venv311/bin/python -m reproduce.v2.evaluate_external --mode free_aa --artifact v2_default_state_dict.pt`

## 3. v2 artifacts and safe loading

Artifacts are local and excluded from git by
`reproduce/v2/artifacts/.gitignore`; the hash manifest is committed.

| Artifact | Bytes | SHA-256 | Load check |
|---|---:|---|---|
| `reproduce/v2/artifacts/v2_default_state_dict.pt` | 3,020,714 | `60b634ff7a81784e5a668ce2194cd3aaaeffe267d93963d428d309bc0b360b28` | `torch.load(..., weights_only=True)` OK; strict load OK |
| `reproduce/v2/artifacts/v2_default.safetensors` | 3,001,928 | `ccd85b99cbb481b30532d683300d50a3dea7392d55ea015e128da7587c4ec9ae` | `safetensors.torch.load_file` OK; strict load OK |

`results/oof_v1.csv`, `results/oof_v2_free_aa.csv`, and
`results/oof_v2_peptide_bond.csv` cover all 3,093 clean sequences exactly once.
The v2 state_dict is a pure tensor mapping; there are no numpy scalars,
optimizer states, or metrics pickled into it.

## 4. v1 reference and contamination caveat

v1 is **not** a clean held-out reference:

- `final_model/multi_aop_train.py:184` used `external_aop.csv` as `val_dir`;
  `:134-149` selected the best checkpoint by `val_acc` on that loader.
- The v1 checkpoint was trained on the full combined data, including sequences
  that appear in the v2 test folds.

Consequently, v1's 5-CV and external numbers are optimistic/contaminated.
The non-inferiority test is therefore conservative: v2 must not fall more
than 0.02 below an *optimistic* v1 reference on every primary metric. v2
exceeds v1 on Accuracy, MCC, PR-AUC, and ROC-AUC, so the gate passes even with
that caveat.

v1 was evaluated with v1 encoding (A=0, I=L) and a CPU-compatible conversion
of its two CUDA-backend sLSTM `_recurrent_kernel_` tensors from `(4, 32, 128)`
into the vanilla layout `(4, 128, 32)`. Strict state_dict loading succeeds.
No CUDA host was available, so exact numerical equivalence to a CUDA run was
not independently checked; this is a residual risk for the v1 reference
numbers.

## 5. Ablation: free-AA vs peptide-bond SMILES

Both modes were trained on the same five folds with the same budget. Default
selection uses mean MCC (tie-break PR-AUC, ROC-AUC, Accuracy) and never uses
external data.

| Metric | free_aa (default) | peptide_bond | Delta (peptide - free) |
|---|---:|---:|---:|
| Accuracy | 0.8125 ± 0.0233 | 0.8092 ± 0.0197 | -0.0032 |
| MCC | 0.6106 ± 0.0495 | 0.6029 ± 0.0428 | -0.0077 |
| PR-AUC | 0.8250 ± 0.0262 | 0.8230 ± 0.0315 | -0.0020 |
| ROC-AUC | 0.8696 ± 0.0154 | 0.8696 ± 0.0157 | 0.0000 |
| Brier | 0.1426 ± 0.0122 | 0.1430 ± 0.0105 | +0.0004 |
| ECE | 0.0515 ± 0.0108 | 0.0455 ± 0.0057 | -0.0060 |

`free_aa` is the default because it has higher mean MCC, Accuracy, and PR-AUC,
ties on ROC-AUC, and slightly better Brier. `peptide_bond` has slightly lower
ECE, but the difference is small relative to fold variance and does not
offset its lower MCC. No evidence justifies the extra complexity of the
peptide-bond graph for this dataset/budget.

## 6. Calibration

Pooled out-of-fold reliability curves are in
`reports/calibration_curve.png`; bin data are in `results/calibration.csv`.

| Model | Brier (mean ± std) | ECE (mean ± std) |
|---|---:|---:|
| v1 checkpoint | 0.2638 ± 0.0070 | 0.2395 ± 0.0067 |
| v2 free_aa | 0.1426 ± 0.0122 | 0.0515 ± 0.0108 |
| v2 peptide_bond | 0.1430 ± 0.0105 | 0.0455 ± 0.0057 |

v1 is severely under-confident/calibration-shifted relative to its observed
positive rate; both v2 curves track the diagonal much more closely. The
readable plot is `reproduce/v2/reports/calibration_curve.png` and the exact
bins are in `reproduce/v2/results/calibration.csv`.

## 7. External set: recall/sensitivity only

The external set is 53 all-positive sequences (0 overlap, length 11-68,
4 sequences >50 AA). Accuracy, MCC, ROC-AUC, and PR-AUC are not valid external
metrics here; only recall/sensitivity is reported.

| Metric | v2 default (clean) | v1 checkpoint (contaminated) |
|---|---:|---:|
| Recall on 49 sequences <=50 AA | **0.7755** (38/49) | 0.4082 (20/49) |
| All-53 windowed recall | **0.7925** (42/53) | 0.4340 (23/53) |
| 4-long N-terminal `[:50]` sensitivity | **0.7500** (3/4) | 0.7500 (3/4) |

Windowing protocol: 50-AA window, stride 25, plus an end-anchored final
window; aggregate maximum probability. `external_aop.csv` is never used by
`train_v2.py` or `train_final.py` (verified by `verify_v2.py`). The v2 final
artifact is trained only on the 3,093 clean rows.

Long-sequence detail:

| Name | Length | v2 windowed | v2 N-terminal `[:50]` | v1 windowed | v1 N-terminal `[:50]` |
|---|---:|---:|---:|---:|---:|
| AP01373 | 68 | 0.6532 | 0.3023 | 0.3542 | 0.1334 |
| FMDB728 | 57 | 0.7722 | 0.7618 | 0.8709 | 0.8709 |
| FMDB722 | 53 | 0.7543 | 0.7543 | 0.8804 | 0.8789 |
| FMDB729 | 52 | 0.8066 | 0.8024 | 0.9025 | 0.8943 |

The AP01373 case shows why silent N-terminal truncation is wrong: v2's
windowed score is 0.6532 (positive at 0.5) while the `[:50]` sensitivity score
is 0.3023. The evaluation reports both views explicitly.

## 8. Leakage and v1/v2 integrity evidence

- Clean data: 3,093 unique sequences; 156 conflict sequences excluded.
- Identity clusters: 3,063, from 97,200 length-compatible pairs and 31 links.
- Fold overlap: `[0, 0, 0, 0, 0]`; no cluster spans folds.
- External overlap with combined: 0.
- `train_v2.py` and `train_final.py` do not reference `external_aop`.
- v1 weights unchanged:
  - `predict/model/best_model_Oct13.pth` = `f6fe42e2...35576`
  - `final_model/best_combined_model.pth` = `916fa08b...0dd1`
- Original CSVs unchanged:
  - combined = `f4ef313f...e6578`
  - external = `5757afbb...087f3`
- v1 inference contract (`predict/`) untouched.

## 9. Verification commands and exit codes

| Command | Exit | Result |
|---|---:|---|
| `Multi_AOP_FastAPI/.venv311/bin/python Multi_AOP_FastAPI/reproduce/v2/verify_v2.py` | 0 | End-to-end data/leakage/artifact/metrics/external checks; see output below |
| `Multi_AOP_FastAPI/.venv311/bin/python -m unittest discover -s Multi_AOP_FastAPI/reproduce/v2/tests -v` | 0 | 16 tests OK |
| `git -C Multi_AOP_FastAPI diff --cached --name-only` | 0 | Only the two pre-existing `.pth` pointers remain staged |
| `cd Multi_AOP_FastAPI && .venv311/bin/python -m reproduce.v2.evaluate_v2` | 0 | Wrote `cv_metrics.json`, `cv_summary.csv`, `calibration.csv`, calibration plot |
| `cd Multi_AOP_FastAPI && .venv311/bin/python -m reproduce.v2.evaluate_external --mode free_aa --artifact v2_default_state_dict.pt` | 0 | Wrote `external_metrics.json`, `external_predictions.csv` |
| `cd Multi_AOP_FastAPI && .venv311/bin/python -m reproduce.v2.train_final --mode free_aa --stem v2_default --epochs 4 --threads 10` | 0 | Wrote both artifacts and `v2_default_manifest.json` |

`verify_v2.py` checks: clean counts, fold leakage, original/v1 hashes, encoding
contract, RDKit validity, artifact sizes/hashes, `weights_only=True` load,
safetensors load, strict model load, single-sequence forward pass, OOF metric
recomputation against `cv_metrics.json`, external recall-only fields, and the
conditional proposal rule. It also checks that `train_v2.py` and
`train_final.py` contain no `external_aop` reference.

## 10. Commit discipline rationale

T09 commits:

- `e343a9c` `feat: add clean v2 dataset and sequence encoding`
- `74ee145` `docs: record v2 data audit and encoding protocol`
- `1532c28` `feat: train and evaluate leakage-free v2 model`
- `6d2830d` `docs: report v2 evaluation and dual-track proposal`
- t7 repair commit: enforce the v1 checkpoint SHA-256 before unpickling,
  correct the 84-key/two-kernel wording, set the CV epoch default to 4, and
  add the fail-closed loader regression test

`e343a9c` has 11 files / 7,435 insertions because it includes six generated
data artifacts (6,158 lines); code and tests are ~1,277 lines. `1532c28` has
20 files / 14,495 insertions because it includes three 3,093-row OOF CSVs
(9,282 lines) and two large metrics JSON files (~3,702 lines); implementation
and verification scripts are ~1,100 lines. These generated artifacts are the
required evaluation evidence, not app changes. Both commits are path-scoped;
neither includes outside-scope files or weight binaries. Total T09 commits:
five (four delivery commits plus one mandatory review-repair commit).

## 11. CR-D1..D7 self-audit

Author mirror self-audit only; t5/t6 remain independent.

| Dimension | Weight | Status | Evidence / notes |
|---|---:|---|---|
| CR-D1 Plan Compliance | 20% | PASS (self-audit) | v2 uses clean 3,093 rows, fixed identity folds, no external training/selection; all requested metrics and artifacts present; no out-of-scope edits. |
| CR-D2 Architecture | 15% | PASS (self-audit) | v2 model duplicates only the CPU-compatible architecture; training/evaluation separated; artifacts are pure state_dict/safetensors; no circular imports. |
| CR-D3 DB/ORM Schema | 15% | N/A | No DB/ORM/schema changes. |
| CR-D4 Cross-Module | 15% | PASS (self-audit) | v1 `predict/` untouched; v1 checkpoint converted only in-memory for baseline evaluation; no app changes. |
| CR-D5 Security/OWASP | 20% | PASS (self-audit) | `weights_only=True` for v2 artifacts; `load_v1_model` enforces the pinned SHA-256 before `weights_only=False` unpickling and fails closed on mismatch; regression test added; no network/user-controlled paths. |
| CR-D6 Performance | 10% | PASS (self-audit) | CPU training ~23.5 min for all 10 CV models; final model 206.6 s; inference is small; no new dependency. |
| CR-D7 Design Pattern | 5% | PASS (self-audit) | Shared metrics/data helpers; one model definition; no speculative abstraction; generated artifacts kept separately with local ignore. |

## 12. Limitations and residual risks

- v1 is contaminated/optimistic; its metrics are only a conservative
  non-inferiority reference, not a clean baseline.
- v1 CUDA-to-vanilla kernel conversion was validated by strict state_dict
  loading and xLSTM backend layout, not by a CUDA numerical reference.
- Fixed 4-epoch budget is a compromise for CPU reproducibility; no
  hyperparameter search was performed. Fold 1 is the weakest (MCC 0.5307).
- External set is all-positive; only recall/sensitivity is valid. The 4 long
  sequences are reported both windowed and under `[:50]` sensitivity.
- `peptide_bond` is not preferred: slightly lower MCC/Accuracy/PR-AUC and
  nearly identical ROC-AUC. If later compute allows, longer training or
  hyperparameter search may change this.
- The v2 final all-data artifact is not itself CV-evaluated; CV numbers are
  from fold models.
- The CoreAdapter proposal is design-only. Wiring v2 into `app/` requires
  separate approval and API-contract tests; v1 remains the default.
- Q1 remains open: the two staged `.pth` LFS pointers are untouched, and no
  `.pth`/`.pt`/`.safetensors` binary is committed.
