# T09 / S9 — V2 Data and Encoding Foundation

Status: t3 self-checks pass; independent verification (t5) and review (t6) are still required.
This is the author self-audit, not a substitute for Maker != Checker.

## 1. Inputs and immutability

Original files were read only; SHA-256 values are enforced by
`reproduce/v2/prepare_data.py:26-27` and re-checked in tests.

| File | SHA-256 |
|---|---|
| `data/combined/combined_data.csv` | `f4ef313fdbd7692a2b0ed5c24e639ef18f3a5369075c474e74ba92ff6a3e6578` |
| `final_model/external_aop.csv` | `5757afbb661f553deb5bf6806dedf23c7b4c626dd841f5a4ca481e1c434087f3` |

Q1 remains open: the two staged `.pth` entries are LFS pointer conversions;
their objects are not on `origin`. T09 leaves them staged and untouched and
does not commit v2 weight binaries.

## 2. Cleaning rule and counts

Input rows: 5,235. Input unique sequences: 3,249.
Multi-row sequences: 1,596 = 1,440 pure-label duplicated + 156 conflicting.
Excess rows: 1,986. Pure-label sequences: 3,093 = 1,262 positive + 1,831
negative.

Arithmetic correction to the task brief: 1,262 + 1,831 = 3,093 pure
sequences, not 3,249. The 3,249 figure is the input unique count including
the 156 conflict sequences. The clean modeling set is 3,093.

Conflict patterns and the chosen rule:

| Pattern | Sequences |
|---|---:|
| `(0,1,1)` | 85 |
| `(0,1)` | 68 |
| `(0,0,1,1)` | 2 |
| `(0,0,1)` | 1 |

Chosen primary rule: exclude all 156 conflict sequences (402 rows) without
inferring labels. This is deterministic, label-agnostic, and avoids unstable
source-priority assumptions.

| Rule | Total | Positive | Negative |
|---|---:|---:|---:|
| Exclude all conflicts (chosen) | 3,093 | 1,262 | 1,831 |
| Majority vote, ties excluded | 3,179 | 1,347 | 1,832 |
| Majority vote, ties positive | 3,249 | 1,417 | 1,832 |
| Majority vote, ties negative | 3,249 | 1,347 | 1,902 |

Source priority is not used: the combined CSV has no source column, provenance
was inferred from name prefixes, and t2 found the result flips ~150 labels
when priority changes.

## 3. Identity-grouped 5-CV

Protocol: exact dedup first; normalized Levenshtein identity
`1 - edit_distance(a,b)/max(len(a),len(b))`; link pairs with `10*d <= max_len`
(>= 0.90); connected components form clusters; `StratifiedGroupKFold(n_splits=5,
shuffle=True, random_state=42)` assigns folds by cluster.

Result: 3,063 clusters (3,045 singletons, 18 multi-member; size distribution
`{1:3045, 2:10, 3:5, 4:2, 5:1}`; largest 5). 97,200 length-compatible pairs
checked; 31 links; 0 mixed-label clusters. Every fold has zero train/test
cluster overlap.

| Fold | Train | Test | Test positive | Test negative | Test clusters | Overlap |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 2,474 | 619 | 253 | 366 | 613 | 0 |
| 1 | 2,474 | 619 | 253 | 366 | 613 | 0 |
| 2 | 2,475 | 618 | 252 | 366 | 612 | 0 |
| 3 | 2,474 | 619 | 252 | 367 | 613 | 0 |
| 4 | 2,475 | 618 | 252 | 366 | 612 | 0 |

The split is saved as `fold` + `cluster_id` in `data/v2/combined_v2_clean.csv`
and summarised in `data/v2/folds.json`.

## 4. External set and >50 AA handling

Audited external set: 53 rows, 53 unique sequences and names, all labels `1`,
0 overlap with combined, length 11-68 AA, 49 sequences <= 50 AA, 4 sequences
> 50 AA:

| Name | Length | Windows |
|---|---:|---|
| AP01373 | 68 | `0:50`, `18:68` |
| FMDB728 | 57 | `0:50`, `7:57` |
| FMDB722 | 53 | `0:50`, `3:53` |
| FMDB729 | 52 | `0:50`, `2:52` |

External evaluation is recall/sensitivity only. Accuracy, MCC, ROC-AUC and
PR-AUC are undefined or uninformative when every label is positive. The
protocol for t4 is:

1. `recall_le50` on the 49 sequences <= 50 AA.
2. Windowed recall on all 53: window 50, stride 25, plus an end-anchored
   final window; aggregate max probability; record per-sequence scores.
3. N-terminal `[:50]` truncation sensitivity for the 4 long sequences,
   reported explicitly and never passed off as full-sequence evaluation.

The v1 caveat is recorded: `final_model/multi_aop_train.py:184` used
`external_aop.csv` as `val_dir`, and `:134-149` selected the best checkpoint by
`val_acc` on that loader. v1 external recall is therefore contaminated and
optimistic. v2 must freeze external for evaluation only; non-inferiority is
decided primarily on internal 5-CV.

## 5. V2 encoding and SMILES

`reproduce/v2/encoding.py` is independent from v1 `predict/`.

- `PAD_IDX = 0`, `VOCAB_SIZE = 21` (`encoding.py:15-16`).
- 20 standard AAs map to 1..20 in the existing v1 order shifted by one
  (`encoding.py:20-24`). Alanine is token 1, never padding.
- `encode_sequence(..., truncate=False)` raises on >50 AA; truncation requires
  the explicit `truncate=True` opt-in (`encoding.py:72-85`).
- `I` SMILES is corrected to `CCC(C)C(N)C(=O)O`; `L` remains
  `CC(C)CC(N)C(=O)O` (`encoding.py:40-41`). All 20 free-AA SMILES and all 20
  peptide single residues were parsed by RDKit; I and L canonicalise
  differently.
- `free_aa_smiles` dot-joins free amino acids; `peptide_smiles` uses
  `Chem.MolFromSequence` and canonicalises a single connected peptide with
  real amide bonds (`encoding.py:122-144`). For `AG`, the free form has 2
  fragments and 0 amide matches; the peptide form has 1 fragment and 1 amide
  match.
- `sequence_to_graph` builds a 12-feature atom / 3-feature bond PyG graph for
  either mode (`encoding.py:192-197`).
- Windowing is explicit: `window_spans(68)` -> `[(0,50),(18,68)]`;
  `window_spans(53)` -> `[(0,50),(3,53)]` (`encoding.py:101-112`).

Full-data validation: both SMILES modes built and parsed for all 3,146
sequences (3,093 clean + 53 external) with 0 failures. Both graph modes built
for all 3,093 clean sequences with 0 failures.

## 6. Generated artifacts

Under `Multi_AOP_FastAPI/data/v2/`:

- `combined_v2_clean.csv` — 3,093 rows with `label`, `source`, `sources`,
  `n_rows`, `cluster_id`, `cluster_size`, `fold`.
- `identity_clusters.csv` — one row per identity cluster.
- `folds.json` — 5-CV protocol, per-fold counts, zero-overlap proof.
- `external_aop_frozen.csv` — byte-identical external copy.
- `external_aop_audit.csv` — lengths, >50 flags, window spans.
- `manifest.json` — input audit, conflict alternatives, hashes, runtime.

## 7. Verification evidence

- `Multi_AOP_FastAPI/.venv311/bin/python -m reproduce.v2.prepare_data` -> exit 0
  (inside `Multi_AOP_FastAPI`); 3,093 clean rows, 1,262 pos, 1,831 neg,
  3,063 clusters, 5 folds, 0 overlap, 4 external >50 AA.
- `Multi_AOP_FastAPI/.venv311/bin/python -m unittest discover -s
  Multi_AOP_FastAPI/reproduce/v2/tests -v` -> exit 0; 14 tests passed.
- Determinism: two consecutive generations produced identical SHA-256 for all
  `data/v2/*` files (`diff` exit 0).
- Original hashes rechecked after generation; values match the table in §1.
- Staged state rechecked: `git -C Multi_AOP_FastAPI diff --cached --name-only`
  still lists only the two pre-existing `.pth` pointers.

## 8. CR-D1..D7 self-audit

This table is the author's mirror self-audit; t5/t6 remain independent.

| Dimension | Weight | Status | Evidence / notes |
|---|---:|---|---|
| CR-D1 Plan Compliance | 20% | PASS (self-audit) | Only `reproduce/v2/` and `data/v2/` written; inputs immutable; counts and conflict rule match t2; no v1/app/final_model/docker/render/test edits. |
| CR-D2 Architecture | 15% | PASS (self-audit) | Encoding separated from data preparation; pure functions; deterministic outputs; package independent of v1. |
| CR-D3 DB/ORM Schema | 15% | N/A | No database, ORM, or schema changes. |
| CR-D4 Cross-Module | 15% | PASS (self-audit) | No v1 `predict/` imports or edits; new package uses only standard libs + installed pandas/numpy/sklearn/RDKit/PyG/torch; manifest records contract. |
| CR-D5 Security/OWASP | 20% | PASS (self-audit) | No network, no `eval`, no pickle loads, no user-controlled paths; input SHA-256 pinned; unknown AAs raise; external frozen copy hash-checked. |
| CR-D6 Performance | 10% | PASS (self-audit) | 97,200 pair checks; SMILES cached; full 3,146-sequence SMILES validation in ~1.5 s; graph validation 3,093 sequences in ~8 s on CPU. |
| CR-D7 Design Pattern | 5% | PASS (self-audit) | Small functions, no speculative abstraction, no new dependency; one shared encoding module for both SMILES modes. |

## 9. Residual risks and handoff to t4

- The 156 conflict sequences are excluded, not resolved; this is the chosen
  conservative rule. Report the 3,093 clean set, not 3,249, as the modeling
  set.
- Identity clustering covers exact + >=90% normalized Levenshtein only; no
  remote-homology or MSA-based leakage test was performed. This is a known
  limitation of the requested split.
- v1 external recall is contaminated by v1's checkpoint selection on the
  external set; v2 non-inferiority must be decided primarily on 5-CV.
- External set has no negatives; only recall/sensitivity is valid.
- The 4 external sequences >50 AA require explicit windowed or
  truncation-sensitivity handling in t4; do not silently slice to 50.
- v2 `peptide_bond` graphs are valid but larger/different in atom count than
  the free-AA baseline; t4 must use identical folds/seeds/budget for the
  ablation.
- Q1 LFS issue is still open; do not commit `.pth` or `.safetensors` weights.
