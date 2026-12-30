# Proposal: CoreAdapter v1/v2 Dual-Track Model Selection

Status: **proposal only**. No `app/`, `predict/`, `final_model/`, `tests/`,
`render.yaml`, or `docker/` file was changed. Requires user approval and a
separate implementation task.

## 1. Why this is proposed

T09 v2 passes the leakage-free non-inferiority gate on the same clean 5-CV
folds:

| Model | Accuracy | MCC | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|
| v1 checkpoint (contaminated) | 0.6770 | 0.3374 | 0.7150 | 0.7374 |
| v2 free_aa (default) | 0.8125 | 0.6106 | 0.8250 | 0.8696 |

v2 external recall is also higher (49 <=50: 0.7755 vs contaminated v1 0.4082;
all-53 windowed: 0.7925 vs 0.4340). v2 artifacts are pure `state_dict` +
safetensors and load with `weights_only=True`. The v2 encoding fixes the
alanine-padding collision and the isoleucine/leucine SMILES bug.

## 2. Current coupling to avoid breaking

`app/adapters/core_adapter.py` currently imports:

- `CombinedModel` from `predict/aop_def.py`
- `aa_to_int`, `aa_to_smiles`, `mol_to_graph` from `predict/aop_dataloader.py`
- `SequenceModel` / `MPNN` from `predict/seq_model_def.py` and
  `predict/graph_model_def.py`

The adapter also normalizes the xLSTM sLSTM backend from `cpu` to `vanilla`
at load time. v1 inference must remain the default and its encoding contract
must not change.

## 3. Proposed model-version contract

Add an explicit per-artifact version specification instead of inferring from
file names:

| Field | v1 track | v2 track |
|---|---|---|
| Model version | `v1` (default) | `v2` (opt-in) |
| Artifact | existing `predict/model/best_model_Oct13.pth` | `v2_default_state_dict.pt` or `v2_default.safetensors` |
| Load path | existing SHA-256 pin; `weights_only=False` remains because v1 contains numpy scalars | SHA-256 pin; `weights_only=True` or safetensors |
| Model class | existing `CombinedModel` | same `CombinedModel` keys/shapes |
| Sequence encoding | v1 A=0, I=L | v2 A=1..20, padding 0, I corrected |
| Graph mode | v1 free-AA | v2 free_aa default (peptide_bond only if separately selected) |
| >50 AA | preserve v1 truncation behavior | windowing (50/25/end-anchored, max) or explicit 422; do not silently truncate |

The critical invariant: **encoding version and artifact version must always
match**. Never feed v1 encoding into v2 weights or vice versa.

## 4. Suggested adapter shape

1. Introduce a small `ModelVersion`/`ModelSpec` mapping with
   `version`, `model_path`, `model_sha256`, `encoding`, `graph_mode`,
   `load_mode`, and `max_aa_policy`.
2. Keep the current v1 code path as the default when `MODEL_VERSION` is
   unset or `v1`.
3. For `MODEL_VERSION=v2`, load the pure artifact with `weights_only=True`
   (or `safetensors.torch.load_file`), require strict state_dict loading, and
   use the v2 encoder/graph builder. Fail closed on key/shape mismatch.
4. Set `last_load_metadata` to include `model_version`, `artifact_sha256`,
   `encoding_version`, `graph_mode`, and `strict_load`. Keep the existing
   fallback warnings for v1 only.
5. Add a v2 >50 AA policy. Recommended default is windowed max-probability
   inference, matching the T09 external protocol; if the product wants a
   stricter API contract, return 422 for >50 AA instead. Do not silently
   truncate v2.
6. Expose configuration via environment/settings, for example
   `MODEL_VERSION=v1|v2`, `V2_MODEL_PATH`, `V2_MODEL_SHA256`,
   `V2_GRAPH_MODE=free_aa`. Keep v1's existing `MODEL_PATH`/`MODEL_SHA256`
   semantics unchanged.
7. Rollout: v1 remains default; enable v2 only by explicit config, canary it
   against the same prediction API, and roll back by unsetting the v2 flag.
   Do not auto-switch per request or based on external data.

## 5. Required tests before any implementation

- v1 and v2 each produce one prediction per valid sequence; response schema
  unchanged.
- v2 `A` is token 1, not padding; `I` and `L` produce distinct graphs/SMILES.
- v2 `state_dict` loads with `weights_only=True` and strict key matching;
  safetensors path loads the same weights.
- SHA-256 mismatch fails closed for both tracks.
- v2 >50 AA windowing is explicit and covered by a test; v1 truncation
  behavior remains unchanged.
- Missing artifact/incompatible keys fail closed (or the existing v1
  production policy applies only to v1).
- Existing v1 adapter tests and API contract tests remain green.

## 6. Risks and non-goals

- The v2 final artifact was trained on all 3,093 clean rows; CV metrics are
  from fold models. Do not present the final artifact as a CV-held-out model.
- v2 external set is all-positive; recall/sensitivity is the only valid
  external metric.
- v1 remains contaminated for evaluation because it was trained on the full
  combined data and selected on external; the proposal does not rehabilitate
  v1 metrics.
- No UI/model-version toggle is proposed here; configuration only.
- Do not change `predict/` inference semantics in the same change.

## 7. Suggested implementation slice (future task)

1. Add a v2 encoding adapter in the app/core layer that reuses the v2
   `encoding.py` contract without importing the whole evaluation package.
2. Add version dispatch in `CoreAdapter.load_model` / `process_sequence`.
3. Add tests for version mismatch, >50 AA, and strict loading.
4. Deploy with v1 default, then opt into v2 after staging verification.
