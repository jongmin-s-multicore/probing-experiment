# CHANGES: 027_lehami_proprio_rollout

어디가 어떻게 바뀌었는지의 기록이다. 사실만 적는다. 결과와 해석은 없다 (실제 데이터로 실행한 적이 없다).

- 1단계 (`lehami/` 패키지 변경) 는 다른 experimenter 세션이 했고, 아래 2절과 4-6절의 1단계 내용은 그 세션의 보고와 `git diff` (변경 전 커밋 c0847a1) 를 옮긴 것이다.
- 2단계 (이 폴더의 `run.py`, `selftest.py`, `.gitignore`, `README.md` 의 세 절, 이 파일, `notes/log.md` 의 한 항목) 는 이 문서를 쓴 experimenter 세션이 했다. 2단계에서는 `lehami/` 와 `config.yaml` 을 고치지 않았다.
- 명령 실행은 메인 세션이 했다 (2026-12-05, WSL, conda `lab07`, CPU).
- 커밋 상태 (메인 세션, 2026-12-05): 로컬 master 에 커밋 3fa040f (`lehami` 파일 7개, 이 폴더, 명세, `notes/hypotheses.md`, `notes/log.md`) 와 ac8e32a (`lehami/cloth_data.py`, `lehami/cloth_experiment.py` 의 027 변경) 가 있고 **push 하지 않았다** (사용자 결정: pod 의 024 / 025 / 026 이 끝난 뒤 push). 경위: 작업 중 같은 작업 폴더의 다른 세션이 만든 커밋 bcb9482, e8ed67c 에 이 실험의 두 cloth 파일 변경이 의존 파일 없이 함께 들어가 origin/master 에서 026 이 실패하는 상태가 되었고 (e8ed67c 만 꺼낸 트리에서 026 selftest 가 TypeError 로 종료 코드 1), 그 세션이 f3faa88 로 두 파일을 026 코드 + pod 수정으로 되돌렸다. ac8e32a 는 그 위에 027 변경을 다시 얹은 것이다. 커밋된 트리 (ac8e32a 를 `git archive` 로 꺼낸 것) 에서: 025 selftest 36 passed 0 failed, 026 selftest 74 passed 0 failed, 027 selftest 191 passed 0 failed, `lehami.evaluate --smoke_test` 통과, frame_cache selftest 20 passed 0 failed 1 skipped.

## 1. 요약: 사용자 문구의 세 요소

요청 문구: "TokenExtractor 비대칭 입력 (Z_V: 단일 프레임 / Z_K: 차분) + Proprioception 결합 + Multi-step rollout loss".

| 요소 | 024 / 026 에 있었나 | 027 에서 한 것 | 코드 위치 |
|---|---|---|---|
| 비대칭 입력 | 있었다 | 프레임 쪽 코드는 그대로. 같은 규칙을 proprio 에 적용 | `lehami/models/lehami_world_model.py` `TokenExtractor.forward`, `_proprio_tokens` |
| proprio 결합 | 없었다 | 새로 넣었다 | 같은 파일 `TokenExtractor`, `LeHamiWorldModel`; 데이터는 `lehami/benchmarks.py`, `lehami/cloth_data.py` |
| multi-step rollout loss | 있었다 | 구간을 config 값으로 늘림. proprio 읽기 항을 새로 넣음 | 같은 파일 `rollout_with_targets`, `LeHamiCrossLoss.forward`; `config.yaml` 의 `train.rollout_horizon` |

- 비대칭 입력 (이미 있던 것): `TokenExtractor.forward` 는 Z_V 를 창의 마지막 프레임 (`x[:, -1]`) 에서, Z_K 를 연속 프레임 차분 (`x[:, 1:] - x[:, :-1]`) 에서만 뽑는다. 프레임이 한 장이면 차분은 0 이다. 이 부분은 027 에서 바뀌지 않았다.
- proprio 결합 (새로 넣은 것): `proprio_dim > 0` 일 때 Z_V 끝에 마지막 프레임의 proprio 로 만든 토큰 하나, Z_K 끝에 연속 프레임 proprio 차분으로 만든 토큰 하나를 붙인다 (`TokenExtractor._proprio_tokens`). 예측된 Z_V 의 proprio 토큰에서 proprio 를 읽는 `proprio_head` 가 생긴다 (`LeHamiWorldModel.read_proprio`). PushT 의 proprio 는 thread0 로더의 값이고 (`benchmarks.collate_slices`), cloth 의 proprio 는 행동의 누적합이다 (`cloth_data.cumulative_action`).
- multi-step rollout loss (이미 있던 것 + 새 항): 학습 loss 는 원래 `rollout_horizon` step 의 open-loop rollout 을 매 step 비교한다 (`rollout_with_targets`, `LeHamiCrossLoss._horizon_mse`). 027 은 config 의 `train.rollout_horizon` 을 PushT 4 → 6, cloth 4 → 11 로 바꿨고, rollout 매 step 의 proprio 읽기 MSE `loss_proprio` 를 더했다 (`LeHamiCrossLoss.forward`, 가중치 `loss_kwargs.proprio_weight`).

## 2. 파일별 변경

"영향" 칸의 근거 기호: R-a, R-b, R-c, R-d 는 6절의 회귀 확인 항목이다. 번호 (주 1 등) 는 표 아래 목록이다. 모든 새 인자의 기본값은 "끔" 이다.

### `lehami/models/lehami_world_model.py`

| 함수 / 클래스 | 이전 | 이후 | 024 / 025 / 026 영향 |
|---|---|---|---|
| `TokenExtractor.__init__` | proprio 없음 | 인자 `proprio_dim=0`. 0 보다 클 때만 `v_prop`, `k_prop`, `prop_norm`, buffer `prop_diff_scale`, `prop_diff_scale_ready` | 없음 (R-a) |
| `TokenExtractor.forward` | `forward(feats)` | `forward(feats, proprio=None)`. 켜짐: 흐름마다 토큰 하나 추가 | 없음 (R-a, R-c) |
| `TokenExtractor._update_prop_diff_scale`, `_proprio_tokens` | 없음 | 새 메서드 | 없음 (꺼짐이면 불리지 않는다) |
| `TokenExtractor.extract_from_pair` | 프레임 2개 | proprio 2개를 선택 인자로 받음 | 없음 (R-d) |
| `LeHamiCrossLoss` | proprio 항 없음 | 인자 `proprio_weight=1.0`, `forward(..., proprio_pred=None, proprio_tgt=None)` | 없음 (R-a, 주 1) |
| `LeHamiWorldModel.__init__` | proprio 없음 | 인자 `proprio_dim=0`, `config["proprio_dim"]`. 켜짐: `proprio_head` | `model_config` 에 `proprio_dim: 0` (5절) |
| `_used_proprio`, `visual_tokens`, `read_proprio` | 없음 | 새 메서드 | 없음 |
| `encode_tokens` | `(obs)` | `(obs, proprio=None)` | 없음 (R-c) |
| `rollout_with_targets` | proprio 없음 | 인자 `proprio=None`. 켜짐: 반환에 `proprio_pred`, `proprio_tgt`, `proprio_init` | 없음 (R-a, 주 2) |
| `compute_loss` | `obs`, `actions` 사용 | `batch.get("proprio")` 도 넘김 | 없음 (R-a, R-d) |

- `TokenExtractor`: 새 모듈과 buffer 는 기존 것을 모두 만든 뒤에 만든다. `proprio_dim == 0` 이면 모듈, buffer, 난수 소비가 그대로다.
- `TokenExtractor.forward`: 켜짐이면 `proprio (B, T_in, D_p)` 가 필수다 (없거나 모양이 다르면 ValueError). 꺼짐인데 proprio 가 오면 ValueError. Z_V 끝에 `prop_norm(v_prop(proprio[:, -1]))` 한 토큰. Z_K 끝에 한 토큰: 연속 차분을 `prop_diff_scale` 로 나누고, 최근 것이 앞에 오게 뒤집고, 0 으로 채워 펼친 뒤 `prop_norm(k_prop(...))`. `T_in == 1` 이면 입력이 전부 0 이다. `prop_diff_scale` 은 학습 모드에서만 running RMS 로 갱신된다.
- `LeHamiCrossLoss.forward`: `proprio_pred`, `proprio_tgt` 가 둘 다 오면 `loss_proprio` (step 별 MSE 의 `horizon_discount` 가중 평균) 를 dict 에 더하고 `loss += proprio_weight * loss_proprio`. 하나만 오면 ValueError. 안 오면 dict 의 키와 값이 그대로다.
- `LeHamiWorldModel`: `_used_proprio` 는 꺼진 모델이면 받은 proprio 를 버리고, 켜진 모델인데 없으면 ValueError. `proprio_head` 는 모든 모듈 뒤에 만든다.
- `rollout_with_targets`: 창마다 그 프레임들의 proprio 를 넘기고, static 시작도 `proprio[:, t_in - 1 : t_in]` 를 쓴다.
- 주 1: `LeHamiCrossLoss` 에 새 모듈은 없다 (state_dict 키가 그대로).
- 주 2: `torch.rand` 호출의 순서와 횟수는 그대로다.

### `lehami/datasets.py`, `lehami/evaluate.py`, `lehami/train.py`, `lehami/alpha_sweep.py`

| 파일 | 함수 / 클래스 | 이전 | 이후 | 024 / 025 / 026 영향 |
|---|---|---|---|---|
| `datasets.py` | `collate_trajectories` | `obs`, `pos`, `vel`, `actions` 를 자름 | `proprio` 도 `obs` 길이로 자름 | 없음 (R-a, 주 3) |
| `evaluate.py` | `PROPRIO_KEYS` | 없음 | 새 상수 | 없음 |
| `evaluate.py` | `collect_rollouts` | proprio 없음 | 배치의 `proprio` 를 넘기고 proprio 키가 있으면 같이 모음 | 없음 (R-c) |
| `evaluate.py` | `proprio_rollout_metrics` | 없음 | 새 함수: `mse_h{h}`, `copy_mse_h{h}` | 없음 |
| `evaluate.py` | `load_model` | 변경 없음 | 변경 없음 | 없음 (R-b) |
| `train.py` | 전체 | 변경 없음 | 변경 없음 | 없음 (주 4) |
| `alpha_sweep.py` | `measure_ratio` | proprio 없음 | `rollout_with_targets` 두 호출에 `proprio=` 를 넘김 | 없음 (R-c: 025 selftest) |

- 주 3: `SyntheticPhysicsDataset` 의 항목에는 `proprio` 키가 없다.
- 주 4: `run_epoch` 가 loss dict 의 모든 키를 집계하므로 `loss_proprio` 는 `train_loss_proprio` / `val_loss_proprio` 로 기록된다. 옛 `model_config` (`proprio_dim` 없음) 는 기본값 0 으로 읽힌다.

### `lehami/benchmarks.py`

| 함수 / 클래스 | 이전 | 이후 | 024 / 025 / 026 영향 |
|---|---|---|---|
| `REPO_ROOT`, `file_sha256`, `pair_count`, `fixed_pairs_file` | 없음 | 새 도우미 | 없음 |
| `SyntheticBenchmark.build_model` | 설정을 그대로 모델에 넘김 | `proprio: true` 면 ValueError | 없음 (R-c) |
| `SyntheticProprioDataset`, `SyntheticProprioBenchmark` | 없음 | 새 클래스 (`type: synthetic_proprio`, selftest 전용) | 없음 |
| `make_benchmark` | `synthetic`, `thread0` | `synthetic_proprio` 등록 | 없음 |
| `PlanningAdapter` | visual 만 사용 | 새 `_proprio`, `_states(visual, proprio=None)`. 켜진 모델이면 `obs["proprio"]` 사용 | 없음 (R-d, 주 5) |
| `collate_slices` | `obs`, `actions` | `"proprio"` 를 항상 더함 (`.float()`) | 배치에 키 하나 추가 (주 6) |
| `Thread0Benchmark` | `action_dim` | `proprio_dim` 속성 (`_load` 에서 설정) | 없음 |
| `Thread0Benchmark.build_model` | 설정을 그대로 모델에 넘김 | `proprio` 스위치를 꺼내 `proprio_dim` 으로 바꿈 | 없음 (주 7) |
| `Thread0Benchmark.check` | 쌍 파일을 보지 않음 | planning 단계가 있고 `plan.pairs_file` 의 파일이 없으면 PROBLEM | 없음 (`pairs_file` 이 없는 config) |
| `Thread0Benchmark.plan` | 러너의 쌍 파일을 뽑거나 읽음 | `plan.pairs_file` 이 있으면 그 파일만 읽음. 결과에 `pairs_file`, `pairs_sha256` | 없음 (`pairs_file` 이 없으면 이전 경로, 결과 키 그대로) |

- `SyntheticProprioBenchmark`: 항목에 `proprio (T, 4)` = 0번 원반의 `[pos | vel]`. `build_model` 이 `proprio` 스위치를 받는다. 가짜 `plan` 은 `plan.pairs_file` 이 있으면 그 파일만 읽고, 없으면 러너의 파일을 한 번 뽑아 재사용한다. 쌍 수가 `n_evals` 와 다르면 오류. 결과는 `metrics`, `episodes`, `start`, `protocol`, `pairs`, `pairs_sha256` (+ `pairs_file`). 성공 목록은 지어낸 값이다 (앞의 `round(plan.success_rate * n_evals)` 쌍이 성공, 기본 0.5; 모델을 쓰지 않는다).
- `PlanningAdapter._proprio`: 모델이 꺼짐이면 None. 켜짐이면 `obs["proprio"]` 를 float32 와 visual 의 device 로 맞추고, 없거나 모양이 다르면 ValueError. `rollout` 의 지름길 (같은 시작 관측을 한 번만 인코딩) 은 visual 과 proprio 가 모두 같을 때만 쓴다.
- `Thread0Benchmark.plan`: `plan.pairs_file` 의 파일이 없으면 FileNotFoundError, 쌍 수가 `n_evals` 와 다르면 ValueError.
- 주 5: proprio 가 꺼진 모델은 `obs["proprio"]` 가 와도 결과가 같다 (selftest 의 adapter 검사).
- 주 6: 024 / 025 의 thread0 배치에 `proprio` 텐서가 실리고, proprio 가 꺼진 모델은 그것을 버린다. 꺼진 모델의 loss 가 proprio 유무와 무관한 것은 합성 배치로 확인했다 (R-d). thread0 의 데이터 경로 자체는 로컬에서 실행하지 않았다. thread0 의 `datasets/pusht_dset.py` 와 `datasets/deformable_env_dset.py` (Rope) 의 항목에 `obs["proprio"]` 가 있는 것은 코드를 읽어 확인했다.
- 주 7: 024 의 config 에는 `model.proprio` 가 없어 `proprio_dim` 0 으로 만들어진다.

### `lehami/experiment.py`

| 함수 / 클래스 | 이전 | 이후 | 024 / 025 / 026 영향 |
|---|---|---|---|
| `select_section` | 없음 | 새 함수: `benchmarks` 의 한 섹션, `base` 재귀 병합 | 없음 |
| `load_config` | `(path, smoke)` | `(path, smoke, section=None)` | 없음 (R-d, 주 8) |
| CLI | `--section` 없음 | `--section`. 단계 subprocess 명령에도 넘김 | 없음 |
| `provenance` | section 없음 | section 을 쓸 때만 `section` 기록 | 없음 |
| `stage_evaluate` | rollout, collapse | rollout 에 proprio 가 있으면 `result[label]["proprio"]` | 없음 (R-c) |
| `load_reference` | 없음 | 새 함수: 기준 실험의 plan 결과를 읽음 | 없음 (`reference` 없는 config 는 None) |
| `main` | 기준 없음 | `results["reference"]`, `judge(..., reference=...)`, 기준 파일이 없으면 `--check` PROBLEM, runner 불일치 SystemExit | 없음 (주 9) |

- `load_config`: `benchmarks` 가 있으면 section 이 필수이고, `base` 는 재귀 깊은 병합, 순환은 오류, `cfg["section"]` 을 기록한다. `benchmarks` 가 없으면 이전 경로 그대로이고 `--section` 을 주면 ValueError.
- `load_reference`: dataset 마다 `pairs_sha256`, seed 별 `episodes` / `start` / `protocol` / `pairs` / `source`, 있으면 `baseline`, `untrained` 의 `episodes`. 없는 파일은 `missing` 목록에 넣고 예외를 던지지 않는다.
- 주 8: 024 / 025 / 026 / synthetic config 를 2-인자로 읽은 dict 가 변경 전 함수의 결과와 같다 (selftest 가 변경 전 함수를 옮겨 놓고 비교한다).
- 주 9: `reference` 가 없는 config 의 `results.json` 에는 `reference` 키가 생기지 않는다. `plan` 단계가 있는데 기준 파일이 없을 때만 PROBLEM 이다.

### `lehami/cloth_data.py`, `lehami/cloth_experiment.py`

| 파일 | 함수 / 클래스 | 이전 | 이후 | 026 영향 |
|---|---|---|---|---|
| `cloth_data.py` | `cumulative_action`, `proprio_stats`, `PROPRIO_SOURCES` | 없음 | 새 함수와 상수 | 없음 |
| `cloth_data.py` | `Plan` | proprio 없음 | `data.proprio` 가 있을 때만 `proprio_dim`, `proprio_mean`, `proprio_std`. 새 `proprio_of`, `_entry` | 없음 (R-c, R-d) |
| `cloth_data.py` | `ClothClips` | `obs`, `actions` | 인자 `with_proprio=False`. 켜짐: 항목에 `proprio` | 없음 (R-c) |
| `cloth_experiment.py` | `probe_models`, `reference_probe_file` | 없음 | 새 함수 | 없음 |
| `cloth_experiment.py` | `row_inputs` | `(obs, acts)` 반환 | 인자 `with_proprio=False`, `(obs, acts, proprio)` 반환 | 없음 (R-c, 주 10) |
| `cloth_experiment.py` | `lehami_features` | 모든 토큰의 평균 | 인자 `proprio0=None`. 시각 토큰만의 평균 | 없음 (R-c, 주 11) |
| `cloth_experiment.py` | `extract` | proprio 없음 | 모델에 proprio 가 있으면 프레임 0 의 proprio 를 넘김 | 없음 (R-c) |
| `cloth_experiment.py` | `stage_train` | proprio 없음, guard 없음 | `model.proprio` 스위치, `ClothClips(with_proprio=...)`, 새 guard | 없음 (R-c, 주 12) |
| `cloth_experiment.py` | `stage_probe` | 두 모델을 probe | `probe.models` 만 probe. `reference` 가 있으면 확인 후 복사 | 없음 (R-c) |
| `cloth_experiment.py` | `missing_prerequisite`, `check_problems` | 두 모델 고정 | `probe.models` 와 기준 파일을 봄 | 없음 (R-c) |
| `cloth_experiment.py` | `curves` | `lehami`, `dinowm` | probe 결과의 모든 모델 | 없음 (R-c) |
| `cloth_experiment.py` | CLI, `main` | `--section` 없음 | `--section`, runner 불일치 SystemExit | 없음 |

- `cumulative_action`: 에피소드의 `raw = actions[:, action_dims]` (정규화 전) 에 대해 `cat([zeros(1, d), cumsum(raw)])`, `(65, d)`. `entry["actions"]` 만 읽는다. 통계는 `action_stats_split` 의 모든 에피소드, 모든 프레임의 `mean(0)`, `std(0) + 1e-6`.
- `stage_train` 의 새 guard: `len(train_loader) < steps_per_epoch` 면 ValueError (이전에는 `fit` 이 조용히 더 적은 step 을 돌았다).
- `stage_probe`: `reference` 가 있으면 `<dir>/s<seed>/probe.json` 의 `rows_digest`, `probe_seeds` 가 이번 것과 같은지 확인하고 (다르면 오류), `reference.models` 의 모델 결과를 복사하고 `source` 를 적는다.
- `check_problems`: `probe.models` 의 이름 검사, `model.proprio` 와 `data.proprio` 의 일치 검사, `probe` 단계가 있을 때 seed 별 기준 파일 검사.
- 주 10: `lehami/` 안의 호출부는 함께 바뀌었다. 026 의 `selftest.py` 는 `row_inputs` 를 직접 부르지 않는다.
- 주 11: proprio 가 꺼진 모델에서는 `visual_tokens` 가 입력을 그대로 돌려주므로 모든 토큰의 평균이다. 특징 차원은 `2 * dim` 그대로다.
- 주 12: guard 에 걸리지 않는 것: 026 의 본 설정은 한 번 도는 데 950 x 4 x 40 // 24 = 6,333 배치 (`steps_per_epoch` 4,125), 스모크는 16 x 4 x 40 // 8 = 320 배치 (20). 026 selftest 의 픽스처는 R-c 에서 통과했다. 이 두 계산은 실행이 아니라 config 값의 산술이다.

### `lehami/verdict.py`

| 함수 / 클래스 | 이전 | 이후 | 024 / 025 / 026 영향 |
|---|---|---|---|
| `judge` | `(criteria, datasets, seeds, smoke)` | 인자 `reference=None`, 규칙 `gain_over_reference` 분기 | 없음 (R-c, R-d) |
| `protocol_differences`, `judge_reference` | 없음 | 새 함수 (규칙 `gain_over_reference`) | 없음 |
| `judge_paired` | `lehami`, `dinowm` 고정 | `criterion.get("models")` 사용 | 없음 (R-c, R-d: 기본값이면 출력 키가 같다) |

- `judge_reference`: seed 마다 `mean(plan.episodes[metric]) - mean(기준 plan.episodes[metric]) >= margin - 1e-9`. `not_evaluable`: 기준이 없거나 `missing` 이 있음, plan 결과 없음, 쌍 수 다름 (0 쌍 포함), 이번 plan 의 `pairs` 가 `"reused"` 가 아니거나 `pairs_sha256` 이 기준 쌍 파일의 sha256 과 다름, `protocol` 이 dict 가 아니거나 다름 (`protocol_may_differ` 의 경로는 제외), 스모크.

### 새 파일

- `experiments/027_lehami_proprio_rollout/config.yaml`, `README.md` 의 뼈대 (메인 세션 작성).
- `experiments/027_lehami_proprio_rollout/run.py` (템플릿을 교체), `selftest.py`, `.gitignore`, `CHANGES.md`, `README.md` 의 세 절 (2단계).
- `notes/specs/exp027_lehami_proprio_rollout_spec.md` (메인 세션 작성).
- `notes/hypotheses.md` 의 "후보 W" 추가는 메인 세션이 했다. `notes/log.md` 끝에 한 항목을 더했다 (2단계).
- 024 / 025 / 026 폴더의 파일, `thread0/` 는 수정하지 않았다.

## 3. config 값의 차이

각 실험의 `config.yaml` 을 대조했다. 바뀐 키만 적는다. 표의 `model`, `train`, `evaluate`, 데이터 블록, `stages`, 판정, `reference`, 스모크 항목은 `selftest.py` 의 "6 config.yaml against 024 and 026" 이 같은 목록으로 검사한다 (`drive.remote`, `approved` 는 027 의 값만 검사한다). 이유는 `config.yaml` 의 주석과 명세에 적힌 것이다.

### 024 의 PushT 대 027 의 `pusht`

| 키 | 024 | 027 `pusht` | 이유 |
|---|---|---|---|
| `model.proprio` | 없음 | `true` | proprio 결합 |
| `model.loss_kwargs` | 없음 | `{proprio_weight: 1.0}` | proprio 읽기 loss 의 가중치 (튜닝하지 않음) |
| `train.rollout_horizon` | 4 | 6 | planner 가 `goal_H` 5 step 을 rollout 한다. 가장 짧은 에피소드가 허용하는 최대는 7 |
| `stages` | `[train, evaluate, plan, untrained, baseline]` | `[train, evaluate, plan]` | 대조값은 024 의 결과를 읽는다 |
| `criteria.pusht.rule` | `gain` | `gain_over_reference` | 024 의 같은 seed 결과와 비교 |
| `reference` | 없음 | `{dir: experiments/024_lehami_pusht_rope/outputs, datasets: {pusht: pusht}}` | 기준값의 위치 |
| `datasets.pusht.plan.pairs_file` | 없음 | `experiments/024_lehami_pusht_rope/outputs/pusht/plan_pairs.pkl` | 024 의 쌍을 읽기만 한다 |
| `datasets.pusht.baseline` | DINO-WM 체크포인트 설정 | 없음 | 024 의 baseline 결과를 기준에서 읽어 보고 |
| `evaluate.horizons` 의 위치 | 공통 `[1, 2, 4]` + `datasets.pusht.evaluate` `[1, 2, 4, 6]` | 섹션의 `evaluate` `[1, 2, 4, 6]` | 데이터셋이 하나라 섹션에 둠 (PushT 의 실효 값은 같다) |
| `datasets.rope` | 있음 | 없음 | 027 은 PushT 와 cloth-move |
| `drive.remote` | `gdrive_rw:exp024_work` | `gdrive_rw:exp027_work` | 업로드 위치 |
| `approved` | `true` | `false` | 가설 W 미확정 |
| `smoke.reference.dir` | 없음 | `experiments/024_lehami_pusht_rope/outputs_smoke` | 스모크의 기준은 024 의 스모크 출력 |
| `smoke.datasets.pusht.plan.pairs_file` | 없음 | `experiments/024_lehami_pusht_rope/outputs_smoke/pusht/plan_pairs.pkl` | 스모크의 쌍 파일 |

- 그대로인 것: `datasets.pusht` 의 나머지 (로더, `frameskip`, 프레임 캐시, env, `plan.base`, `plan.overrides`, `plan.lehami_overrides`), `train` 의 나머지 (epochs 10, batch 32, lr, `max_train_batches` 2000 등), `evaluate` 의 실효 값, `model` 의 나머지, seeds `[0, 1, 2]`, 문턱 0.10, 스모크의 크기.
- 구조: 027 은 섹션 (`benchmarks.<섹션>`) 을 쓰고 `runner`, `run_order`, 섹션별 `name` / `output_dir` 이 있다.

### 026 대 027 의 `cloth`

| 키 | 026 | 027 `cloth` | 이유 |
|---|---|---|---|
| `model.proprio` | 없음 | `true` | proprio 결합 |
| `model.loss_kwargs` | 없음 | `{proprio_weight: 1.0}` | proprio 읽기 loss 의 가중치 (튜닝하지 않음) |
| `data.proprio` | 없음 | `{source: cumulative_action}` | cloth-sim 에 proprio 가 없어 행동 누적합을 쓴다 |
| `train.rollout_horizon` | 4 | 11 | 판독은 step 12. 65 프레임, frameskip 5, history 2 에서 가능한 최대가 11 |
| `train.steps_per_epoch` | 4125 (15 epoch) | 625 (99 epoch) | 13 프레임 창은 에피소드당 시작 위치가 5개라 한 번 도는 데 791 배치다. `total_steps` 61,875 는 같다 |
| `train.val_start_stride` | 8 | 1 | 시작 위치가 5개뿐이라 모두 쓴다 |
| `stages` | `[train, extract_lehami, extract_dinowm, probe]` | `[train, extract_lehami, probe]` | DINO-WM 의 값은 026 에서 복사 |
| `dinowm` | 체크포인트 설정 | 없음 | 위와 같음 |
| `probe.models` | 없음 (기본 `[lehami, dinowm]`) | `[lehami]` | 이번 LeHami 만 probe |
| `criteria.cloth_size.models` | 없음 (기본 `[lehami, dinowm]`) | `[lehami, lehami_026]` | 026 의 LeHami 와 비교 |
| `reference` | 없음 | `{dir: experiments/026_lehami_cloth_size/outputs, models: {lehami_026: lehami, dinowm: dinowm}}` | 기준값의 위치와 이름 |
| `drive.remote` | `gdrive_rw:exp026_work` | `gdrive_rw:exp027_work` | 업로드 위치 |
| `approved` | `true` | `false` | 가설 W 미확정 |
| `smoke.reference.dir` | 없음 | `experiments/026_lehami_cloth_size/outputs_smoke` | 스모크의 기준은 026 의 스모크 출력 |

- 그대로인 것: `data` 의 나머지 (에피소드 규칙, 크기, 행동 차원, 프레임 캐시, probe 행), `train` 의 나머지 (`total_steps` 61,875, batch 24, lr 등), `rollout`, `encoder`, `probe` 의 나머지, 판정의 지표 / step / 문턱 / 전제, seeds, 스모크의 `data.limit` 과 크기.
- 단일 요인 대조 `cloth_h4` 의 `train` 은 026 의 `train` 과 같다.

## 4. 명세와 다르게 구현한 점

1단계 (`lehami/`):

- `k_prop` 의 입력 폭은 `proprio_dim * max(max_history - 1, 1)` 이다.
- `pairs_sha256` 은 `plan.pairs_file` 이 있을 때만 결과에 넣는다 (024 / 025 의 `plan.json` 내용을 그대로 두려고).
- `provenance.section` 은 section 을 쓸 때만 기록한다.
- 명세에 없는 추가 검사: `Thread0Benchmark.plan` 의 쌍 수 검사; `judge_reference` 는 `protocol` 이 dict 가 아니거나 쌍이 0 개면 `not_evaluable`; 두 러너의 runner 불일치 SystemExit; `benchmarks` 없는 config 에 `--section` 이면 ValueError; `cloth_experiment.check_problems` 의 `probe.models` 이름 검사와 `model.proprio` / `data.proprio` 일치 검사; `rollout_with_targets` 의 proprio 프레임 수 검사.
- 범위 밖이라 고치지 않은 것: `eval_metrics.evaluate_mpc_suite` 와 `lehami.evaluate` CLI 는 proprio 를 넘기지 않는다 (proprio 를 켠 체크포인트로 부르면 ValueError). `lehami.frame_cache`, `lehami.cloth_cache` 의 CLI 는 `--section` 이 없어 027 config 를 읽지 못한다 (027 은 024 / 026 의 캐시를 재사용한다).

2단계 (`run.py`; 명세에 없는 선택):

- 러너가 SystemExit 을 내면 (받지 않는 인자 등) 그 섹션의 종료 코드로 치고 다음 섹션을 계속한다. 정수 코드는 그대로, 문자열이면 출력하고 1.
- 어느 섹션의 출력 폴더에도 `results.json` 이 없으면 이 폴더의 `results.json` 을 쓰지 않는다.
- 스모크의 병합 파일은 `name` 에 `_smoke` 를 붙인다 (러너의 규칙과 같게).
- 고른 섹션의 `runner` 가 `planning`, `cloth` 가 아니면 아무것도 돌리지 않고 오류로 끝난다.
- `config.yaml` 의 키 구조는 바꾸지 않았다.

## 5. 기존 실험 산출물에 생기는 유일한 차이

`model_config` 에 `proprio_dim: 0` 이 생긴다. 앞으로 만들어지는 024 / 026 의 체크포인트, `train.json`, `lehami.train` 의 `config.json` 에 해당한다. `model_state` 의 키와 값, 단계 결과의 다른 내용은 같다 (R-a).

## 6. 회귀 확인의 명령과 결과

메인 세션 실행, 2026-12-05, WSL, conda `lab07` (`~/miniconda3/envs/lab07/bin/python`), CPU. 변경 전 커밋 c0847a1. 스크립트 `/tmp/exp027_step1_regress_v2.sh`.

- R-a 비트 동일 학습. 아래 명령을 변경 전후로 실행했다.

  ```bash
  python -m lehami.train --synthetic --output_dir <폴더> --epochs 2 --batch_size 16 --rollout_horizon 3 --lr 1e-3 --weight_decay 0.01 --seed 0 --device cpu --dim 32 --num_k_tokens 4 --num_v_tokens 4 --train_trajectories 64 --val_trajectories 32
  ```

  결과: `metrics.jsonl` 은 `time_s` 를 뺀 모든 값이 같다 (2 epoch). `best.pt` 의 `model_state` 72 개 텐서가 모두 `torch.equal`. `model_config` 는 `proprio_dim: 0` 만 더해졌다. 비교 스크립트 0 failed.
- R-b 변경 전 `best.pt` 가 새 `lehami.evaluate.load_model` 로 읽힌다 (`proprio_dim` 0, state 동일).
- R-c 기존 selftest. 모두 변경 전과 같은 수다.

  | 명령 | 결과 |
  |---|---|
  | `python -m lehami.evaluate --smoke_test` | SMOKE TEST PASSED |
  | `python experiments/025_lehami_alpha_sweep/run.py --selftest` | 36 passed, 0 failed |
  | `python experiments/026_lehami_cloth_size/run.py --selftest` | 74 passed, 0 failed |
  | `python -m lehami.frame_cache_selftest` | 20 passed, 0 failed, 1 skipped |

- R-d 1단계의 새 기능 점검 스크립트 `python /tmp/exp027_step1_check_d.py`: 123 passed, 0 failed.
- 바뀐 `lehami` 파일 9개의 CR 바이트 0. 메인 세션이 9개 파일의 diff 를 읽어 검토했다.
- 새 selftest `python experiments/027_lehami_proprio_rollout/run.py --selftest`: 191 passed, 0 failed (약 4분). 첫 실행은 189 passed, 2 failed 였다. 실패 2건은 새로 쓴 파일의 줄바꿈이 CRLF 인 것을 잡은 검사였고, LF 로 바꾼 뒤 다시 돌린 값이 위 수치다.

## 7. 확인하지 못한 것

- 실제 데이터와 GPU 로 실행한 적이 없다. `results.json` 이 없다.
- 서버에서 처음 실행되는 것:
  - thread0 데이터 경로의 `collate_slices` proprio (실제 `TrajSlicerDataset`, 프레임 캐시 경로 포함), `Thread0Benchmark.build_model` 의 proprio 스위치.
  - `Thread0Benchmark.plan` 의 `pairs_file` (024 의 실제 `plan_pairs.pkl`), 024 의 실제 `plan.json` 과의 `protocol` 비교.
  - 실제 `Preprocessor` 와 `PlanningAdapter`, thread0 의 planner 와 evaluator.
  - 실제 cloth 데이터와 캐시, 13 프레임 창 학습, 026 의 실제 `probe.json` 과의 `rows_digest` / `probe_seeds` 비교.
  - 실제 DINOv2 인코더, GPU / AMP, `num_workers` 가 0 보다 큰 로더.
  - Drive 업로드 (`gdrive_rw:exp027_work/<섹션의 name>`).
  - Python 3.9 + torch 2.3 (로컬은 3.9 문법 파싱만 검사).
- 학습 시간과 메모리는 재지 않았다.
- cloth 의 proprio (행동 누적합) 가 실제 picker 위치와 같은지 확인하지 않았다.
- 024 / 026 의 실제 출력 (기준값) 은 로컬에 없다. 기준값을 읽는 코드는 selftest 의 가짜 기준 실행으로만 시험한다.
