# 실험 027 구현 명세: lehami_proprio_rollout

- 작성: 메인 세션 (Copilot), 2026-12-05. 구현자: experimenter.
- 가설: `notes/hypotheses.md` "## 후보 W" (H027-P, H027-C). 미확정이다. 이 명세는 코드와 CPU selftest 까지만 다룬다. GPU 실행, pod 접속, `approved: true` 는 하지 않는다.
- 설정: `experiments/027_lehami_proprio_rollout/config.yaml` 은 메인 세션이 이미 썼다. 값 (seed, 문턱, horizon, 학습량) 은 바꾸지 않는다. 구현에 필요해서 키 이름이나 구조를 바꿔야 하면 바꾸고 CHANGES.md 에 적는다.
- 가장 중요한 제약: **024 / 025 / 026 의 동작을 바꾸지 않는다.** 이 실험들은 같은 `lehami/` 코드로 pod 에서 돌고 있거나 곧 돈다. proprio 를 끄면 (기본값) 모델의 state_dict 키, 난수 소비 순서, 출력, 단계 결과 파일의 내용이 지금과 같아야 한다. 아래 "회귀 확인" 을 통과해야 한다.

## 0. 배경 (코드로 확인한 사실)

- 사용자가 요청한 세 요소 중 두 개는 024 모델에 이미 있다. `TokenExtractor` 는 Z_V 를 마지막 프레임에서, Z_K 를 프레임 차분에서만 뽑는다. 학습 loss 는 `rollout_horizon` step 의 open-loop rollout 을 매 step 비교한다. 없는 것은 proprio 다.
- 027 의 변경은 세 가지다. (1) proprio 를 같은 비대칭 규칙으로 두 토큰 흐름에 붙인다. (2) `rollout_horizon` 을 평가 구간까지 늘린다 (config 값만 바뀐다. PushT 6, cloth 11). (3) rollout 매 step 의 proprio 읽기 loss 를 더한다.
- PushT 의 proprio: thread0 의 `PushTDataset` 이 `obs["proprio"]` (4 차원, 정규화됨) 를 준다. `lehami/frame_cache.py` 의 캐시 경로도 같은 값을 준다. `TrajSlicerDataset.proprio_dim` 이 차원이다.
- cloth-sim 의 proprio: 데이터에 없다. `metadata.pt` 항목의 키는 `video_path, actions (64, 8), length, seed, cloth_dimx, cloth_dimy, x0, n_attempts` 다. `cloth_dimx, cloth_dimy, x0` 는 천 크기 정보이므로 **절대 모델 입력으로 쓰지 않는다.** proprio 는 행동의 누적합으로 만든다 (2.1).
- 기준값은 재사용한다 (025 가 024 를 쓰는 방식). PushT 는 024 의 `plan.json` 과 `plan_pairs.pkl`, cloth 는 026 의 `probe.json`.

## 1. 모델 (`lehami/models/lehami_world_model.py`)

모든 새 인자의 기본값은 "끔" 이고, 꺼져 있으면 새 모듈과 buffer 를 만들지 않는다.

### 1.1 `TokenExtractor(..., proprio_dim: int = 0)`

`proprio_dim > 0` 일 때만:

- 모듈: `v_prop = _mlp(proprio_dim, dim, dim)`, `k_prop = _mlp(proprio_dim * (max_history - 1), dim, dim)`, `prop_norm = nn.LayerNorm(dim, elementwise_affine=False)`. buffer: `prop_diff_scale` (1), `prop_diff_scale_ready` (False). 기존 모듈을 모두 만든 뒤에 만든다.
- `forward(feats, proprio=None)`: `proprio` 는 `(B, T_in, proprio_dim)` 이고 필수다 (없거나 모양이 다르면 `ValueError`). `proprio_dim == 0` 인데 `proprio` 가 오면 무시하지 말고 `ValueError` (배선 오류를 잡는다. 무시는 `LeHamiWorldModel` 쪽에서 한다, 1.3).
- Z_V: 기존 `N_V` 토큰 뒤에 `prop_norm(v_prop(proprio[:, -1]))` 한 토큰을 붙인다. 마지막 프레임 한 장의 proprio 만 쓴다.
- Z_K: 기존 `N_K` 토큰 뒤에 한 토큰을 붙인다. 입력은 연속 프레임 proprio 차분 `proprio[:, 1:] - proprio[:, :-1]` 을 `prop_diff_scale` 로 나눈 것이다 (`diff_scale` 과 같은 방식: 학습 모드에서만 running RMS 갱신, 스칼라 하나). 가장 최근 차분이 앞에 오도록 뒤집고, `max_history - 1` 개가 되도록 0 으로 채워 펼친 뒤 `prop_norm(k_prop(...))`. `T_in == 1` 이면 차분은 전부 0 이다 (정지 장면은 항상 같은 토큰).
- 반환은 그대로 `(z_k, z_v)` 이고 모양은 `(B, N_K + 1, D)`, `(B, N_V + 1, D)`. proprio 토큰은 **항상 마지막 토큰**이다. `extract_from_pair` 도 proprio 를 받게 한다.

### 1.2 `LeHamiCrossLoss(..., proprio_weight: float = 1.0)`

- `forward(..., proprio_pred=None, proprio_tgt=None)`. 둘 다 `(B, T, proprio_dim)` 로 오면 `loss_proprio` = step 별 MSE 를 `horizon_discount` 가중으로 평균한 값 (`_horizon_mse` 와 같은 가중). `loss += proprio_weight * loss_proprio`, 반환 dict 에 `loss_proprio` 추가.
- 오지 않으면 반환 dict 의 키와 값이 지금과 같아야 한다 (`loss_proprio` 키 없음).
- 다른 항 (pred, nce, cross, orth) 은 토큰 수에 무관하게 그대로 쓴다 (proprio 토큰도 다른 토큰과 같이 들어간다).

### 1.3 `LeHamiWorldModel(..., proprio_dim: int = 0)`

- `self.config` 에 `proprio_dim` 을 넣는다 (체크포인트에서 다시 만들 수 있게). 이 키가 없는 옛 체크포인트는 기본값 0 으로 읽힌다.
- `proprio_dim > 0` 이면 `self.proprio_head = _mlp(dim, dim, proprio_dim)` 을 **다른 모든 모듈 뒤에** 만든다.
- 모든 공개 메서드는 `proprio_dim == 0` 이면 받은 `proprio` 를 버린다 (배치에 항상 proprio 가 실려 와도 024 모델이 그대로 동작하게). `proprio_dim > 0` 인데 `proprio` 가 없으면 `ValueError`.
- `encode_tokens(obs, proprio=None)`.
- `read_proprio(z_v)`: `proprio_head(z_v[..., -1, :])`.
- `rollout_with_targets(obs, actions, horizon=None, static_init=None, proprio=None)`: 창마다 `proprio[:, h : h + t_in]` 을 같이 넘긴다. static 시작은 `feats[:, t_in - 1 : t_in]` 과 `proprio[:, t_in - 1 : t_in]` 로 Z_K 를 뽑는다. 반환 dict 에 proprio 가 켜졌을 때만 `proprio_pred = read_proprio(z_v_pred)` `(B, H, P)`, `proprio_tgt = proprio[:, t_in : t_in + H]`, `proprio_init = proprio[:, t_in - 1]` 을 더한다. `proprio_dim == 0` 일 때 `torch.rand` 호출 순서와 횟수가 지금과 같아야 한다.
- `compute_loss(batch, horizon=None)`: `batch.get("proprio")` 를 넘기고, 있으면 loss 에 `proprio_pred, proprio_tgt` 를 넘긴다.
- 시각 토큰만 꺼내는 도우미 (예: `visual_tokens(z)` = proprio 가 켜졌으면 마지막 토큰을 뺀 것). cloth 특징이 쓴다 (4.3).
- 모듈 docstring 과 클래스 docstring 을 고친다.

## 2. 데이터

### 2.1 cloth (`lehami/cloth_data.py`)

- config `data.proprio: {source: cumulative_action}`. 키가 없으면 꺼짐 (026 과 같음). 다른 `source` 값은 오류.
- 정의: 에피소드의 `raw = actions[:, action_dims]` (정규화 전, `(64, d)`). `P = cat([zeros(1, d), cumsum(raw, dim=0)])` `(65, d)`. `P[t]` 는 프레임 t 까지의 누적 변위이고 `P[0] = 0`.
- 통계: `action_stats_split` 의 모든 에피소드의 모든 프레임에 대한 `mean(0)`, `std(0) + 1e-6` (행동 통계와 같은 분할, 같은 방식). `Plan.proprio_mean`, `Plan.proprio_std`, `Plan.proprio_dim`, `Plan.proprio_of(split, number)` → 정규화된 `(65, d)`.
- `ClothClips(..., with_proprio: bool = False)`: 켜지면 항목에 `"proprio": P[idx]` `(seq_len, d)` (프레임과 같은 인덱스).
- 꺼져 있으면 `Plan` 이 proprio 통계를 계산하지 않고 항목도 지금과 같다.

### 2.2 PushT (`lehami/benchmarks.py`)

- `collate_slices`: `"proprio": torch.stack([item[0]["proprio"] ...]).float()` 를 더한다 (항상. 모델이 필요 없으면 버린다).
- `Thread0Benchmark._load`: `self.proprio_dim = slices["train"].proprio_dim`.

## 3. 러너 공통: config 의 섹션 (`lehami/experiment.py`)

- `load_config(path, smoke, section=None)`. YAML 에 `benchmarks` 가 있으면:
  - `section` 이 없으면 오류 ("pass --section").
  - 섹션에 `base: <다른 섹션>` 이 있으면 `deep_merge(benchmarks[base], 섹션)` (한 단계면 충분, 재귀도 좋다. 순환은 오류).
  - `cfg = deep_merge(benchmarks 를 뺀 최상위, 위의 섹션)`. `base`, `runner` 는 cfg 에 남겨도 된다. `cfg["section"] = section`.
  - 그 뒤는 지금과 같다 (`smoke` 를 꺼내고, `--smoke` 면 덮어쓰고 이름과 `output_dir` 에 `_smoke`).
- `benchmarks` 가 없는 config (024, 025, 026, synthetic) 는 지금과 똑같이 읽혀야 한다. `load_config(path, smoke)` 2-인자 호출도 그대로 동작해야 한다 (`alpha_sweep`, 각 실험의 `run.py` 가 쓴다).
- `lehami.experiment` 와 `lehami.cloth_experiment` 의 CLI 에 `--section` 을 더하고, 단계별 subprocess 명령에도 그대로 넘긴다. `provenance` 에 `section` 을 기록한다.

## 4. 러너별 변경

### 4.1 `lehami/benchmarks.py`

- 모델 설정의 `proprio` (bool) 는 모델 인자가 아니라 러너가 쓰는 스위치다. `build_model` 이 꺼내서 `proprio_dim = self.proprio_dim if 켜짐 else 0` 으로 바꾼다. `SyntheticBenchmark.build_model` 은 `proprio: true` 면 오류를 낸다 (false 나 키 없음은 지금과 같다).
- `PlanningAdapter`: 모델의 `proprio_dim > 0` 이면 `obs["proprio"]` 를 쓴다.
  - `_states(visual, proprio)`: 프레임 j 의 상태는 `feats[:, lo : j + 1]` 과 `proprio[:, lo : j + 1]` 에서.
  - thread0 의 `Preprocessor.transform_obs` 는 proprio 를 float64 로 줄 수 있다. `float32` 와 visual 의 device 로 맞춘다. 마지막 차원이 `proprio_dim` 과 다르면 오류.
  - `rollout` 의 "모든 표본이 같은 시작 관측" 지름길은 visual 과 proprio 가 모두 같을 때만 쓴다.
  - 반환 구조는 그대로다 (`visual` = Z_V, `proprio` = Z_K. 이제 각각 proprio 토큰을 하나 더 가진다).
  - `proprio_dim == 0` 이면 지금과 같은 경로, 같은 결과.
- `Thread0Benchmark.plan`: spec 의 `plan.pairs_file` (저장소 루트 기준 상대 경로) 이 있으면 그 파일만 쓴다. 없으면 `FileNotFoundError` (쌍을 새로 뽑지 않는다). 결과에 `pairs_file` (문자열) 과 `pairs_sha256` 을 넣는다 (`pairs_file` 이 없는 기존 경로에서도 `pairs_sha256` 을 넣어도 된다. 기존 키는 지우지 않는다). `check` 는 planning 단계가 있을 때 이 파일이 없으면 PROBLEM.
- selftest 용 benchmark `type: synthetic_proprio` (`make_benchmark` 에 등록, "selftest only" 라고 적는다. `alpha_sweep.StubSweepBenchmark` 가 선례): `SyntheticPhysicsDataset` 항목에 `proprio` = 0번 원반의 `pos` 와 `vel` 을 이은 4 차원 `(T, 4)` 을 더하고 (행동이 0번 원반에 작용한다), `build_model` 이 `proprio: true` 를 받고, `plan` 은 thread0 없이 `StubSweepBenchmark.plan` 처럼 쌍 파일을 읽어 `episodes`, `start`, `protocol`, `pairs`, `pairs_sha256` 을 가진 결과를 만든다. `lehami/datasets.py` 의 `collate_trajectories` 가 `proprio` 도 `obs` 와 같은 길이로 자르게 한다.

### 4.2 `lehami/experiment.py`, `lehami/evaluate.py`, `lehami/train.py`, `lehami/alpha_sweep.py`

- `evaluate.collect_rollouts`: 배치에 `proprio` 가 있으면 넘긴다. 반환에 `proprio_pred, proprio_tgt, proprio_init` 이 있으면 같이 모은다.
- `stage_evaluate`: 모델의 `proprio_dim > 0` 이면 `result[label]["proprio"]` 에 horizon 마다 `mse_h{h}` (예측 대 실제, 표본과 차원 평균) 와 `copy_mse_h{h}` (시작 proprio 를 그대로 둔 값 대 실제. 움직이지 않는다고 본 참고값) 를 넣는다. 단위는 정규화된 proprio. 꺼져 있으면 결과가 지금과 같다.
- `train.run_epoch` 는 배치의 모든 텐서를 device 로 옮기므로 그대로일 것이다. 확인만 한다.
- `alpha_sweep.measure_ratio`: `rollout_with_targets` 두 호출에 `proprio=batch.get("proprio")` (device 로 옮겨서) 를 넘긴다. 025 selftest 가 그대로 통과해야 한다.
- `stage_plan` / `stage_untrained`: 4.1 의 `pairs_file` 처리는 benchmark 안에서 하므로 인자는 그대로 두어도 된다.
- 기준값 읽기 `load_reference(cfg)`: `cfg["reference"]` (`dir`, `datasets: {이 config 의 dataset: 기준의 dataset 폴더}`) 가 있으면 dataset 마다 `<dir>/<ds>/s<seed>/plan.json` 의 `episodes`, `start`, `protocol`, `pairs` 와 `<dir>/<ds>/plan_pairs.pkl` 의 sha256, 있으면 `<dir>/<ds>/baseline.json` 과 `untrained.json` 의 `episodes` 를 읽는다. 없는 파일은 `missing` 목록에 경로를 적는다 (예외를 던지지 않는다). `results.json` 의 `reference` 에 넣고 `judge(..., reference=...)` 로 넘긴다. `--check` 는 `plan` 단계가 있는데 기준 파일이 없으면 PROBLEM 을 낸다.

### 4.3 `lehami/cloth_experiment.py`

- `stage_train`: `model.proprio` 스위치를 꺼내고, 켜졌으면 `data.proprio` 가 있어야 한다 (없으면 오류). `ClothClips(with_proprio=...)`, `proprio_dim = plan.proprio_dim`.
- 새 guard: `len(train_loader) < steps_per_epoch` 이면 `ValueError` (지금은 `fit` 이 조용히 더 적은 step 을 돈다. 026 의 본 설정과 스모크, selftest 픽스처는 이 guard 에 걸리지 않는다. 걸리지 않는 것을 026 selftest 로 확인한다).
- `row_inputs`: proprio 가 켜졌으면 프레임 0 의 proprio `(E, 1, d)` 도 준다.
- `lehami_features(model, obs0, acts, proprio0=None)`: 특징은 026 과 같은 정의, 즉 **시각 토큰만의 평균** `[Z_V 의 앞 N_V 토큰 평균 | Z_K 의 앞 N_K 토큰 평균]` 이다. proprio 토큰은 넣지 않는다. proprio 가 꺼진 모델에서는 026 과 같은 값이어야 한다.
- probe 대상 모델을 설정으로: `probe.models` (기본 `[lehami, dinowm]`). `stage_probe`, `missing_prerequisite`, `collect`, `curves` 가 이 목록을 쓴다. `extract_dinowm` 이 `stages` 에 없고 `probe.models` 에도 없으면 필요 없다.
- 기준값: `cfg["reference"]` (`dir`, `models: {결과 이름: 026 의 모델 이름}`) 가 있으면 `stage_probe` 가 `<dir>/s<seed>/probe.json` 을 읽어, `rows_digest` 와 `probe_seeds` 가 이번 것과 같은지 확인한 뒤 (다르면 오류로 단계 실패) 해당 모델의 결과를 `result[결과 이름]` 으로 복사하고 `source` (경로) 를 적는다. `check_problems` 는 `probe` 단계가 있는데 seed 별 기준 파일이 없으면 PROBLEM. `curves` 는 probe 결과에 있는 모든 모델을 다룬다.
- 026 config (`reference` 없음, `probe.models` 없음, `data.proprio` 없음) 에서는 단계 결과와 `results.json` 의 구조가 지금과 같아야 한다.

### 4.4 `lehami/verdict.py`

- `judge(criteria, datasets, seeds, smoke, reference=None)`.
- 새 규칙 `gain_over_reference` (`judge_reference`): seed 마다 `mean(plan.episodes[metric]) - mean(reference plan.episodes[metric]) >= margin - TOLERANCE`. `not_evaluable` 과 `reason`:
  - 기준이 없거나 `missing` 이 있음, 이번 plan 결과 없음;
  - 쌍 수가 다름;
  - 이번 plan 의 `pairs` 가 `"reused"` 가 아니거나 `pairs_sha256` 이 기준 쌍 파일의 sha256 과 다름;
  - `protocol` 이 다름 (dict 전체 비교. 다른 키 경로를 `protocol_differences` 로 적는다. `criterion["protocol_may_differ"]` 에 적힌 점 표기 경로는 비교에서 뺀다. 기본은 빈 목록);
  - 스모크.
  - seed 항목: `value`, `reference`, `start` (이번 plan 의 start 평균), `gain`, `passed`. 판정과 별개로 `dino_wm`, `reference_untrained` (기준에 있으면 평균) 를 적는다.
- `judge_paired`: `criterion.get("models", ["lehami", "dinowm"])` 의 `[a, b]` 로 `cell(a) - cell(b)` 를 본다. 기본값일 때 출력이 지금과 같아야 한다 (seed 항목의 키 `lehami`, `dinowm`, `difference`, `passed`). 일반화한 경우 키는 모델 이름이다.

## 5. 실험 폴더 `experiments/027_lehami_proprio_rollout/`

- `run.py` (템플릿 파일을 교체): 024 / 025 / 026 의 `run.py` 형식.
  - `--benchmark <섹션> [...]` (기본 = config 의 `run_order`), `--check`, `--smoke`, `--selftest`, 나머지 인자는 러너로 넘긴다.
  - 섹션의 `runner` 가 `planning` 이면 `lehami.experiment.main([... "--section", s])`, `cloth` 면 `lehami.cloth_experiment.main([...])`.
  - 끝나면 이 폴더의 `results.json` (스모크는 `results_smoke.json`) = `{"name", "benchmarks": {섹션: 그 러너의 results.json 내용}}` 을 쓴다. 이번에 돌리지 않은 섹션이라도 출력 폴더에 `results.json` 이 있으면 넣는다. 종료 코드는 섹션 종료 코드의 최댓값.
- `selftest.py` (CPU, thread0 / decord / 실제 데이터 없이; 026 의 selftest 구조를 따른다). 최소한:
  1. 모델: proprio 를 끈 모델의 state_dict 키에 proprio 관련 키가 없음. 켠 모델의 토큰 모양. 프레임 한 장이면 Z_K 의 proprio 토큰이 proprio 값과 무관함 (값을 바꿔도 같음). Z_V 의 proprio 토큰은 마지막 프레임의 proprio 에만 의존 (이전 프레임의 proprio 를 바꿔도 같음). Z_K 의 proprio 토큰은 차분에만 의존 (두 프레임의 proprio 에 같은 상수를 더해도 같음). 시각 토큰은 proprio 와 무관. proprio 가 꺼진 모델에 proprio 가 실린 배치를 넣으면 실리지 않은 배치와 loss 가 같음. 켠 모델에 proprio 가 없으면 오류. `loss_proprio` 가 있고 유한함. 체크포인트 저장 후 다시 읽기.
  2. `PlanningAdapter` 를 가짜 encoder 로: proprio 가 float64 로 와도 동작, `encode_obs` / `rollout` 의 모양, 표본마다 같은 시작 관측일 때의 지름길 결과가 지름길 없는 결과와 같음, proprio 가 표본마다 다르면 지름길을 쓰지 않음.
  3. cloth proprio: 누적합 정의를 손으로 계산한 값과 비교, 프레임 0 에서 모든 에피소드가 같은 값, 통계, `ClothClips` 항목의 proprio 가 프레임 인덱스와 맞음, `cloth_dimx` 같은 키를 읽지 않음 (메타데이터에 그런 키를 넣고 값을 바꿔도 proprio 가 같음).
  4. 판정: `gain_over_reference` 의 충족 / 미충족 / 경계 (0.10 정확히) / 기준 없음 / 쌍 수 다름 / sha 다름 / protocol 다름 / `protocol_may_differ` / 스모크. `judge_paired` 의 `models` 일반화와 기본값 호환.
  5. 섹션: `load_config` 의 `base` 병합 (깊은 병합, 섹션이 이김), `benchmarks` 가 있는데 섹션이 없으면 오류, 024 / 026 config 가 예전과 같은 dict 로 읽힘.
  6. 실제 `config.yaml` 점검: 모든 섹션이 읽힘. PushT 섹션의 `datasets.pusht` 가 024 config 의 PushT 블록과 `baseline`, `evaluate`, `plan.pairs_file` 만 다름. cloth 섹션의 `data` 가 026 과 `proprio` 만 다르고 `probe` 가 `models` 만 다름. `total_steps` 가 `steps_per_epoch` 의 배수. seq_len 이 데이터에 들어감 (PushT `history + 6 <= 9`, cloth `(history + 11 - 1) * 5 <= 64`). `approved` 가 false.
  7. planning 러너 전체 (`type: synthetic_proprio` 픽스처 config, 섹션 사용): 기준 실행 (proprio 끔, horizon 짧게) 을 먼저 돌려 기준 폴더를 만들고, 027 식 섹션을 그 기준으로 돌린다. `--check`, 승인 없으면 거부 (exit 2), 본 실행 exit 0, `evaluate` 결과에 proprio 지표, plan 이 기준의 쌍 파일을 읽음 (sha 같음), 판정 상태가 수치와 맞음, 기준 폴더를 지우면 `--check` 가 PROBLEM, 재실행 시 건너뜀, 스모크.
  8. cloth 러너 전체 (026 selftest 의 픽스처를 가져다 쓴다): 026 식 config 로 기준 실행을 만들고, 027 식 섹션 (proprio, `probe.models: [lehami]`, `reference`) 을 돌린다. proprio 가 학습 배치에 들어감, 특징 차원이 `2 * dim` 그대로, 기준 복사 (`lehami_026`, `dinowm`) 와 `source`, 판정이 `lehami - lehami_026`, probe 행이 다르면 (예: `test_per_level` 을 바꾸면) probe 단계 실패, guard (`steps_per_epoch` 가 loader 보다 크면 학습 실패), 스모크.
  9. `run.py` 의 병합 `results.json`.
- `.gitignore`: `outputs/`, `outputs_smoke/`, `__pycache__/`.
- `README.md`: 메인 세션이 뼈대를 썼다. "구현 후 채울 것" 표시가 있는 절 (실행 방법의 세부, 확인한 것과 확인하지 못한 것, 파일) 을 채운다. 가설, 성공 기준, 주장하려는 것의 문장은 바꾸지 않는다.
- `CHANGES.md`: 사용자가 요구한 "어디가 어떻게 바뀌었는지" 의 기록이다. 파일마다 (함수 / 클래스 단위로) 이전 동작, 이후 동작, 024 / 025 / 026 에 미치는 영향 (없으면 "없음" 과 그 근거가 된 확인) 을 표로 적는다. 사용자 문구의 세 요소가 각각 코드 어디에 대응하는지 (이미 있던 것 / 새로 넣은 것) 도 적는다. 마지막에 회귀 확인의 실제 명령과 결과 (통과 / 실패 수) 를 적는다.

## 6. 회귀 확인 (필수, 결과를 CHANGES.md 에 적는다)

변경 전 기준은 메인 세션이 `/tmp/exp027_pre/` 에 만들어 두었다 (커밋은 `commit.txt`).

1. 비트 동일 학습: 아래 명령을 다른 폴더로 다시 돌려 `metrics.jsonl` 이 `time_s` 를 빼고 `/tmp/exp027_pre/run/metrics.jsonl` 과 완전히 같고, `best.pt` 의 `model_state` 의 키와 텐서가 `torch.equal` 로 같은지 확인한다. (`model_config` 에는 `proprio_dim: 0` 이 더해져도 된다.)

   ```bash
   ~/miniconda3/envs/lab07/bin/python -m lehami.train --synthetic --output_dir <새 폴더> --epochs 2 --batch_size 16 --rollout_horizon 3 --lr 1e-3 --weight_decay 0.01 --seed 0 --device cpu --dim 32 --num_k_tokens 4 --num_v_tokens 4 --train_trajectories 64 --val_trajectories 32
   ```

2. 변경 전 체크포인트 `/tmp/exp027_pre/run/best.pt` 가 새 코드의 `lehami.evaluate.load_model` 로 읽힌다.
3. 기존 selftest 가 변경 전과 같은 수로 통과: `python -m lehami.evaluate --smoke_test` (SMOKE TEST PASSED), `experiments/025_lehami_alpha_sweep/run.py --selftest` (36 passed, 0 failed), `experiments/026_lehami_cloth_size/run.py --selftest` (74 passed, 0 failed), `python -m lehami.frame_cache_selftest` (20 passed, 0 failed, 1 skipped).
4. 새 selftest: `experiments/027_lehami_proprio_rollout/run.py --selftest` 실패 0.
5. Python 3.9 문법 호환 (pod 는 3.9 + torch 2.3): 새 코드에 `match`, `X | Y` 타입 (런타임 평가되는 곳), 3.10 전용 문법을 쓰지 않는다. `from __future__ import annotations` 를 유지한다.

## 7. 하지 않는 것

- GPU, pod, RunPod, Colab, Drive 업로드, 실제 데이터 내려받기. `approved` 변경.
- thread0 수정. 024 / 025 / 026 폴더의 파일 수정.
- git commit. 저장소의 index 에 사용자의 다른 작업이 staged 되어 있다. 커밋하지 말고 바뀐 파일 목록만 보고한다.
- 결과 해석. `notes/hypotheses.md` 수정.
- `notes/log.md` 에는 끝에 한 항목만 더한다 (날짜, 변경점, 통과 여부. 해석 없음. 기존 항목의 형식을 따른다).

## 8. 실행 환경

- 저장소: WSL `Ubuntu-D` 의 `~/mylab` (Windows 경로 `\\wsl.localhost\Ubuntu-D\home\jaekyungkim\mylab`). 파일은 LF, UTF-8 로 쓴다.
- Python: `~/miniconda3/envs/lab07/bin/python` (CPU). decord, torchvision, hydra, einops 는 없다.
- 명령은 WSL 안에서 돌린다. PowerShell 에서 `wsl -d Ubuntu-D -- bash -c "..."` 로 부르면 PowerShell 이 `$변수` 를 먼저 치환한다. 여러 줄이나 `$` 가 있는 명령은 스크립트 파일로 만들어 (`\\wsl.localhost\Ubuntu-D\tmp\<이름>.sh`, LF) `wsl -d Ubuntu-D -- bash /tmp/<이름>.sh` 로 돌린다.
- 재시도 한도: 같은 실패를 3회 넘게 반복하지 않는다. 3회 실패하면 멈추고 원인을 보고한다.
