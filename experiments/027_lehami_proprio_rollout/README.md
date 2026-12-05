# 027_lehami_proprio_rollout

024 / 026 의 LeHami 모델에 proprio 를 붙이고 rollout loss 의 구간을 평가 구간까지 늘린 개선판을 PushT (planning) 와 cloth-move (천 크기 판독) 에서 학습하고, 같은 seed 번호의 024 / 026 결과와 비교한다.

상태 (2026-12-05): 코드, 설정, CPU selftest 만 있다. 실제 데이터와 GPU 로 실행한 적이 없고 `results.json` 이 없다. `config.yaml` 은 `approved: false`. 어디가 어떻게 바뀌었는지는 [CHANGES.md](CHANGES.md) 에 있다.

## 검증할 가설

[notes/hypotheses.md](../../notes/hypotheses.md) 의 "후보 W" (H027-P, H027-C). 메인 세션의 제안이고 **사용자 확정 전**이다. 문턱 0.10 은 024 / 026 과 같은 탐색적 값이다.

- H027-P (PushT): 학습 seed 0, 1, 2 각각에서, 024 의 평가 쌍 (50쌍, planning seed 99) 위의 성공률(027) − 성공률(024 LeHami, 같은 seed 번호) ≥ 0.10.
- H027-C (cloth-move): 학습 seed 0, 1, 2 각각에서, open-loop rollout step 12 의 천 크기 판독 R2 (학습하지 않은 크기) 가 R2(027) − R2(026 LeHami, 같은 seed 번호) ≥ 0.10. 전제는 026 과 같다 (step 0 의 R2 − label permute R2 ≥ 0.10).

## 사용자 요청의 세 요소와 이 실험의 변경

요청: "TokenExtractor 비대칭 입력 (Z_V: 단일 프레임 / Z_K: 차분) + Proprioception 결합 + Multi-step rollout loss".

| 요소 | 024 / 026 모델 | 027 |
|---|---|---|
| 비대칭 입력 | 이미 있음. Z_V 는 마지막 프레임 한 장, Z_K 는 프레임 차분에서만 뽑는다 | 그대로. 같은 규칙을 proprio 에도 적용한다 |
| proprio 결합 | 없음 | Z_V 에 현재 프레임 proprio 토큰 1개, Z_K 에 proprio 차분 토큰 1개 (프레임이 한 장이면 차분 0) |
| multi-step rollout loss | 이미 있음. 4 step open-loop rollout 을 매 step 비교 | 구간을 평가 구간까지: PushT 6 (planner 는 5 step 을 계획), cloth 11 (판독은 step 12; 데이터가 허용하는 최대). 매 step 의 proprio 읽기 loss 추가 |

## 방법

- 모델: 024 와 같은 구조 (frozen DINOv2 ViT-S/14 → Z_K, Z_V 각 8 토큰 x 128 차원 → leapfrog cross-attention predictor) 에 proprio 토큰을 흐름마다 하나씩 더한다 (각 9 토큰). Z_V 의 proprio 토큰은 그 프레임의 proprio 에서, Z_K 의 proprio 토큰은 연속 프레임의 proprio 차분에서 만든다. rollout 매 step 에서 예측된 Z_V 의 proprio 토큰으로 proprio 를 읽어 실제 값과 비교하는 loss 를 더한다 (`proprio_weight: 1.0`, 튜닝하지 않음).
- proprio 의 출처:
  - PushT: thread0 로더가 주는 값 (agent 위치 2 + 속도 2, 데이터셋 통계로 정규화). planning 때는 thread0 가 시작 / 목표 관측의 proprio 를 같은 통계로 정규화해 준다.
  - cloth-move: 데이터에 proprio 가 없다 (DINO-WM 은 0 더미를 쓴다). 행동의 누적합 (프레임 0 기준 두 picker 의 누적 변위 6 차원, `ind_train` 통계로 정규화) 을 쓴다. 모델이 이미 받는 행동의 함수이고 프레임 0 에서는 모든 에피소드가 같은 값이다. 메타데이터의 천 크기 항목 (`cloth_dimx`, `cloth_dimy`, `x0`) 은 쓰지 않는다. 실제 picker 위치와 같은지는 확인하지 않았다 (추정).
- PushT (섹션 `pusht`, 러너 `lehami.experiment`): 024 와 같은 데이터, optimizer step 수 (10 epoch x 2000), batch, lr. `rollout_horizon` 만 6. 단계는 `train` → `evaluate` → `plan`. planning 은 024 와 같은 thread0 MPC-CEM 설정이고 비용도 alpha 0 (Z_V 의 MSE; 이제 Z_V 에 proprio 토큰이 있다). 시작 / 목표 쌍은 024 의 `plan_pairs.pkl` 을 읽기만 한다. 기준값은 024 의 `pusht/s<seed>/plan.json` 이다.
- cloth-move (섹션 `cloth`, 러너 `lehami.cloth_experiment`): 026 과 같은 에피소드 (mid4, 크기당 950), optimizer step 수 (61,875), batch, lr, 프레임 캐시. `rollout_horizon` 만 11 (13 프레임 창). 단계는 `train` → `extract_lehami` → `probe`. rollout 과 probe 는 026 과 같다 (프레임 0 한 장에서 시작, 실제 행동 12 chunk, 같은 행, 같은 라벨, 같은 ridge). 판독 특징도 026 과 같은 정의다: 시각 토큰만의 평균 `[Z_V | Z_K]` 256 차원. proprio 토큰은 넣지 않는다. 기준값은 026 의 `s<seed>/probe.json` 의 `lehami` 이고, `dinowm` 도 거기서 복사해 나란히 보고한다.
- 단일 요인 대조 (기본 실행에 없음): `pusht_noproprio`, `pusht_h4`, `cloth_noproprio`, `cloth_h4`. 각각 모델 3개를 더 학습한다. 같은 규칙으로 판정 값을 내지만 가설 W 의 판정은 `pusht`, `cloth` 섹션만이다.

## 성공 기준

`config.yaml` 의 각 섹션 `criteria` 를 `lehami/verdict.py` 가 읽어 그 섹션 `results.json` 의 `verdict` 에 쓴다. 경계 비교 허용차 1e-9.

| 섹션 | 지표 | 규칙 | 문턱 |
|---|---|---|---|
| `pusht` | 쌍별 `success` 의 평균 | 027 − 024 (같은 seed, 같은 쌍 파일, 같은 planning 설정) ≥ 문턱 | 0.10 |
| `cloth` | step 12 의 `r2_unseen` | 027 − 026 LeHami (같은 seed, 같은 probe 행) ≥ 문턱 | 0.10 |

- 학습 seed 3개 모두 통과하면 `criterion_met`, 하나라도 미달이면 `criterion_not_met`.
- `not_evaluable`: 024 / 026 의 기준 결과가 없음, 쌍 수나 쌍 파일이 다름, planning 설정이 다름, probe 행이 다름, 필요한 단계가 실패했거나 없음, cloth 의 전제 미달, 스모크.

## 실행 방법

저장소 루트에서 `thread0` 환경 안에서. 024 의 PushT 본 실행과 026 의 본 실행이 끝나 있어야 한다 (기준값과 쌍 파일, 프레임 캐시).

```bash
source thread0/repro/env.sh
python experiments/027_lehami_proprio_rollout/run.py --selftest                    # CPU, thread0 와 실제 데이터 없이
python experiments/027_lehami_proprio_rollout/run.py --check                       # 경로, 패키지, 기준 결과, 캐시, rclone remote
python experiments/027_lehami_proprio_rollout/run.py --smoke                       # 모든 단계를 아주 작게 -> results_smoke.json
python experiments/027_lehami_proprio_rollout/run.py                               # 본 실행 (approved: true 필요) -> results.json
python experiments/027_lehami_proprio_rollout/run.py --benchmark pusht             # 한 섹션만
python experiments/027_lehami_proprio_rollout/run.py --benchmark pusht_noproprio   # 단일 요인 대조 (이름을 줘야 돈다)
```

- 본 실행은 `config.yaml` 의 `approved: true` 가 있어야 시작한다 (없으면 섹션마다 종료 코드 2 로 거부). 사람 승인 뒤에만 바꾼다. 본 실행 전에 이 폴더와 `lehami/` 의 변경을 커밋한다 (`provenance.git.code_dirty` 에 남는다).
- 섹션과 러너: `run.py` 는 섹션을 차례로 돌린다. `--benchmark` 가 없으면 `config.yaml` 의 `run_order` (`pusht`, `cloth`) 다. 섹션의 `runner` 가 `planning` 이면 `lehami.experiment`, `cloth` 면 `lehami.cloth_experiment` 를 `--config <이 폴더의 config.yaml> --section <섹션>` 으로 부른다. 한 섹션이 실패해도 다음 섹션은 돈다. 모르는 섹션 이름은 아무것도 돌리지 않고 오류로 끝난다.
- 종료 코드: 돌린 섹션의 종료 코드 중 최댓값. 0 정상, 1 단계 실패 또는 업로드 실패, 2 `--check` 의 PROBLEM, 승인 없는 본 실행, 러너가 받지 않는 인자.
- 출력 폴더 (`outputs/` 아래, git 에 넣지 않는다). 스모크는 `outputs/<섹션>_smoke/`, 단일 요인 대조는 `outputs/<섹션 이름>/` 이다.
  - `outputs/pusht/`: `config.yaml` (병합된 섹션 설정), `results.json`, `upload.json`, `logs/pusht_s<seed>_<단계>.log`, `pusht/s<seed>/{train.json, evaluate.json, plan.json, train/{best.pt, last.pt, metrics.jsonl}, plan/}`. `plan_pairs.pkl` 은 여기에 만들지 않는다 (024 의 파일을 읽는다).
  - `outputs/cloth/`: `config.yaml`, `plan.json` (에피소드 목록 요약), `results.json`, `upload.json`, `logs/cloth_size_s<seed>_<단계>.log`, `s<seed>/{train.json, extract_lehami.json, probe.json, features_lehami.npz, train/{best.pt, last.pt, metrics.jsonl}}`.
- 이 폴더의 `results.json` (스모크는 `results_smoke.json`): `{"name", "benchmarks": {섹션: 그 섹션 출력 폴더의 results.json 내용}}`. `config.yaml` 의 모든 섹션 중 출력 폴더에 `results.json` 이 있는 것을 전부 넣는다 (이번에 돌리지 않은 섹션 포함). `--check` 때와, 어느 섹션에도 `results.json` 이 없을 때는 쓰지 않는다. 판정은 섹션별 `verdict` 에 있다.
- 재개: 단계마다 별도 프로세스로 돌고 `<단계>.json` 을 쓴다. 끝난 단계는 건너뛰고, 실패한 단계는 다시 시도하며, 학습은 `train/last.pt` 의 마지막 epoch 에서 이어진다 (총 step 수가 같아야 한다). 프로세스가 죽으면 같은 명령을 다시 실행한다.
- 러너로 넘어가는 인자: `--stages`, `--force`, `--no_upload`, planning 섹션의 `--datasets`. 고른 모든 섹션의 러너에 같은 인자가 간다. 단계 이름이 러너마다 다르므로 (`planning`: `train`, `evaluate`, `plan`; `cloth`: `train`, `extract_lehami`, `probe`) `--stages` 는 `--benchmark` 로 한 러너의 섹션만 고른 뒤에 쓴다. 다른 러너의 섹션은 그 인자를 거부하고 그 섹션의 종료 코드가 2 가 된다. `--force` 로 `train` 을 다시 하면 그 seed 의 뒤 단계 결과도 지운다. cloth 섹션에는 `dinowm` 설정이 없어서 `--stages extract_dinowm` 은 쓸 수 없다.
- 기준 결과 (읽기만 한다): PushT 는 `experiments/024_lehami_pusht_rope/outputs/pusht/` 의 `plan_pairs.pkl` 과 `s<seed>/plan.json` (있으면 `baseline.json`, `untrained.json` 도 읽어 나란히 보고), cloth 는 `experiments/026_lehami_cloth_size/outputs/s<seed>/probe.json`. 스모크는 각각 `outputs_smoke` 를 읽는다. 없으면 `--check` 가 PROBLEM 을 낸다. 쌍 파일은 새로 뽑지 않는다 (없으면 `plan` 단계가 실패한다). cloth 의 `probe` 단계는 기준의 `rows_digest`, `probe_seeds` 가 이번 것과 다르면 실패한다.
- 프레임 캐시: 024 의 PushT 캐시 (`$DINO_WORK/frame_cache/pusht_noise`) 와 026 의 cloth 캐시 (`$DINO_WORK/frame_cache/cloth_sim`) 를 그대로 읽는다. `lehami.frame_cache`, `lehami.cloth_cache` 의 CLI 에는 `--section` 이 없어서 이 config 로는 캐시를 만들 수 없다. 캐시는 024 / 026 의 config 로 만든 것을 쓴다.
- 업로드: 섹션이 끝날 때 그 섹션의 출력 폴더를 `gdrive_rw:exp027_work/<섹션의 name>` 으로 올린다 (rclone copy 후 check). 예: `gdrive_rw:exp027_work/027_lehami_proprio_rollout_pusht`, 스모크는 `..._pusht_smoke`. `--no_upload` 로 끈다. 이 폴더의 병합 `results.json` 은 업로드 대상이 아니다. 서버에 rclone remote `gdrive_rw` 가 있어야 한다.
- 로컬 selftest (CPU, conda `lab07`): `~/miniconda3/envs/lab07/bin/python experiments/027_lehami_proprio_rollout/run.py --selftest`.

## 이 실험으로 주장하려는 것

기준을 충족하면: "proprio 를 붙이고 rollout loss 의 구간을 늘린 LeHami 는, 같은 seed 번호의 024 / 026 LeHami 보다 PushT planning 성공률이 0.10 이상 높다 (같은 50쌍) / cloth-move 의 12 step rollout 에서 학습하지 않은 천 크기의 선형 판독 R2 가 0.10 이상 높다 (학습 seed 3개 모두)."

주장할 수 없는 것:

- 어느 변경이 원인인지. proprio, 구간, proprio loss 를 한꺼번에 넣었다. 단일 요인 대조는 기본 실행에 없다.
- 024 / 026 과 독립적인 결론. 기준값은 그 실험들의 실행 값이고 여기서 다시 재지 않는다.
- 유의성. seed 3개, PushT 50쌍 (이항 표준오차 약 0.02 - 0.07), 문턱은 탐색적이다.
- 학습량이 같다는 것. optimizer step 수와 batch 는 같지만 표본당 프레임 수가 늘었다 (PushT 8 대 6, cloth 13 대 6).
- leapfrog 구조나 Z_K 의 역할. 구조를 뺀 대조가 없다. PushT 에서는 DINO-WM 도 proprio 를 쓴다.
- DINO-WM 과의 우열. 판정하지 않고 나란히 보고한다.
- cloth 의 proprio 가 실제 picker 위치라는 것 (행동 누적합이다).

## 비용

측정하지 않았다. 스모크의 `stage_seconds` 와 cloth 의 `projected_full_train_seconds` 를 보고한 뒤 승인을 받는다.

- 규모: 학습 6회 (PushT 3 x 20,000 step, batch 32, 표본당 8 프레임; cloth 3 x 61,875 step, batch 24, 표본당 13 프레임), PushT planning 3회 (50쌍), cloth 판독 3회. 단일 요인 대조를 돌리면 섹션마다 학습 3회가 더해진다.
- 참고 (추정): 024 의 PushT 는 프레임 캐시를 쓴 뒤 epoch 당 257 s 였다 (`notes/log.md` 2026-12-04~05, 표본당 6 프레임). 인코더 시간이 프레임 수에 비례한다고 보면 027 의 PushT 는 epoch 당 약 340 s 다. cloth 는 측정값이 없다.

## 확인 필요 (메인 세션이 고른 것, 사용자 확정 전)

1. 가설과 문턱 0.10 (두 섹션).
2. cloth 의 proprio 정의 (행동 누적합). 대안: cloth 에서는 proprio 없이 구간만 늘린다 (`cloth_noproprio` 섹션이 그 설정이다).
3. rollout 구간 PushT 6, cloth 11.
4. `proprio_weight: 1.0` (튜닝하지 않음).
5. planning 비용 alpha 0. 025 의 결과를 보지 않았다.
6. cloth 판독 특징에서 proprio 토큰을 뺀 것 (026 과 같은 정의를 유지하려고).
7. 단일 요인 대조를 함께 돌릴지.

## 확인한 것과 확인하지 못한 것

로컬 (WSL, conda `lab07`, CPU, 2026-12-05; 실행은 메인 세션). 실제 데이터가 아니므로 수치는 의미가 없고 기록하지 않았다. 명령과 세부는 [CHANGES.md](CHANGES.md) 6절에 있다.

회귀 확인 (`lehami/` 변경 전 커밋 c0847a1 과 비교, 스크립트 `/tmp/exp027_step1_regress_v2.sh`):

- 비트 동일 학습: 합성 데이터 학습 (`python -m lehami.train --synthetic ...`, 2 epoch) 을 변경 전후로 실행. `metrics.jsonl` 은 `time_s` 를 뺀 모든 값이 같고, `best.pt` 의 `model_state` 72 개 텐서가 모두 `torch.equal`, `model_config` 는 `proprio_dim: 0` 만 더해졌다. 비교 스크립트 0 failed.
- 변경 전 `best.pt` 가 새 `load_model` 로 읽힌다 (`proprio_dim` 0, state 동일).
- 기존 selftest 가 변경 전과 같은 수로 통과: `python -m lehami.evaluate --smoke_test` SMOKE TEST PASSED, 025 `run.py --selftest` 36 passed 0 failed, 026 `run.py --selftest` 74 passed 0 failed, `python -m lehami.frame_cache_selftest` 20 passed 0 failed 1 skipped.
- 1단계의 새 기능 점검 스크립트 (`/tmp/exp027_step1_check_d.py`): 123 passed, 0 failed. 이 검사들은 이 폴더의 `selftest.py` 로 옮겼다.
- 바뀐 `lehami` 파일 9개의 CR 바이트 0.

새 selftest (`run.py --selftest`): 191 passed, 0 failed (약 4분). 첫 실행은 189 passed, 2 failed 였다. 실패 2건은 새로 쓴 파일의 줄바꿈이 CRLF 인 것을 잡은 검사였고, LF 로 바꾼 뒤 다시 돌린 값이 위 수치다.

selftest 가 시험하는 것 (통과 여부는 위 줄). thread0, decord, 실제 데이터, GPU 없이 돈다.

- 모델: proprio 를 끄면 state_dict 키, 초기값, loss 키가 그대로이고 배치의 proprio 를 버린다. 켜면 토큰이 흐름마다 하나 늘고, Z_V 의 proprio 토큰은 마지막 프레임의 proprio 에만, Z_K 의 proprio 토큰은 차분에만 의존하며 (한 프레임이면 값과 무관), 시각 토큰은 proprio 와 무관하다. `loss_proprio`, proprio 누락 오류, 체크포인트 저장과 읽기.
- `PlanningAdapter` (가짜 encoder): float64 proprio, 모양, 같은 시작 관측의 지름길과 전체 계산의 일치, proprio 가 표본마다 다르면 지름길을 쓰지 않음.
- cloth proprio: 누적합을 손으로 계산한 값과 비교, 프레임 0 의 값이 모든 에피소드에서 같음, 통계, clip 항목의 프레임 인덱스, `cloth_dimx` / `cloth_dimy` / `x0` 를 바꿔도 값이 같음. 판독 특징이 시각 토큰만의 평균이고 차원이 `2 * dim` 그대로임.
- 판정: `gain_over_reference` 의 충족, 미충족, 경계 (0.10), 기준 없음, 쌍 수 다름, 쌍 파일 다름, protocol 다름, `protocol_may_differ`, 스모크. `paired_difference` 의 `models` 와 기본값 호환.
- config: 섹션과 `base` 병합, 024 / 025 / 026 / synthetic config 가 이전과 같은 dict 로 읽힘. 이 폴더의 `config.yaml` 이 024 의 PushT 블록, 026 의 설정과 어디가 다른지 (CHANGES.md 3절의 표와 같은 목록), 창 길이가 데이터에 들어가는지, `total_steps` 가 `steps_per_epoch` 의 배수인지, `approved` 가 false 인지.
- planning 러너 전체 (`type: synthetic_proprio`, 가짜 planner): 기준 실행 → 027 식 섹션. `--check`, 승인 없는 실행 거부, proprio 지표, 기준의 쌍 파일 읽기, 판정, 기준 폴더가 없을 때의 `--check`, 재실행 시 건너뜀, 스모크.
- cloth 러너 전체 (026 selftest 의 픽스처와 stub encoder): 026 식 config 의 기준 실행 → 027 식 섹션. proprio 가 든 학습, 특징, 기준 복사 (`lehami_026`, `dinowm`) 와 `source`, 판정, probe 행이 다를 때의 실패, `steps_per_epoch` guard, 스모크.
- `run.py`: 섹션 선택, 러너로 가는 인자, 종료 코드, 병합 `results.json` / `results_smoke.json`, 이 폴더의 `config.yaml` 로 `--check` 가 예외 없이 끝나는지.

서버에서 처음 실행되는 것 (로컬에서 한 번도 돌지 않았다):

- thread0 데이터 경로: 실제 `TrajSlicerDataset` 항목의 `obs["proprio"]` 와 `proprio_dim` (프레임 캐시 경로 `CachedSlices` 포함), `collate_slices` 가 더하는 `proprio`, `Thread0Benchmark.build_model` 의 proprio 스위치.
- `Thread0Benchmark.plan` 의 `plan.pairs_file`: 024 의 실제 `plan_pairs.pkl` 읽기, 쌍 수 검사, sha256. 024 의 실제 `plan.json` 과의 `protocol` 비교 (selftest 는 가짜 planner 의 protocol 만 비교한다).
- 실제 `Preprocessor` 가 주는 proprio 와 `PlanningAdapter` (dtype, 모양, CEM 표본의 지름길), thread0 의 planner 와 evaluator 가 토큰 9개짜리 상태를 받는 것.
- 실제 cloth 데이터 (`metadata.pt` 의 행동으로 만든 proprio 와 통계), 026 의 실제 프레임 캐시, 13 프레임 창 학습, 026 의 실제 `probe.json` 과의 `rows_digest` / `probe_seeds` 비교.
- 실제 DINOv2 인코더, GPU 와 AMP (proprio 토큰 경로의 autocast 포함), `num_workers` 가 0 보다 큰 로더.
- 실제 Drive 업로드 (`gdrive_rw:exp027_work/<섹션의 name>`).
- Python 3.9 + torch 2.3. 로컬은 Python 3.9 문법으로 파싱되는지만 검사한다.
- 학습 시간과 메모리. 표본당 프레임 수가 늘었고 (PushT 8, cloth 13) 측정값이 없다.

범위 밖이라 고치지 않은 것: `lehami.evaluate` CLI 와 `eval_metrics.evaluate_mpc_suite` 는 proprio 를 넘기지 않는다 (proprio 를 켠 체크포인트로 부르면 ValueError). 이 실험의 단계는 이 둘을 쓰지 않는다.

## 파일

- `config.yaml`: 설정, seed, 섹션 (`pusht`, `cloth`, 단일 요인 대조 4개), 판정 기준, 승인 플래그. 메인 세션 작성.
- `run.py`: 섹션마다 `lehami.experiment` 또는 `lehami.cloth_experiment` 를 이 설정으로 실행하고, 섹션별 `results.json` 을 이 폴더의 `results.json` (스모크는 `results_smoke.json`) 하나로 모은다.
- `selftest.py`: CPU selftest (`run.py --selftest`). cloth 픽스처는 `experiments/026_lehami_cloth_size/selftest.py` 의 함수를 불러 쓴다 (그 파일은 수정하지 않았다).
- `CHANGES.md`: `lehami/` 와 설정에서 어디가 어떻게 바뀌었는지, 024 / 025 / 026 에 미치는 영향, 회귀 확인의 명령과 결과.
- `.gitignore`: `outputs/`, `outputs_smoke/`, `__pycache__/`.
- 명세: [notes/specs/exp027_lehami_proprio_rollout_spec.md](../../notes/specs/exp027_lehami_proprio_rollout_spec.md).
- `outputs/`: 섹션별 단계 결과, 로그, 체크포인트. git 에 넣지 않고 Drive 에 올린다. 아직 없다.
- `results.json`, `results_smoke.json`: 아직 없다 (실행한 적이 없다).
