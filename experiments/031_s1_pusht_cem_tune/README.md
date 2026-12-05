# 031_s1_pusht_cem_tune

024 의 Push-T 체크포인트 (재학습 없음) 로 CEM-MPC 설정 (warm-start, action chunk k, horizon H, 샘플 수 S) 을 탐색해 이후 실험의 planner 기본값 하나를 정한다.

- 계획서 ID: Exp 026 (사용자 계획서 2026-12-05). 폴더 번호와 계획서 번호의 대응은 [공통 명세](../../notes/specs/exp028_041_program_spec.md) 1절.
- 상태 (2026-12-05): 코드 구현 완료 (`run.py`, `lehami/pusht_tune.py`: search, efficiency, select, evaluate_selected). GPU / 실제 데이터로 실행한 적이 없고 `results.json` 이 없다. `config.yaml` 은 `approved: false`. 로컬에서는 CPU 합성 selftest 만 했다 ([CHANGES.md](CHANGES.md)).

## 검증할 가설

[notes/hypotheses.md](../../notes/hypotheses.md) 의 "후보 X". 메인 세션의 제안값이고 사용자 확정 전이다.

- H031: 탐색 쌍에서 고른 설정의 평가 쌍 성공률 (024 의 seed 0, 1, 2 평균) − 024 의 plan 결과 (같은 쌍, 같은 seed 평균) ≥ 0.05.
- 계획서의 "024 평균 0.56" 은 사용자가 준 값이고 로컬 `results.json` 으로 확인하지 못했다. 기준값은 실행 시점에 024 의 `plan.json` 에서 읽는다.

## 방법

- 모델: 024 의 학습 seed 0, 1, 2 체크포인트 (U0). 비용은 024 와 같이 Z_V 의 MSE 만 (`alpha: 0`).
- 격자 10개 (`config.yaml` 의 `grid`): H ∈ {5, 10}, k ∈ {1, 2, 5}, S ∈ {300, 1000}, warm-start 유무. opt step 30, top 10% 는 고정. `c00` 은 024 의 설정이다.
- 예산: 모든 설정이 에피소드당 실행 행동 50개 (`max_iter = 50 / k`).
- 성공 판정: 모든 설정이 행동 5개마다 한 번, 모두 10번. `thread0` 의 MPC 는 반복마다 성공을 판정하므로, 이것을 맞추지 않으면 k 가 작은 설정이 판정 횟수만으로 유리해진다.
- 탐색 쌍 (planning seed 100, 20쌍) 에서 3 seed 평균 성공률이 가장 높은 설정 하나를 고른다. 동률이면 계획 시간이 짧은 쪽, 그다음 격자 번호가 작은 쪽. 평가 쌍 (seed 99, 50쌍) 은 선택에 쓰지 않는다.
- 고른 설정을 평가 쌍에서 seed 마다 한 번 실행한다 (`evaluate_selected`). 이 값이 032 의 기준 (U0 + 같은 planner) 이다.
- 산출물: `outputs/selected_planner.json` (다른 모든 Push-T 실험의 `tuned` arm), 격자 설정별 계획 시간.

공통 프로토콜 (통일 조건, planner arm, 효율 측정, 장기 rollout, 통계 보고) 은 [공통 명세](../../notes/specs/exp028_041_program_spec.md) 4-5절을 따른다. 값은 이 폴더의 `config.yaml` 이 정한다.

## 성공 기준

- H031: `mean_gain`, 문턱 0.05 (제안값, 025 와 같은 크기).

기준이 되는 결과가 없거나 실패했으면, 평가 쌍 / 초기 상태 / 데이터 / planner 설정이 다르면, 스모크 실행이면 `not_evaluable` 이다. 기준은 결과를 본 뒤에 바꾸지 않는다.

## 의존성과 GPU

- 024 의 체크포인트 (`outputs/pusht/s{0,1,2}/train/best.pt`, 024 3차 시도 결과), 028 의 `plan_pairs.pkl` (평가 쌍) 과 `search_pairs.pkl` (탐색 쌍), 판정용 024 `plan.json` 이 필요하다. 없는 파일을 기다리는 단계는 `waiting` (종료 코드 2). 쌍 파일은 읽기 전용이다.
- 이 실험의 `selected_planner.json` 을 028, 032, 035, 036, 037 의 `tuned` arm 이 기다린다.
- GPU 1개를 쓴다 (`run.py --gpu N`). seed 가 여럿이면 그 GPU 에서 차례로 돈다.

## 실행 방법

저장소 루트에서, `thread0` 환경 안에서.

```bash
python experiments/031_s1_pusht_cem_tune/run.py --selftest        # CPU, 합성 픽스처
python experiments/031_s1_pusht_cem_tune/run.py --check           # 의존 파일 (없으면 WAITING, 종료 코드 2)
python experiments/031_s1_pusht_cem_tune/run.py --smoke --gpu 0   # 격자 c00 c03 c06, 쌍 2개 -> results_smoke.json (GPU 승인 필요)
python experiments/031_s1_pusht_cem_tune/run.py --gpu 0           # 본 실행 (approved: true 와 사용자 승인 필요) -> results.json
```

`selected_planner.json` 형식과 단계는 `lehami/pusht_tune.py` 의 docstring 과 [CHANGES.md](CHANGES.md). 비용은 아직 측정하지 않았다 (스모크로 재서 보고 후 승인).

## 이 실험으로 주장할 수 있는 것과 없는 것

- 주장할 수 있는 것: 탐색 쌍에서 고른 planner 설정이 따로 둔 평가 쌍에서 024 의 설정보다 성공률이 높은지.
- 고른 설정이 최적이라고 주장할 수 없다. 격자 10개 중 하나이고 탐색 쌍은 20쌍이다.
- 이 설정은 U0 로 고른 것이다. 다른 모델 (U1, U2, DINO-WM) 에도 좋은 설정이라는 보장이 없다.
- seed 3개, 평가 쌍 50쌍이다. 유의성을 주장하지 않는다.

## 확인 필요

- 격자와 문턱 0.05.
- H 10 은 학습 rollout 구간 (4) 과 목표 구간 (`goal_H` 5) 보다 길다. 비용은 계획의 마지막 step 에서만 잰다 (`thread0` 의 `mode: last`).
- λ_K 는 0 으로 둔다 (025 의 결과를 보지 않았다).
- 비용: 격자 10 x seed 3 x 20쌍 + 평가. k 1 설정은 계획 횟수가 5배다. 스모크로 재서 보고한다.
