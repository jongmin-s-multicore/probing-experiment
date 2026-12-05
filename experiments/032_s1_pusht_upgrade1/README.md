# 032_s1_pusht_upgrade1

1차 모델 (U1 = 024 모델 + AdaLN-Zero 행동 주입 + EMA 가중치) 을 Push-T 에서 3 seed 로 학습하고 031 이 고른 planner 로 평가한다.

- 계획서 ID: Exp 027 (사용자 계획서 2026-12-05). 폴더 번호와 계획서 번호의 대응은 [공통 명세](../../notes/specs/exp028_041_program_spec.md) 1절.
- 상태 (2026-12-05): 코드 구현 완료 (train, evaluate, rollout_long, plan arm 3개, efficiency, 판정). GPU / 실제 Push-T 데이터로 실행한 적이 없고 `results.json` 이 없다. `config.yaml` 은 `approved: false`. 로컬에서는 CPU 합성 selftest 만 했다 ([CHANGES.md](CHANGES.md)).

## 검증할 가설

[notes/hypotheses.md](../../notes/hypotheses.md) 의 "후보 X". 메인 세션의 제안값이고 사용자 확정 전이다.

- H032-a: `tuned` arm 에서 seed 평균 성공률(U1) − seed 평균 성공률(U0, 031 의 `evaluate_selected`) ≥ 0.10.
- H032-b: `tuned` arm 에서 (seed 간 최대 − 최소)(U1) / (seed 간 최대 − 최소)(U0) ≤ 0.5.
- 계획서의 "시드 분산 0.68 대 0.40" 은 사용자가 준 값이고 로컬 `results.json` 으로 확인하지 못했다. 기준값은 실행 시점에 031 의 결과에서 읽는다.

## 방법

- 모델: U1. 024 와 다른 것은 `model.action_injection: adaln_zero` 와 `train.ema.decay: 0.999` 둘이다. rollout loss 는 024 와 같은 4 step (024 에 이미 있다).
- 데이터와 평가: `thread0` 의 Push-T (`pusht_noise`, frameskip 5), 024 의 평가 쌍 (`plan_pairs.pkl`, planning seed 99, 50쌍). proprio 는 쓰지 않는다 (037 제외).
- 학습량은 024 와 같다 (10 epoch x 2000 batch x 32, rollout 4 step).
- planning arm: `default` (`thread0` 의 `pusht_mpc`), `tuned` (031 이 고른 설정), `wallclock` (DINO-WM `default` 의 계획 시간을 넘지 않는 가장 큰 S, 보고용). 에피소드당 실행 행동 50개, 성공 판정은 행동 5개마다.
- 단계: `train` → `evaluate` → `rollout_long` (10 / 20 / 40 step, 상태 판독 오차) → `plan` (arm 별) → `efficiency` (토큰 수, ms / 행동, GPU 메모리).
- 나란히 보고 (판정 없음): U0 `default` (024 의 plan), DINO-WM vision-only 와 proprio 공개본 (028).

공통 프로토콜 (통일 조건, planner arm, 효율 측정, 장기 rollout, 통계 보고) 은 [공통 명세](../../notes/specs/exp028_041_program_spec.md) 4-5절을 따른다. 값은 이 폴더의 `config.yaml` 이 정한다.

## 성공 기준

- H032-a: `mean_gain`, 문턱 0.10. H032-b: `seed_range_ratio`, 0.5 이하. 둘 다 제안값이다.

기준이 되는 결과가 없거나 실패했으면, 평가 쌍 / 초기 상태 / 데이터 / planner 설정이 다르면, 스모크 실행이면 `not_evaluable` 이다. 기준은 결과를 본 뒤에 바꾸지 않는다.

## 의존성과 구현 상태

- 구현: `lehami/pusht_runner.py` (단계 `train`, `evaluate`, `rollout_long`, `plan` 의 arm `default` / `tuned` / `wallclock`, `efficiency`, `wallclock_select`), `lehami/pusht_eval.py`, `lehami/pusht_protocol.py`, `lehami/pusht_mpc.py`. 상세와 편차는 [CHANGES.md](CHANGES.md).
- 기다리는 파일 (없으면 그 단계만 `waiting`, 종료 코드 2): 028 의 `plan_pairs.pkl` (평가 쌍, 모든 planning / efficiency), 031 의 `selected_planner.json` (`tuned`, `wallclock`), 028 의 `search_pairs.pkl` 과 DINO-WM `efficiency_*_default.json` (`wallclock_select`). 판정은 `criteria` 의 기준 결과 파일을 읽고, 없으면 `not_evaluable`. 쌍 파일은 읽기 전용이며 여기서 만들지 않는다.
- 실제 Push-T 경로 (thread0 의 PlanWorkspace, 시뮬레이터, DINOv2 인코더) 는 로컬에서 실행하지 못했다 (omegaconf, hydra, gym, einops 등이 로컬 conda 환경에 없다). 첫 GPU 스모크가 처음 시험이다.

## 실행 방법

저장소 루트에서, `thread0` 환경 안에서 (`source thread0/repro/env.sh`).

```bash
python experiments/032_s1_pusht_upgrade1/run.py --selftest        # CPU, 합성 픽스처, thread0 / 데이터 / GPU 없이
python experiments/032_s1_pusht_upgrade1/run.py --check           # 경로, 패키지, 의존 파일 (없으면 WAITING, 종료 코드 2)
python experiments/032_s1_pusht_upgrade1/run.py --smoke --gpu 0   # 아주 작게 -> results_smoke.json (GPU 승인 필요)
python experiments/032_s1_pusht_upgrade1/run.py --gpu 0           # 본 실행 (approved: true 와 사용자 승인 필요) -> results.json
```

다른 인자: `--stages`, `--force`, `--no_upload`, `--fetch-deps`. 같은 명령을 다시 실행하면 끝난 단계는 건너뛴다. 종료 코드: 0 완료, 1 실패, 2 기다리는 단계가 있음.


## 이 실험으로 주장할 수 있는 것과 없는 것

- 주장할 수 있는 것: 같은 planner, 같은 평가 쌍에서 U1 이 U0 보다 성공률이 높은지, seed 간 범위가 줄었는지.
- seed 3개다. 평균과 표준편차를 보고하지만 유의성을 주장하지 않는다. Push-T 50쌍의 이항 표준오차는 약 0.04-0.07 이다.
- leapfrog 구조나 Z_K 가 원인이라는 주장은 할 수 없다. 구조를 뺀 대조 모델이 없다.
- AdaLN-Zero 와 EMA 를 한꺼번에 넣는다. 어느 것이 원인인지 주장할 수 없다.
- seed 3개의 범위 비 (H032-b) 는 매우 불안정한 통계다. 충족해도 "분산이 줄었다" 는 일반 주장의 근거로는 약하다.
- DINO-WM 과의 우열은 여기서 판정하지 않는다 (035 에서 한다).

## 확인 필요

- 문턱 0.10, 0.5.
- EMA decay 0.999, AdaLN-Zero 를 force block 에만 넣는 것, rollout 4 step 고정 (계획서의 "2~4 step").
- 단일 요인 대조 (AdaLN-Zero 만, EMA 만) 를 함께 돌릴지. 지금은 없다.

## 실행 상태

GPU / 실제 데이터 실행 없음, `results.json` 없음. CPU 합성 selftest 결과는 [CHANGES.md](CHANGES.md).
