# 037_s2_pusht_proprio

선택 ablation. U2 에 proprio 토큰 (027 의 코드) 을 넣은 모델을 Push-T 에서 3 seed 로 학습해 proprio 를 쓰는 DINO-WM 공개본과 비교한다.

- 계획서 ID: Exp 031b (사용자 계획서 2026-12-05). 폴더 번호와 계획서 번호의 대응은 [공통 명세](../../notes/specs/exp028_041_program_spec.md) 1절.
- 상태 (2026-12-05): 코드 구현 완료 (train, evaluate, rollout_long, plan arm 3개, efficiency, 판정). GPU / 실제 Push-T 데이터로 실행한 적이 없고 `results.json` 이 없다. `config.yaml` 은 `approved: false`. 로컬에서는 CPU 합성 selftest 만 했다 ([CHANGES.md](CHANGES.md)).

## 검증할 가설

[notes/hypotheses.md](../../notes/hypotheses.md) 의 "후보 X". 메인 세션의 제안값이고 사용자 확정 전이다.

- H037: `default` 와 `tuned` 두 arm 모두에서 seed 평균 성공률(U2 + proprio) − 성공률(DINO-WM proprio 공개본, 028) ≥ 0.00.
- 계획서의 "0.90+ 트랙" 값은 기준으로 쓰지 않는다. 기준값은 실행 시점에 028 의 결과에서 읽는다.

## 방법

- 모델: U2 + `model.proprio: true` (Z_V 에 현재 프레임의 proprio 토큰 1개, Z_K 에 proprio 차분 토큰 1개, rollout 의 proprio 판독 loss). 035 와 다른 것은 proprio 하나다. rollout 구간은 4 로 둔다 (027 은 6).
- proprio: `thread0` 로더의 값 (agent 위치 2 + 속도 2, 데이터셋 통계로 정규화). 비용은 Z_V 의 MSE 이고 Z_V 에 proprio 토큰이 들어 있다.
- 학습량은 024 와 같다 (10 epoch x 2000 batch x 32, rollout 4 step).
- planning arm: `default` (`thread0` 의 `pusht_mpc`), `tuned` (031 이 고른 설정), `wallclock` (DINO-WM `default` 의 계획 시간을 넘지 않는 가장 큰 S, 보고용). 에피소드당 실행 행동 50개, 성공 판정은 행동 5개마다.
- 단계: `train` → `evaluate` → `rollout_long` (10 / 20 / 40 step, 상태 판독 오차) → `plan` (arm 별) → `efficiency` (토큰 수, ms / 행동, GPU 메모리).
- proprio 를 쓰는 모델끼리만 비교한다 (별도 행). U2 (035) 와의 차이는 판정 없이 보고한다.

공통 프로토콜 (통일 조건, planner arm, 효율 측정, 장기 rollout, 통계 보고) 은 [공통 명세](../../notes/specs/exp028_041_program_spec.md) 4-5절을 따른다. 값은 이 폴더의 `config.yaml` 이 정한다.

## 성공 기준

- H037: `mean_gain`, 문턱 0.00, 두 arm 모두 (제안값).

기준이 되는 결과가 없거나 실패했으면, 평가 쌍 / 초기 상태 / 데이터 / planner 설정이 다르면, 스모크 실행이면 `not_evaluable` 이다. 기준은 결과를 본 뒤에 바꾸지 않는다.

## 의존성과 구현 상태

- 구현: `lehami/pusht_runner.py` (단계 `train`, `evaluate`, `rollout_long`, `plan` 의 arm `default` / `tuned` / `wallclock`, `efficiency`, `wallclock_select`), `lehami/pusht_eval.py`, `lehami/pusht_protocol.py`, `lehami/pusht_mpc.py`. 상세와 편차는 [CHANGES.md](CHANGES.md).
- 기다리는 파일 (없으면 그 단계만 `waiting`, 종료 코드 2): 028 의 `plan_pairs.pkl` (평가 쌍, 모든 planning / efficiency), 031 의 `selected_planner.json` (`tuned`, `wallclock`), 028 의 `search_pairs.pkl` 과 DINO-WM `efficiency_*_default.json` (`wallclock_select`). 판정은 `criteria` 의 기준 결과 파일을 읽고, 없으면 `not_evaluable`. 쌍 파일은 읽기 전용이며 여기서 만들지 않는다.
- 실제 Push-T 경로 (thread0 의 PlanWorkspace, 시뮬레이터, DINOv2 인코더) 는 로컬에서 실행하지 못했다 (omegaconf, hydra, gym, einops 등이 로컬 conda 환경에 없다). 첫 GPU 스모크가 처음 시험이다.

## 실행 방법

저장소 루트에서, `thread0` 환경 안에서 (`source thread0/repro/env.sh`).

```bash
python experiments/037_s2_pusht_proprio/run.py --selftest        # CPU, 합성 픽스처, thread0 / 데이터 / GPU 없이
python experiments/037_s2_pusht_proprio/run.py --check           # 경로, 패키지, 의존 파일 (없으면 WAITING, 종료 코드 2)
python experiments/037_s2_pusht_proprio/run.py --smoke --gpu 0   # 아주 작게 -> results_smoke.json (GPU 승인 필요)
python experiments/037_s2_pusht_proprio/run.py --gpu 0           # 본 실행 (approved: true 와 사용자 승인 필요) -> results.json
```

다른 인자: `--stages`, `--force`, `--no_upload`, `--fetch-deps`. 같은 명령을 다시 실행하면 끝난 단계는 건너뛴다. 종료 코드: 0 완료, 1 실패, 2 기다리는 단계가 있음.


## 이 실험으로 주장할 수 있는 것과 없는 것

- 주장할 수 있는 것: 같은 평가 쌍, 같은 planner 설정에서 proprio 를 쓰는 우리 모델의 seed 평균 성공률이 DINO-WM 공개본의 값 이상인지.
- seed 3개다. 평균과 표준편차를 보고하지만 유의성을 주장하지 않는다. Push-T 50쌍의 이항 표준오차는 약 0.04-0.07 이다.
- leapfrog 구조나 Z_K 가 원인이라는 주장은 할 수 없다. 구조를 뺀 대조 모델이 없다.
- 문턱이 0 이다. 충족은 "점추정이 낮지 않다" 는 뜻이다.
- DINO-WM 공개본은 체크포인트 하나이고 학습 데이터 사용량과 튜닝이 다르다.

## 확인 필요

- 문턱 0.00.
- 선택 ablation 이다. 실행 여부는 사용자가 정한다.
- `027_lehami_proprio_rollout` (가설 미확정, 미실행) 과 겹친다. 027 을 따로 실행할지는 사용자 결정이다.

## 실행 상태

GPU / 실제 데이터 실행 없음, `results.json` 없음. CPU 합성 selftest 결과는 [CHANGES.md](CHANGES.md).
