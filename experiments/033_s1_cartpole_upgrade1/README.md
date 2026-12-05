# 033_s1_cartpole_upgrade1

1차 모델을 DMControl `Cartpole-swingup` 에서 3 seed 로 학습하고 목표 이미지 MPC 로 평가해 DINO-WM (`029_b2_dinowm_cartpole`) 과 비교한다.

- 계획서 ID: Exp 028 (사용자 계획서 2026-12-05). 폴더 번호와 계획서 번호의 대응은 [공통 명세](../../notes/specs/exp028_041_program_spec.md) 1절.
- 상태 (2026-12-05): 설계만 있다. 실행한 적이 없고 `results.json` 이 없다. `config.yaml` 은 `approved: false`.

## 검증할 가설

[notes/hypotheses.md](../../notes/hypotheses.md) 의 "후보 X". 메인 세션의 제안값이고 사용자 확정 전이다.

- H033-a: seed 평균 return(U1, λ_K = r) − seed 평균 return(DINO-WM, 029) ≥ 50.
- H033-b: seed 평균 hold(λ_K = r) − seed 평균 hold(λ_K = 0) ≥ 0.10. 같은 모델, 같은 초기 상태.
- 전제: 029 의 G029 (DINO-WM 이 무작위 행동보다 return 100 이상 높다). 미달이면 H033-a 는 `not_evaluable`.

## 방법

- 모델: U1 (024 모델 + AdaLN-Zero + EMA). 학습 설정은 024 의 값 그대로다 (이 데이터에 맞춰 튜닝하지 않았다).
- 데이터: `040_d1_dmc_cartpole_data` 의 900 에피소드. DINO-WM 과 같은 데이터, 같은 분할 (manifest sha256 을 결과에 기록).
- 평가: 초기 상태 20개 (`env.reset` seed 1000-1019), 에피소드 전체 (기록 step 250) 를 멈춤 없이 실행. CEM 은 DINO-WM 과 같은 코드, 같은 값 (H 10, k 5, S 300, top 30, opt 10, warm-start). `wallclock` arm 은 보고용.
- 비용: `MSE(Z_V) + λ_K * MSE(Z_K)`. 목표 이미지 한 장의 Z_K 는 움직임이 없는 값이라 λ_K > 0 은 "목표에서 멈춰라" 항처럼 작동할 것으로 추정한다.
- λ_K: `r` 은 025 의 정의대로 학습 seed 마다 검증 분할에서 잰 분산비다. 판정 arm 은 λ_K = 0 과 λ_K = r 둘이고 결과를 보고 고르지 않는다.
- 탐색용 초기 상태 (seed 2000-2009) 에서 λ_K ∈ {0, 0.3r, r, 3r} 의 평균 return 을 재고 가장 높은 배수를 `outputs/selected_lambda.json` 에 쓴다 (038 이 읽는다).
- 지표: `return` (0-1000), `reach`, `hold` (공통 명세 5.3). `rollout_long` (10 / 20 / 40 step), `efficiency`.

공통 프로토콜 (통일 조건, planner arm, 효율 측정, 장기 rollout, 통계 보고) 은 [공통 명세](../../notes/specs/exp028_041_program_spec.md) 4-5절을 따른다. 값은 이 폴더의 `config.yaml` 이 정한다.

## 성공 기준

- H033-a: `mean_gain`, return 50. H033-b: `mean_gain`, hold 0.10. 둘 다 제안값이다.

기준이 되는 결과가 없거나 실패했으면, 평가 쌍 / 초기 상태 / 데이터 / planner 설정이 다르면, 스모크 실행이면 `not_evaluable` 이다. 기준은 결과를 본 뒤에 바꾸지 않는다.

## 의존성과 GPU

- 모든 단계가 `040_d1_dmc_cartpole_data` 의 데이터를 기다린다. 판정과 `wallclock` arm 은 029 를 기다린다.
- 이 실험의 `selected_lambda.json` 을 038 이 기다린다.
- GPU 1개를 쓴다 (`run.py --gpu N`). seed 가 여럿이면 그 GPU 에서 차례로 돈다.

## 실행 방법

저장소 루트에서, `thread0` 환경 안에서 실행한다.

```bash
source thread0/repro/env.sh
python experiments/033_s1_cartpole_upgrade1/run.py --selftest        # CPU, 실제 데이터 없이
python experiments/033_s1_cartpole_upgrade1/run.py --check           # 경로, 패키지, 의존 파일, 업로드 대상
python experiments/033_s1_cartpole_upgrade1/run.py --smoke --gpu 0   # 모든 단계를 아주 작게 -> results_smoke.json
python experiments/033_s1_cartpole_upgrade1/run.py --gpu 0           # 본 실행 (approved: true 필요) -> results.json
```

- 기다리는 단계는 필요한 파일이 없으면 `waiting` 으로 남고 종료 코드 2 로 끝난다. 같은 명령을 다시 실행하면 끝난 단계를 건너뛰고 이어 간다.
- 본 실행 전에 스모크의 단계별 시간으로 비용을 외삽해 보고하고 승인을 받는다. 비용은 아직 측정하지 않았다.

## 이 실험으로 주장할 수 있는 것과 없는 것

- 주장할 수 있는 것: 같은 데이터, 같은 planner 에서 U1 의 return 이 DINO-WM 보다 높은지, 비용의 Z_K 항이 꼭대기 유지율을 올리는지.
- λ_K 의 효과가 있어도 Z_K 가 운동량을 담는다는 증거는 아니다 (멈춤 항 해석은 추정).
- seed 3개, 평가 초기 상태 20개다. 유의성을 주장하지 않는다.
- 목표 이미지 한 장을 향한 MPC 의 결과다. 보상을 쓰는 방법 (예: 모델 기반 RL) 과 비교할 수 없다.
- leapfrog 구조나 Z_K 가 원인이라는 주장은 할 수 없다. 구조를 뺀 대조 모델이 없다.

## 확인 필요

- 문턱 50, 0.10 과 λ_K 격자.
- return 문턱 50 은 범위 (0-1000) 의 5% 로 잡은 제안값이고 근거가 약하다.
- 학습 설정 (10 epoch x 2000 batch) 이 이 데이터에 적절한지 모른다. 스모크로 비용을 재서 보고한다.

## 구현 상태 (실험자 B, 2026-12-05)

CPU 스모크(`DMC_STUB_ENCODER=1`, 소형 conv 인코더, 040 스모크 데이터) 통과: train, evaluate, rollout_long, plan(ratio, search, eval, random), efficiency 완료, `selected_lambda.json` 작성. wallclock 단위는 029 결과 파일을 기다린다(`waiting`, 종료 코드 2). 스모크 판정은 `not_evaluable`. 실제 DINOv2 로 실행하지 않았다. 스모크 값은 결과가 아니다.

세부 파일, 스펙과 다른 점, GPU 실행에 아직 필요한 것은 [CHANGES.md](CHANGES.md). `approved: false` 유지, 가설 후보 X 는 확정되지 않았다.
