# 038_s2_cartpole_upgrade2

2차 모델을 DMControl `Cartpole-swingup` 에서 3 seed 로 학습하고 목표 이미지 MPC 로 평가해 DINO-WM (`029_b2_dinowm_cartpole`) 과 비교한다.

- 계획서 ID: Exp 032 (사용자 계획서 2026-12-05). 폴더 번호와 계획서 번호의 대응은 [공통 명세](../../notes/specs/exp028_041_program_spec.md) 1절.
- 상태 (2026-12-05): 설계만 있다. 실행한 적이 없고 `results.json` 이 없다. `config.yaml` 은 `approved: false`.

## 검증할 가설

[notes/hypotheses.md](../../notes/hypotheses.md) 의 "후보 X". 메인 세션의 제안값이고 사용자 확정 전이다.

- H038-a: seed 평균 return(U2) − seed 평균 return(U1, 033 의 같은 배수) ≥ 50.
- H038-b: seed 평균 return(U2) − seed 평균 return(DINO-WM, 029) ≥ 50.
- 전제: 029 의 G029. 미달이면 H038-b 는 `not_evaluable`.

## 방법

- 모델: U2 (U1 + N_V 16 / N_K 8 + Z_V self-attention 1층). 학습 설정은 024 의 값 그대로다 (이 데이터에 맞춰 튜닝하지 않았다).
- 데이터: `040_d1_dmc_cartpole_data` 의 900 에피소드. DINO-WM 과 같은 데이터, 같은 분할 (manifest sha256 을 결과에 기록).
- 평가: 초기 상태 20개 (`env.reset` seed 1000-1019), 에피소드 전체 (기록 step 250) 를 멈춤 없이 실행. CEM 은 DINO-WM 과 같은 코드, 같은 값 (H 10, k 5, S 300, top 30, opt 10, warm-start). `wallclock` arm 은 보고용.
- 비용: `MSE(Z_V) + λ_K * MSE(Z_K)`. 목표 이미지 한 장의 Z_K 는 움직임이 없는 값이라 λ_K > 0 은 "목표에서 멈춰라" 항처럼 작동할 것으로 추정한다.
- λ_K: 033 이 탐색용 초기 상태에서 고른 배수 (`selected_lambda.json`) 를 이 모델의 `r` 에 곱해 쓴다. λ_K = 0 과 r 의 결과도 함께 보고한다.
- 지표: `return` (0-1000), `reach`, `hold` (공통 명세 5.3). `rollout_long` (10 / 20 / 40 step), `efficiency`.

공통 프로토콜 (통일 조건, planner arm, 효율 측정, 장기 rollout, 통계 보고) 은 [공통 명세](../../notes/specs/exp028_041_program_spec.md) 4-5절을 따른다. 값은 이 폴더의 `config.yaml` 이 정한다.

## 성공 기준

- H038-a, H038-b: `mean_gain`, return 50 (제안값).

기준이 되는 결과가 없거나 실패했으면, 평가 쌍 / 초기 상태 / 데이터 / planner 설정이 다르면, 스모크 실행이면 `not_evaluable` 이다. 기준은 결과를 본 뒤에 바꾸지 않는다.

## 의존성과 GPU

- 모든 단계가 `040_d1_dmc_cartpole_data` 의 데이터를 기다린다. planning 은 033 의 `selected_lambda.json` 을, 판정은 033 과 029 를 기다린다.
- GPU 1개를 쓴다 (`run.py --gpu N`). seed 가 여럿이면 그 GPU 에서 차례로 돈다.

## 실행 방법

저장소 루트에서, `thread0` 환경 안에서 실행한다.

```bash
source thread0/repro/env.sh
python experiments/038_s2_cartpole_upgrade2/run.py --selftest        # CPU, 실제 데이터 없이
python experiments/038_s2_cartpole_upgrade2/run.py --check           # 경로, 패키지, 의존 파일, 업로드 대상
python experiments/038_s2_cartpole_upgrade2/run.py --smoke --gpu 0   # 모든 단계를 아주 작게 -> results_smoke.json
python experiments/038_s2_cartpole_upgrade2/run.py --gpu 0           # 본 실행 (approved: true 필요) -> results.json
```

- 기다리는 단계는 필요한 파일이 없으면 `waiting` 으로 남고 종료 코드 2 로 끝난다. 같은 명령을 다시 실행하면 끝난 단계를 건너뛰고 이어 간다.
- 본 실행 전에 스모크의 단계별 시간으로 비용을 외삽해 보고하고 승인을 받는다. 비용은 아직 측정하지 않았다.

## 이 실험으로 주장할 수 있는 것과 없는 것

- 주장할 수 있는 것: 같은 데이터, 같은 planner 에서 U2 의 return 이 U1 과 DINO-WM 보다 높은지.
- 토큰 수와 self-attention 을 한꺼번에 넣는다. 어느 것이 원인인지 주장할 수 없다.
- seed 3개, 평가 초기 상태 20개다. 유의성을 주장하지 않는다.
- 목표 이미지 한 장을 향한 MPC 의 결과다. 보상을 쓰는 방법 (예: 모델 기반 RL) 과 비교할 수 없다.
- leapfrog 구조나 Z_K 가 원인이라는 주장은 할 수 없다. 구조를 뺀 대조 모델이 없다.

## 확인 필요

- 문턱 50.
- 033 이 고른 배수는 U1 로 고른 것이다. U2 에도 좋은 값이라는 보장이 없다.
- return 문턱 50 은 범위 (0-1000) 의 5% 로 잡은 제안값이고 근거가 약하다.
- 학습 설정 (10 epoch x 2000 batch) 이 이 데이터에 적절한지 모른다. 스모크로 비용을 재서 보고한다.

## 구현 상태 (실험자 B, 2026-12-05)

CPU 스모크(스텁 인코더) 통과: 033 스모크의 `selected_lambda.json` 을 읽고 단위를 실행했다. wallclock 은 029 결과를 기다린다(`waiting`). 실제 DINOv2 로 실행하지 않았다.

세부 파일, 스펙과 다른 점, GPU 실행에 아직 필요한 것은 [CHANGES.md](CHANGES.md). `approved: false` 유지, 가설 후보 X 는 확정되지 않았다.
