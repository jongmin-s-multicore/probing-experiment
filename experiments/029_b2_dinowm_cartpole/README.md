# 029_b2_dinowm_cartpole

DMControl `Cartpole-swingup` 에서 DINO-WM 을 우리 모델과 같은 데이터 (`040_d1_dmc_cartpole_data`) 로 학습하고, 수직 정지 목표 이미지로 MPC 를 평가한다.

- 계획서 ID: B-2 (사용자 계획서 2026-12-05). 폴더 번호와 계획서 번호의 대응은 [공통 명세](../../notes/specs/exp028_041_program_spec.md) 1절.
- 상태 (2026-12-05): 설계만 있다. 실행한 적이 없고 `results.json` 이 없다. `config.yaml` 은 `approved: false`.

## 검증할 가설

[notes/hypotheses.md](../../notes/hypotheses.md) 의 "후보 X". 메인 세션의 제안값이고 사용자 확정 전이다.

- 가설 없음. 측정 실험이다. 결과는 033, 038 의 비교선으로 쓰인다.
- 전제 G029: seed 평균 return(DINO-WM) − 평균 return(무작위 행동) ≥ 100. 미달이면 이 베이스라인과의 비교는 모두 `not_evaluable` 이다.

## 방법

- 데이터: `040_d1_dmc_cartpole_data` 의 900 에피소드 (train / val 은 manifest 의 분할). manifest 의 sha256 을 결과에 기록한다.
- 모델: `thread0/train.py` 의 DINO-WM, proprio 없음, `num_hist` 3, frameskip 1, 100 epoch (upstream 기본값). 학습 seed 0, 1, 2.
- 평가: 초기 상태 20개 (`env.reset` seed 1000-1019), 에피소드 전체 (기록 step 250) 를 멈춤 없이 실행. CEM 은 H 10, k 5, S 300, top 30, opt 10, warm-start (LeHami 와 같은 코드, 같은 값).
- 지표: `return` (0-1000), `reach`, `hold` (공통 명세 5.3). 대조: 같은 초기 상태의 무작위 행동.
- `rollout_long` (10 / 20 / 40 step), `efficiency` (토큰 수, ms / 행동, GPU 메모리).

공통 프로토콜 (통일 조건, planner arm, 효율 측정, 장기 rollout, 통계 보고) 은 [공통 명세](../../notes/specs/exp028_041_program_spec.md) 4-5절을 따른다. 값은 이 폴더의 `config.yaml` 이 정한다.

## 성공 기준

- G029 (전제) 만 있다. 문턱 100 은 제안값이다.

기준이 되는 결과가 없거나 실패했으면, 평가 쌍 / 초기 상태 / 데이터 / planner 설정이 다르면, 스모크 실행이면 `not_evaluable` 이다. 기준은 결과를 본 뒤에 바꾸지 않는다.

## 의존성과 GPU

- 모든 단계가 `040_d1_dmc_cartpole_data` 의 데이터를 기다린다.
- GPU 1개를 쓴다 (`run.py --gpu N`). seed 가 여럿이면 그 GPU 에서 차례로 돈다.

## 실행 방법

저장소 루트에서, `thread0` 환경 안에서 실행한다.

```bash
source thread0/repro/env.sh
python experiments/029_b2_dinowm_cartpole/run.py --selftest        # CPU, 실제 데이터 없이
python experiments/029_b2_dinowm_cartpole/run.py --check           # 경로, 패키지, 의존 파일, 업로드 대상
python experiments/029_b2_dinowm_cartpole/run.py --smoke --gpu 0   # 모든 단계를 아주 작게 -> results_smoke.json
python experiments/029_b2_dinowm_cartpole/run.py --gpu 0           # 본 실행 (approved: true 필요) -> results.json
```

- 기다리는 단계는 필요한 파일이 없으면 `waiting` 으로 남고 종료 코드 2 로 끝난다. 같은 명령을 다시 실행하면 끝난 단계를 건너뛰고 이어 간다.
- 본 실행 전에 스모크의 단계별 시간으로 비용을 외삽해 보고하고 승인을 받는다. 비용은 아직 측정하지 않았다.

## 이 실험으로 주장할 수 있는 것과 없는 것

- 주장할 수 있는 것: 같은 데이터와 같은 planner 에서 잰 DINO-WM 의 return, 도달 / 유지율, 계획 시간.
- DINO-WM 의 학습 설정은 upstream 기본값이고 이 데이터에 맞춰 튜닝하지 않았다. "DINO-WM 의 최선" 이라고 주장할 수 없다.
- 평가 초기 상태 20개, seed 3개다. 유의성을 주장하지 않는다.

## 확인 필요

- 목표 이미지 한 장으로 이 태스크를 푸는 MPC 가 실패할 수 있다 (추정). 전제 G 가 이를 걸러 낸다.
- DINO-WM 학습 비용 (100 epoch x 3 seed). 스모크로 재서 보고한다.
- DINO-WM 이 3 프레임 이력으로 학습하고 계획 때 2 프레임을 받는 것이 문제 없는지 experimenter 가 코드로 확인한다. 안 되면 `num_hist` 2 로 바꾸고 `CHANGES.md` 에 적는다.
- CEM 설정 (H 10, k 5, S 300, opt 10) 은 튜닝하지 않은 제안값이다.

## 구현 상태 (실험자 B, 2026-12-05)

`--selftest` 통과 (venv with thread0 packages: 8 passed, 0 skipped; DINO-WM 어댑터가 `VWorldModel.rollout` 과 최대 절대 차 0.0). CPU 스모크(`--smoke`)의 train 단계는 3 배치(batch 4)가 약 17분 안에 끝나지 않아 중단했다(VGG16 가중치 다운로드 후 첫 step 에서 진행 없음; 원인 미확인). 그래서 DINO-WM 의 rollout_long / plan / efficiency 단계는 이 머신에서 실행하지 못했다. results.json / results_smoke.json 없음.

세부 파일, 스펙과 다른 점, GPU 실행에 아직 필요한 것은 [CHANGES.md](CHANGES.md). `approved: false` 유지, 가설 후보 X 는 확정되지 않았다.
