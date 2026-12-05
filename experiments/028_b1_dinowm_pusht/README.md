# 028_b1_dinowm_pusht

Push-T 에서 DINO-WM 을 우리 모델과 같은 조건으로 측정한다. proprio 없이 학습한 DINO-WM (vision-only) 이 주 비교선이고, proprio 를 쓰는 공개 체크포인트는 참고 행이다.

- 계획서 ID: B-1 (사용자 계획서 2026-12-05). 폴더 번호와 계획서 번호의 대응은 [공통 명세](../../notes/specs/exp028_041_program_spec.md) 1절.
- 상태 (2026-12-05): 설계만 있다. 실행한 적이 없고 `results.json` 이 없다. `config.yaml` 은 `approved: false`.

## 검증할 가설

[notes/hypotheses.md](../../notes/hypotheses.md) 의 "후보 X". 메인 세션의 제안값이고 사용자 확정 전이다.

- 가설 없음. 측정 실험이다. 결과는 032, 035, 036, 037 의 비교선으로 쓰인다.
- 계획서의 "vision-only 약 0.74 예상" 은 사용자가 준 값이고 출처를 확인하지 못했다. 기준으로 쓰지 않는다.

## 방법

- `vision_only`: `thread0/train.py` 로 DINO-WM 을 proprio 없이 학습한다. 학습 설정은 공개 체크포인트의 `hydra.yaml` 을 그대로 쓰고 proprio 만 뺀다. planning 비용에도 proprio 항이 없다 (`alpha: 0`). 학습 seed 1개.
- `proprio_released`: 공개 체크포인트 (OSF). `default` arm 은 024 의 `baseline` 단계 결과를 그대로 읽고, `tuned` arm 만 새로 돌린다.
- 평가: 024 의 평가 쌍 (planning seed 99, 50쌍), arm `default` 와 `tuned`. 에피소드당 실행 행동 50개, 성공 판정은 행동 5개마다.
- `rollout_long`, `efficiency` 는 두 모델 모두에 대해 잰다 (rollout 토큰 수는 코드에서 읽는다).

공통 프로토콜 (통일 조건, planner arm, 효율 측정, 장기 rollout, 통계 보고) 은 [공통 명세](../../notes/specs/exp028_041_program_spec.md) 4-5절을 따른다. 값은 이 폴더의 `config.yaml` 이 정한다.

## 성공 기준

- 판정 없음 (`criteria: {}`). 모든 단계가 끝나면 결과 표만 쓴다.

기준이 되는 결과가 없거나 실패했으면, 평가 쌍 / 초기 상태 / 데이터 / planner 설정이 다르면, 스모크 실행이면 `not_evaluable` 이다. 기준은 결과를 본 뒤에 바꾸지 않는다.

## 의존성과 GPU

- `train`, `default` arm, `rollout_long`, `efficiency` 는 바로 시작할 수 있다 (024 의 `plan_pairs.pkl` 과 `baseline.json` 필요).
- `tuned` arm 은 031 의 `selected_planner.json` 을 기다린다.
- GPU 1개를 쓴다 (`run.py --gpu N`). seed 가 여럿이면 그 GPU 에서 차례로 돈다.

## 실행 방법

저장소 루트에서, `thread0` 환경 안에서 실행한다.

```bash
source thread0/repro/env.sh
python experiments/028_b1_dinowm_pusht/run.py --selftest        # CPU, 실제 데이터 없이
python experiments/028_b1_dinowm_pusht/run.py --check           # 경로, 패키지, 의존 파일, 업로드 대상
python experiments/028_b1_dinowm_pusht/run.py --smoke --gpu 0   # 모든 단계를 아주 작게 -> results_smoke.json
python experiments/028_b1_dinowm_pusht/run.py --gpu 0           # 본 실행 (approved: true 필요) -> results.json
```

- 기다리는 단계는 필요한 파일이 없으면 `waiting` 으로 남고 종료 코드 2 로 끝난다. 같은 명령을 다시 실행하면 끝난 단계를 건너뛰고 이어 간다.
- 본 실행 전에 스모크의 단계별 시간으로 비용을 외삽해 보고하고 승인을 받는다. 비용은 아직 측정하지 않았다.

## 이 실험으로 주장할 수 있는 것과 없는 것

- 주장할 수 있는 것: 같은 데이터, 같은 인코더, 같은 평가 쌍, 같은 planner 설정에서 잰 DINO-WM 의 Push-T 성공률, 계획 시간, 장기 rollout 오차.
- DINO-WM 의 학습 seed 는 1개다. DINO-WM 쪽에는 seed 간 표준편차가 없다.
- vision-only DINO-WM 은 우리가 학습한 것이고 저자의 값이 아니다. 저자 논문의 수치와 같다고 주장할 수 없다.

## 확인 필요

- DINO-WM 학습 비용 (공개본 설정 그대로). 스모크로 재서 보고한다. 비용이 크면 epoch 수나 seed 수를 사용자가 정한다.
- `thread0` 에서 proprio 를 빼는 방법 (`conf/proprio_encoder/dummy.yaml` 등) 은 experimenter 가 코드로 확인해 `CHANGES.md` 에 적는다.
- `tuned` 설정은 LeHami 로 고른 것이라 DINO-WM 에 불리할 수 있다. 그래서 `default` arm 을 함께 보고한다.
