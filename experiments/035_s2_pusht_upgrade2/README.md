# 035_s2_pusht_upgrade2

2차 모델 (U2 = U1 + N_V 16 / N_K 8 + drift 뒤 Z_V self-attention 1층, vision-only) 을 Push-T 에서 3 seed 로 학습하고 vision-only DINO-WM (028) 과 비교한다.

- 계획서 ID: Exp 030 (사용자 계획서 2026-12-05). 폴더 번호와 계획서 번호의 대응은 [공통 명세](../../notes/specs/exp028_041_program_spec.md) 1절.
- 상태 (2026-12-05): 실제 Push-T 실험은 미실행이며 `results.json` 이 없다. `config.yaml` 은 `approved: false`. 합성 CPU selftest 통과 여부는 아래 실행 상태를 참조한다.

## 검증할 가설

[notes/hypotheses.md](../../notes/hypotheses.md) 의 "후보 X". 메인 세션의 제안값이고 사용자 확정 전이다.

- H035-a: `default` 와 `tuned` 두 arm 모두에서 seed 평균 성공률(U2) − 성공률(vision-only DINO-WM, 028) ≥ 0.00.
- H035-b: `tuned` arm 에서 seed 평균 성공률(U2) − seed 평균 성공률(U1, 032) ≥ 0.05.

## 방법

- 모델: U2. U1 (032) 과 다른 것은 `num_v_tokens: 16` (U1 은 8) 과 `v_self_attention_layers: 1` 이다. 계획서가 2차에 넣은 "Z_V 단일 프레임 / Z_K 차분 분리" 는 024 부터 있던 것이라 U1 과의 차이가 아니다.
- 데이터와 평가: `thread0` 의 Push-T (`pusht_noise`, frameskip 5), 024 의 평가 쌍 (`plan_pairs.pkl`, planning seed 99, 50쌍). proprio 는 쓰지 않는다 (037 제외).
- 학습량은 024 와 같다 (10 epoch x 2000 batch x 32, rollout 4 step).
- planning arm: `default` (`thread0` 의 `pusht_mpc`), `tuned` (031 이 고른 설정), `wallclock` (DINO-WM `default` 의 계획 시간을 넘지 않는 가장 큰 S, 보고용). 에피소드당 실행 행동 50개, 성공 판정은 행동 5개마다.
- 단계: `train` → `evaluate` → `rollout_long` (10 / 20 / 40 step, 상태 판독 오차) → `plan` (arm 별) → `efficiency` (토큰 수, ms / 행동, GPU 메모리).
- 나란히 보고 (판정 없음): U0 `tuned` (031), DINO-WM proprio 공개본 (028), `wallclock` arm.

공통 프로토콜 (통일 조건, planner arm, 효율 측정, 장기 rollout, 통계 보고) 은 [공통 명세](../../notes/specs/exp028_041_program_spec.md) 4-5절을 따른다. 값은 이 폴더의 `config.yaml` 이 정한다.

## 성공 기준

- H035-a: `mean_gain`, 문턱 0.00, 두 arm 모두. H035-b: `mean_gain`, 문턱 0.05. 제안값이다.

기준이 되는 결과가 없거나 실패했으면, 평가 쌍 / 초기 상태 / 데이터 / planner 설정이 다르면, 스모크 실행이면 `not_evaluable` 이다. 기준은 결과를 본 뒤에 바꾸지 않는다.

## 의존성과 구현 상태

아래 의존성은 계획된 Push-T 실험 프로토콜이다. 현재 진입점은 이 프로토콜을 실행하지 않는다. 제공되는 명령은 `--check`와 합성 데이터만 쓰는 CPU `--selftest`/`--smoke`뿐이다. GPU 옵션이나 본 실행 모드는 없으며, 설정에 적힌 전체 Push-T 단계와 planner arm은 구현되지 않았다.

- 계획상 `tuned`/`wallclock`은 031을 기다리고, 판정은 028 (H035-a)과 032 (H035-b)를 참조한다. 이 의존성 처리는 현재 runner에 연결되지 않았다.

## 실행 방법

저장소 루트에서 실행한다. 아래 검사는 CPU와 내장 합성 데이터만 사용한다.

```bash
python experiments/035_s2_pusht_upgrade2/run.py --check
python experiments/035_s2_pusht_upgrade2/run.py --selftest
python experiments/035_s2_pusht_upgrade2/run.py --smoke  # --selftest와 같은 CPU 합성 workflow
```

`--selftest`/`--smoke`는 임시 폴더에서 기존 `lehami.experiment`의 일반 `train → evaluate → plan` 경로를 호출한다. 데이터는 `synthetic_proprio` fixture이며, planner는 fixture의 stub이다. `device: cpu`, 비활성 CUDA, 임시 출력 폴더를 강제하고 실험용 `results.json`을 만들지 않는다. 이는 이 실험의 Push-T 프로토콜을 실행하는 것이 아니다.

현재 제공되는 것은 `--check`와 합성 CPU selftest/smoke뿐이다. `--check`는 설정과 `approved: false`만 확인하며 데이터나 의존 경로 검사는 하지 않는다. 설정에 적힌 Push-T `train`, `evaluate`, `rollout_long`, planner arm, `efficiency`, `mean_gain` 판정의 완전한 실행 경로는 구현되지 않았다. 그러므로 실제 실험을 시작하는 명령은 없고, GPU 실행도 시작할 수 없다. selftest/smoke는 Push-T 결과를 검증하지 않는다.

## 이 실험으로 주장할 수 있는 것과 없는 것

- 주장할 수 있는 것: 같은 평가 쌍, 같은 planner 설정 (두 가지) 에서 U2 의 seed 평균 성공률이 vision-only DINO-WM 의 값 이상인지.
- seed 3개다. 평균과 표준편차를 보고하지만 유의성을 주장하지 않는다. Push-T 50쌍의 이항 표준오차는 약 0.04-0.07 이다.
- leapfrog 구조나 Z_K 가 원인이라는 주장은 할 수 없다. 구조를 뺀 대조 모델이 없다.
- H035-a 의 문턱은 0 이다. 충족은 "점추정이 낮지 않다" 는 뜻이고 "더 낫다" 는 뜻이 아니다. "더 낫다" 는 주장은 짝 차이의 bootstrap 구간이 0 을 포함하지 않을 때만 검토한다.
- DINO-WM 의 학습 seed 는 1개다. 학습량과 튜닝도 다르다.
- 토큰 수와 self-attention 을 한꺼번에 넣는다. 어느 것이 원인인지 주장할 수 없다.

## 확인 필요

- 문턱 0.00, 0.05.
- N_V 16 / N_K 8 은 튜닝하지 않은 제안값이다.
- 단일 요인 대조 (토큰 수만, self-attention 만) 를 함께 돌릴지.

## 실행 상태

2026-12-05: 부모 세션 보고에 따르면 네 폴더의 CPU-only selftest가 모두 성공했다. 이 통과는 합성 데이터 기반 runner smoke에만 해당하며, Push-T 데이터나 이 실험의 전체 설정 단계에 대한 검증은 아니다. 실제 실험 결과 `results.json`은 여전히 없다.
