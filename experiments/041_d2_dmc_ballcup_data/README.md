# 041_d2_dmc_ballcup_data

DMControl `Ball-in-cup-catch` 의 오프라인 데이터 900 에피소드를 만든다. DINO-WM 과 우리 모델이 같은 데이터를 쓴다 (030, 034, 039).

- 계획서 ID: DMControl 데이터 수집 공통 규칙 (사용자 계획서 2026-12-05). 폴더 번호와 계획서 번호의 대응은 [공통 명세](../../notes/specs/exp028_041_program_spec.md) 1절.
- 상태 (2026-12-05): 설계만 있다. 실행한 적이 없고 `results.json` 이 없다. `config.yaml` 은 `approved: false`.

## 검증할 가설

[notes/hypotheses.md](../../notes/hypotheses.md) 의 "후보 X". 메인 세션의 제안값이고 사용자 확정 전이다.

- 가설 없음. 데이터 수용 기준 A041 만 있다 (아래).

## 방법

- 환경: `dm_control.suite`, action repeat 4, 에피소드는 env step 1000 (기록 step 250). 기록 step 마다 224 x 224 프레임, 행동, qpos, qvel, 보상을 저장한다.
- 정책: 상태 입력 SAC (torch 로 직접 구현), agent seed 0, env step 300,000. 10,000 step 마다 정책을 저장하고 잡음 없이 10 에피소드 평가한다.
- 수집: `early` 300 (균등 무작위 행동), `mid` 300 (평가 return 이 200-600 인 저장 정책 + 행동 잡음 0.1), `late` 300 (평가 return 800 이상인 마지막 저장 정책 + 행동 잡음 0.3). 구간에 맞는 저장 정책이 없으면 가장 가까운 것을 쓰고 `band_missed: true` 를 남긴다.
- 분할: 에피소드 단위 9 : 1 (seed 0), 구간별 층화.
- 목표 이미지: 공이 컵 안에 정지한 상태를 직접 설정해 렌더링한 한 장 (`outputs/dataset/goal.png`).
- 산출물: `outputs/dataset/` 과 `manifest.json` (에피소드 목록, 구간, 분할, sha256). Drive 에 올린다.

공통 프로토콜 (통일 조건, planner arm, 효율 측정, 장기 rollout, 통계 보고) 은 [공통 명세](../../notes/specs/exp028_041_program_spec.md) 4-5절을 따른다. 값은 이 폴더의 `config.yaml` 이 정한다.

## 성공 기준

- A041 (데이터 수용 기준, 가설 아님): 구간별 300 에피소드, `band_missed` 없음, `late` 구간의 평균 return ≥ 600, 전체 기록 step 중 목표 근처 (보상이 문턱 이상) 의 비율 ≥ 0.10. 미달이면 `not_accepted` 와 사유를 쓰고 사용자가 결정한다.

기준이 되는 결과가 없거나 실패했으면, 평가 쌍 / 초기 상태 / 데이터 / planner 설정이 다르면, 스모크 실행이면 `not_evaluable` 이다. 기준은 결과를 본 뒤에 바꾸지 않는다.

## 의존성과 GPU

- 바로 시작할 수 있다. 의존하는 파일이 없다.
- 이 데이터를 030, 034, 039 가 기다린다.
- GPU 1개를 쓴다 (`run.py --gpu N`). seed 가 여럿이면 그 GPU 에서 차례로 돈다.

## 실행 방법

저장소 루트에서, `thread0` 환경 안에서 실행한다.
독립 수집 환경, headless 렌더와 공용 서버 주의사항은 [028–042 환경 안내](../environment_028_042/README.md)를 참조한다. `--check`는 렌더를 시도하며 단순 import 검사와 다르다.

```bash
source thread0/repro/env.sh  # 전체 thread0 환경일 때만; source 전에 DINO_ENV 확인
python experiments/041_d2_dmc_ballcup_data/run.py --check --no_upload  # 렌더 포함; 서버 사용 허가 후
python experiments/041_d2_dmc_ballcup_data/run.py --smoke --gpu 0 --no_upload  # 승인 후 작은 스모크 -> results_smoke.json
python experiments/041_d2_dmc_ballcup_data/run.py --gpu 0           # 본 실행 (approved: true 필요) -> results.json
```

- 기다리는 단계는 필요한 파일이 없으면 `waiting` 으로 남고 종료 코드 2 로 끝난다. 같은 명령을 다시 실행하면 끝난 단계를 건너뛰고 이어 간다.
- 본 실행 전에 스모크의 단계별 시간으로 비용을 외삽해 보고하고 승인을 받는다. 비용은 아직 측정하지 않았다.

## 이 실험으로 주장할 수 있는 것과 없는 것

- 이 실험은 데이터를 만들 뿐이다. 모델에 대한 주장은 없다.
- SAC 의 성능에 대한 주장도 없다 (agent seed 1개, 튜닝 안 함).

## 확인 필요

- action repeat 4, 수집 구간의 return 경계 (200-600, 800), 행동 잡음, 수용 기준의 값. 모두 제안값이다.
- SAC 가 env step 300,000 안에 return 800 에 닿는지 (추정, 확인 안 함). 닿지 않으면 수용 기준 미달로 보고한다.
- dm_control (mujoco) 과 `thread0` 환경의 mujoco-py 가 같은 conda 환경에서 함께 동작하는지. pod 에서 확인한다.
- 렌더링은 GPU (EGL) 를 쓴다. SAC 학습 자체는 작다.

## 구현 상태 (실험자 B, 2026-12-05)

`--smoke --no_upload` 통과(6 에피소드, acceptance `smoke_not_judged`). `selftest.py` 가 이제 있다. 전체 SAC 학습과 수집은 실행하지 않았다.

세부 파일, 스펙과 다른 점, GPU 실행에 아직 필요한 것은 [CHANGES.md](CHANGES.md). `approved: false` 유지, 가설 후보 X 는 확정되지 않았다.

### Mid-band remedy (2026-12-05, user decision)
스펙의 10k 스냅샷 간격에서 벗어난 점: 10k 간격 SAC 의 어떤 스냅샷도 평가 return 이 [200, 600] 에 없어 mid 밴드가 `band_missed` 였다. 같은 agent seed(0)로 SAC 를 1000 env step 간격 스냅샷으로 다시 돌려(`outputs/agent_fine`) mid 300 에피소드만 그 밴드의 스냅샷에서 다시 수집한다(early / late 와 그 split 은 유지, 이전 mid 는 `outputs/dataset/_superseded_mid/` 로 이동). 1000 간격에서도 밴드에 스냅샷이 없으면 밴드를 넓히지 않고 `band_missed` 를 기록하고 멈춘다(종료 코드 3). 새 SAC 가 기존 10k 시점의 평가 return 을 재현했는지는 `stages/mid_remedy.json` 에 기록한다. 실행: `python experiments/041_d2_dmc_ballcup_data/run.py --remediate-mid --gpu 0`. 자세한 내용은 CHANGES.md.
