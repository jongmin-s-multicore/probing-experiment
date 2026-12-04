# 025_lehami_alpha_sweep

실험 024 가 학습한 LeHami PushT 체크포인트 (학습 seed 0, 1, 2) 로, planning 비용의 `Z_K` 가중치 alpha 를 바꿔 성공률이 alpha 0 보다 높아지는지 본다. 재학습은 없다. 모든 단계는 `lehami/alpha_sweep.py` 에 있고 `run.py` 가 이 폴더의 `config.yaml` 로 부른다.

상태 (2026-12-04): 코드와 설정만 있다. 실제 데이터로 실행한 적이 없고 `results.json` 이 없다. `config.yaml` 은 `approved: false`.

## 검증할 가설

[notes/hypotheses.md](../../notes/hypotheses.md) 의 "후보 U" (H025-P). 사용자 설계 선택 2026-12-04. 가설과 기준의 확정, GPU 실행은 사람 승인 대기. 문턱 0.05 는 탐색적 값이다.

- H025-P: 학습 seed 0, 1, 2 각각에서, 탐색으로 고른 alpha 의 024 평가 쌍 (planning seed 99, 50쌍) 성공률 − 같은 쌍의 alpha 0 성공률 (024 의 plan 결과) ≥ 0.05.

## 방법

모델과 planner 는 024 와 같다. thread0 의 MPC-CEM, `plan_pusht.yaml` + 024 의 PushT 설정 (`goal_source: dset`, `goal_H: 5`, `max_iter: 10`). thread0 의 목표 비용에서 alpha 는 "proprio" 항의 가중치이고, `PlanningAdapter` 에서 그 항이 `Z_K` 다 (`lehami_overrides.objective.alpha`).

**1. 분산비 r (학습 seed 마다, 결과 전에 고정한 정의).** 체크포인트로 PushT 검증 분할에서 측정한다.

- 표본: 검증 분할의 윈도 (`history + horizon` = 2 + 5 프레임, frameskip 5) 중 전체에 고르게 띄운 512개 (`n_samples`; 검증 분할은 같은 에피소드의 윈도가 이웃하므로 앞쪽 512개를 쓰지 않는다). 결정적이다.
- 상태 쌍 (윈도마다): 시작 상태 = 처음 `history` 프레임에서 추출한 토큰, 끝 상태 = `horizon` (= `goal_H` = 5) 모델 step 뒤. 즉 planner 의 시작과 목표 간격이다.
- 주 정의 `extracted` (alpha 격자를 정한다): 끝 상태도 해당 프레임에서 추출한 토큰 (`Z_K` 는 실제 프레임 차분에서). 차이 `d = 끝 − 시작`, shape (표본, 토큰 8, 차원 128).
- r = (`d_V` 의 제곱의 평균) / (`d_K` 의 제곱의 평균). 평균은 표본, 토큰, 차원 전체에 대해 하나로 합친다. 이 값은 비용이 두 상태 사이에서 계산하는 MSE 와 같은 양이다. 위치별 평균을 뺀 분산의 비 `r_centered` 도 함께 기록하지만 격자에는 쓰지 않는다.
- 참고로만 기록 `predicted`: 시작 `Z_K` 를 프레임 한 장에서 만든 것 (planner 가 주는 것과 같음) 으로 두고, 끝 상태를 실제 행동으로 `horizon` step rollout 한 예측 토큰으로 한 같은 통계.
- 출력: `outputs/pusht/s<seed>/ratio.json` (두 정의의 모든 통계, 표본 수).

**2. 탐색.** alpha ∈ {0, 0.1r, 0.3r, r, 3r, 10r} (그 seed 의 r, 격자는 `config.yaml` 의 `sweep.alpha_multipliers`). 탐색 쌍: planning seed 100 으로 thread0 방식으로 뽑은 PushT 20쌍. 첫 탐색 실행 (첫 seed, alpha 0) 이 `outputs/pusht/search_pairs.pkl` 로 저장하고, 이후 모든 alpha 와 seed 가 그 파일을 읽는다. 024 의 seed 99 쌍과 겹치는 수는 `results.json` 의 `pairs_overlap` 와 `outputs/pusht/pairs_overlap.json` 에 기록한다 (시작+목표 상태가 같은 쌍, 시작 상태만 같은 쌍, 목표 상태만 같은 쌍). 서로 다른 seed 로 `random.randint` 를 쓰므로 우연히 겹칠 수 있다. 겹침을 막는 코드는 없고 숨기지 않고 기록만 한다.

**3. 선택.** seed 마다 alpha > 0 중 탐색 성공률이 가장 높은 것, 동률이면 더 작은 alpha. `outputs/pusht/s<seed>/select.json`.

**4. 평가.** 고른 alpha 로 024 의 평가 쌍 (`experiments/024_lehami_pusht_rope/outputs/pusht/plan_pairs.pkl`, 50쌍, planning seed 99) 에서 planning. 쌍은 읽기만 하고 뽑지 않는다. alpha 0 의 기준값은 같은 seed 의 024 `plan.json` 의 `episodes.success` 평균이며 다시 돌리지 않는다.

체크포인트는 `<024 출력>/pusht/s<seed>/train/best.pt` (024 의 `plan` 단계가 읽는 파일). 경로는 `config.yaml` 의 `sweep.reference` 에서 바꾼다.

## 성공 기준

`config.yaml` 의 `criteria` 를 `judge_sweep` 이 읽어 `results.json` 의 `verdict.pusht` 에 쓴다. seed 0, 1, 2 각각에서 `성공률(고른 alpha, 평가 쌍) − 성공률(alpha 0, 024)` ≥ 0.05 (허용차 1e-9, 024 와 같음).

- 3/3: `criterion_met`. 하나라도 미달: `criterion_not_met`.
- 024 의 PushT plan 결과가 없거나 쓸 수 없음, 쌍 수 불일치, 필요한 단계 결과 없음, 스모크: `not_evaluable`.

## 실행 방법

저장소 루트에서 `thread0` 환경 안에서.

```bash
source thread0/repro/env.sh
python experiments/025_lehami_alpha_sweep/run.py --check      # 경로, 패키지, 024 출력, rclone remote 확인
python experiments/025_lehami_alpha_sweep/run.py --smoke      # 024 의 outputs_smoke 를 기준으로 아주 작게 -> results_smoke.json
python experiments/025_lehami_alpha_sweep/run.py              # 본 실행 (approved: true 필요) -> results.json
python experiments/025_lehami_alpha_sweep/run.py --selftest   # CPU, thread0 없이 가짜 planner 로 러너 점검
bash experiments/025_lehami_alpha_sweep/pod_next.sh           # pod 에서 024 끝난 뒤: check, smoke, (smoke 0 이면) 본 실행, 각 최대 3회
```

- 단계마다 별도 프로세스, 단계 JSON (`ratio.json`, `search_a<k>.json`, `select.json`, `test.json`), 로그는 `outputs/logs/`. 끝난 단계는 건너뛰고 실패한 것은 다시 시도하며, 프로세스가 죽으면 같은 명령을 다시 실행한다. `--stages ratio search test`, `--force` (선택한 단계와 그에 의존하는 단계의 결과를 지움), `--no_upload`.
- 끝나면 `outputs/` 를 `gdrive_rw:exp025_work/025_lehami_alpha_sweep` 로 올린다 (rclone copy 후 check; 스모크는 `..._smoke`).
- 본 실행 전에 이 폴더와 `lehami/` 의 변경을 커밋한다 (`provenance.git.code_dirty`).
- `pod_next.sh` 는 024 의 PushT 본 실행 출력 (체크포인트 3개, plan.json 3개, plan_pairs.pkl) 이 없으면 아무것도 돌리지 않고 종료 코드 3 으로 끝난다. 종료 코드는 `pod_next.log` 에 남는다.

## 이 실험으로 주장하려는 것

기준을 충족하면: "024 의 LeHami PushT 모델에서, 분산비 r 의 배수 격자에서 탐색 쌍으로 고른 alpha > 0 의 planning 비용이 alpha 0 보다 평가 쌍 성공률이 0.05 이상 높다 (학습 seed 3개 모두)."

주장할 수 없는 것:

- 유의성. 평가 쌍 50개의 이항 표준오차가 약 0.02 - 0.07 이고 문턱은 탐색적이다.
- `Z_K` 가 운동량을 담는다는 것. 시작/목표가 한 장씩이라 둘의 `Z_K` 에 움직임 정보가 없어 alpha > 0 이 "목표에서 멈춰라" 항으로 작동한다는 설명은 추정이며 이 실험이 검사하지 않는다.
- 024 와 독립적인 결론. 024 의 PushT 체크포인트와 alpha 0 결과에 의존한다. 평가 쌍의 alpha 0 기준값은 024 실행의 값이고 이 실험에서 다시 측정하지 않는다.
- 선택 과정은 탐색 20쌍에 기반한다. 20쌍에서 고른 alpha 는 잡음일 수 있고, 6개 alpha 중 최고값을 고르는 것은 탐색 쌍 성공률을 낙관적으로 만든다 (평가 쌍은 이와 별개).

## 비용 (대략의 planning 횟수, 시간은 측정하지 않았다)

- 탐색: 6 alpha x 3 seed x 20쌍 = 360 쌍 planning (프로세스 18개). 평가: 3 seed x 50쌍 = 150 쌍 (프로세스 3개). 합 510 쌍 planning, 21개 planning 프로세스. 분산비 측정은 seed 당 윈도 512개의 인코딩과 rollout 뿐이다 (프로세스 3개).
- 비교: 024 의 PushT 는 LeHami 3 + untrained + DINO-WM 의 5 실행 x 50쌍 = 250 쌍 planning. 쌍당 planning 설정은 같다 (max_iter 10). 프로세스마다 데이터 로드와 모델 로드의 고정 비용이 든다.
- 시간은 스모크의 `stage_seconds` 와 024 본 실행의 `plan` 단계 시간에서 외삽해 보고한다 (추정).

## 확인한 것과 확인하지 못한 것

로컬 (CPU, 2026-12-04) 에서 `run.py --selftest` 로 확인한 것: 러너 전체 흐름 (분산비, 탐색, 선택, 평가, 판정, 재시작, 승인 거부), 가짜 planner 와 합성 특징. selftest 통과 36, 실패 0 (lab07, CPU). 실제 thread0 planning, PushT 데이터, GPU, rclone 업로드는 로컬에서 실행하지 않았다.

서버에서 처음 실행되는 것:

- 이 코드가 `Thread0Benchmark.plan` 에 alpha 와 planning seed / n_evals 를 바꾼 사양을 주는 경로 (사양을 합치는 부분 `spec_with` 는 selftest 에서 가짜 planner 로만 확인).
- 실제 PushT 검증 분할에서의 분산비 측정과 thread0 로더의 윈도 (`eval_loader` 의 `collate_slices`) 위에서의 `Subset`.
- 탐색 쌍 파일의 첫 샘플링과 이후 재사용 (024 의 쌍 재사용 경로 `goal_source=file` 과 같음; thread0 는 이 경우 `update_env` 를 부르지 않는다. PushT 블록 모양이 기본값 "T" 일 때는 차이 없음).
- 024 스모크 출력 (`outputs_smoke`) 을 기준으로 한 `--smoke`.

## 확인 필요 (설계가 고정하지 않은 구현 선택)

1. r 의 정의 (제곱 평균, 추출 토큰, 512 윈도, 간격 5). 위에 결과 전에 고정함.
2. 탐색 pair 의 겹침은 막지 않고 기록한다.
3. 탐색에서 alpha 0 도 같이 돌려 표에 남기지만 선택 후보가 아니다.
4. 평가 단계의 seed 는 024 의 `plan` 단계와 같은 방식으로 학습 seed 로 `set_seed` 한다. planning seed 는 99.

## 파일

- `config.yaml`, `run.py`, `selftest.py`, `pod_next.sh`, `.gitignore`
- `../../lehami/alpha_sweep.py`: 측정, 선택, 판정, 러너 (024 의 `lehami.experiment` 의 도우미를 재사용; `lehami/` 의 기존 파일은 바꾸지 않았다).
- `outputs/`, `outputs_smoke/`: 단계별 결과, 로그, planning 산출물 (git 에 넣지 않고 Drive 에 올림).
