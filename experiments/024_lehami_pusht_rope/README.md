# 024_lehami_pusht_rope

LeHami 식 leapfrog cross-attention world model (`lehami/`) 을 PushT 와 Rope 에서 학습하고, `thread0` (DINO-WM) 의 planner 와 시뮬레이터로 planning 을 평가한다. 한 번의 실행이 두 데이터셋, 학습 seed 3개, 대조 실행, 판정, Drive 업로드까지 한다.

상태 (2026-12-04): 코드와 설정만 있다. 실제 데이터로 실행한 적이 없고 `results.json` 이 없다.

## 검증할 가설

[notes/hypotheses.md](../../notes/hypotheses.md) 의 "후보 T" (H024-P, H024-R). 가설과 성공 기준은 2026-12-04 사용자 승인. GPU 본 실행과 학습 설정은 별도 승인 대기다. 문턱은 탐색적 제안값으로, 통계적 유의성 기준은 아니다.

- H024-P (PushT): 학습한 LeHami 로 planning 한 성공률이 시작 상태의 성공률과 무학습 모델로 planning 한 성공률보다 각각 0.10 이상 높다. 학습 seed 0, 1, 2 모두에서.
- H024-R (Rope): 학습한 LeHami 로 planning 한 뒤의 평균 Chamfer distance 가 시작 상태와 무학습 모델 planning 의 평균보다 각각 10% 이상 작다. 학습 seed 0, 1, 2 모두에서.

## 방법

- 모델: frozen DINOv2 ViT-S/14 패치 토큰 (196 x 384) → `Z_K` (연속 두 프레임의 차분에서) 와 `Z_V` (현재 프레임에서), 각 8 토큰 x 128 차원 → leapfrog cross-attention predictor. 학습 rollout 의 절반은 한 프레임에서 시작한다 (`static_init_prob: 0.5`). planner 가 시작 이미지를 한 장만 주기 때문이다.
- 데이터: `thread0` 의 로더 그대로. PushT 는 `$DATASET_DIR/pusht_noise` (frameskip 5), Rope 는 `$DATASET_DIR/deformable/rope` (frameskip 1). proprio 는 쓰지 않는다.
- 단계 (데이터셋마다):
  1. 학습 seed 마다 `train` → `evaluate` (검증 분할의 open-loop rollout 오차; 두 프레임 시작과 한 프레임 시작을 따로) → `plan`.
  2. 한 번씩 `untrained` (학습하지 않은 LeHami, seed 0 초기화, 같은 planner) 와 `baseline` (DINO-WM 체크포인트, `thread0` 의 `plan.planning_main`).
- planning: `thread0` 의 MPC-CEM 과 시뮬레이터. 설정은 `thread0/repro/jobs/benchmark.txt` 의 `pusht_mpc`, `rope_mpc` 와 같다 (PushT: 50쌍, `goal_source=dset`, `goal_H=5`, `max_iter=10`. Rope: 10쌍, `random_state`, `goal_H=5`, `max_iter=5`. seed 99). LeHami 의 목표 비용은 `Z_V` 의 MSE 만 쓴다 (`alpha: 0`). DINO-WM 은 `thread0` 설정 그대로다 (`alpha: 1`).
- 시작/목표 쌍: 데이터셋의 첫 planning 실행이 `thread0` 방식으로 뽑아 `plan_pairs.pkl` 에 저장하고, 이후 모든 planning 실행 (다른 seed, `untrained`, `baseline`) 이 그 파일을 읽는다.
- 대조값:
  - `start`: 시작 상태에 환경의 목표 판정 (`eval_state`) 을 그대로 적용한 값. 시뮬레이터는 돌리지 않는다. 아무 행동도 하지 않은 결과에 해당한다.
  - `untrained`: 위 2번. MPC 는 반복마다 성공을 검사하므로, 검사 횟수가 같은 대조가 필요하다.
  - `baseline`: 판정에 쓰지 않고 나란히 보고한다.

## 성공 기준

`config.yaml` 의 `criteria` 를 `lehami/verdict.py` 가 읽어 `results.json` 의 `verdict` 에 쓴다.

| 데이터셋 | 지표 (쌍별 `eval_state`) | 규칙 | 문턱 |
|---|---|---|---|
| PushT | `success` 의 평균 | LeHami − 대조 ≥ 문턱 | 0.10 |
| Rope | `chamfer_distance` 의 평균 | 1 − LeHami / 대조 ≥ 문턱 | 0.10 |

- 대조는 `start` 와 `untrained` 둘 다이고, 학습 seed 3개 모두 통과해야 `criterion_met` 이다. 하나라도 미달이면 `criterion_not_met`.
- 필요한 단계가 없거나 실패했으면, 쌍 수가 다르면, 스모크 실행이면 `not_evaluable`.
- 경계값 비교에는 1e-9 의 허용차가 있다 (부동소수 뺄셈 오차).

## 실행 방법

저장소 루트에서, `thread0` 환경 안에서 실행한다. 데이터는 `thread0/repro/setup/download_data.sh` 로 받는다.

```bash
source thread0/repro/env.sh
python experiments/024_lehami_pusht_rope/run.py --check    # 경로, 패키지, rclone remote 만 확인
python experiments/024_lehami_pusht_rope/run.py --smoke    # 모든 단계를 아주 작게 → results_smoke.json
python experiments/024_lehami_pusht_rope/run.py            # 본 실행 → results.json
```

- 본 실행은 `config.yaml` 의 `approved: true` 가 있어야 시작한다. 사람 승인 뒤에만 바꾼다. 본 실행 전에 이 폴더와 `lehami/` 의 변경을 커밋한다 (`results.json` 의 `provenance.git.code_dirty` 에 남는다).
- 단계마다 별도 프로세스로 돌고 `outputs/<데이터셋>/s<seed>/<단계>.json` 을 쓴다. 끝난 단계는 건너뛰고, 실패한 단계는 다시 시도하며, 학습은 마지막으로 끝난 epoch 에서 이어진다. 프로세스가 죽으면 같은 명령을 다시 실행한다. 단계별 출력은 `outputs/logs/` 에 있다.
- `--datasets pusht`, `--stages plan untrained`, `--force`, `--no_upload` 를 줄 수 있다. `--force` 로 `train` 을 다시 하면 그 seed 의 `evaluate`, `plan` 결과도 지운다.
- 끝나면 `outputs/` 를 `gdrive_rw:exp024_work/024_lehami_pusht_rope` 로 올린다 (rclone copy 후 check). 스모크는 `..._smoke` 로 올린다. 서버에 rclone remote `gdrive_rw` 가 있어야 한다.
- `thread0` 는 이 저장소의 git 에 들어 있지 않다. 서버에서 `mylab/thread0` 에 두거나 `config.yaml` 의 `thread0_dir` 를 바꾼다. 로컬 확인은 `thread0` 커밋 11ba488 로 했다.
- Rope 의 `baseline` 은 `$DINO_TRAIN/outputs/train_rope/` (`hydra.yaml`, `checkpoints/model_latest.pth`) 가 있어야 한다. 없으면 `--check` 가 알려 준다.

## 이 실험으로 주장하려는 것

기준을 충족하면: "이 모델의 latent rollout 을 planner 의 비용으로 쓰면, 같은 planner 를 무학습 모델로 돌리거나 아무것도 하지 않는 것보다 목표에 가까워진다 (PushT 성공률, Rope Chamfer distance; 학습 seed 3개)."

주장할 수 없는 것:

- DINO-WM 보다 낫다, 같다, 못하다. LeHami 는 proprio 를 쓰지 않고, 학습량과 튜닝이 다르고, DINO-WM 체크포인트는 하나다.
- seed 간 유의성. seed 3개이고, Rope 는 10쌍이다.
- `Z_K` 가 운동량을, `Z_V` 가 위치를 담는다는 것, 그리고 leapfrog 구조가 이득의 원인이라는 것. 구조를 뺀 대조 모델이 없다. 구현은 엄밀한 symplectic 이 아니다.

## 비용

측정하지 않았다. 스모크의 `stage_seconds` 를 본 실행 규모로 외삽해 보고한 뒤 승인을 받는다.

- 본 실행 규모: 학습 6회 (2 데이터셋 x 3 seed. PushT 10 epoch x 2000 step, Rope 50 epoch x 전체 슬라이스), planning 10회 (LeHami 6, untrained 2, DINO-WM 2).
- 참고: `thread0/README.md` 의 표에 DINO-WM 의 `pusht_mpc` 5.3 h, `rope_mpc` 4.2 h 가 적혀 있다 (24 GB GPU. 열의 정의는 그 문서에서 확인 필요).

## 확인한 것과 확인하지 못한 것

로컬 (CPU, 2026-12-04) 에서 통과한 것. 실제 데이터가 아니므로 수치는 의미가 없고 기록하지 않았다.

- `thread0` 의 실제 로더, DINOv2, MPC-CEM, PushT 시뮬레이터로 PushT 픽스처 (시뮬레이터로 만든 8 + 8 에피소드) 스모크: seed 0, 1 의 `train` / `evaluate` / `plan` 과 `untrained`. 세 planning 실행의 시작/목표 쌍이 같음.
- `baseline` 단계: `thread0` 의 모델 로더만 LeHami 어댑터로 바꿔 실행. `thread0` 의 DINO-WM predictor 가 CUDA 를 요구해 실제 체크포인트는 불러오지 못했다.
- 단계 실패 시 종료 코드 1 과 `results.json` 의 오류 기록, 재실행 시 이어 하기, 승인 없는 본 실행 거부, rclone 업로드 (로컬 폴더 대상).
- Rope 픽스처 (파일 형식만 맞춘 가짜 프레임) 의 `train` / `evaluate`.
- 판정 규칙: 충족, 미충족, 스모크, 결과 누락, 단계 실패, 쌍 수 불일치, 대조 평균 0, 부동소수 경계.

서버에서 처음 실행되는 것:

- 실제 PushT / Rope 데이터, GPU 와 AMP, Python 3.9 + torch 2.3 (로컬은 문법 호환만 검사).
- Rope 의 planning 전체 (FleX 가 로컬에 없다). 시작 상태 대조에서 데이터셋의 입자 상태 (평평하게 저장됨) 를 (입자, 4) 로 되돌리는 부분이 여기에 포함된다.
- DINO-WM 체크포인트 로딩과 실제 Drive 업로드.

## 확인 필요 (설계가 고정하지 않은 구현 선택)

1. 문턱 0.10 (두 데이터셋). 사용자 승인한 탐색적 기준이며 근거는 약하다.
2. 학습 설정 (`model`, `train`) 은 튜닝하지 않은 시작값이다.
3. `untrained` 는 seed 0 초기화 하나만 쓴다.
4. LeHami 의 planning 비용은 `Z_V` 만 쓴다 (`alpha: 0`).
5. 다른 seed 와 대조 실행은 시작/목표 쌍을 파일에서 읽는다. `thread0` 는 이 경우 `update_env` 를 부르지 않는다. PushT 의 블록 모양이 기본값 "T" 일 때는 차이가 없다.
6. `evaluate` 는 검증 분할의 일부 배치만 쓴다 (`max_batches: 50`).

## 파일

- `config.yaml`: 설정, seed, 판정 기준, 승인 플래그.
- `run.py`: `lehami.experiment` 를 이 설정으로 실행하고 `results.json` (스모크는 `results_smoke.json`) 을 이 폴더로 복사한다.
- `outputs/`, `outputs_smoke/`: 단계별 결과, 로그, 체크포인트. git 에 넣지 않고 Drive 에 올린다.
