# 024_lehami_pusht_rope

LeHami 식 leapfrog cross-attention world model (`lehami/`) 을 PushT 와 Rope 에서 학습하고, `thread0` (DINO-WM) 의 planner 와 시뮬레이터로 planning 을 평가한다. 한 번의 실행이 두 데이터셋, 학습 seed 3개, 대조 실행, 판정, Drive 업로드까지 한다.

상태 (2026-12-05): 3차 시도 준비. 실제 데이터로 완료한 실행이 없고 `results.json` 이 없다 (1차: worker 64개 SIGKILL, 2차: 출력이 pod 와 함께 사라짐). 3차 시도의 변경은 [CHANGES.md](CHANGES.md): 평가 쌍을 028 의 `plan_pairs.pkl` 에서 읽는다 (`datasets.pusht.plan.pairs_file`, 읽기 전용, 없으면 planning 단계만 `waiting`, 종료 코드 2, sha256 기록).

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

## 프레임 캐시 (PushT 데이터 경로, 속도 전용)

측정 (RunPod L40S pod, 커밋 bbe08b1, PushT 본 실행): 학습 1 epoch (2000 step x batch 32 + 검증 100 배치) 가 1745 s, GPU 는 대부분 놀았다. 원인: `thread0/datasets/pusht_dset.py` 의 `get_frames()` 가 샘플마다 decord `VideoReader` 로 `episode_XXX.mp4` 를 열어 에피소드 전체 (`range(seq_length)`) 를 디코딩하고 변환까지 한 뒤 `TrajSlicerDataset` 이 몇 프레임만 남긴다. pod 의 CPU 는 13.6 코어 (cgroup `cpu.max`), 메모리 125 GB (`memory.max`; worker 64개에서 SIGKILL) 라 `num_workers` 를 12 로 낮췄다.

변경: 모든 mp4 를 한 번만 디코딩해 디스크에 저장하고 (`lehami/frame_cache.py`), 데이터셋이 decord 대신 이 파일을 읽는다. 속도만 바꾼다. 모델이 받는 텐서는 decord 경로와 같다 (같은 프레임, 같은 `/ 255.0`, 같은 변환, uint8 -> float32). 슬라이스 목록, 순서, 셔플은 그대로다 (thread0 가 만든 `TrajSlicerDataset.slices` 를 그대로 쓴다). thread0 는 수정하지 않는다.

저장 형식 (format 2, 2026-12-05 수정): 무압축 uint8 은 pod 에서 dry-run 으로 train 327.6 GiB (18685 에피소드, 2,336,736 프레임, T 49/125.1/246, 프레임 224x224x3), val 0.4 GiB (21 에피소드, 2514 프레임) 로 나왔고 여유 디스크 260.7 GiB 라 거부되었다 (아무것도 쓰지 않음). 그래서 프레임마다 무손실 zlib (`zlib.compress(frame.tobytes(), 1)`) 로 압축한다. pod 에서 에피소드 하나 (109 프레임, 원본 16.4 MB) 로 잰 값: 0.60 MB (27배), 압축 0.05 s/에피소드, 해제 0.25 ms/프레임. 전체 크기는 쓰기 전에 알 수 없어 추정값만 출력한다 (아래).

- 캐시: 에피소드마다 파일 하나 `<dir>/<split>/ep_<idx:06d>.zfr` = 헤더 (매직, T, H, W, C) + int64 오프셋 (T+1개) + 프레임별 압축 바이트를 이어 붙인 것. 프레임 하나 = 원본 uint8 `(H, W, 3)` (`get_batch(range(T))` 의 출력) 을 압축한 것. `<dir>/<split>/manifest.json` 에 format, 압축 방식, 모양, dtype, 원본 바이트 `raw_bytes`, 압축 바이트 `compressed_bytes`, 원본 mp4 의 크기/mtime, `complete`. `<split>` 은 `train`, `val`. 에피소드 파일은 `*.tmp.<pid>` 로 쓴 뒤 rename 하므로 중단돼도 온전한 파일만 남고, 같은 명령을 다시 실행하면 헤더 구조가 맞는 에피소드는 건너뛴다.
- 읽기: 호출마다 파일을 열어 `os.pread` 로 헤더, 오프셋, 요청한 프레임의 바이트만 읽고 `zlib.decompress` 한 뒤 `np.frombuffer(...).reshape(H, W, 3)`. 프로세스에 캐시를 올리지 않고 (mmap 도 없음) worker 는 OS 페이지 캐시만 공유한다. 슬라이스에 필요한 프레임만 해제하고 변환한다 (thread0 는 에피소드 전체를 디코딩하고 변환한 뒤 자른다). 변환 (`Resize`, `CenterCrop`, `Normalize`) 이 프레임별이라 결과가 같고, `--verify` 가 실제 데이터에서 `torch.equal` 로 확인한다.
- 사용: `config.yaml` 의 `datasets.pusht.frame_cache: {dir: $DINO_WORK/frame_cache/pusht_noise, required: true}`. `required: true` 에서 캐시가 없거나 불완전하면 `--check` 가 `PROBLEM` 을 내고 단계가 `frame cache is required but not usable` 로 실패한다 (조용한 대체 없음). `required: false` 는 경고 후 decord 로 돌아간다. 캐시를 쓰는 단계: `train`, `evaluate`, `plan`, `untrained` (`bench._load`), `baseline` (thread0 가 자기 데이터셋을 만드는 `plan.planning_main` 앞에서 `get_frames` 를 교체. 데이터 경로가 설정의 `data_path` 와 다르면 decord 로 읽고 경고를 한 번 출력). 025 의 `ratio` 단계 (`bench.eval_loader`) 도 같은 설정으로 캐시를 읽는다.
- 스모크: `smoke.datasets.pusht.frame_cache: null`. 8 에피소드는 decord 로 읽는다 (캐시 없는 경로 테스트를 겸한다). 캐시 경로는 `python -m lehami.frame_cache_selftest` 가 가짜 mp4 로 확인한다.
- 학습 재개와 단계 파일 배치는 바뀌지 않는다 (`train/last.pt`, `s<seed>/<stage>.json` 그대로; 캐시 코드는 난수를 쓰지 않고 로더 호출 순서도 같다).

캐시 만들기 (pod, `source thread0/repro/env.sh` 후 저장소 루트에서):

```bash
python -m lehami.frame_cache --config experiments/024_lehami_pusht_rope/config.yaml --dataset pusht --dry-run   # 추정 크기만 출력
python -m lehami.frame_cache --config experiments/024_lehami_pusht_rope/config.yaml --dataset pusht [--workers N]   # 빌드
python -m lehami.frame_cache --config experiments/024_lehami_pusht_rope/config.yaml --dataset pusht --verify 200   # decord 와 정확히 비교
python experiments/024_lehami_pusht_rope/run.py --check
```

- 추정 크기: 분할마다 `sum(seq_lengths) * (표본 압축 바이트 / 표본 프레임 수)`. 표본 = 시드 고정 무작위 에피소드 `--sample` 개 (기본 20) 를 메모리에서 디코딩/압축 (디스크에 쓰지 않음). `seq_lengths.pkl` 에서 프레임 수를, 에피소드 몇 개를 열어 `H, W` 를 잰다 (원본 크기 `raw_bytes` 와 표본 압축비도 출력). 쓸 양 (추정 - 이미 쓴 양) x 1.5 가 `남은 디스크 - --margin-gb (기본 20)` 를 넘으면 아무것도 쓰지 않고 종료 코드 3 으로 거부한다.
- 빌드 중 여유 디스크가 margin 아래로 내려가면 (배치마다 확인) 끝난 에피소드를 남기고 manifest 없이 종료 코드 4 로 멈춘다. 공간을 확보한 뒤 같은 명령으로 이어 간다.
- 병렬: 기본 `min(cgroup CPU 쿼터, 8)` 프로세스. 학습 (로더 worker 12개) 이 같은 13.6 코어 쿼터에서 동시에 돌고 있으면 `--workers` 로 줄인다.
- `--verify K`: 시드 고정 K개 샘플 (분할, 에피소드, 전체 또는 무작위 프레임 부분집합) 을 decord 와 정확히 비교하고, 이어서 슬라이스 항목 (`CachedSlices[i]`, 교체된 `get_frames`, 에피소드 전체) 을 decord 경로의 항목과 `torch.equal` 로 비교한다. 하나라도 다르면 종료 코드 1.
- 알려진 한계: 전체 압축 크기는 표본 추정이며 실제 값은 빌드 후 manifest 의 `compressed_bytes` 에 있다.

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
- 변경 기록 (CHANGES): 2026-12-05 (format 2: 프레임별 zlib 압축) `lehami/frame_cache.py`, `lehami/frame_cache_selftest.py` 추가, `lehami/benchmarks.py` (`Thread0Benchmark.check/_load/plan/baseline`) 와 `config.yaml` (`datasets.pusht.frame_cache`, 스모크에서는 null) 변경. 속도 전용이며 결과와 해석은 없다. 사용자 승인 2026-12-05.
- `outputs/`, `outputs_smoke/`: 단계별 결과, 로그, 체크포인트. git 에 넣지 않고 Drive 에 올린다.
