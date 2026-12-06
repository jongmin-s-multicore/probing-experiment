# CHANGES: 028_b1_dinowm_pusht (구현, GPU 스모크 준비)

2026-12-05, experimenter. 커밋과 push 는 하지 않았다. GPU, RunPod pod, Drive 쓰기, 본 실행은 하지 않았다. `config.yaml` 의 `approved: false` 는 그대로다. `results.json` / `results_smoke.json` 은 쓰지 않았다 (실제 실행 결과가 없다). `thread0`, 024-027, 기존 `lehami/*.py` 는 수정하지 않았다.

## 만든 / 바꾼 파일

| 파일 | 내용 |
|---|---|
| `experiments/028_b1_dinowm_pusht/run.py` | 진입점 (`--selftest --check --smoke --gpu --stages --force --no_upload --fetch-deps --recompute-reused`) |
| `experiments/028_b1_dinowm_pusht/selftest.py` | CPU 시험 12개 (아래) |
| `experiments/028_b1_dinowm_pusht/.gitignore` | `outputs/`, `outputs_smoke/` |
| `experiments/028_b1_dinowm_pusht/config.yaml` | 키 추가 (아래 "config 변경"). 기존 값은 바꾸지 않았다 |
| `experiments/028_b1_dinowm_pusht/README.md` | 상태, 학습 비용 절감 옵션, 의존성과 실행 상태, 실행 방법 절만 사실대로 고쳤다 |
| `lehami/dinowm_runner.py` (신규) | 단계 순서, `waiting` / 종료 코드 2, 단위별 서브프로세스, 024 baseline 재사용 검증, 결과 모음, 쌍 bootstrap, 업로드 (`lehami.experiment.upload` 재사용) |
| `lehami/dinowm_train.py` (신규) | `thread0/train.py` 의 `Trainer` 를 그대로 쓰는 `train` 단계 |
| `lehami/dinowm_vision.py` (신규) | `ZeroProprioEncoder`, 예산 / 체크포인트 비율 도구 (torch 만 필요) |
| `lehami/dinowm_eval.py` (신규) | arm 해석, 체크포인트 로드, `plan`, `efficiency`, `rollout_long` |
| `lehami/dinowm_mpc.py` (신규) | 성공 판정 시점을 고정한 `MPCPlanner` 하위 클래스 |
| `lehami/ridge_probe.py` (신규) | rollout_long 의 상태 판독 ridge probe (torch 만 필요) |
| `lehami/dino_feature_cache.py` | 042 가 만든 것을 그대로 재사용 (수정 안 함) |

## thread0 가 proprio 를 빼는 방법 (코드 확인)

- `conf/proprio_encoder/dummy.yaml` 은 `models.dummy.DummyRepeatActionEncoder` 이다. 이것은 proprio 를 없애지 않는다. `forward` 가 입력을 `emb_dim // in_chans` 번 반복해 `emb_dim` 폭에 채워 돌려준다 (정보가 그대로 남는다). thread0 에는 proprio 를 정말로 빼는 설정이 없다.
- 이 실험은 `lehami.dinowm_vision.ZeroProprioEncoder` (`proprio_encoder._target_` 만 바꿈) 를 쓴다: 입력과 상관없이 `proprio_emb_dim` 폭의 0 을 돌려준다. 폭을 그대로 두므로 predictor 입력 차원 (384 + proprio 10 + 행동 10 등) 과 손실 정의가 공개 설정과 같다. 대가: 손실 `z_loss` 에 항상 0 인 10차원이 섞여 있다 (공개 설정에서도 proprio 10차원이 섞여 있다).
- 체크포인트에는 `proprio_encoder` 객체가 통째로 pickle 된다 (thread0 의 `save_ckpt`). 그래서 이 체크포인트를 읽으려면 `lehami` 가 import 되어야 한다 (`lehami.dinowm_eval.load_wm` 은 `lehami` 가 있는 곳에서 돌므로 문제없다).
- planning 의 `alpha: 0` 에서는 proprio 항이 비용에 안 들어간다. 학습한 predictor 의 proprio 출력은 0 에 가깝다 (유한하므로 `0 * 값` 이 nan 이 되지 않는다).

## 공개 체크포인트의 학습값

`$DINO_CKPT/outputs/pusht/hydra.yaml` 은 로컬에 없다 (`$DINO_CKPT` 미설정, `~/dinowm/` 에는 빈 `data/` 만 있다). 그래서 공개 Push-T 의 epochs, batch size, 학습률 등은 확인하지 못했다. 참고로 `thread0/conf/train.yaml` 의 기본값은 epochs 100, batch_size 32, `encoder_lr 1e-6`, `predictor_lr 5e-4`, `action_encoder_lr 5e-4`, `decoder_lr 3e-4`, `num_hist 3`, `num_pred 1`, `frameskip 5`, `proprio_emb_dim 10`, `action_emb_dim 10`, `concat_dim 1`, `env.num_workers 16` 이다 (공개본이 이 값인지는 확인하지 못했다). `train` 단계는 hydra.yaml 이 없으면 `waiting` 이다. 있으면 그 파일을 기반 설정으로 읽고 `modifications` 에 `{key, old, new}` 로 바뀐 키를 전부 남긴다. 바꾸는 키: `proprio_encoder`, `env.dataset.data_path` (로컬 데이터), `ckpt_base_path`, `training.seed`, `plan_settings.plan_cfg_path` (null), 그리고 비용 옵션 / 스모크가 요구하는 것.

참고 (repro/SETTINGS.md): `pusht_noise` train 18685 궤적, val 21 궤적, 길이 49-246, 평균 125. 한 epoch 의 창 수는 약 18685 x (125 - 19) = 2.0M (코드 `TrajSlicerDataset` 로 추정), batch 32 면 epoch 당 약 62k step (추정). 공개 설정 그대로 100 epoch 는 매우 크다. 그래서 `max_optimizer_steps` 와 `checkpoint_fractions` 를 넣었다. 비용은 스모크의 step 시간으로 외삽해야 한다 (측정 전).

## 학습 비용 옵션 (기본값 = 공개본 동작, 모두 꺼짐)

모두 `dinowm.train` 아래, `train.json` 에 `options`, `modifications`, `feature_cache`, `step_seconds_first_n` 으로 기록된다.

(a) `has_decoder: false` → `has_decoder` 와 `model.train_decoder` 를 둘 다 false 로 (명세 4.1 요청대로). 확인한 것: CPU 픽스처에서 decoder 없이 학습 / 검증 / 체크포인트 저장 / 로드가 된다. 확인 못 한 것: 동등성. decoder 손실은 `z_pred.detach()`, `z.detach()` 로 predictor 에 gradient 를 주지 않지만, decoder 초기화와 forward 가 난수 상태를 쓰므로 (predictor 는 decoder 보다 먼저 만들어져 초기 가중치는 같지만 이후 dropout 마스크가 달라진다, 추정) 학습 결과가 비트 단위로 같다고 할 수 없다.

(b) `feature_cache` (042 의 `lehami/dino_feature_cache.py` 재사용). 이미지 증강 조사 결과: Push-T 의 변환은 `default_transform` = `Resize(224)`, `CenterCrop(224)`, `Normalize(0.5, 0.5)` 와 모델 안의 `Resize(196)` 뿐이고 무작위 증강이 없다 (`thread0/datasets/img_transforms.py`, `models/visual_world_model.py`). DataLoader 는 `shuffle=False` 이고 슬라이스 순서는 `TrajSlicerDataset` 생성 때 한 번 섞인다 (`np.random.permutation`, `training.seed` 로 고정). thread0 의 `VWorldModel.train()` 은 frozen encoder 도 train 모드로 바꾼다. 실제 DINOv2 ViT-S/14 (torch.hub 85a2460) 에는 dropout / batch norm / drop path 가 없고, CPU 에서 train 모드와 eval 모드의 출력이 완전히 같으며 (최대 절대차 0.0) batch 4 와 batch 1 의 출력도 같았다 (`SELFTEST_REAL_DINO=1` 시험). GPU 커널 (TF32, batch 크기에 따른 알고리즘 선택) 에서는 확인하지 않았다. 042 의 코드는 학습 전에 모든 고정 배치를 원 encoder 와 `torch.equal` 로 대조하므로 GPU 에서는 이것이 실제 검사가 된다 (어긋나면 오류로 멈춘다). 저장 크기: 프레임 하나가 float32 196 x 384 = 301 KB. 공개 설정 전체 (약 2.3M 프레임) 는 약 0.7 TB 라서 불가능하다 (추정). 그래서 `max_optimizer_steps` 로 도달 가능한 창만 (고정 순서의 앞 `steps x batch` 개) 자르고, 추정 크기가 `feature_cache.max_gib` (기본 200) 를 넘으면 거부한다. 캐시는 창이 반복해서 쓰일 때만 이득이다 (공개 설정은 epoch 안에서 창이 반복되지 않는다). 속도는 측정하지 않았다. `mixed_precision` 과 함께 쓰면 오류 (캐시는 float32, 원 경로 encoder 는 autocast).

(c) `mixed_precision: bf16 | fp16` → `ACCELERATE_MIXED_PRECISION` 환경변수 (Trainer 가 `Accelerator()` 를 만들기 전에 설정). 확인한 것: 키 검증만. 실행해 본 적 없다 (아래 "하지 못한 것").

예산: `max_optimizer_steps` 는 상한만 둔다 (epochs x steps_per_epoch 를 넘지 않음). 실행 epoch 수를 `ceil(예산 / steps_per_epoch)` 로 줄이고 마지막 epoch 을 `BudgetedLoader` 가 자른다. `checkpoint_fractions: [0.25, 0.5, 1.0]` 은 예산의 해당 비율 step 에서 `checkpoints/model_step<N>.pth` 를 저장한다 (`Trainer.save_ckpt` 와 같은 내용, `model_latest.pth` 는 건드리지 않음). 평가 단계는 `eval_checkpoint: step<N>` 으로 고른다. 기본값 (`null`, `[]`) 은 공개본 동작 (epochs 전부, thread0 의 epoch 체크포인트).

## 명세 / config 와 다른 점, 충돌 (조용히 해결하지 않고 보고)

1. 명세 7절 5번 "`run.py` 는 얇게": 공통 코드는 `lehami/dinowm_*.py` 에 있고 `run.py` 는 얇다. 맞다. 다만 명세는 `--selftest` 를 `selftest.py` 로 두라고 했고 그대로 했다.
2. `PlanWorkspace.__init__` 은 MPC 의 horizon 과 `n_taken_actions` 를 `goal_H` (5) 로 덮어쓴다 (031 CHANGES 가 지적한 것과 같다). `default` arm 은 H = k = 5 라 영향이 없어 원래 `planning.mpc.MPCPlanner` 를 그대로 쓴다. H 또는 k 가 5 와 다른 arm (`tuned`) 은 `lehami.dinowm_mpc.PeriodicCheckMPCPlanner` 를 쓴다: `plan()` 첫머리에서 arm 값을 다시 적용하고, 성공을 실행 행동 5, 10, ..., 50 개 시점에서만 센다. k 가 5 의 약수가 아니면 (예: k = 2 의 5번째 행동) 시점이 chunk 안에 있어 그 시점까지의 행동으로 evaluator 를 다시 돌려 (prefix 재생) 판정한다. 이 chunk 중간 판정 경로는 실행해 보지 않았다 (픽스처는 k = 1, 5 만).
3. 예산 50 행동이 k 로 나누어떨어지지 않으면 오류 (`max_iter = 50 // k`). `--check` 가 config 의 arm 에서 미리 알려 준다. config 의 `max_iter` 가 `50 / k` 와 다르면 `--check` 가 problem 으로 보고한다.
4. `tuned_planner` (031 의 `selected_planner.json`) 의 형식은 031 에 `run.py` 가 없어 정해져 있지 않다. `n_taken_actions` 와 `sub_planner` (horizon, num_samples, topk, opt_steps) 를 최상위 또는 `planner` / `selected` 아래에서 찾고, 없으면 키 이름을 적은 오류를 낸다 (대기가 아니라 실패). 031 의 형식이 정해지면 `lehami/dinowm_eval.py::read_tuned_planner` 를 맞춰야 한다.
5. 024 의 `baseline.json` 은 쓴 쌍 파일의 해시를 기록하지 않는다. `default` arm 재사용 (`proprio_released`) 은 protocol 의 값 (n_evals, seed, goal_H, alpha, max_iter, n_taken_actions, sub_planner, 체크포인트 이름, 성공 목록 길이) 이 이 config 와 같을 때만 읽고, 이 config 의 쌍 파일 해시를 옆에 기록한다. 쌍 파일이 같다는 것과 planning 코드 revision 이 같다는 것은 검증할 수 없고 `verification.not_verifiable` 에 적는다. 다르면 단계가 실패한다 (조용한 대체 없음). `--reuse-024-baseline` (기본 꺼짐, 의미 반대) 로 새로 돌릴 수 있다.
6. config 에 추가한 키 (기존 값은 그대로): `dinowm.train.{eval_checkpoint, has_decoder, mixed_precision, max_optimizer_steps, checkpoint_fractions, feature_cache, step_timing_first_n, num_workers}`, `rollout_long.probe.pool_grid: 7`, `fetch:` (Drive 경로, 확인 안 됨), smoke 의 `depends_on.baseline_024` (024 outputs_smoke) 와 `arms.tuned.planner_file` (031 outputs_smoke). `pool_grid: 7` 은 experimenter 의 선택이다: DINO-WM 의 패치 latent 196 x 384 를 7 x 7 x 384 = 18816 차원으로 평균 풀링해 ridge 를 맞춘다 (전체 해상도는 n = 20000 에서 Gram 행렬이 너무 크다). 풀링이 probe 오차를 키울 수 있다 (추정). 사용자가 다른 값을 원하면 config 만 바꾸면 된다.
7. `rollout_long`: 검증 궤적마다 프레임 0 에서 시작하는 한 구간만 쓴다 (config 에 시작 위치 지정이 없다). 검증 궤적은 21 개뿐이고 (repro/SETTINGS.md) 길이 49-246 이라 horizon 40 (프레임 201 개 필요) 에 쓸 수 있는 궤적은 적다. horizon 마다 쓴 궤적 수를 `n_episodes` 로 남긴다. `history` 시작은 모델의 `num_hist` (3) 프레임이고 horizon < 3 이면 건너뛴다 (스모크의 horizon 2).
8. 상대 latent 오차는 평균의 비 (`mean MSE_pred / mean MSE(real_0, real_t)`) 를 주 값으로 하고 궤적별 비의 중앙값을 같이 남긴다.
9. `efficiency` 는 CEM 한 번 (`CEMPlanner.plan`, `evaluator=None`) 만 잰다: evaluator 가 없으므로 시뮬레이터와 성공 시 조기 종료가 없다 (명세 4.4 "시뮬레이터 제외"). thread0 의 `CEMPlanner` 는 `eval_every: 1` 이면 최적화 step 마다 시뮬레이터를 돌리므로, 이 값은 `plan` 단계의 `planning_timing` (시뮬레이터 포함) 과 다르다. 에피소드 1개 (쌍 파일의 첫 쌍), 계획 `plans` 번, 첫 번 버림, 중앙값, ms / 실행 행동 = CEM 시간 / k. rollout 만의 시간은 `wm.rollout` 호출 합. 토큰 수는 첫 predictor 호출의 입력 shape 에서 읽는다 (concat_dim 1 이라 행동 / proprio 는 토큰이 아니라 채널에 붙는다). "배분 평균 시간" 은 `plan` 결과의 `planning_timing` (기존 `recorded_planning_times`) 에 있다.
10. `waiting` 과 `results*.json`: 실행된 단위가 하나도 없으면 결과 파일을 쓰지 않는다 (waiting 상태만으로는 결과가 아니다). 하나라도 실행되면 waiting 단위는 `{"status": "waiting", "missing": [...]}` 로 결과에 들어간다. 종료 코드: 0 전부 끝, 1 실패 (업로드 포함), 2 기다리는 단위가 있음. `--check` 는 환경 문제 (패키지, 데이터, rclone remote) 를 problem (종료 코드 1) 으로, 의존 파일 부재를 WAITING (종료 코드 2) 으로 낸다.
11. `--fetch-deps` 의 Drive 경로 (`gdrive_rw:exp024_work/024_lehami_pusht_rope/pusht/...`) 는 024 의 업로드 규칙 (`<drive.remote>/<name>`, 출력 폴더 내용) 에서 추정한 것이고 확인하지 못했다 (Drive 목록 조회가 403 quota 로 실패, 아래).
12. 스모크는 `tuned` arm 이 031 의 smoke 출력 (`outputs_smoke/selected_planner.json`) 을 기다리므로 031 smoke 가 없으면 종료 코드 2 로 끝난다 (나머지 단계는 돈다).
13. 명세 7절 1번 ("기본값 불변: 024-027 동작 비트 단위 동일") 은 해당 없음: 기존 `lehami/*.py` 를 한 줄도 바꾸지 않았다 (`git status` 로 확인할 수 있다: 이 작업의 신규 파일 외 변경은 이전부터 있던 것).

## 024 출력과 pod 파일은 없다 (2026-12-05 사용자 확인) 와 그에 따른 변경

024 의 `plan_pairs.pkl`, `baseline.json`, 체크포인트와 pod `rmloujd1og6qax` 의 env / 데이터 / 공개 체크포인트 / 프레임 캐시는 어디에도 없다. Drive 와 pod 는 찾지 않았다 (지시). 위에서 적은 Drive 조회 시도 (3회, 403 quota) 는 이 지시 이전에 한 것이다. 변경:

1. `pairs` 단계 (첫 단위). thread0 의 `PlanWorkspace` 가 쌍을 뽑는 코드 (`plan.seed(99)` 다음 검증 궤적에서 `prepare_targets`, `goal_source: dset`) 를 모델 없이 호출해 thread0 의 `plan_targets.pkl` 을 그대로 저장한다 (024 의 첫 planning 이 `plan_pairs.pkl` 로 복사한 것과 같은 형식). 평가 쌍: seed 99, 50쌍, goal_H 5 -> `experiments/028_b1_dinowm_pusht/outputs/pusht/plan_pairs.pkl` (`depends_on.pairs` / `datasets.pusht.plan.pairs_file`, 경로 설정 가능). 탐색 쌍: seed 100, 20쌍 -> `.../outputs/pusht/search_pairs.pkl` (`pairs.search`). 파일이 이미 있으면 다시 만들지 않는다 (`.pkl` 은 건드리지 않고 sha256 과 쌍 수만 기록한다). 새로 만들면 `<file>.meta.json` (seed, n_evals, goal_H, 저장소와 thread0 의 commit / dirty, 검증 궤적 수와 길이 해시) 과 `pairs.json` (sha256 포함) 을 쓴다. 스모크는 `outputs_smoke/` 에 2쌍 / 2쌍. `pairs.generate: false` 면 파일이 있어야 하고 없으면 `plan` / `efficiency` 가 waiting. 다음 단계의 `plan` / `efficiency` 는 이 실행에 `pairs` 단계가 있으면 파일을 의존으로 보지 않는다.
   - 확인한 것: 픽스처에서 `pairs` 단계 단독 실행 (20 s) 과, 기존 방식 (024 의 `Thread0Benchmark.plan` 이 복사한 `plan_targets.pkl`) 으로 뽑은 같은 시드의 쌍 파일의 배열 6개가 모두 일치한다. 실제 검증 궤적 (21 개) 으로는 돌려 보지 않았다.
2. `proprio_released` / `default` 는 이제 여기서 공개 체크포인트로 실행한다. 024 `baseline.json` 재사용은 `--reuse-024-baseline` 또는 config `models.proprio_released.arms_from_024: [default]` 일 때만 (기본 꺼짐), 그때만 `depends_on.baseline_024` 가 필요하다. config 의 `fetch:` 에서 024 Drive 경로를 지웠다.
3. `pod_setup.sh`, `pod_fetch.py` (새 pod 용, 아래). 한 번도 실행하지 않았다 (`--dry-run` 과 `bash -n` 만).

## pod 설정 스크립트 (`pod_setup.sh`, `pod_fetch.py`)

Push-T 실험 전부 (024, 028, 031, 032, 035, 036, 037) 가 쓰는 입력이 같다: `$DATASET_DIR/pusht_noise`, `$DINO_CKPT/outputs/pusht` (공개 체크포인트), `$DINO_WORK/frame_cache/pusht_noise`, dino_wm env. 그래서 한 스크립트가 이것을 다 준비한다 (프레임 캐시는 028 config 로 만들지만 024 와 같은 경로 / 같은 데이터다). 단계: preflight (디스크 40 GB 이상), apt (root 일 때), env (`thread0/repro/setup/install_env.sh`), download, unpack, verify (torch + CUDA, mujoco_py, DINOv2), cache (`lehami.frame_cache` + `--verify 50`), envfile (`$DINO_WORK/pod_env.sh`, `~/.bashrc` 에 source 추가). 단계마다 3회 시도 (CLAUDE.md), 시간과 디스크 사용량을 `$DINO_WORK/pod_setup/pod_setup.log` 에 남기고 끝난 단계는 `$DINO_WORK/.pod_setup/<step>.done` 으로 건너뛴다 (멱등).
- mujoco tar 소유권 오류: `install_env.sh` 의 `tar -xz` / `tar -xj` 에 `--no-same-owner` 가 없어서 root 에서 실패했다. thread0 는 수정하지 않으므로 `TAR_OPTIONS=--no-same-owner` 와 `--no-same-owner` 를 붙이는 `tar` 래퍼 (`$DINO_WORK/tools/shim`) 를 PATH 맨 앞에 둔다. 효과는 확인하지 못했다 (pod 에서 실행 안 함).
- 내려받는 곳: 저자들의 OSF 프로젝트 bmw48 (`thread0/README.md` 의 view-only 링크, `repro/setup/osf_download.py` 의 `API`). OSF API 에서 읽은 값 (2026-12-05): `pusht_noise.zip` 2785304515 bytes md5 0e8c60fe4b22efc67774334b29e894e8 (URL https://osf.io/download/k2d8w/), `outputs.zip` (공개 체크포인트, 세 환경) 953204628 bytes md5 5f21e8306df578d292f92d0028c4cc31 (https://osf.io/download/xvzs4/). 다운로드는 thread0 의 `osf_download.py` (64 MB 구간 재개, OSF md5 검증) 를 쓰고, `pod_fetch.py` 가 URL, 크기, OSF md5, 받은 파일의 sha256 을 `$DINO_WORK/pod_setup/osf_files.json` 에 기록한다. sha256 은 아직 없다 (받아 본 적 없음).
- 설정되는 환경변수 (`thread0/repro/env.sh` 기준, `DINO_WORK` 기본 `/workspace/dinowm`): `DATASET_DIR=$DINO_WORK/data`, `DINO_CKPT=$DINO_WORK/checkpoints`, `DINO_ENV`, `TORCH_HOME`, `WANDB_MODE=disabled`.
- 이 스크립트가 다루지 않는 것: Rope 의 `deformable.zip` 과 PyFleX (024 의 rope 데이터셋), 실험별 rclone 설정 (Drive 업로드), 031 / 032 등의 입력 파일.

## 로컬에서 한 점검

환경: `lab07` (python 3.10, torch 2.14.1+cu130; hydra / einops / torchvision 등 thread0 패키지 없음), 그리고 thread0 점검용 임시 venv (lab07 위에 `--system-site-packages`, hydra-core 1.2.0, einops 0.4.1, torchvision, accelerate, wandb, decord, gym 0.23.1, pymunk, ...; 저장소 밖 scratchpad, 지움 가능). GPU 없음, 실제 데이터 없음, 실제 체크포인트 없음.

- `run.py --selftest`: lab07 에서 passed=10 failed=0 skipped=2 (thread0 패키지 필요 시험과 실제 DINO 시험이 skip). 임시 venv 에서 passed=11 failed=0 skipped=1 (`SELFTEST_REAL_DINO=1` 시험만 skip), `SELFTEST_REAL_DINO=1` 로 실제 DINOv2 시험 통과 (아래 결과 요약 참고).
- `run.py --check --no_upload`: lab07 에서 종료 코드 1 (패키지 없음, `$DATASET_DIR` 미설정이 PROBLEM, 의존 파일은 WAITING). 임시 venv 에서 `$DATASET_DIR` 미설정만 PROBLEM.
- `--smoke` 는 GPU 가 없어 의도한 설정으로는 돌릴 수 없다: thread0 의 `models/vit.py:58` 이 `generate_mask_matrix(...).to('cuda')` 를 하드코딩해서 CPU 에서 Trainer 가 만들어지지 않는다 (확인: `RuntimeError: Found no NVIDIA driver`). 그래서 저장소 밖 임시 shim (`torch.Tensor.to('cuda')` 를 cpu 로, `torch.load(weights_only=False)`, `mujoco_py` / `d4rl` 가짜 모듈) 과 합성 Push-T 픽스처 (8 + 3 궤적, 40 프레임, 합성 이미지, 합성 hydra.yaml = `thread0/conf` 를 합쳐 resolve 한 것) 로 `--smoke` 전 단계를 CPU 에서 돌렸다 (결과는 아래).

## 하지 못한 것 / GPU 스모크 전에 필요한 것

- 하지 않은 것: GPU 실행, 실제 Push-T 데이터와 프레임 캐시, 실제 공개 체크포인트와 hydra.yaml, 실제 024 쌍 / baseline, 031 의 selected_planner.json, mixed precision 실행, 실제 데이터에서의 feature_cache, decoder 포함 (`has_decoder: true`) 학습 실행 (픽스처는 decoder 끔), Drive 업로드, 효율 측정의 GPU 시간, chunk 중간 성공 판정 경로.
- (갱신: 위 "024 출력과 pod 파일은 없다" 절. 쌍 파일은 `pairs` 단계가 만들고 024 baseline 은 필요 없다.)
- 필요한 것: 환경변수 `DINO_WORK`, `DATASET_DIR`, `DINO_CKPT` (`source thread0/repro/env.sh`), `pusht_noise` 데이터, 프레임 캐시 (`python -m lehami.frame_cache --config experiments/028_b1_dinowm_pusht/config.yaml --dataset pusht`; 스모크는 `frame_cache: null` 이라 불필요), 공개 체크포인트 `$DINO_CKPT/outputs/pusht/{hydra.yaml, checkpoints/model_latest.pth}`, 024 smoke 쌍 `experiments/024_lehami_pusht_rope/outputs_smoke/pusht/plan_pairs.pkl` (없으면 `plan` / `efficiency` 단위가 waiting), 024 smoke `baseline.json`, 031 smoke `selected_planner.json` (없으면 `tuned` waiting), GPU 1개, `torch 2.3` (pod: `plan.load_model` 이 `torch.load` 를 기본 weights_only 로 부르므로 torch >= 2.6 에서는 읽지 못한다), `wandb` 비활성 (`WANDB_MODE=disabled`, env.sh 가 설정).
- 열린 질문: (1) `pool_grid` 7 과 horizon 별 궤적 수가 적은 것 (21 개 val 궤적), (2) `tuned` 형식, (3) 공개 학습 설정과 비용, (4) 스모크의 `tuned` 가 031 smoke 를 기다려 종료 코드 2 가 되는 것, (5) 학습 중 val 단계 (`openloop_rollout` 등) 가 큰 val 로 오래 걸리는지 (스모크에서 측정할 수 있다).

## 2 GPU 학습의 NCCL P2P 와 watchdog (pod 결과 반영, 2026-12-05)

- pod (RTX 6000 Ada 4장, thread0 env) 에서 `--smoke --gpus 2,3 --stages train --force` 가 train 에서 멈췄다 (두 프로세스 GPU 100%, CPU 94%, 메모리 608 MiB 고정, 4.5 분 로그 진전 없음, ptrace 불가라 stack 없음). `NCCL_P2P_DISABLE=1` 이면 같은 명령이 67 s 에 종료 코드 0 (NCCL 초기화, ring / tree 연결 확인). 원인은 확인하지 못했다 (P2P 와 관련 있어 보인다는 것까지가 관측).
- 변경 1: 다중 GPU 런처가 환경에 `NCCL_P2P_DISABLE` 이 없으면 `1` 로 설정한다 (`dinowm.train.nccl_p2p_disable`, 기본 true; false 면 건드리지 않음; 이미 설정돼 있으면 그 값 유지). `train.json` 에 `options.nccl_p2p_disable` 과 프로세스가 실제로 쓴 값 `nccl_p2p_disable_env` 를 기록한다. 단일 GPU 경로에는 영향이 없다.
- 변경 2: watchdog (`dinowm_train.run_with_watchdog`). 런처가 학습을 새 process group 으로 띄우고 heartbeat 파일 (`$TMPDIR` 또는 /tmp, 환경변수 `LEHAMI_HEARTBEAT`) 의 갱신을 본다. 메인 프로세스가 학습 시작 시와 optimizer step 마다 갱신한다. 첫 갱신 (시작) 이후 첫 step 이 `watchdog_start_seconds` (기본 1800) 안에 끝나지 않거나, 그 뒤 `watchdog_step_seconds` (기본 3600, epoch 사이 검증 포함) 동안 step 이 없으면 group 전체에 SIGTERM, 15 s 뒤 SIGKILL 하고 `WATCHDOG: ...` 를 출력, 종료 코드 124 로 끝난다 (러너가 train 을 실패로 기록하고 로그 꼬리를 남긴다). 기본값은 넉넉하게 잡은 것이고 근거 있는 값이 아니다. 실제 학습에서 한 epoch 의 검증이 1 시간을 넘으면 `watchdog_step_seconds` 를 올려야 한다. 스모크에서 hang 을 빨리 보려면 config 의 smoke 절에서 줄일 수 있다 (줄이지 않았다).
- 시험: selftest `NCCL / watchdog` (CPU): heartbeat 없음 -> 시작 한도에서 종료 (124), 첫 step 뒤 정지 -> step 한도에서 종료 (124), 정상 진행 / 종료 코드 통과, 자식의 자식도 함께 종료. 실제 NCCL hang 에서의 동작은 시험하지 못했다 (GPU 없음). GPU 쪽 hang 이 커널 안에서 SIGKILL 에도 안 죽는 경우는 확인하지 못했다.

## tuned arm 의 budget / success_check 검사 (C 의 요청)

`dinowm_eval.read_tuned_planner(path, plan_spec)` (`arm_planner` 가 부름) 는 031 의 `selected_planner.json` 에서 `budget` 과 `success_check` 를 읽어 이 config 의 `datasets.pusht.plan.budget` / `success_check` 와 다르면 (키가 없어도) `ValueError("<file>: budget {...} differs from this experiment's {...}")` 를 낸다. `lehami.pusht_protocol.read_selected` 와 같은 키와 비교 방식이다 (그쪽은 형식 문자열 `031_selected_planner_v1` 도 요구하지만 여기서는 기존처럼 옛 형태도 읽는다; 둘 다 budget / success_check 는 필요하다). 이전 스모크에서 031 의 budget 10 파일이 028 의 budget 5 로 조용히 쓰인 것이 이 검사가 없어서였다. 시험: selftest `planner arms` (budget 불일치, success_check 불일치, 키 없음).

## tuned arm 의 warm_start (C 의 요청, 2026-12-05)

`dinowm_eval.arm_planner` 는 이제 031 의 `selected_planner.json` (`031_selected_planner_v1`: 최상위 `n_taken_actions`, `warm_start`, `sub_planner{horizon, num_samples, topk, opt_steps, var_scale}`) 의 `warm_start` 를 따른다. `warm_start: false` 이고 H, k, 5 가 모두 같지 않으면 `lehami.pusht_mpc.WarmStartMPCPlanner` (C 의 파일, import 만, 수정 없음; false 면 sub-planner 에 `actions=None`) 를 쓰고, true 거나 키가 없으면 (이전 동작) `PeriodicCheckMPCPlanner`, H = k = 5 면 thread0 의 `MPCPlanner` (남는 행동이 없어 둘이 같다). `var_scale` 은 파일 값이 그대로 CEM 에 전달된다 (없으면 1; `efficiency` 의 CEMPlanner 에도 같은 값). `plan_<model>_<arm>.json` 에 `effective_setting` (n_taken_actions, horizon, num_samples, topk, opt_steps, var_scale, 유효 warm_start, planner_class, WarmStartMPCPlanner 일 때는 실행 후 `planner_last`) 를 기록한다. 출력 위치 `<out>/pusht/plan_<model>_<arm>.json`, `efficiency_<model>_<arm>.json` 은 그대로. 시험: selftest `arm_planner` (v1 형식, warm 켜짐 / 꺼짐 / H = k = 5 의 target 선택, var_scale 0.7 전달) 와 `warm_start on/off` (두 planner 클래스를 가짜 sub-planner 로 3 반복 돌려, warm 은 [None, rest, rest], cold 는 [None, None, None] 을 받음; thread0 패키지가 있는 환경에서만, 없으면 skip). 실제 CEM / 시뮬레이터로는 실행하지 않았다.

## `stage_train` 의 dataset 인자, CPU 스모크 주의

- `lehami.dinowm_train.stage_train(..., dataset="pusht")`: `cfg["datasets"][dataset]` (없으면 `{}`) 에서 `loader_kwargs.n_rollout` 과 `frame_cache` 를 읽는다. 기본값은 이전과 같다. 데이터 위치는 `data_path` 인자와 released `hydra.yaml` 의 `env.dataset` 이 정하므로 다른 환경 (DMControl) 은 `datasets` 항목 없이 호출할 수 있다.
- `thread0/models/vit.py` 가 `generate_mask_matrix(...).to('cuda')` 를 하드코딩하므로 (thread0 는 수정하지 않는다) CPU 스모크는 `Tensor.to('cuda')` 를 cpu 로 돌리는 shim 이 있어야 Trainer 가 만들어진다.

## 다중 GPU (data parallel) 학습, 선택 사항 (기본 꺼짐)

- 스위치: config `dinowm.train.num_gpus: 1` (기본), CLI `run.py --gpus 1,2` (`CUDA_VISIBLE_DEVICES=1,2` 와 `num_gpus=2` 로 덮어씀; `--gpu N` 과 같이 쓰면 오류). `num_gpus: 1` 이면 기존 단일 프로세스 경로 그대로 (아래 ZeroProprioEncoder 변경 제외).
- 실행: `train` 단위 프로세스는 `accelerate launch --num_processes N --multi_gpu -m lehami.dinowm_runner --unit train ...` 만 띄운다 (`dinowm_train.launch_train`). 나머지 단계 (rollout_long, plan, efficiency) 는 보이는 첫 GPU 하나만 쓴다. CUDA 가 없으면 (CPU 점검 전용) `torch.distributed.run` + `ACCELERATE_USE_CPU=true` 로 띄운다 (`accelerate launch --cpu` 는 N > 1 이어도 프로세스 하나를 띄운다, 확인함).
- 배치: thread0 의 `training.batch_size` 는 전체 (global) 배치이고 프로세스마다 `batch_size / N`. N=2 면 16, N=4 면 8 (released 값이 32 일 때, 추정: hydra.yaml 을 못 봤다). 나누어떨어지지 않으면 (N=3, 배치 32) `check_batch_split` 이 약수 목록과 함께 `ValueError` 로 거부하고 (`--check` 도 hydra.yaml 이 있으면 미리 거부) 배치를 바꾸지 않는다. `train.json` 에 `num_processes`, `gpu_batch_size`, `effective_batch_size` (`batch_size` 는 global 과 같다, `frames_per_step` 도 global 기준) 를 기록한다.
- DDP 안전 처리 (코드 주석과 `dinowm_train.py` 머리말에도 있음):
  - `BudgetedLoader` / `max_optimizer_steps`: 준비된 (샤딩된) loader 를 감싸므로 프로세스별 배치를 센다. 한 optimizer step = 프로세스마다 배치 하나이고 프로세스들의 배치 수는 같다 (accelerate `even_batches`) 라 모두 같은 step 에서 멈춘다. 즉 예산은 optimizer step 수이고, 같은 예산이면 보는 샘플 수는 N 과 무관하다.
  - `checkpoint_fractions`: 모든 프로세스가 같은 step 에서 `wait_for_everyone()`, 메인 프로세스만 `model_step<N>.pth` 저장, 다시 barrier.
  - `feature_cache`: 메인이 만들고 (없을 때) 나머지는 barrier 에서 기다린다. 이후 프로세스마다 설치하고 자기 배치에 대해 `torch.equal` 인증을 한다 (042 의 `install_trainer_cache(..., allow_multiprocess=True)`, 기본값 False 라 042 동작 불변). 도달 가능 창 수는 global 배치로 계산. 메인에서 빌드가 실패하면 나머지는 barrier 에서 멈추지만 launcher 가 프로세스 하나의 실패에 전체를 종료한다 (추정, 확인 안 함).
  - `ZeroProprioEncoder`: DDP 는 grad 가 필요한 파라미터가 없는 모듈을 거부한다 (CPU 로 실제 확인한 오류: `DistributedDataParallel is not needed when a module doesn't have any parameter that requires a gradient`). 그래서 `fc` 를 학습 가능하게 하고 출력에 `0.0 * (fc.weight.sum() + fc.bias.sum())` 를 더한다. 출력은 여전히 정확히 0, 기울기는 0. 이 변경은 단일 GPU 경로에도 적용된다 (파라미터 이름 / 수는 같고, 출력은 같다; 이전에는 requires_grad False, 이제 True 로 action_encoder optimizer 에 들어가 weight decay 가 fc 에 적용된다, 출력과 무관).
  - step 시간: 프로세스마다 `cuda.synchronize` 후 측정, `train.json` 에는 메인의 값. 결과 파일: `stage_train` 은 메인 프로세스만 결과를 돌려주고 (나머지는 None) `train.json` 은 메인만 쓴다. waiting / 종료 코드는 부모 러너가 보고, launcher 의 종료 코드는 한 프로세스라도 실패하면 0 이 아니다. `WORLD_SIZE` 가 `num_gpus` 와 다르면 오류.
- CPU 점검 (한 것): `ddp_check.py` (이 폴더) 를 1 프로세스와 2 프로세스 (gloo, `torch.distributed.run`, accelerate `Accelerator`) 로 돌린다. 작은 모델 + `ZeroProprioEncoder` + `BudgetedLoader` (예산 3 step, epoch 4 step) + step 2 체크포인트 (barrier, 메인만 저장). 결과: 두 프로세스 모두 steps = 3, 체크포인트 파일 1개, 같은 데이터 순서에서 step 별 loss 가 1 프로세스와 일치 (최대 차이 < 1e-5 를 시험이 요구, 관측은 float32 반올림 수준 ~1e-7), 최종 파라미터 합도 같다. `selftest.py` 의 "2-process CPU (gloo) data parallel" (accelerate 가 있을 때만, 없으면 skip) 이다.
- 못 한 것: 실제 thread0 `Trainer` 로 2 프로세스 CPU 학습. 시도했고 (픽스처 + shim, 합성 데이터) 두 가지를 알았다: (1) `ZeroProprioEncoder` 가 DDP 에서 거부됨 (위, 고침), (2) accelerate 1.15 의 MULTI_CPU 경로는 grad 가 없는 모듈 (frozen DINOv2 encoder) 도 무조건 DDP 로 감싸 `Trainer.init_models` 의 `prepare(encoder, ...)` 에서 같은 오류로 실패한다. accelerate 소스에는 GPU 경로에 `if any(p.requires_grad ...)` 검사가 있어 (accelerator.py 1888행 근처, 앞뒤 문맥은 읽지 않음) GPU 에서는 건너뛸 것으로 보이나 (추정), 확인하지 못했다. 그 뒤 임시 디렉터리 (venv, 픽스처) 가 지워져 Trainer 수준 재시험을 못 했다. GPU 스모크 (아래 2-GPU 명령) 에서 확인해야 한다. 또 feature_cache + 다중 프로세스, bf16 + 다중 프로세스, 실제 NCCL 은 시험 못 했다.
- CPU / RAM: `env.num_workers` (released 값 또는 `dinowm.train.num_workers`) 는 프로세스당 값이다. N=2 면 DataLoader worker 가 2배 (released 16 이면 32, 추정) 로 CPU 코어 상한과 RAM 을 더 쓴다 (이전 pod 의 cgroup 은 13.6 코어, 64 worker 에서 SIGKILL 이 났다). 2 GPU 로 돌릴 때는 `num_workers` 를 절반 이하로 두는 것을 권한다. 프레임 캐시가 있으면 디코딩 부담이 줄어든다.

## 다른 experimenter 의 파일에 한 변경 (소유 구분 전에 한 것, 이후 편집 없음)

2026-12-05 오후 소유 구분 (C: 024 재실행 준비, `lehami/benchmarks.py`, `lehami/experiment.py`, 024 폴더) 이전에 024 재실행 요청을 받아 아래를 바꿨다. 되돌리지 않았고 더 고치지 않는다. C 가 유지할지 정해야 한다. 목적: 외부 쌍 파일은 이미 있던 `plan.pairs_file` 옵션을 쓰고, 이것이 `baseline` 단계에는 적용되지 않던 것과 "없으면 waiting" 을 채웠다.
- `lehami/benchmarks.py`: (a) `SyntheticBenchmark.check` 와 `Thread0Benchmark.check` 의 쌍 파일 부재 메시지 앞에 `WAITING, nothing is run: ` 을 붙였다 (종료 코드는 그대로 2, 동작 불변). (b) `Thread0Benchmark.baseline`: `plan.pairs_file` 이 설정돼 있으면 그 파일을 쓰고 (없으면 FileNotFoundError, 쌍 수가 `n_evals` 와 다르면 ValueError) 결과에 `pairs_file`, `pairs_sha256` 을 추가한다. 설정이 없으면 기존과 같다.
- `lehami/experiment.py`: import 에 `fixed_pairs_file` 추가, `missing_prerequisite(..., fixed_pairs=False)` 인자 추가 (`plan.pairs_file` 이 설정되면 `baseline` 이 `<out>/plan_pairs.pkl` 을 기다리지 않는다), 호출부 한 곳.
- `experiments/024_lehami_pusht_rope/config.yaml`: `datasets.pusht.plan.pairs_file: experiments/028_b1_dinowm_pusht/outputs/pusht/plan_pairs.pkl` 와 주석, smoke 의 `pairs_file: null`. 다른 값은 바꾸지 않았다 (`num_workers: 12`, 프레임 캐시 `required: true` 는 이미 그대로였다). 024 CHANGES.md 는 쓰지 않았다.
- 시험 (CPU, 픽스처, 임시 venv + shim): 024 config 사본으로 `--smoke` (train / evaluate / plan / untrained / baseline, seed 0) 종료 코드 0, 실패 단계 없음. plan, untrained, baseline 이 모두 외부 쌍 파일을 읽고 같은 `pairs_sha256` 을 기록했다 (plan / untrained 의 `pairs: reused`). 없는 파일을 가리키면 `--check` 가 `WAITING, nothing is run` 을 내고 종료 코드 2. `pairs_file` 이 없는 경로는 위 변경이 닿지 않는다 (024 의 `lehami.evaluate --smoke_test` 와 합성 smoke 는 다시 돌리지 않았다).

## 계획 단계 TF32 스위치 (2026-12-06, 명세 `notes/specs/planning_precision_tf32.md`, 사용자 승인 2026-12-06 ~12:45 KST; 커밋 / 배포 전, 메인 세션이 검토)

- config 최상위 키 `planning_precision: tf32 | fp32`. 키가 없으면 fp32 (기존 동작). 024, 028-039 의 config.yaml 에 `tf32` 를 `device:` 다음 줄에 추가 (smoke 는 상속).
- 새 파일 `lehami/planning_precision.py`: `apply(cfg, planning)` 가 `torch.backends.cuda.matmul.allow_tf32` 와 `torch.backends.cudnn.allow_tf32` 를 `precision == "tf32"` 로 둔다 (명세 그대로, fp32 / 키 없음이면 둘 다 False; torch 기본값은 cudnn True 이므로 계획 단위에서 fp32 일 때 cudnn 이 기본값과 달라진다). 잘못된 값이면 ValueError. `planning=False` 면 아무것도 건드리지 않고 None.
- 적용 위치 (각 `run_unit` 맨 앞, 모델 생성 / 로드 전, 단위는 `--unit` 서브프로세스이므로 그 프로세스 안): `lehami/experiment.py` (plan, untrained, baseline), `lehami/dinowm_runner.py` (plan, efficiency), `lehami/dmc_runner.py` (plan, efficiency; 029/030/033/034/038/039), `lehami/pusht_runner.py` (plan, efficiency, wallclock_select), `lehami/pusht_tune.py` (search, evaluate_selected, efficiency). train / evaluate / rollout_long / pairs / select 는 호출하지 않으므로 기본값 그대로. `lehami/dinowm_eval.py` 는 단위 진입점이 없어 (dinowm_runner 가 호출) 바꾸지 않았다.
- 기록: 계획 단위 json 에 `planning_precision`, `allow_tf32` (실제 `torch.backends.cuda.matmul.allow_tf32`), `allow_tf32_cudnn` 추가. `lehami/experiment.py` 의 `provenance()` 에 `planning_precision` (config 값, 없으면 "fp32") 추가 -> 모든 러너의 results.json provenance 에 들어간다.
- 시험: 새 `lehami/planning_precision_selftest.py` (`python -m lehami.planning_precision_selftest`). 러너마다 새 프로세스에서 stub config 로 `run_unit` 을 불러 계획 단위는 tf32 -> True, fp32 / 키 없음 -> False, train 류는 기본값 (matmul False, cudnn True) 임을 확인, 13개 config 의 값, json 병합 코드 존재 확인. 기존 selftest 는 고치지 않았다 (028 selftest.py 는 다른 세션의 미커밋 변경이 있음).
- 변경 파일: `lehami/planning_precision.py` (new), `lehami/planning_precision_selftest.py` (new), `lehami/experiment.py`, `lehami/dinowm_runner.py`, `lehami/dmc_runner.py`, `lehami/pusht_runner.py`, `lehami/pusht_tune.py`, 13개 config.yaml (024, 028-039), 이 파일.
