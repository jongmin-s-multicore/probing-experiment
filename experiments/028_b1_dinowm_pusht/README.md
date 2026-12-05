# 028_b1_dinowm_pusht

Push-T 에서 DINO-WM 을 우리 모델과 같은 조건으로 측정한다. proprio 없이 학습한 DINO-WM (vision-only) 이 주 비교선이고, proprio 를 쓰는 공개 체크포인트는 참고 행이다.

- 계획서 ID: B-1 (사용자 계획서 2026-12-05). 폴더 번호와 계획서 번호의 대응은 [공통 명세](../../notes/specs/exp028_041_program_spec.md) 1절.
- 상태 (2026-12-05): 코드 구현 완료, GPU 스모크 준비 상태다. GPU 에서 실행한 적이 없고 `results.json` 이 없다 (CPU 점검만 했다, [CHANGES.md](CHANGES.md)). `config.yaml` 은 `approved: false` 이고 GPU 실행은 사용자 승인 전이다.

## 검증할 가설

[notes/hypotheses.md](../../notes/hypotheses.md) 의 "후보 X". 메인 세션의 제안값이고 사용자 확정 전이다.

- 가설 없음. 측정 실험이다. 결과는 032, 035, 036, 037 의 비교선으로 쓰인다.
- 계획서의 "vision-only 약 0.74 예상" 은 사용자가 준 값이고 출처를 확인하지 못했다. 기준으로 쓰지 않는다.

## 방법

- `vision_only`: `thread0/train.py` 로 DINO-WM 을 proprio 없이 학습한다. 공개 체크포인트 설정을 기준으로 하되 proprio 와 아래 비용 절감 옵션의 변경을 명시적으로 기록한다. planning 비용에도 proprio 항이 없다 (`alpha: 0`). 학습 seed 1개.
- `proprio_released`: 공개 체크포인트 (OSF). `default` arm 은 024 의 `baseline` 단계 결과를 그대로 읽고, `tuned` arm 만 새로 돌린다.
- 평가: 024 의 평가 쌍 (planning seed 99, 50쌍), arm `default` 와 `tuned`. 에피소드당 실행 행동 50개, 성공 판정은 행동 5개마다.
- `rollout_long`, `efficiency` 는 두 모델 모두에 대해 잰다 (rollout 토큰 수는 코드에서 읽는다).

공통 프로토콜 (통일 조건, planner arm, 효율 측정, 장기 rollout, 통계 보고) 은 [공통 명세](../../notes/specs/exp028_041_program_spec.md) 4-5절을 따른다. 값은 이 폴더의 `config.yaml` 이 정한다.

## 성공 기준

- 판정 없음 (`criteria: {}`). 모든 단계가 끝나면 결과 표만 쓴다.

기준이 되는 결과가 없거나 실패했으면, 평가 쌍 / 초기 상태 / 데이터 / planner 설정이 다르면, 스모크 실행이면 `not_evaluable` 이다. 기준은 결과를 본 뒤에 바꾸지 않는다.

## 학습 비용 절감 옵션 (구현됨, 기본값 = 공개본 동작, 모두 꺼짐)

`config.yaml` 의 `dinowm.train` 에 있고, 쓴 값은 `train.json` 의 `options`, `modifications`, `feature_cache` 에 기록된다.

- `has_decoder: false`: decoder 와 그 손실 / optimizer 를 끈다 (`has_decoder`, `model.train_decoder` 둘 다 false).
- `feature_cache`: frozen DINOv2 특징을 한 번 계산해 재사용한다 (`lehami/dino_feature_cache.py`). `mixed_precision` 과 함께 쓸 수 없다. 저장 크기 추정은 [CHANGES.md](CHANGES.md).
- `mixed_precision: bf16 | fp16`: accelerate 혼합정밀.
- `max_optimizer_steps`, `checkpoint_fractions`: 학습 상한과 예산 비율별 체크포인트 (`model_step<N>.pth`).
- 동등성 (decoder 제거, 캐시, 혼합정밀) 은 검증하지 않았다. 캐시는 합성 CPU 시험에서 predictor 입력이 같음만 확인했다. 비용 절감이나 공정성은 주장하지 않는다.

## 의존성과 실행 상태

- 필요한 파일: 031 의 `selected_planner.json` (`tuned` arm), `$DINO_CKPT/outputs/pusht/{hydra.yaml, checkpoints/model_latest.pth}`, `$DATASET_DIR/pusht_noise`, `$DINO_WORK/frame_cache/pusht_noise`. 쌍 파일은 `pairs` 단계가 만든다 (아래). 024 의 `baseline.json` 은 `--reuse-024-baseline` 일 때만 필요하다. 없으면 그 단계는 `waiting` 으로 기록되고 종료 코드 2 로 끝난다. 같은 명령을 다시 실행하면 끝난 단계는 건너뛴다.
- 2026-12-05: 024 의 출력과 이전 pod 의 파일 (env, 데이터, 공개 체크포인트, 프레임 캐시) 은 어디에도 없다 (사용자 확인). 새 pod 는 `pod_setup.sh` 로 준비한다 (실행한 적 없음). 로컬에는 031 의 출력과 `$DINO_CKPT` 도 없다. 로컬에서 한 점검은 [CHANGES.md](CHANGES.md) 에 있다.
- 본 실행 전에 스모크의 단계별 시간으로 비용을 외삽해 보고하고 승인을 받는다. 비용은 아직 측정하지 않았다.

## 2 GPU 학습 (선택)

`dinowm.train.num_gpus: 1` (기본, 단일 프로세스) 또는 `run.py --gpus 1,2`: `train` 단계만 `accelerate launch` 로 N 프로세스 data parallel. 전체 배치는 그대로이고 프로세스당 `batch / N` (N 이 약수가 아니면 거부, 조용히 바꾸지 않음). `train.json` 에 `num_processes`, `gpu_batch_size`, `effective_batch_size`. `num_workers` 는 프로세스당이라 CPU / RAM 이 N 배 든다. 자세한 것과 확인한 것 / 못 한 것은 [CHANGES.md](CHANGES.md) "다중 GPU". 실제 Trainer 로는 GPU 에서 처음 돌아간다. pod 에서 P2P 켠 채로 2 GPU 가 멈춘 적이 있어 `nccl_p2p_disable` (기본 true, `NCCL_P2P_DISABLE=1`) 과 진전이 없으면 launch 를 죽이는 watchdog (`watchdog_start_seconds` 1800, `watchdog_step_seconds` 3600, 종료 코드 124) 가 기본으로 켜져 있다.

## 쌍 파일 (다른 실험이 읽는 인터페이스)

`pairs` 단계가 thread0 의 `PlanWorkspace` 방식 (planning seed, 검증 궤적, `goal_source: dset`) 으로 한 번만 만든다. 있으면 다시 만들지 않는다. 경로는 config 로 바꿀 수 있다.
- 평가 쌍: `experiments/028_b1_dinowm_pusht/outputs/pusht/plan_pairs.pkl` (seed 99, 50쌍, goal_H 5). 탐색 쌍: `.../outputs/pusht/search_pairs.pkl` (seed 100, 20쌍).
- 형식: thread0 `plan_targets.pkl` (pickle 된 dict; 픽스처에서 확인한 shape, n = 쌍 수). `obs_0`, `obs_g`: dict `visual` [n, 1, 224, 224, 3], `proprio` [n, 1, 4]; `state_0`, `state_g`: ndarray [n, 7]; `gt_actions`: Tensor [n, goal_H, 10]; `goal_H`: int. 읽는 쪽은 `goal_source: file`, `goal_file_path: <경로>` 로 thread0 `PlanWorkspace` 에 넘긴다 (024 의 `plan.pairs_file`).
- 출처 기록: `<파일>.meta.json` (seed, n_evals, goal_H, commit / dirty, 검증 궤적 수 / 길이 해시), 실행 결과 `outputs/pusht/pairs.json` 의 sha256. 쌍 파일을 쓰는 실험은 sha256 을 결과에 기록해야 한다.

## 실행 방법

환경만 준비할 때는 [028–042 환경 안내](../environment_028_042/README.md)를 따른다. `pod_setup.sh`는 전용 새 pod용이며 환경 설치 외에 apt, 데이터 다운로드·압축 해제, GPU 검증, 캐시 생성과 `~/.bashrc` 수정을 할 수 있다. 공용 서버의 환경만 준비하기 위해 실행하지 않는다.

저장소 루트에서, `thread0` 환경 안에서 실행한다.

```bash
source thread0/repro/env.sh  # source 전에 DINO_ENV를 원하는 prefix로 지정; PATH를 변경한다
python experiments/028_b1_dinowm_pusht/run.py --selftest        # CPU, 실제 데이터 없이
python experiments/028_b1_dinowm_pusht/run.py --check           # 경로, 패키지, 의존 파일, 업로드 대상
python experiments/028_b1_dinowm_pusht/run.py --smoke --gpu 0   # 모든 단계를 아주 작게 -> results_smoke.json
python experiments/028_b1_dinowm_pusht/run.py --smoke --gpus 1,2 # 같은 스모크, train 만 2 GPU (스모크 배치 4 -> GPU 당 2)
python experiments/028_b1_dinowm_pusht/run.py --gpu 0           # 본 실행 (approved: true 필요) -> results.json
```

## 이 실험으로 주장할 수 있는 것과 없는 것

- 주장할 수 있는 것: 같은 데이터, 같은 인코더, 같은 평가 쌍, 같은 planner 설정에서 잰 DINO-WM 의 Push-T 성공률, 계획 시간, 장기 rollout 오차.
- DINO-WM 의 학습 seed 는 1개다. DINO-WM 쪽에는 seed 간 표준편차가 없다.
- vision-only DINO-WM 은 우리가 학습한 것이고 저자의 값이 아니다. 저자 논문의 수치와 같다고 주장할 수 없다.

## 확인 필요

- DINO-WM 학습 비용 (공개본 설정 그대로). 스모크로 재서 보고한다. 비용이 크면 epoch 수나 seed 수를 사용자가 정한다.
- `thread0` 에서 proprio 를 빼는 방법 (`conf/proprio_encoder/dummy.yaml` 등) 은 experimenter 가 코드로 확인해 `CHANGES.md` 에 적는다.
- `tuned` 설정은 LeHami 로 고른 것이라 DINO-WM 에 불리할 수 있다. 그래서 `default` arm 을 함께 보고한다.
