# 실험 설명: 026_lehami_cloth_size
- 상태 (2026-12-06): 코드와 설정, CPU selftest 만 완료. GPU/RunPod 실행 없음, 결과 없음 (이 문서의 어떤 수치도 결과가 아니다). 사용자 요청 2026-12-06 ("queue 026 with tf32 and save qualitative results for it") 으로 추가한 것: (1) config `precision: tf32` (모든 stage 의 프로세스에서 TF32 matmul/cudnn, 모델 생성 전에 설정, 각 stage json 과 provenance 에 기록; 키가 없으면 이전 동작), `amp: true` 는 그대로; (2) stage `qualitative` (probe 뒤, 판정과 무관); (3) 이 pod (A100 x4) 용 실행: seed 별 `--unit` 프로세스를 GPU 별로, `pod_026.sh` 는 스모크까지만. 가설, 기준, 문턱, seed, 데이터 규칙, 학습 길이는 바꾸지 않았다.
- 검증할 가설: H026, notes/hypotheses.md "## 후보 V: LeHami rollout 의 천 크기 보존" (사용자 선택 2026-12-05, 가설 확인 2026-12-05 은 메인 세션 전달). 가설, 문턱, 사용자 선택은 바꾸지 않았다.
- 질문: 같은 천 크기 (mid4: a060, a080, a125, a160) 로 학습한 LeHami 와 DINO-WM 중, t=0 한 장에서 시작한 open-loop rollout 이 길어질 때 천 크기를 선형으로 더 잘 유지하는 쪽은 어느 쪽인가.

## 방법
- 데이터: cloth-sim (ACWM-Phys 형식, `<split>/episode_%05d.mp4` 512x512 65 프레임, `metadata.pt` actions (64, 8)). 분할 `{a026,a040,a060,a080,ind,a125,a160,a200,a248}_{train,test}`. 위치 `$DATASET_DIR/cloth_sim` (HF `hanbin5/cloth-sim`, Drive `dino-wm-videos/[data]/[cloth-sim] cloth_move`).
- LeHami 학습 (`lehami/cloth_experiment.py` stage `train`, seed 0/1/2): mid4 의 4 크기 각 950 episode, frameskip 5 (행동 5개 x 6 차원 = 30 차원 / step), history 2 + rollout_horizon 4 = 6 프레임 창, 모델/lr/loss 는 024 와 같다 (`config.yaml` model, train). proprio 미사용. 프레임은 224x224 uint8 캐시 (아래). 검증 = 같은 4 분할에서 DINO-WM 이 학습하지 않은 episode (번호 % 40 == 19, 크기당 50, 계 200).
- 학습량: 기본 = DINO-WM mid4 와 같은 61,875 optimizer step, batch 24 (체크포인트 README: 15 epoch x 4,125 step). 설정은 `train.total_steps` (= `steps_per_epoch` 의 배수) 한 값이고, 스모크가 `projected_full_train_seconds` (마지막 epoch 의 초/step x `reference_total_steps`) 를 기록한다. 사용자가 `total_steps` 만 바꾸면 된다. LeHami 의 lr (3e-4), optimizer (AdamW, cosine), 모델 크기는 DINO-WM 과 같지 않다 (해석 제한 3).
- DINO-WM: `model_weights/dino-wm-cloth-size/outputs/train_cloth_sim_h1f5_mid4_s{0,1,2}` epoch 15 (같은 seed 번호끼리 짝). 코드는 thread0 의 `hanbin5/ood-pull` 브랜치 (pod_026.sh 가 별도 worktree `$DINO_WORK/ood_pull_src` 로 받는다; thread0 의 체크아웃은 건드리지 않는다).
- rollout (두 모델 모두 같은 행, 같은 프레임 0, 같은 실제 행동): 프레임 0 한 장 -> step 0 상태, 실제 행동 12 chunk 로 step 1..12.
  - LeHami: 프레임 0 한 장에서 추출한 (Z_K, Z_V) (한 장이라 Z_K 는 움직임 정보가 없다, `static_init` 과 planner 의 시작과 같다) -> `model.rollout`. 특징 = [Z_V 토큰 평균 | Z_K 토큰 평균] (128 + 128 = 256 차원), step 0 은 추출된 상태.
  - DINO-WM: experiments/002 `model_io.rollout` 과 같은 되먹임 (num_hist 1, 예측 latent 의 action 부분을 실제 행동 임베딩으로 교체, step 12 에서는 교체 안 함), 특징 = z 의 앞 384 차원, fp16 캐스트 뒤 float32 패치 평균 (022/006 풀링), step 0 = 인코딩된 프레임 0. selftest 가 stub 모델로 002 `model_io.rollout` 과 일치를 확인한다.
- probe (002 / 022 / 006 프로토콜, `lehami/cloth_probe.py`; 002 의 `exp002.directions.ridge_fit` 을 import 해서 쓴다, 복사하지 않음):
  - 라벨 = 에피소드 크기의 log 명목 면적비 (002 의 primary target `log_nominal_area_ratio`; 면적비는 002 config 와 같고 `--check` 가 비교한다). 에피소드당 한 샘플.
  - 행 순서와 구성: probe 학습 행 먼저, 그 뒤 test 행. 아래 "probe 선택" 참조.
  - ridge (표준화 X, alpha {0.1 .. 10000} 을 학습 행 안의 episode-grouped 3-fold CV 로 선택), probe seed 0..4 (폴드 시드), step 마다 (모델, step 칸) 재학습 (`retrained`). 칸의 수치 = probe seed 평균 R2 (R2 = 1 - SSE/SST, test 행의 role 마스크 위에서).
  - role: `unseen` (학습 안 한 크기: ind, a026, a040, a200, a248), `trained` (a060, a080, a125, a160), `all`. 판정에 쓰는 것은 `unseen` (022 보고서의 대표 수치 role). 세 role 모두 저장한다. MAE, 공통 라벨 분산 R2 (`r2c`), 레벨별 예측 평균, probe seed 별 R2, 선택된 alpha 도 저장 (022 와 같은 항목).
  - 전제 대조: 같은 probe 를 학습 행 라벨을 학습 행끼리 섞어 (`RandomState(1000 + probe seed)`) 다시 적합한 R2 (`perm_r2_*`), 같은 test 행에 적용. step 마다 계산하고 판정에는 step 0 만 쓴다.
- 판정 (`lehami/verdict.py` `judge_paired`, 규칙 `paired_difference`, 허용차 1e-9; config `criteria`):
  - 전제: 학습 seed 3개 x 두 모델 모두에서 step 0 의 `r2_unseen - perm_r2_unseen >= 0.10`. 하나라도 미달, 수치 없음/NaN, 스모크면 `not_evaluable`.
  - 본 판정: 학습 seed 0/1/2 각각 `r2_unseen(LeHami, step 12) - r2_unseen(DINO-WM, step 12) >= 0.10` (같은 seed 번호끼리). 3/3 이면 `criterion_met`, 하나라도 미달이면 `criterion_not_met`. 필요한 단계가 실패했거나 없으면 `not_evaluable`. step 1..11 곡선은 판정 없이 `results.json` 의 `curves` 에 둔다 (모델별, seed 별, seed 평균과 표본 SD).

## probe 선택 (결과 전에 고정, 2026-12-05 실험자)
- probe 학습 행 = mid4 의 4 크기, 크기당 `*_train` 의 mid4 선택 목록 (아래) 의 처음 225 episode, 계 900 행. 이유: 002/022 의 probe 학습 행은 "조건의 학습 크기 각 N 개, metadata 순서 앞 N 개" 이고 (022 는 a060/ind/a160 x 300 = 900 행을 두 조건 모두에 썼다), 가장 가까운 대응은 "mid4 학습 크기 x 같은 행 수 합계 900" 이다. 행 수 900 을 022 와 맞췄다.
- test 행 = 9 크기 `*_test` 의 처음 100 episode, 계 900 행 (002/022 와 같음). role 은 mid4 기준으로 다시 정해진다: trained = a060, a080, a125, a160, interp = ind (학습 범위 안, 학습 안 한 크기, 002 에서는 a080/a125 였다), extrap = a026, a040, a200, a248. 그래서 `unseen` 은 5 크기 (002/022 는 6 크기) 이고 002/022 와 직접 비교할 수 없다.
- 한계 (022 와 같음): probe 학습 행은 두 모델의 학습 episode 와 겹친다 (mid4 선택 목록에서 뽑았으므로). 겹침 없는 대안 (선택 목록 밖 episode) 은 쓰지 않았다.
- 모든 모델이 같은 캐시 프레임을 읽는다. 002/022 의 프레임도 224x224 uint8 이었다.

## DINO-WM mid4 episode 목록 (확정, 코드로 재현)
- 출처: thread0 브랜치 `hanbin5/ood-pull` (읽기 전용 fetch). `ood_pull/results/lab/cloth_mid4_seeds03/run_train.sh`, `cloth_mid4_longer/run_train.sh`, `cloth_multisize/run_stage1.sh` 가 같은 명령을 쓴다: `repro/colab/predictor_multi.py ... --tag mid4 --extra_split a060_train,a080_train,a125_train,a160_train --extra_train all:mod40=0.1.2.....18 --base_train none`. 선택 규칙 `pick` (`repro/colab/predictor_long.py`): 파일 이름에서 `episode` 뒤 첫 숫자열을 episode 번호로 읽어, 번호 % 40 가 {0, ..., 18} 이면 학습에 쓴다. 분할당 2,000 중 950 (19/40), 4 분할 3,800. 체크포인트 README 의 "a060, a080, a125, a160: 950 each (3,800)" 와 같다.
- 검증/통계: `--base_train none` 이라 ind_train 의 episode 는 학습에 안 쓰고, 검증 집합과 action 통계는 ind_train 기준 (README: 200 held-out 1.00x episode 로 검증, 1.00x 학습 분할 전체의 통계로 정규화). LeHami 는 같은 행동 통계 (ind_train 2,000 episode 전체, 6 차원, `std + 1e-6`) 로 정규화한다. 검증 episode 는 위 200 개를 재현하지 않고 학습 크기의 미사용 episode 를 쓴다 (`select_episodes` 의 잔여 19 번).
- 코드 일치 검증: `lehami/cloth_data.py` 의 `select_episodes` 는 selftest 에서 predictor_long.py 의 `pick` 을 그대로 옮긴 함수와 비교된다 (2,000 개 합성 이름 + 로컬에 있는 실제 `a060_train`, `a160_train` metadata: 각 950, 목록 일치). `a080_train`, `a125_train` 의 실제 metadata 는 로컬에 없어서 (Drive 에서 받지 않았다) 이 두 분할은 같은 규칙의 합성 확인뿐이다. `Plan` 은 학습 크기마다 선택 수가 950 이 아니면 중단한다 (`select.expected_per_level`).
- 다 확인하지 못한 것: 학습 episode 의 순서/섞임은 같지 않다 (DINO-WM 은 토큰을 한 번 계산해 batch 를 자기 generator 로 뽑는다). 목록은 같고 순서와 batch 구성은 같지 않다.

## 프레임 캐시 (속도만)
- CPU 디코드가 병목 (pod 13.6 core). `python -m lehami.cloth_cache --config experiments/026_lehami_cloth_size/config.yaml` 이 필요한 episode 만 (학습 4 분할의 선택 + 검증 잔여 19 번 = 크기당 1,000, test 9 분할 각 100, 계 4,900) 디코드해서 224x224 uint8 로 `$DINO_WORK/frame_cache/cloth_sim/<split>/ep_<번호>.zfr` 에 둔다 (`lehami/frame_cache.py` 의 프레임별 zlib 컨테이너, 이어서 실행 가능). 크기 변환 = 프레임/255 를 bilinear antialias 로 224 정사각형, 반올림 uint8 (thread0 `default_transform` 의 Resize(224) 와 같은 연산; CenterCrop 은 정사각형이라 무동작). `--verify N` 이 pod 에서 torchvision 경로와 비교한다 (허용 최대 차 1 레벨). 읽을 때 [-1, 1] 로 정규화.
- 이 캐시는 uint8 반올림 (최대 1/255) 이 있다. thread0 의 float 경로와 비트 동일하지 않다 (024 의 PushT 캐시는 비트 동일이었다). 두 모델이 같은 캐시를 읽으므로 모델 간 비교에는 영향 없음 (추정).

## 성공 기준
- 위 판정. 전제 통과 + 3 seed 모두 step 12 의 `r2_unseen` 차이 >= 0.10 이면 `criterion_met`.

## Run on the A100 pod (4x A100 80 GB, repo /workspace/mylab; 2026-12-06)
- 환경: `source /workspace/dinowm/pod_env.sh` (DATASET_DIR, DINO_TRAIN, DINO_WORK, DINO_ENV; DINOWM_SRC 는 비어 있어도 된다, 스크립트가 `$DINO_WORK/ood_pull_src` 로 정한다).
- (a) setup + smoke (GPU 없이 가능한 부분은 `STOP_AFTER=cache` 로 먼저): `cd /workspace/mylab && STOP_AFTER=cache bash experiments/026_lehami_cloth_size/pod_026.sh` -> (GPU 가 비면) `CUDA_VISIBLE_DEVICES=<g> bash experiments/026_lehami_cloth_size/pod_026.sh` (다운로드/캐시는 이어서 건너뜀, 이어서 `--check`, `--smoke`; 스모크 뒤 멈춘다, 본 실행은 시작하지 않는다). 환경 변수: `EXP026_CACHE_WORKERS` (기본 8), `EXP026_SMOKE_WORKERS` (4), `WAIT_FOR_025` (기본 0), `STOP_AFTER=ckpts|cache|check|smoke`. 단계마다 3회 재시도, 종료 코드 0/1/3/4/5/10/11 (머리말), 로그 `pod_026.log`.
- (b) seed S 학습 (GPU g): `cd /workspace/mylab && source /workspace/dinowm/pod_env.sh && export DINOWM_SRC=${DINOWM_SRC:-$DINO_WORK/ood_pull_src} && CUDA_VISIBLE_DEVICES=g CLOTH_NUM_WORKERS=12 $DINO_ENV/bin/python experiments/026_lehami_cloth_size/run.py --unit S train >> experiments/026_lehami_cloth_size/train_sS.log 2>&1`. `--unit S train` = `train` stage 한 개를 이 프로세스에서 (stage 서브프로세스는 만들지 않음); `train/last.pt` 에서 이어가므로 중단되면 같은 명령을 다시 실행한다. 끝나면 `outputs/sS/train.json`. `CLOTH_NUM_WORKERS` 는 `train.num_workers` (12) 를 덮어쓰고 train.json 의 `num_workers` 에 기록된다 (CPU 상한 때문에 16 이하로). 세 seed 는 서로 다른 GPU 에서 동시에 돌려도 된다 (seed 별 폴더 `outputs/s<S>/` 만 쓴다).
- (c) 나머지 stage: `cd /workspace/mylab && source /workspace/dinowm/pod_env.sh && export DINOWM_SRC=${DINOWM_SRC:-$DINO_WORK/ood_pull_src} && CUDA_VISIBLE_DEVICES=g $DINO_ENV/bin/python experiments/026_lehami_cloth_size/run.py` (인자 없음 = 본 실행, `approved: true`). 끝난 단위 (stage json 이 있는 것) 는 건너뛰므로, 세 `train.json` 이 있으면 extract_lehami, extract_dinowm, probe, qualitative 만 seed 0, 1, 2 순서로 돌고, `results.json` 과 판정을 쓰고 `gdrive_rw:exp026_work/` 로 올린다. 학습이 안 끝난 seed 가 있으면 이 호출이 그 학습을 이어서 한다.
- 스모크 단위 한 개만: `... run.py --smoke --unit 0 qualitative` 등 (`--smoke` 는 `outputs_smoke/`).

## qualitative stage (사용자 요청 2026-12-06; 판정과 무관)
- 위치: `outputs/qualitative/` (seed 별은 `s<seed>/`), 끝난 표시는 `outputs/s<seed>/qualitative.json`. 선행: 해당 seed 의 train, extract_lehami, extract_dinowm, probe 가 끝나 있어야 한다.
- 부분집합 규칙 (config `qualitative`): 9 크기 각각 test episode 의 앞 `per_level` (2) 개 (episode 번호 순) = 18 episode, 같은 episode 를 모든 seed 와 두 모델이 쓴다.
- `episodes/<level>_<number>_real.png`: 실제 프레임 rollout step 0..12 (영상 프레임 5 x step) 가로 띠 (13 프레임, 224 px).
- `s<seed>/area_ratio_per_episode.png`: episode 별 두 모델의 예측 면적비 (step 0..12) 와 실제 면적비; `s<seed>/area_ratio_by_level.png`: step 0, 4, 8, 12 에서 크기별 예측 면적비 평균 (+-1 SD, test 100 episode) 대 실제; 수치는 `s<seed>/predictions.json`. 예측 = probe stage 와 같은 코드 (`cloth_probe.fit_predict`), 같은 행, 같은 features 파일로 ridge 를 다시 적합한 값 (probe stage 는 적합 결과를 저장하지 않는다), probe seed = config `qualitative.probe_seeds` ([0], probe stage 의 seed 0), 예측 면적비 = exp(예측 log 면적). `qualitative.json` 의 `probe_refit.check_vs_probe_json` 에 probe.json 의 `r2_unseen_probe_seeds` 와의 최대 차이와 alpha 일치 여부가 기록된다.
- `s<seed>/loss_curves.png`: LeHami 학습/검증 loss (`train/metrics.jsonl`, epoch 별, 지표마다 한 패널).
- `s<seed>/rollout_latents.npz`: LeHami `lehami_z_k` / `lehami_z_v` (episode, step 0..12, token, dim; step 0 = 추출된 상태), DINO-WM `dinowm_visual_z` (episode, step 0..12, patch, 384, float16), episode 식별자.
- `s<seed>/dinowm_decoded/<level>_<number>.png`: DINO-WM 체크포인트에 decoder 가 있을 때만 (위 줄 실제, 아래 줄 decoder 출력). decoder 가 없으면 건너뛰고 이유가 `qualitative.json` 의 `skipped` 에 기록된다. decoder 가 학습된 것인지는 코드가 확인하지 않는다; 단계별 픽셀 MSE (`dinowm_decoded.mse_to_real_by_step_0_1_scale`) 가 같이 기록된다. LeHami 는 decoder 가 없다 (latent 만 저장).
- 그림의 수치는 이 실행의 출력 (features, probe.json, metrics.jsonl, 체크포인트) 에서만 온다. 정성적 자료이며 판정, 주장에 쓰지 않는다 (사용 전 리뷰 필요).

## 실행 방법
- 로컬 selftest (CPU, conda `lab07`): `~/miniconda3/envs/lab07/bin/python experiments/026_lehami_cloth_size/run.py --selftest`
- (이전 pod 기록, 참고용) pod (L40S 48 GB, 125 GB RAM, 여유 디스크 약 249 GB; `DINO_ENV=/workspace/dinowm/envs/dino_wm`, `DINO_WORK=/root/exp024/dinowm`, 저장소 `/root/exp024/mylab`): `cd /root/exp024/mylab && bash experiments/026_lehami_cloth_size/pod_026.sh`. 순서: 데이터와 체크포인트 rclone 내려받기 -> ood-pull 코드 -> 025 가 끝날 때까지 대기 (`WAIT_FOR_025=0` 으로 끔) -> 캐시 생성과 검증 -> `--check` -> `--smoke` -> (스모크 종료 코드 0 이면) 본 실행. 단계마다 최대 3회. 로그 `experiments/026_lehami_cloth_size/pod_026.log`. 종료 코드는 스크립트 머리말.
- 수동: `python experiments/026_lehami_cloth_size/run.py --check | --smoke | (본 실행)`; 단계 단위 `--stages train extract_lehami extract_dinowm probe qualitative`, `--force`, `--no_upload`. 필요한 환경 변수: `source thread0/repro/env.sh` 의 값과 `DINOWM_SRC` (ood-pull worktree).
- 산출: `experiments/026_lehami_cloth_size/outputs/` (git 에 없음; `s<seed>/{train.json, extract_lehami.json, extract_dinowm.json, probe.json, qualitative.json, features_*.npz, train/last.pt}`, `qualitative/`, `logs/`, `plan.json`, `results.json`), 끝에 `gdrive_rw:exp026_work/<name>` 로 업로드 (스모크 `<name>_smoke`). 요약본이 이 폴더의 `results.json` (스모크 `results_smoke.json`) 로 복사된다.
- 재개: 같은 명령을 다시 실행하면 끝난 단계는 건너뛰고, 학습은 `train/last.pt` 에서 이어간다 (총 step 수가 같아야 한다).

## 내려받는 데이터 크기 (추정, `rclone size` 로 일부만 측정)
- 학습 4 분할 전체 (mp4 8,000 개; 선택 episode 만 받지 않고 분할째 받는다) 약 0.73 GiB: a080_train 160 MiB, a125_train 197 MiB (Drive `rclone size` 측정), a060_train 146 MB, a160_train 229 MB (로컬 폴더 `du`). test 9 분할 합 약 88 MB (로컬 `du`), ind_train metadata 5 MB, DINO-WM 체크포인트 3 x 122 MB (model_15.pth + hydra.yaml) 약 0.37 GB. 합계 약 1.2 GB. 프레임 캐시: 4,900 episode x 65 프레임 x 224x224x3 = 약 48 GB 원본, zlib level 1 압축 후 크기는 측정 전 (추정 상 수 GB 에서 수십 GB; 디스크 여유 249 GB 안).

## 이 실험으로 내가 주장하려는 것
- 같은 mid4 학습 크기, 같은 seed 번호의 LeHami 와 DINO-WM 에 대해, t=0 한 장에서 시작한 12 step open-loop rollout 의 pooled latent 에서 천 크기를 선형 ridge 로 읽은 R2 (학습하지 않은 크기, step 12) 의 차이와 step 0..12 의 곡선. 선형으로 읽히는 정도의 차이일 뿐이다.
- 주장하지 않는 것 (가설 해석 제한): seed 3개로 유의성 없음; 특징 차원과 구조 (256 대 384, 토큰 pooling 대 패치 평균) 가 달라 probe 용량이 다르다 (정보량 차이 아님); 학습량/optimizer/학습 코드가 다르다; 효과가 있어도 leapfrog 구조나 Z_K 가 원인이라는 주장 불가 (구조를 뺀 대조 없음); planning 성공은 재지 않는다. 추가로: probe 학습 행이 학습 episode 와 겹친다; LeHami 의 Z_K 는 step 0 에서 프레임 정보가 없다 (입력 한 장).

## 해결하지 못한 것 / 확인 필요
- 로컬에서 실제 mp4 디코드, 실제 DINOv2 인코더, 실제 DINO-WM 체크포인트 로드 (hydra, `ood-pull` 모델 코드) 는 돌려보지 못했다 (decord, torchvision, hydra, einops 가 로컬 env 에 없고 GPU/pod 금지). 이 경로는 stub 으로만 검증했다. pod 의 `--check`/`--smoke` 가 첫 실제 확인이다.
- DINO-WM 쪽 패치 수/차원 가정 (z 의 앞 384 차원이 visual, 패치 196) 은 002/022 의 `model_io` 를 따른 것이다. 체크포인트 README 와 `hydra.yaml` 로 pod 에서 확인한다.
- 검증 episode 가 DINO-WM 과 다르다 (위).
