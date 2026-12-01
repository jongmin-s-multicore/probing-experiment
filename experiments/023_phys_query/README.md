# 023 phys_query: frame-0 학습 질의 조건화 ("Know what you are dealing with")

상태: 코드 작성과 CPU selftest 까지 (승인 범위). **GPU 스모크와 본 실행은 사람 승인 전이다.** `config.yaml` 은 `pilot: true`, `approved.gpu_smoke: false`, `approved.gpu_main: false` 이고, `run.py` 는 이 플래그가 true 가 아니면 cache / train / evaluate 를 종료 코드 4 로 거부한다. 결과 없음.
설계: [notes/specs/phys_query_design.md](../../notes/specs/phys_query_design.md) (모든 선택은 사용자 위임으로 메인 세션이 고정, 2026-12-01). 가설: [notes/hypotheses.md](../../notes/hypotheses.md) "후보 S" (H023-a / b / c / e1). 구현 선택 중 설계 문서가 고정하지 않은 것은 [CHANGES.md](CHANGES.md) 에 "확인 필요" 로 모았다.

## 검증할 가설
- **H023-a (주)**: 002 (b) 체크포인트를 같은 조건으로 3 epoch (5,571 step) 미세조정할 때, 프레임 0 의 동결 DINOv2 패치 토큰을 학습 질의 4개로 cross-attention 한 z_phys 를 proprio 슬롯에 더하면 (arm Q), 추가 학습만 한 arm (N-ft) 보다 E12 가 5% 이상 낮다 (r_Q <= -0.05, seed 3/3, 합친 95% 군집 부트스트랩 CI 상한 < 0).
- **H023-b (사용 확인, a 성립 시만)**: 시험 때 z_phys 를 다른 레벨 에피소드의 것으로 바꾸면 이득의 절반 이상이 사라지고 (seed 3/3, 증가분 CI 하한 > 0), 같은 레벨 다른 에피소드의 것으로 바꿀 때의 증가는 레벨 간 교체 증가의 절반 미만.
- **H023-c (부)**: 질의가 천 마스크 패치만 보는 Q-obj 가 Q 보다 상대 차로 0.02 이상 낮다 (seed 3/3, CI 상한 < 0).
- **H023-e1 (부)**: H023-a 와 같은 규칙을 E1 (k=1) 에 적용.
- 크기 라벨, 박스 라벨은 쓰지 않는다. 학습 신호는 predictor 의 다음 z 손실 뿐.

## 방법
- 기준 모델: 002 (b) `exp002_multi_60_ind_160_s{0,1,2}` 의 `model_latest` (인코더 동결 DINOv2, predictor, action / proprio 인코더). arm 3개 x 학습 seed 3개 = 9 run. 세 arm 은 같은 base 체크포인트, 같은 slice 순서 (seed 별), 같은 step 수, 같은 lr.
- **N-ft**: proprio 입력 0 그대로 추가 학습. **Q**: `PhysQuery` (K=4 질의, d=384, 학습 2D 위치 임베딩 14x14 를 key 에 더함, cross-attention 1층 4 head, 질의 평균, MLP, z_phys 16 차원) -> `Linear(16 -> 10)` (가중치와 편향 모두 0 초기화) 출력을 **모든 프레임의** proprio 임베딩 (`proprio_encoder(0)`) 에 더한다. **Q-obj**: 같지만 프레임 0 의 HSV 천 마스크 (002 `masks.cloth_mask`) 덮임 비율 >= 0.25 인 패치만 attention (그 밖은 -inf; 마스크가 비면 전 패치 + 개수 기록).
- 학습 (`finetune.py`, 자체 루프): 학습 900 에피소드 (002 (b) manifest, 0.9/0.1 분할 seed 42 의 학습 부분 810) 의 slice (t, t+5) 를 LazyTrajSlicerDataset 과 같은 규칙으로 만들고, batch 24, 5,571 step. 손실 = `VWorldModel.forward` 의 z_loss (visual + proprio 차원, concat_dim 1, 대상 detach). 디코더 미사용. predictor AdamW lr 5e-5, action_encoder / proprio_encoder lr 5e-4 (002 와 같음), 질의 모듈 AdamW lr 1e-4 wd 0.01. 모든 slice 마다 그 에피소드의 프레임 0 토큰을 질의 입력으로 함께 준다. 인코더 토큰은 학습 전에 한 번 캐시한다 (fp16 memmap, 학습 에피소드의 모든 원시 프레임; 캐시 대 live `encode_obs` 상대 차 < 1e-3 점검). 500 step 마다 체크포인트 (재개 지원).
- 평가 (`evalcore.py`, `stages.py evaluate`): test 9 레벨 x 100 에피소드 (018 eval_rows 와 같은 행), 프레임 0 에서 12 step open-loop, 매 step proprio 슬롯을 arm 의 고정 임베딩으로 다시 쓴다 (z_phys 는 실제 프레임 0 에서 한 번만 계산). E_k = ||z^_k - z_k||^2 / ||z_0 - z_k||^2 (visual 384 차원만, 018 `e_curve`), 에피소드별 E1..E12 저장. 모드: main (모든 arm), swap_cross_level (seed 18001 레벨 derangement, 받는 레벨의 같은 순번 에피소드), swap_within_level (같은 레벨 순환 이동 1), fixed_train_mean (학습 부분 에피소드 z_phys 평균) (Q, Q-obj). 기술용: z_phys (16 차원) 와 프레임 0 평균 패치 토큰 (384 차원) 에서 log 명목 면적비를 leave-one-level-out ridge 로 판독.
- 판정 (`verdict.py`): 에피소드 군집 부트스트랩 2,000회 (seed 20231201, 레벨 층화, 모든 arm / seed / mode 에 같은 재표본), 9 레벨 같은 가중. 기계 라벨만 출력하고 `interpretation: null`.

## 성공 기준 (결과 전 고정, config `criteria`)
설계 문서 4절 그대로: a: r_Q <= -0.05 (seed 3/3) 그리고 합친 r_Q CI 상한 < 0. b (a 성립 시만): 레벨 간 교체 증가 >= 0.5 x 이득 (seed 3/3), 증가분 CI 하한 > 0, 레벨 내 교체 증가 < 0.5 x 레벨 간 증가. c: r_Q-obj - r_Q <= -0.02 (seed 3/3), CI 상한 < 0. e1: a 규칙을 E1 에. 반증 라벨: `a_not_met`, `a_met_b_not_met`, `a_met_b_met` (문구 해석은 사람이 한다).

## 실행 방법
환경: `conda activate lab07` 후 (또는 `conda run -n lab07 --no-capture-output python run.py ...`). 본 저장소의 lab07 에는 hydra / torchvision / einops / cv2 / decord 가 없으므로 GPU 단계는 Colab 에서 한다 (`colab/`).
```
python run.py check                       # 설정 일치, 브랜치 코드 가정 (CPU)
python run.py selftest                    # CPU, 토이 모델
# --- 아래는 사람 승인과 config approved 플래그 true 이후에만 (아니면 종료 코드 4) ---
python run.py manifest                    # 학습 / 평가 manifest (CPU, 데이터 필요)
python run.py cache --kind train --smoke --seed 0 ; python run.py cache --kind eval --smoke --seed 0
python run.py train --arm Q --seed 0 --smoke ; python run.py evaluate --arm Q --seed 0 --smoke ; python run.py aggregate --smoke
# 본 실행: --smoke 없이 cache --kind train / eval, 그리고 arm {N-ft,Q,Q-obj} x seed {0,1,2} 의 train, evaluate, 마지막에 aggregate -> results.json
```
환경 변수: `EXP023_DATA`, `DINO_TRAIN` (002 체크포인트), `EXP023_TRAIN`, `EXP023_CACHE`, `ACWM_PHYS_SRC`, `DINO_WORK`. Colab 스모크: `colab/colab_cli_smoke.py` 머리말 (실행한 적 없음).

## 비용 추정 (실측 없음, 설계 문서 5.3 의 2-5 GPU 시간을 코드 기준으로 다시 본 값; 추정)
- 스모크 (L4): 세션 설치 약 10-15 분 (venv, 브랜치 checkout, 입력 압축 해제), 캐시 (학습 48 에피소드 x 65 프레임 + test 27 x 13 프레임) 약 2-3 분, 3 arm x 50 step 약 1-2 분, 평가 3 에피소드/레벨 1-2 분. 합계 약 20-30 분, 약 0.6-1.0 CU (022 스모크 1.08 CU 를 기준으로 한 추정).
- 본 실행 (L4): 학습 캐시 (810 에피소드 x 약 65 프레임, 영상 디코딩이 병목일 가능성) 15-30 분, 평가 캐시 약 5 분, 학습 run 당 5,571 step (predictor 만, 캐시 토큰) 약 10-25 분 x 9 = 1.5-3.8 시간, 평가 run 당 모드 수에 비례 (N-ft 1개, Q / Q-obj 4개) 약 2-6 분 x 9, 설치와 점검 15 분. 합계 약 3-5 시간, 약 5-9 CU (추정; 이전 L4 세션의 CU 율 약 1.5-2 CU/시간 기준). 디스크: 학습 캐시 약 7.9 GB (fp16), 평가 캐시 약 3.5 GB (fp32).
- 이 숫자는 스모크의 step 시간 (s/step) 과 캐시 시간 실측으로 바뀐다.

## 이 실험으로 내가 주장하려는 것
- (H023-a 성립 시) "002 (b) 체크포인트를 추가 3 epoch 미세조정할 때, 프레임 0 에서 학습한 맥락 (z_phys) 을 proprio 슬롯에 더한 모델의 12-step open-loop 오차가 같은 추가 학습량의 N-ft 보다 5% 이상 낮았다 (3 seed 모두, 합친 CI 가 0 을 넘지 않음)." (H023-b 까지 성립 시) "그 이득은 z_phys 를 다른 레벨 에피소드 것으로 바꾸면 사라지는 부분이 이득의 절반 이상이며 같은 레벨 내 교체에는 덜 민감했다."
- (불성립 시) 설계 문서 4절의 반증 문구: "프레임 0 에서 학습한 맥락은 같은 추가 학습량 대비 12-step 오차를 5% 이상 줄이지 않았다 (미세조정 3 epoch, 002 (b) 체크포인트 기준)" 또는 "오차는 줄었지만 이득이 레벨 정보 사용으로 설명되지 않는다".
- 주장하지 않는 것: 처음부터 맥락과 함께 학습한 모델의 결과, 일반적인 물리 파라미터 추론 (데이터에서 달라지는 물체 속성은 크기뿐), 다른 데이터셋으로의 일반화. 이 README 의 문장은 결과가 나오기 전의 주장 틀이며, 숫자는 results.json 에서만 가져온다.
