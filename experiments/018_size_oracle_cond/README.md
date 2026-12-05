# 018_size_oracle_cond (설계 문서 후보 S3: oracle 크기 조건화)

상태: **0단계 (본 학습 전 점검) 까지 구현.** 본 학습 10 run 은 실행하지 않았다. `config.yaml` 의 `pilot: true` 유지. 결과 해석 없음 (`interpretation: null`).
출처: `notes/hypotheses.md` "### 018 Size oracle conditioning" (가설·성공 기준·seed 5개·900 에피소드·GPU 승인은 사용자 확정 2026-11-18), `notes/specs/size_explicit_design.md` "후보 S3".
구현 선택 중 사람 확인이 필요한 것은 `CHANGES.md` 의 "확인 필요" 항목이다.

## 검증할 가설
H018: a060+ind+a160 로 학습할 때, 참 크기 c = log(명목 면적비) (ind = 0, 고정 변환) 를 proprio 슬롯으로 받는 arm O 는 조건 없는 arm N (같은 코드, 상수 0 조건, 새로 학습) 보다 k=12 open-loop 의 persistence 정규화 latent 오차
`E12 = 평균_에피소드 [ ||ẑ_12 - z_12||² / ||z_0 - z_12||² ]` (visual 384 차원) 가 작다. 판정량 `ΔE12 = E12(O) - E12(N)`, 크기 9종 같은 가중.

## 방법
- 학습: 002 의 브랜치 `train.py` 를 수정 없이 사용 (002 의 resume 패치만 적용). 학습 데이터 목록·step 예산 (15 epoch x 1857 step = 27855) 은 002 (b) 와 같다.
  arm N: `obs["proprio"]` = 0 (== 002 와 같은 코드 경로), arm O: `obs["proprio"]` = c(레벨). 데이터 로더 (`src/exp018/data.py`, 002 의 `ManifestDataset` 를 상속해 `get_frames` 만 바꿈) 외에 모델 코드 변경 없음.
  학습 seed 5개 (0-4) x arm 2개 = 10 run. 런 이름 `exp018_<arm>_s<seed>`.
- 평가: 크기 9종 test 에피소드 (각 100개, 002 와 같은 앞 100개), 프레임 0 에서 시작하는 k=12 open-loop. 동결 DINOv2 의 visual 토큰은 한 번 계산해 캐시한다 (`cache` 단계).
  - 주 rollout `main`: 매 step 예측 뒤 proprio 채널을 참 조건 임베딩으로 다시 쓴다. 보조 `feedback`: 코드 기본 동작 (예측된 proprio 채널을 되먹임).
  - O 대조: `mixed` (9개 레벨의 seed 고정 derangement 로 다른 레벨의 조건값을 입력), `fixed` (학습 에피소드 조건 평균).
  - 대조 predictor: random-init predictor (seed 1234 + 학습 seed, 002/004/013 규칙) + 해당 run 의 인코더/조건 입력.
  - 지표: E12 (주), 층별(학습/보간/외삽) E12, E_k 곡선, 1-step teacher-forced 오차, proprio 인코더 가중치 norm 과 레벨 조건 임베딩 거리.
- 판정 함수 (`src/exp018/verdict.py`): 기준은 config `criteria` 에서 읽는다. `sd_N` 은 0단계 (g) 값을 사람이 config 에 고정하기 전에는 null 이고, 그때 판정은 `not_evaluable` 이다. interpretation 은 항상 null.

## 성공 기준 (hypotheses.md 018, 설계 문서 제안값 그대로 확정)
ΔE12 <= -max(0.05 x E12(N), 3 x sd_N), 학습 seed 5개 모두에서 O 가 N 의 seed 범위 밖 (아래), 시험 시점에 O 의 조건을 섞으면 E12 가 N 수준 이상으로 나빠짐.
반증: ΔE12 가 문턱 미달. 이때 섞기에도 E12 불변이면 "조건이 무시됨", 섞기에 반응하면 "조건은 읽히지만 open-loop 오차 이득 없음".
"범위 밖", "N 수준 이상", "불변" 의 조작적 정의는 CHANGES.md 에 제안으로 적었다 (확인 필요).

## 0단계 (본 학습 전 점검)
(a) 평가 때 레벨별 조건 값이 서로 다른지 assert (`check`, `evaluate`), (b) rollout 재설정 함수 단위 테스트 (`selftest`, `smoke_checks`), (c) E12 가 visual 384 차원만 쓰는지 assert, (d) 학습 로그의 `z_visual_loss` 존재 확인,
(e) proprio 인코더 가중치 norm 과 레벨 간 조건 임베딩 거리 로그, (f) 1 epoch smoke (16 에피소드/레벨 x 2 arm), (g) 기존 002 (b) 체크포인트 3개에서 E12 의 seed sd 측정 (추론만) -> `results/stage0_g.json`.

## 실행 방법
conda 환경 (`lab07`) 에서 CPU 단계, GPU 단계는 Colab (L4, uv venv 예외는 002..017 과 같음).
```
cd experiments/018_size_oracle_cond
python run.py check ; python run.py manifest ; python run.py selftest              # CPU
python run.py train --arm N --seed 0 --smoke ; python run.py train --arm O --seed 0 --smoke   # GPU, 1 epoch smoke
python run.py cache --smoke --from-run exp018smoke_N_s0                           # GPU
python run.py evaluate --arm N --seed 0 --smoke ; python run.py evaluate --arm O --seed 0 --smoke
python run.py smoke_checks --smoke
python run.py cache --from-run <002 (b) s0 run 폴더 절대경로> ; python run.py stage0_g          # (g), 002 체크포인트는 DINO_TRAIN 아래
# 본 학습 (0단계 보고를 사람이 읽은 뒤에만): python run.py train --arm {N,O} --seed {0..4} ; python run.py evaluate ... ; python run.py aggregate
```
환경 변수: `ACWM_PHYS_SRC` (브랜치 checkout, 002 resume 패치 적용), `EXP018_DATA` (cloth_sim), `EXP018_TRAIN` (학습 run 폴더), `DINO_TRAIN` (002 run 폴더, 읽기 전용), `EXP018_CACHE`, `DINO_WORK`.
종료 코드: 0 정상, 1 실패 (단계 키당 연속 3회까지, `results/attempts.json`), 3 config null, 4 전제 누락 (시도 소모 없음).

### Colab 노트북 (사용자가 직접 실행하는 경우)
`colab/build_notebook.py` -> `colab/exp018_colab.ipynb`. 코드는 공개 저장소를 clone 하므로 **사람이 018 코드를 commit/push 한 뒤** REPO_REF 를 지정한다 (이 작업은 커밋하지 않았다).
순서: A1-A6 (GPU, Drive mount, clone, venv, ACWM 체크아웃 + resume 패치, 데이터 복사) -> B `check`, `manifest`, `selftest` -> D 승인 플래그 `APPROVED_STAGE0_018 = True` 로 바꿈 -> E 1 epoch smoke -> F (g) -> G 결과는 Drive `exp018_work/results` 에 있음.
본 학습 셀 H 는 `APPROVED_MAIN_TRAIN_018 = False` 로 막혀 있다. 노트북 전체가 Colab 에서 실행된 적 없음 (미검증).
Colab CLI 경로 (이번 0단계에 사용): `colab/colab_cli_stage0.py` 의 docstring.

## 이 실험으로 내가 주장하려는 것
(결과가 나온 뒤에만 채운다. 지금은 없음.) 0단계 산출물은 "코드 경로 점검 통과 여부, sd_N 측정값, 비용 추정" 이며 효과에 대한 주장이 아니다.
허용될 주장의 범위 (설계 문서): cloth_sim, 학습 크기 a060+ind+a160, 학습 seed 5개, 이 predictor 구조 (`num_hist 1`, 패치별 concat 조건) 로 한정.

## 파일
`config.yaml`, `run.py`, `CHANGES.md`, `src/exp018/{base,data,evalcore,verdict,stages,selftest}.py`, `colab/{build_notebook.py,exp018_colab.ipynb,colab_cli_stage0.py}`,
`manifests/` (stage `manifest` 가 만듦), `results/`, `logs/`.
