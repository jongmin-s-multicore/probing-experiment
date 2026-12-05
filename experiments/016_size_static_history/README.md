# 실험 설명: 016_size_static_history

상태 (2026-11-18): 실행 완료 (로컬 CPU 본 분석: check, stage0, analyze_s1, analyze_s2, aggregate 모두 성공; Colab export_meta/extract 는 Claude(colab CLI, 사용자 지시 2026-11-18) 가 실행). `config.yaml` `pilot: false`, 코드 커밋 0807bff. results.json 있음 (`release_checklist` 둘 다 true), 판정 status: S1 criterion_not_met, S2 criterion_not_met. 해석 없음 (`interpretation: null`); /review-experiment 대기.

## 검증할 가설 (notes/hypotheses.md "### 016 Size static/history", 사용자 확정 2026-11-18, 결과 보기 전)
- **H016-S1 (면적 외 정지 단서)**: 후기 프레임(8-11)에서 mask 특징 M(log 면적, log 폭, log 높이, log bbox 넓이, 면적/bbox 넓이 + 이차항)으로 설명한 뒤, `pred_out6` 표현의 선형 판독 ŝ_z 가 추가하는 크기(s = log 명목 면적비) 설명력 R²(s|M,ŝ_z) − R²(s|M) 이 학습된 (b) multi_60_ind_160 predictor 에서 random-init predictor 보다 크다. 주 지표 `D_S1 = [초과 R²]_(b) − [초과 R²]_random-init`.
  - 성공 기준: `D_S1 >= 0.03`, 에피소드 층화 bootstrap 95% CI 하한 > 0, 학습 seed 0/1/2 모두 `D_S1 > 0`. 주 평가 = leave-one-level-out, 보조 = 에피소드 묶음 CV.
  - 반증: CI 가 0 포함 또는 `D_S1 < 0.03`. 문구 제한: "동역학" 이라고 쓰지 않는다 (num_hist 1). 인코더 층에서만 양수면 DINOv2 의 성질.
- **H016-S2 (프레임 이력 식별 가능성, 데이터 수준)**: 후기 창에서 프레임 수 H=1 → H=4 로 늘릴 때의 R² 이득이 DINO 인코더 특징이 mask 특징 이력보다 크다. 주 지표 `D_S2 = [R²(H=4) − R²(H=1)]_DINO − [같은 양]_mask`.
  - 성공 기준: `D_S2 >= 0.03`, 에피소드 쌍대 bootstrap 95% CI 하한 > 0. 시간 섞기 대조는 기술용. 데이터와 동결 인코더의 성질이며 world model 의 성질로 쓰지 않는다.
- 공통: 평가 에피소드 = 기존 test 100 (크기 9종). 창 정의와 문턱은 0단계(mask 특징만의 R² 표) 직후, 표현을 열기 전에 고정. "보고만" 기준선이 판정값 이상이면 reading 에 "검출" 을 쓰지 않는다. 결과에 `pilot: true`, `git_status_dirty: true` 가 남지 않게 한다.

## 이 실험으로 내가 주장하려는 것
- 코드가 위 두 가설을 사전 규칙대로 계산하고 판정한다는 것까지. 결과 수치는 results.json 에서만 가져온다. 해석은 하지 않는다 (`results.json` 의 `interpretation` 은 null). 결과가 나오면 `/review-experiment` 를 거친다.
- 이 코드 단계에서 주장하는 것은 selftest(합성 데이터)가 판정 경계, 누수 없음, 합성 세계에서의 부호를 통과했다는 것뿐이다. selftest 의 숫자는 결과가 아니다.

## 방법

### 데이터와 캐시 (실제 파일을 열어 확인함, 메모리 맵)
| 항목 | 확인 결과 |
|---|---|
| 파일 | `~/mylab_cache/exp004/enc/{tokens_k12,rand_k12}.npy`, `~/mylab_cache/exp005/{feat_pred_out6,feat_pred_out6_rand}.npy` 4개, 각 2,167,603,328 byte |
| shape / dtype | 4개 모두 `(1800, 8, 196, 384)` float16 (에피소드 행, 캐시 프레임, 패치, DINOv2 차원). 행 `::300` 표본은 모두 유한 |
| 프레임 축 | `[0,1,2,3,8,9,10,11]` (002 config `frames.early_flat` + `late_deformed` 의 합집합; 코드가 config 와 대조) |
| 행 순서 | 행 0-899 = train 부분 (a060, ind, a160 각 300), 행 900-1799 = test 부분 (9종 config 순서 a026 ... a248 각 100). 010 `tasks_ts2000.npz` 의 900개 입력에서 `row`→레벨 인덱스 = (row−900)//100 및 `s_eval` = log 면적비가 전부 일치함을 `check` 가 확인 |
| 표본 절댓값 평균 (행 900-902, 프레임 0·5) | enc ours 1.98, enc random 0.80, pred_out6 ours 1.94, pred_out6 random 0.79 (눈으로 본 스케일 점검, 판정에 안 씀) |
| `pred_out6` seed 0 | (b) multi_60_ind_160 학습 seed 0 과 random-init predictor seed 1234 (005 `feat` 규칙, 014 README 기록). 코드 경로로 재확인한 것은 파일 존재와 shape 뿐이고 내용이 005 의 규칙대로 만들어졌는지는 이 기계에서 재현하지 못함 (체크포인트 없음) |
| 로컬에 **없는** 것 | mask 특징(`mask_feat`), 행동, 픽셀, seed 1·2 의 `pred_out6`. mask 특징과 행동은 002 Q1 캐시(Drive)에만 있고 로컬 4개 캐시에는 행동이 없다. `export_meta`(Colab, CPU) 가 `mask_feat`, `actions_raw`, 16x16 블록 평균 픽셀(`pixel16`), `rows.json` 을 만든다 |

### 판독기 입력과 평가 (config 에 사전 고정)
- 표현 = 패치 평균 384차원 (float32 누적). 평가 에피소드 900 (test 행), 후기 창 프레임 8-11 → 에피소드당 4 표본. R² 는 모든 보류 표본을 풀링하고 SST 는 전체 평균 기준.
- 프로토콜: `lolo` (주; 보류 레벨 1종, 나머지 test 8종으로 판독기 학습, 9 폴드), `group_cv` (보조; 레벨별로 고르게 나눈 5 폴드 에피소드 묶음), `train3` (기술용; train 행 a060/ind/a160 900 로 학습 → test 900 평가, 002 Q1 규약).
- 보류 레벨의 라벨은 어떤 적합에도 쓰이지 않는다 (selftest 가 라벨을 바꿔 예측이 같음을 확인).

### S1 계산 (폴드마다)
1. 훈련 표본 X(384) 표준화 → 안쪽 교차적합(LOLO 에서는 안쪽도 레벨 단위, 그 외 에피소드 5 폴드)으로 ridge 판독기의 정칙화 α 선택 (격자 `readout.ridge_alpha_grid`), 훈련 표본의 ŝ_z = 안쪽 보류 예측, 보류 표본의 ŝ_z = 훈련 전체에 적합한 판독기의 예측. **ŝ_z 는 절편을 뺀 기울기 부분**이다 (CHANGES 3번).
2. M = 5 mask 특징을 전역 표준화한 뒤 이차항 포함 20열. 2단계 ridge(`stage2_ridge` 0.001): s ~ M 와 s ~ [M, ŝ_z]. 초과 R² = R²(M, ŝ_z) − R²(M).
3. `D_S1(seed k) = 초과(b, seed k) − 초과(random-init predictor, seed k)`, `D_S1` = seed 평균. CI = 에피소드를 레벨 안에서 재표집(층화) 2000 회, 같은 재표집 인덱스를 모든 모델에 쓴다(쌍대). 재표집은 보류 예측의 에피소드별 SSE 위에서 하고 판독기를 다시 적합하지 않는다 (CI 에 판독기 적합 변동은 들어가지 않음).
4. 대조/보조 (모두 같은 파이프라인): random-init 인코더, DINO 인코더 층의 같은 양(기술용), 픽셀 baseline `pixel16`, 행동만 baseline (행동 5스텝 x 6 = 30열; `actions_raw` 가 없으면 그 사실을 results 에 기록하고 생략), 초기 프레임 창(0-3) 음성 대조, 면적 bin 층화 순열 귀무(에피소드의 창 평균 log 면적 10분위 안에서 라벨 치환, 전체 파이프라인 재적합, 기본 50회), 학습/보간/외삽(역할별) 및 레벨별 값, ŝ_z 와 log 면적의 크기 내 잔차 상관. 설계 문서의 "교차 크기 쌍 AUC" 는 구현하지 않았다.
5. 판정 (`aggregate`): `criterion_met` iff `D_S1 >= 0.03` 이고 CI 하한 > 0 이고 seed 0/1/2 모두 `D_S1 > 0`. 필요한 seed 중 하나라도 없거나 NaN 이면 `not_evaluable` (seed 0 만 있으면 탐색값만 보고). 문턱은 config 에서 읽는다 (selftest 가 문턱을 바꿔 판정이 바뀜을 확인). "보고만" 기준선(random-init predictor, random-init 인코더, 픽셀, 행동, 초기 창의 (b) 초과 R²) 중 하나라도 문턱 이상이면 `detection_wording_allowed: false` 이고 reading 에 판정 문구를 붙이지 않는다 (reading 에는 해당 한국어 단어를 아예 쓰지 않음).

### S2 계산
- 창은 후기 마지막 프레임(11)에서 끝나는 중첩 창: H=1 `{11}`, H=2 `{10,11}`, H=4 `{8,9,10,11}`. 특징 = DINO(인코더 패치 평균 384/프레임) 또는 mask 이력(프레임별 이차항 20열). 같은 폴드(lolo 주, group_cv 보조).
- 판독기 용량을 H 간에 맞춘다: 창 특징(프레임 연결)을 표준화 → 훈련 폴드에서 PCA 로 최대 r = 64 열 → ridge (α 는 안쪽 교차적합). 따라서 모든 H, 모든 특징에서 판독기 입력 차원이 최대 64 로 같다 (selftest 가 확인; r = 32, 128 민감도 기술용).
- `D_S2 = [R²(H=4) − R²(H=1)]_DINO − [같은 양]_mask`; CI = 층화 에피소드 bootstrap 2000 (같은 인덱스를 DINO 와 mask 에 씀).
- 대조: mask 이력, 같은 프레임 H 번 반복, 시간 섞기(에피소드별 창 안 순서 치환, 기술용), random-init 인코더, 프레임 0 포함 창 `{0}`, `{0,11}`, `{0,8,9,10,11}` (양성 대조), 프레임별 단일 프레임 R². 판정 기준선(문구 규칙): random-init 인코더와 반복 대조의 D_S2 유사값.

### 0단계와 고정 (lock)
`stage0` 는 mask 특징만으로 프레임별, 창별 R²(lolo/group_cv/train3, 역할별, 레벨별 MSE, 크기 내 log 면적 sd) 표를 `results/stage0.json` 에 쓴다. **표현 파일을 열지 않는다** (selftest: 표현 캐시가 존재하지 않는 경로에서도 실행됨). 이때 config 의 `data, windows, representations, success, protocols, readout, controls` 절의 해시(lock)를 기록하고, `analyze_s1/analyze_s2` 는 해시가 다르면 PREFLIGHT 오류(exit 4)로 멈춘다 (`--allow-config-change` 는 결과에 기록되고 pilot 이 됨).

### results.json
`pilot`, `pilot_reasons` (config 플래그 true, 결과 폴더가 기본이 아님, `--smoke`, `--allow-config-change`, stage0 없음 또는 lock 불일치), `git_status_dirty` (run.py, config.yaml, src, colab, README.md, CHANGES.md 의 수정/미추적 여부; results/logs 는 제외), `code_version`, `config_sha256`, `lock_sha256`, `environment`, S1/S2 판정과 수치, `release_checklist`, `interpretation: null`.

## 실행 방법
환경: `~/miniconda3/envs/lab07/bin/python` (numpy 1.26, PyYAML, torch CPU; 분석은 numpy 만 씀). 기존 실험 코드는 import 만 하고 수정하지 않았다.
```
cd ~/mylab/experiments/016_size_static_history
PY=~/miniconda3/envs/lab07/bin/python
$PY run.py selftest                  # CPU, 합성 데이터, 약 1분. 로그 logs/selftest_*.log
$PY run.py check                     # 설정, 캐시 shape, 행 순서, meta, 사용 가능한 seed
# --- Colab (GPU 승인 후; colab/exp016_colab.ipynb, APPROVED_EXTRACT_016 = True 를 사람이 설정) ---
#   export_meta (CPU) -> meta/{mask_feat,actions_raw,pixel16}.npy, rows.json
#   extract     (GPU) -> seed 1, 2 의 pred_out6 (+ random-init 1235, 1236), pooled/*.npy
#   결과 cache016/ 를 ~/mylab_cache/exp016/ 로 복사 (또는 EXP016_CACHE)
# --- 로컬 (CPU) ---
$PY run.py stage0                    # 표현을 열기 전에 먼저. results/stage0.json
$PY run.py analyze_s1 --dry-run      # 계획 출력. 모든 단계 --dry-run 지원
$PY run.py analyze_s1                # results/s1.json (+ s1_sse.npz)
$PY run.py analyze_s2                # results/s2.json
$PY run.py aggregate                 # results/results.json, ./results.json
# 빠른 점검(결과 아님): --smoke  -> s1_smoke.json 등, pilot: true
```
환경 변수: `EXP004_CACHE`, `EXP005_CACHE`, `EXP016_CACHE` (기본 `~/mylab_cache/exp004`, `exp005`, `exp016`). 같은 단계 3회 연속 실패하면 `attempts.json` 이 막는다 (CLAUDE.md).
본 실행 체크리스트: (1) Colab `extract` 승인 플래그 (2) 사람이 `config.yaml` 의 `pilot: false` (3) 코드와 config 를 커밋(작업 트리가 깨끗해야 `git_status_dirty: false`) 한 뒤 stage0 → 분석 → aggregate (4) results.json 의 `release_checklist` 확인.

## 비용 추정 (추정 표시; 실측은 괄호에 명시한 것만)
- GPU `extract`: 체크포인트당 약 137 s (실측, 005 `feat`, Colab L4, notes/log.md 2026-11-09) → 2개 약 5 분 + 모델 로드 (추정). Colab 로컬 디스크 8.7 GB (전체 특징 4개), Drive 로는 meta + pooled 약 70 MB 만 복사 (기본).
- `export_meta`: Q1 캐시 프레임 약 3.5 GB 읽기, 수 분 (추정, 실측 없음).
- 로컬 CPU: 풀링 4개 파일 합 26 s (이 기계 실측). `analyze_s1` 은 표현 하나, 창 하나, 프로토콜 3개에 약 10 s (이 기계 실측, 진짜 표현 + 가짜 mask 로 한 스모크; 값은 결과가 아님) → 표현 10개 x 창 2개 약 5 분 + 순열 귀무 50회 x 표현 8개 약 1 시간 (추정). `analyze_s2` 약 5-10 분 (스모크 주 실행 67 s 에서 외삽, 추정). `aggregate` 수 초.

## 알려진 한계
- LOLO 에서 극단 레벨(a026, a248)은 판독기 외삽이므로 R² 가 낮거나 음수일 수 있다 (역할별 값을 같이 보고).
- CI 는 에피소드 재표집만 반영한다 (판독기 재적합, 학습 seed 변동은 CI 밖; seed 별 값을 모두 표시하고 "seed 3개 모두 > 0" 조건이 별도로 있음). 유의성 문구를 쓰지 않는다.
- S1 의 `num_hist 1`: 한 프레임 표현에서 mask 특징을 빼고 남는 것은 면적 외 정지 단서일 뿐 동역학이 아니다.
- S2 는 데이터와 동결 인코더의 성질이다. 모델 문맥은 프레임 0 한 장 (006).
- 패치 평균 풀링은 공간 구조를 버린다 (설계 문서 S1 지정). 어텐티브 판독기보다 약하다.
- 로컬에서 mask 특징을 만들 수 없어 Colab `export_meta` 에 의존한다. 이 기계에서 `export_meta`, `extract` 는 실행하지 못했다 (selftest 는 합성 입력으로 `export_meta_arrays` 와 `--dry-run` 만 확인). Colab 노트북은 미검증.
- seed 1, 2 의 추출이 seed 0(005)과 같은 규칙인지는 같은 함수(`exp005.feats.extract_layers`)와 config 로 보장했을 뿐 서로 대조하지 못했다.
- 같은 test 100 에피소드가 001-015 에서 반복 사용되었다 (설계 문서 4절 17번; 새 held-out 에피소드는 사람 결정 항목, 이번에는 기존 test 사용 확정).
