# 017_anchor_spring

상태: 코드와 selftest 완료, Stage 0 (P0, CPU) 실행 완료, GPU 단계(tracks, stage1, 파일럿, 본 실행, evaluate)는 **미실행** (사람 승인 대기). `pilot: true`. 결과 없음, `interpretation: null`.

## 검증할 가설
- notes/hypotheses.md "## 후보 N: anchor + 스프링 길이 보존" 과 그 아래 확정 기록 (2026-11-18).
  - H017-a 보존: M3 대 M0, extrap split, t+1→t+8 크기 R² 하락 차 ≥ 0.05 (잠정), seed 0/1/2 짝 비교 3/3 같은 부호, 전이 probe 와 새 probe 둘 다, random-init+anchor 대조는 문턱 미달.
  - H017-b 위치: M2 > M2-rand (해석은 "anchor 위치 + 좌표 감독 묶음"으로 제한; 순수 위치 효과는 M2-nosup 대 M2-rand).
  - H017-c 추적 대 면적: 후반 프레임에서 M3 > M3-remask (R²) 이고 디코딩 면적 기울기가 1 에 더 가깝다.
  - H017-d 거리 보존 기여: M3 가 M2 보다 디코딩 면적 기울기 1 쪽으로 ≥ 0.1 (잠정), R² 하락이 작다.
  - H017-e 비용: M3 의 다음 z MSE 가 M0 대비 상대 +5% 이내 (잠정, 3 seed 평균).
  - 탐색(판정 없음): M1 과 M3 의 거리.
- 설계: notes/specs/anchor_spring_design.md. 원문 명세: notes/specs/exp7_anchor_spring_spec.md. 구현 선택과 **확인 필요** 항목: [CHANGES.md](CHANGES.md).

## 이 실험으로 내가 주장하려는 것
- 이 구조(천 위 anchor 토큰 + 좌표 감독 + 2D 스프링 길이 보존)를 DINO-WM 에 붙여 002 조건 (b) 설정으로 학습하면 rollout t+1→t+8 의 읽힌 크기 R² 하락과 디코딩 면적 기울기가 M0 와 어떻게 다른지를 **숫자로 기록**한다 (seed 짝 차이, 문턱은 Stage 2 파일럿 후 고정). 효과가 있다/없다는 해석은 이 폴더가 하지 않는다 (`/review-experiment`). 아직 아무 수치도 없다.

## 방법 (요약)
- 기반: 002 조건 (b) `multi_60_ind_160` 학습 설정 (num_hist 1, num_pred 1, frameskip 5, batch 24, predictor lr 5e-5, 15 epoch = 27855 step). DINOv2 ViT-S/14 동결. M0 도 017 코드로 다시 학습.
- 변형: M0, M1 (가중 MSE), M2 (anchor + 좌표 감독), M3 (M2 + 스프링), M2-rand, M2-nosup, M3-remask. 대조: random-init predictor + anchor 모듈, 라벨 셔플 probe, mask 면적 + anchor 껍질 면적 baseline.
- 모듈: `src/exp017/` (`anchor.py` numpy 기하, `amodel.py` anchor 토큰/손실, `core.py` 학습 step/rollout, `data.py` 추적 저장소/슬라이스, `world.py` branch 모델 생성/체크포인트, `gpu_stages.py`, `stage0_p0.py`, `analysis.py`, `selftest.py`). 다른 실험의 파일은 수정하지 않고 import 만 한다 (exp002 의 common/data/probes/directions/masks/model_io/cache/evalgrid).
- Stage 0 = P0: 기존 mp4 에 CoTracker3 로 2D 의사 정답, tracker 오차 측정. 결과 `results/STAGE0.md`.

## 실행 방법
환경: 로컬 CPU 점검은 `~/miniconda3/envs/lab07/bin/python run.py ...` (cv2 없음), Stage 0 는 `~/mylab_cache/exp017/venv_stage0/bin/python` (생성 방법은 CHANGES.md 17). GPU 단계는 `colab/exp017_colab.ipynb` (`colab/build_notebook.py` 로 재생성; 공개 저장소를 clone 하고 `REPO_REF` 를 checkout; 모든 GPU 셀은 `APPROVED_*` 플래그 False 가 기본).

| 단계 | 명령 | 자원 | 상태 |
|---|---|---|---|
| selftest | `python run.py selftest` | CPU, 약 3~10분 | lab07: 179 통과 / 0 실패 / 1 skip (cv2 없음), stage-0 venv: 180 / 0 / 0 |
| check | `python run.py check` (전제 누락 시 exit 4, 시도 소모 안 함) | CPU | 완료 |
| cost | `python run.py cost` | CPU | 완료 (`results/cost.json`) |
| stage0 | `python run.py stage0` | CPU, 약 40~60분 | 완료 (`results/STAGE0.md`) |
| manifest | `python run.py manifest` | CPU | 로컬 데이터 있으면 가능 |
| tracks | `python run.py tracks [--max-episodes 4]` | **GPU** | 미실행 |
| stage1 | `python run.py stage1 --variant V --max-episodes 3 --max-steps 5` | **GPU** | 미실행 |
| train | `python run.py train --variant V --seed S [--lambda-c --lambda-s] [--pilot]` | **GPU** | 미실행 |
| evaluate | `python run.py evaluate --variant V --seed S` / `--control random_init --seed S` | **GPU** | 미실행 |
| analyze, aggregate | `python run.py analyze`, `python run.py aggregate` | CPU | 코드만 (합성 입력으로 selftest) |

종료 코드: 0 정상, 1 실패 (단계별 `results/attempts.json`, 연속 3회면 중단), 3 config 값 null (예: `loss.chosen`), 4 전제 누락 (시도 소모 안 함). 재시도는 단계 키(`stage:<이름>[:<variant>]`)마다 최대 3회.

## GPU 단계와 규모 (모두 추정, 실측 없음; Stage 1 이 step 시간/VRAM 을 처음 잰다)
| 단계 | 규모 | 측정할 것 |
|---|---|---|
| tracks | 에피소드 1800 (학습 3레벨 x 300 + test 9레벨 x 100) x 65 프레임 = 117,000 프레임, anchor 32점. CPU 실측: 256 px, 영상당 약 3.5~6 분 (순방향+역방향, 8 스레드). GPU 시간은 미측정 | 영상당 초 (`tracks_smoke/meta.json`), vis 분포 |
| stage1 | 7 변형 x 5 step (3 에피소드) | step 시간, 최대 VRAM, 파라미터 수, branch 모델 생성/로더/체크포인트 경로가 실제로 도는지 (이 기계에서 한 번도 실행 못 함) |
| pilot (Stage 2) | M3 λ 격자 9 + M0 seed 0, 1 = 11 run x `train.pilot_epochs` 2 epoch (run 당 3714 step) | 검증 `val_unit_objective`, seed 간 sd (문턱 고정용) |
| main (Stage 3) | 7 변형 x 3 seed = 21 run x 27855 step (총 584,955 step, batch 24) | 학습 곡선, 체크포인트 |
| evaluate | 21 모델 + random-init 대조 (seed 당 2종) x test 900 에피소드 x rollout 12 step + 디코딩 + teacher-forced 12 시작 프레임 | `rollouts/*.npz` |
추가 파라미터 211,134개 (predictor 해석적 19,964,232개의 1.06%), 해석적 추가 FLOPs 약 1.62 GFLOPs/샘플 (predictor 의 +18.5%, 측정 아님). `results/cost.json`.

## 성공 기준
- 위 가설의 문턱(0.05 / 0.1 / +5%)은 잠정값. Stage 2 파일럿의 seed 간 sd 를 본 뒤, 본 실행 결과를 보기 전에 notes/hypotheses.md 에 고정 기록한다.
- results.json 에는 사전 규칙의 기계적 결과만 (`criterion_met` / `criterion_not_met` / `not_evaluable`), `interpretation: null`. 규칙 세부는 CHANGES.md 13.

## 산출물
- `results/STAGE0.md`, `results/stage0_p0.json`, `results/cost.json`, `results/check.json`, (이후) `results/size_r2.csv`, `results/drift.csv`, `results/models_metrics.json`, `results/predictions/`, `results/results.json` + `./results.json`.
- 대용량 (rollout 풀링 z, 체크포인트, tracks) 은 `$EXP017_CACHE` (기본 `~/mylab_cache/exp017`, Colab: Drive `exp017_work/cache017`).
