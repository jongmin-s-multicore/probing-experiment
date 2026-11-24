# 020_spatial_drift

상태: **본 실행 완료 (2026-11-24)**, 공식 출력 `not_evaluable` (분기 B5_unresolved_valid_lt_2: 유효 판독기 0개). `config.yaml`: `pilot: false`, `approved.gpu_main_extract: true` (사용자 승인 2026-11-24). 탐색 재분석 R020 (사후, 판정 없음) 은 `reanalysis/` 에 있다.

- 검증할 가설: notes/hypotheses.md "후보 P" (H020-a, H020-b, H020-c), 사용자 확정 2026-11-24. 원문 notes/specs/exp020_spatial_drift_spec.md, 설계 notes/specs/spatial_drift_design.md (2절 A~F, 3절).
- 이 실험으로 내가 주장하려는 것: 002 (a) single_ind, (b) multi_60_ind_160 체크포인트 (seed 0/1/2, model_latest) 의 12-step open-loop 에서 서로 다른 판독기 3개 (디코더+HSV, 원형 점수, 패치 kNN) 로 읽은 천 면적의 크기 곡선 기울기 S_k 와 영역별 전경 점수 변화를 기록한다. 판독기 유효성은 정답을 아는 주입 (C1~C3) 으로 따로 잰다. 코드가 내는 것은 기계적 라벨 (criterion_met / criterion_not_met / not_evaluable) 뿐이고 원인을 증명한다고 주장하지 않는다. `interpretation` 은 항상 null.
- 성공 기준: 설계 문서 3절, config `criteria` (사용자 확정 2026-11-24, 결과를 본 뒤 바꾸지 않는다): S_1 - S_12 >= 0.2, C1 [0.9, 1.1], C2 [0.8, 1.2], C3 ±0.1, 유효 판독기 >= 2.

## 구조

```
run.py                  단계 진입점 (check, selftest, stats, mkmini, prep, extract, analyze, smoke_report)
config.yaml             사용자 확정 criteria + 구현 파라미터 (모두 "제안", 데이터를 보기 전에 고정)
src/exp020/
  base.py               경로, 설정, 상수 (002 / 018 은 import 만 한다)
  metrics.py            S_k (영 면적 처리), 군집 부트스트랩, 영역 분할, 부호 있는 변화, 부호 거리, C1/C2/C3 평가
  readouts.py           RD (디코더+HSV), RP (원형 점수 + 단조 덮임률 보정), RK (패치 kNN)
  calib.py              C2 이식 / C3 잡음 입력 (정답을 아는 입력)
  prep.py               캐시 assert, 실제 마스크 패치 덮임률, 출처 에피소드 적합, 미니 캐시, 행동 통계
  extract.py            GPU: 체크포인트 1개의 rollout/teacher-forcing/잡음/실제 토큰을 판독기로 즉시 읽어 스칼라만 저장
  analyze.py, verdict.py  CPU: 지표, 유효성, 영역, 기계적 판정, pilot 차단
  stages.py, selftest.py
colab/                  make_code_bundle.sh (로컬), colab_cli_smoke.py, colab_cli_main.py (Colab CLI 드라이버)
data/action_stats.json  6개 체크포인트 학습 manifest 의 행동 평균/표준편차 (stats 단계)
results/                attempts.json, <main|smoke>/extract/*.npz|json, smoke/cost_estimate.json
results.json            analyze (main).   results_smoke.json: analyze --smoke
reanalysis/             R020 탐색 재분석 (CPU, 사후, 판정 없음; run_r020.py, config_r020.yaml, results_r020.json, r*.csv, fig*.png, selftest_r020.log)
```

재사용 (수정 없이 import): 002 `common`, `model_io` (load_world_model, encode_batch, acts_from_raw, to_u8, encoder_fingerprint), `masks.cloth_mask`; 018 `evalcore` (build_z, set_cond_slot, open_loop, 모두 proprio 값 0 으로 호출), `stages.action_stats_from_manifest`. 001 `extract.run_batch` 의 decode 규약 (`img, _ = decoder(lat)`) 과 `diagnose` 의 면적 정의를 따랐다.

## 측정 정의 (코드와 일치)

- **평가 에피소드**: 002 캐시의 part=test, 9 레벨 x 100 (캐시 순서). 모델 입력은 캐시의 DINO 토큰 (frames_u8 에서 계산된 fp16) + 학습 manifest 로 정규화한 행동. 첫 배치에서 프레임 -> 인코더 재계산이 캐시 토큰과 일치하는지 (상대오차 < 5e-3), `build_z` 가 `model.encode` 와 모든 채널에서 같은지 assert 한다.
- **모드**: `ol_feedback` (코드 기본, 예측 proprio 되먹임; **판정 기준 모드**), `ol_reset` (매 step proprio 를 proprio_encoder(0) 로 재설정; 보고용), `tf1` (실제 z_{k-1} 에서 1-step), `noise` (실제 토큰 + 등방 가우시안, 패치 평균 오차 norm 을 ol_feedback 에 맞춤; 기준선, 디코딩 안 함), `persistence` (프레임 0 판독값 복사; 분석 단계에서 계산), `real_tokens`.
- **판독기** (면적 단위는 모두 224x224 프레임의 픽셀):
  - RD: 디코더 -> uint8 -> 002 의 HSV 마스크, 면적 = 마스크 픽셀.
  - RP: s = cos(z, mu_fg) - cos(z, mu_bg). 면적 = 256 x sum f(s), f = 출처 에피소드의 (점수, 패치 덮임률) 에서 PAV 로 만든 단조 보정 함수. 문턱 tau (Youden J, 정답 = 덮임률 >= 0.5) 는 따로 기록하고 erase/fill rate 에 쓴다.
  - RK: 코사인 kNN (k=10) 의 이웃 덮임률 평균 = 패치 덮임률 추정. 면적 = 256 x 합.
- **출처 에피소드 결정 (프로토타입, 문턱, f, 은행)**: 평가는 같은 test 100 에피소드이므로 test 에피소드를 `rank_in_level % 2` 로 2 fold 로 나눠 **교차 적합**한다. fold g 의 에피소드는 fold 1-g 에피소드로 적합한 파라미터만 쓴다 (프로토타입 all9 버전, f, tau, kNN 은행 모두). 평가 에피소드 자신은 어떤 적합에도 들어가지 않는다 (prep 에서 assert). RP 의 ind 버전은 캐시의 part=train ind 300 에피소드 (test 와 분리된 분할) 로 적합한다.
  **판정에 쓰는 RP = all9 (교차 적합)**, ind 버전은 보고만 한다 (config `readout_impl.judged_rp_version`, 결과를 보기 전에 지정). "유효 판독기 개수" 는 RD, RP(all9), RK 세 개만 센다 (rp_ind 로 2개를 채우지 않는다).
- **보정 시험** (모델마다, 판독기마다):
  - C1: 실제 토큰을 읽은 레벨별 평균 면적 / 실제 마스크 면적 (프레임 1..12 합침) 이 9 레벨 모두 c1_band 안이고, 레벨 평균 면적의 크기 기울기도 c1_band 안.
  - C2: 평가 a248 의 R2 (ID 경계 밖 천 패치) 를 같은 fold 의 다른 에피소드의 같은 위치 배경 토큰 (덮임률 == 0) 으로 교체 (지움), a026 의 R2' (천 밖, ID 경계 안) 를 ind 이상 레벨 에피소드의 천 토큰 (덮임률 >= 0.99) 으로 교체 (채움). 참 변화 = 256 x sum(공여 덮임률 - 원래 덮임률). 읽은 변화 합 / 참 변화 합 이 c2_band 안 (두 레벨 모두). 에피소드 앞 24개, k in {1,4,8,12}.
  - C3: 같은 k 의 ind 에피소드 (앞 24개) 의 ol_feedback 오차 (zhat_k - z_k) 를 a248/a026 실제 토큰에 더하고, 면적 합의 상대 변화가 c3_tol 이내 (레벨, k 마다 모두).
  - **유효** = 조건 (a) 또는 (b) 의 세 seed 모두에서 C1, C2, C3 통과.
- **영역** (실제 마스크의 패치 덮임률 >= 0.5 를 천으로): 근사 ID 경계 = 실제 덮임률 지도를 무게중심 기준 선형 1/sqrt(명목 면적비) 로 축소/확대 (양선형 역사상) 한 뒤 >= 0.5. R1 천 & ID 안, R2 천 & ID 밖, R2' 천 아님 & ID 안, R3 나머지. 두 이진 마스크의 곱이라 모든 패치가 정확히 한 영역에 속한다. 부호 거리 곡선은 ID 경계를 쓰지 않고 실제 천 가장자리까지의 패치 단위 거리 (안쪽 음수) 로 만든다 (bin = round(d) 를 [-4,4]).
- **부호 있는 전경 점수 변화** = (예측 점수 - s_0) - (실제 점수 - s_0) = 예측 점수 - 같은 프레임 실제 점수 (RP: s, RK: 덮임률 추정). 영역별 평균을 프레임 평균해 에피소드 값 Q_R 로 둔다 (영역이 빈 프레임은 제외, 에피소드에 영역이 한 번도 없으면 NaN 으로 제외). erase/fill rate: 실제 천 패치 중 예측 점수 < tau (RK 는 0.5) 비율 / 실제 비천 패치 중 >= tau 비율. `||dz||`, `||zhat - z||` 는 패치별로 저장 (그림용, 판정에 안 씀).
- **크기 곡선 기울기 S_k**: 프레임 k 마다 9 레벨 평균 예측 면적의 log 대 9 레벨 평균 실제 면적 (같은 프레임) 의 log 의 OLS 기울기. 레벨 평균 예측 면적 <= 0 또는 NaN 인 레벨은 회귀에서 **제외**하고 개수를 기록 (`n_excluded_levels`, 바닥값 대체 없음). 남은 레벨 < 3 이면 NaN.
- **부트스트랩**: 레벨 안에서 에피소드를 통째로 (12 프레임 함께) 복원추출, 2000회, seed 20, 같은 추출을 모든 통계에 공유. S_1 - S_12 의 CI 는 같은 추출에서 직접 계산.
- **판정 (기계적)**: H020-a = 조건 (a) `ol_feedback`, 모든 유효 판독기, 3 seed 모두에서 S_1 - S_12 >= 0.2 이고 CI 하한 > 0 이면 criterion_met; 유효 판독기 < 2 이거나 seed < 3 이거나 NaN 이면 not_evaluable. H020-b = RP 와 RK 가 모두 유효해야 평가 가능; 큰 천 (a200+a248) 의 Q_R1 - Q_R2 와 Q_R3 - Q_R2, 작은 천 (a026+a040) 의 Q_R2' - Q_R3 의 에피소드 군집 부트스트랩 CI 하한이 모두 > 0 (RP, RK, 3 seed 전부). **ID 크기 대조 (2026-11-24 사용자 승인)**: 위 H020-b 의 세 CI 에 더해, ind 에피소드에 비교 레벨의 명목 면적비 가짜 경계를 적용한 같은 D 와의 짝지은 차 (OOD 평균 - ind 대조 평균, OOD 는 군집 재추출, ind 는 두 비율을 함께 군집 재추출) 의 CI 하한도 모두 > 0 이어야 criterion_met. 대조 없음/NaN 은 not_evaluable, 원 기준만의 결과는 `original_criterion_only`. ol_reset/tf1/noise 의 같은 차와 ind 빈 가짜 영역 수는 보고만. 한계: ind 오차가 OOD 보다 작을 수 있어 완전한 귀무는 아니다. H020-c = k=12 의 레벨별 A/A_ind 를 converged_to_ID / overshoot / compressed / no_compression 으로 라벨 (기술용). 결과 분기표 라벨은 비배타 목록 + 우선순위 첫 항목.
- **pilot 차단**: `pilot: true` 이거나 `--smoke` 이면 판정 라벨은 `pilot_verdicts` 아래에만 쓰고 `verdicts_main` 은 null. 평가 에피소드 < 100/레벨 이거나 seed 가 3개가 아니면 모든 판정이 not_evaluable.
- **저장량 추정** (모델 1개, 900 에피소드): 면적 float64 (4 판독기 x 4 모드 x 12 + real 13) 약 1.3 MB, 패치 점수 float16 (3 판독기 x (4 모드 x 12 + 13) x 196) 약 52 MB, 오차/dz norm float16 약 22 MB, 보정 배열 소량 -> 압축 전 약 80 MB, 6 모델 약 0.5 GB. 예측 토큰 자체는 저장하지 않는다: 6 모델 x 900 x 12 x 196 x 384 x 4 B = 모드당 약 19.5 GB (float32, 4 모드면 약 78 GB, 계산값). 저장 대신 판독기를 즉시 적용하고 면적/점수/norm 만 남긴다. 위 용량도 shape 에서 계산한 추정이며 실측은 스모크의 `npz_bytes` 로 한다.

## 실행 방법

로컬 (CPU, conda env lab07):
```
cd experiments/020_spatial_drift
conda activate lab07
python run.py selftest            # 합성 데이터 known-answer 테스트. lab07 에는 cv2 가 없어 cv2 테스트 1개는 skip
~/mylab_cache/exp017/venv_stage0/bin/python run.py selftest      # cv2 있음: skip 0
python run.py check
python run.py stats --manifests-dir <dir>/exp002_<cond>_s<seed>/train_manifest.json 들의 상위 폴더   # data/action_stats.json
```
스모크 (Colab L4, 4 에피소드, 사용자가 실행; 2026-11-24 변경: 데이터는 Colab 에 **마운트한 Drive** 에서 읽고 코드 tarball 만 올린다):
```
bash colab/make_code_bundle.sh                  # 로컬: ~/mylab_cache/exp020/code_bundle/code020.tgz (다운로드 없음)
colab new -s exp020 --gpu L4
(세션에서 Drive 를 마운트해 /content/drive/MyDrive/exp002_work 가 보이게 한다; 마운트는 상호작용이라 스크립트가 하지 않는다)
colab upload -s exp020 ~/mylab_cache/exp020/code_bundle/code020.tgz /content/code020.tgz
colab exec -s exp020 --timeout 3000 --env STEP=setup -f colab/colab_cli_smoke.py   # 마운트/파일 확인 -> 코드, venv, 브랜치 -> 미니 캐시 (읽기 전용) -> 체크포인트 2개 복사 (시간 기록) -> check, selftest; 실패 시 /content/SETUP_FAILED + 비0 종료
colab exec -s exp020 --timeout 7200 --env STEP=smoke -f colab/colab_cli_smoke.py   # SETUP_OK 없으면 거부. prep -> extract -> analyze -> smoke_report, 실패 시 중단
colab exec -s exp020 --timeout 600  --env STEP=pack  -f colab/colab_cli_smoke.py   # 파생 결과만 (Drive 내용 없음)
colab download -s exp020 /content/out020.tgz ; colab stop -s exp020
```
/content/drive 아래에는 아무것도 쓰지 않는다. 복사한 체크포인트 파일의 크기, sha256, 복사 시간은 `drive_copy_manifest.json` 과 `timing_cli.jsonl` 에 남는다.

본 추출 (별도 승인 후): `prep` -> `extract` (6 모델) -> `analyze`. `approved.gpu_main_extract` 가 false 이면 `extract` 는 preflight 에서 멈춘다 (exit 4). 재시도는 단계 키마다 최대 3회 (results/attempts.json).

## 결과

- 본 실행: 2026-11-24 Colab L4, 6 모델 (002 (a) single_ind, (b) multi_60_ind_160, seed 0/1/2) x 900 평가 에피소드, 번들 sha256 c2d03c453e2af29ddad2e229f60d8389d79efba5c1573278f351fdec08255a27. `pilot: false`.
- 공식 출력 (`results.json` `verdicts_main.primary`): H020-a `not_evaluable`, H020-b `not_evaluable`, 분기 B5_unresolved_valid_lt_2 (일치 목록에 B3_RP_RK_drop_RD_fails_C3 도 있음), 유효 판독기 0개, `interpretation: null`. 판정 코드와 문턱은 결과를 본 뒤 바꾸지 않았다.
- 위치: `results.json` (analyze), `results/main/extract/*.npz|json` 의 원본은 `~/mylab_cache/exp020/main_dl/x/` 에도 있다, `results/attempts.json`, `results/main/` (timing, manifest, prep_meta), `logs/`. 스모크는 `results/smoke_colab/`.
- 리뷰: `notes/reviews/020_prior.md`, `020_stats.md`, `020_skeptic.md`. 보고서: `reports/020_spatial_drift.md`. 분석가 보조 파일: `analysis/`.
- 탐색 재분석 R020 (2026-11-24, 사용자 "Go", 사후 탐색, 판정 아님): 코드 `reanalysis/run_r020.py`, 결과 `reanalysis/results_r020.json`. 계획은 notes/hypotheses.md "탐색 재분석 계획 R020". 숫자는 `results_r020.json` 과 `reanalysis/*.csv` 에서만 가져온다.
