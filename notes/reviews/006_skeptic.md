# 006_size_readout_reanalysis 리뷰 (회의론자 관점)

- 리뷰 일자: 2026-11-10
- 입력: `experiments/006_size_readout_reanalysis/` 의 `results.json`, `results/`(parts 포함), `README.md`, `config.yaml`, `CHANGES.md`, `run.py`, `src/exp006/*.py`, `notes/hypotheses.md` 후보 J 절(340-353행), `notes/log.md` 312-322행. 근거 확인을 위해 002 의 `src/exp002/data.py`, `model_io.py`, `common.py` 도 읽었다. 다른 분석가 파일은 읽지 않았다.
- 표기: **[확인]** = 코드/파일을 읽어서 확인한 것, **[의심]** = 읽어서 의심되지만 실행해 확인하지 못한 것, **추정** = 근거가 약한 해석.
- 아래 수치는 모두 `experiments/006_size_readout_reanalysis/results.json`(이하 `RJ`)에서 가져왔고 행 번호를 붙였다. 조건 표기: (a) `single_ind`, (b) `multi_60_ind_160`, role `unseen`, 학습 시드 3개 평균.

## 0. 요약

치명적 결함(수치를 무효로 만드는 버그나 누수)은 **확인되지 않았다**. test 행이 probe 학습에 들어가는 경로는 찾지 못했고(`stages_an.retrain_fit_apply`, `stages_f.py:101`), 002 재현 차이도 작다(rollout R² 최대 |차| 1.46e-4, `RJ:1011`). 문제는 해석에 있다. README 가 "주장하려는 것"으로 둔 분석 F(질문 4: 1-step 손실인가 누적인가)는 설계상 그 질문을 분리하지 못한다. 재학습 probe(C, F)의 학습 행은 world model 의 학습 episode 와 겹치는데 README 는 이를 밝히지 않는다. 비교 기준으로 쓴 "천장"과 "untrained" 기준선은 각각 상한과 하한 역할을 하지 못한다. `dirty: true` 는 코드 구조상 항상 true 가 되므로 코드 동일성의 근거가 되지 못한다.

## 1. 치명

확인된 것 없음. (아래 중요-2 의 누수성 혼입은 test 평가 누수가 아니어서 치명으로 올리지 않았다. 다만 C/F 의 (a)-(b) 비교에는 직접 영향을 준다.)

## 2. 중요

### 중요-1. 분석 F 는 "1-step 손실 대 누적"을 분리하지 못한다 [확인 + 추정]
- 정의상 teacher-forced(TF) step k 는 실제 프레임 k-1 의 인코더 latent 를 입력으로 받는다(`extract.py:128-138`). 주 타깃 `log_nominal_area_ratio` 는 episode 안에서 상수이므로(README 3절 공통 정의) 입력을 그대로 복사하는 predictor 도 TF 에서는 천장에 가까운 R² 를 낸다. 따라서 TF R² 가 높다는 것은 "1-step 동역학이 크기를 보존한다"가 아니라 "입력에 크기 정보가 있다"를 주로 보여 줄 수 있다.
- 데이터: (b) TF 전이 R² 는 0.857(step 1) -> 0.788(step 12)(`RJ:202952-202965`)이고, 인코더 천장은 0.894 -> 0.820(`RJ:200764-200776`)이다. 간격이 step 1 에서 약 0.037, step 12 에서 약 0.032 로 거의 일정하다. 즉 TF 곡선은 인코더 곡선을 따라 움직인다. persistence(프레임 0 복사)는 모든 step 에서 0.894(`RJ:107591-107603`)로 TF 보다 **모든 step 에서 높다**. 두 조건 모두 학습된 predictor 의 1-step 출력이 입력 복사보다 못하다.
- TF 와 open-loop(OL)의 차이에는 최소 세 요인이 섞인다. (i) 입력 분포(실제 latent 대 예측 latent), (ii) 되먹임 횟수, (iii) **proprio 부분 되먹임**. `model_io.rollout` 은 예측된 404차원 전체를 되먹이고 action 부분만 교체한다(`002 model_io.py:134-139`). 그래서 OL 에서는 의미 없는 자리표시자인 proprio 의 예측값이 표류할 수 있지만 TF 에서는 매번 실제 인코딩 값이 들어간다. README 10절은 이 차이를 "정의에 따른 사실"로만 기록했고 크기는 재지 않았다. OL 과 TF 의 차이 가운데 proprio 표류 몫은 알 수 없다(추정).
- latent 공간의 오차(예측 pooled latent 와 실제 프레임 k pooled latent 사이의 거리)를 재지 않는다. 그래서 "OL 하락이 1-step 오차 누적으로 설명되는가"를 정량 모형으로 확인할 수 없다. "TF > OL" 은 불완전한 모든 모델에서 기대되는 결과라 그 자체는 정보가 적다.
- 결론: "하락은 누적 때문이다"라는 해석은 이 설계로 뒷받침되지 않는다. 할 수 있는 말은 "TF 와 OL 의 차이가 step 에 따라 커진다"라는 기술까지다.

### 중요-2. 재학습 probe(C, F)의 학습 행이 world model 학습 episode 와 겹친다 (README 미기재) [확인]
- 002 `src/exp002/data.py:4-7` 에 따르면 (b) 는 a060/ind/a160 `_train` 의 앞 300개로 학습했고, (a) 는 ind `_train` 의 앞 900개로 학습했다("the first 300 are the ones (b) uses for ind"). probe 학습 행은 "the (b) training episodes"로, 캐시의 `part=train` 900행(`data.py:76-88`)이다. world model 은 이 가운데 0.9 비율을 train 으로 썼다(`load_manifest_slice_train_val`, `split_ratio=0.9`, `data.py:158-170`).
- 따라서 C/F 의 재학습 probe 는 다음과 같이 학습한다. (b) 는 900행 거의 전부가 predictor 가 학습한 episode 의 rollout 이다. (a) 는 ind 300행이 학습 episode 이고, a060/a160 600행은 처음 보는 크기다. 평가는 두 조건 모두 처음 보는 test episode 에서 한다. probe 학습 분포와 평가 분포가 다르고, **그 차이가 조건마다 다르다.**
- README 3절 C 와 `stages_an.py:207`(`limitation_a`)은 "(a) 의 a060/a160 은 predictor 가 못 본 크기"만 적었다. "(b) 와 (a)-ind 의 probe 학습 행은 predictor 의 in-sample rollout"이라는 점은 적지 않았다.
- 영향(추정): C 와 F 의 `retrained` 값과 `a_minus_b` 차이(`RJ` F.a_minus_b, 271788행 이후)는 "latent 가 담은 정보" 외에 "in-sample 대 out-of-sample rollout 의 품질 차이"도 반영한다. 방향은 단정할 수 없다.

### 중요-3. "천장"은 상한이 아니고, 정적 라벨에서 step 별 R² 는 정보량 척도가 아니다 [확인 + 추정]
- 인코더 천장 자체가 step 에 따라 떨어진다. 전이 0.894 -> 0.820(`RJ:200764-200776`), 재학습 0.924 -> 0.779(`RJ:130377-130389`). persistence 0.894 는 step 7 이후 천장(0.882, `RJ:200771`)보다 높다. 그래서 002 의 `drop = R²(인코더 k) - R²(rollout k)`(README 7절)는 움직이는 기준을 뺀 값이다. "rollout 이 잃은 양"과 "뒤 프레임이 원래 더 읽기 어려운 양"이 섞인다.
- 예측 latent 의 재학습 R² 가 같은 step 의 인코더 재학습 R² 보다 높은 경우가 여럿 있다. (a) TF 재학습 step 2: 0.944(`RJ:254581`) 대 인코더 0.927(`RJ:130379`). step 6: 0.924(`RJ:254585`) 대 0.890(`RJ:130383`). step 7: 0.905 대 0.878. (b) TF 재학습 step 4: 0.931(`RJ:220165`) 대 0.913(`RJ:130381`). 예측이 실제 latent 보다 크기를 더 잘 드러낸다는 뜻이므로, R² 차이를 "정보 소실량"으로 읽으면 안 된다. 가능한 설명(모두 추정): 예측 latent 가 프레임 k-1 의 정보를 담는다(앞 프레임이 더 쉽다), predictor 출력이 nuisance 분산을 줄인다(평활화), 중요-2 의 in-sample 효과, 900 표본 ridge 의 추정 분산.
- 전이 probe 와 재학습 probe 의 차이에는 학습 방식 차이도 섞인다. 전이 probe 는 프레임 0..11 전체로 학습하고, 재학습 probe 는 해당 step 하나로 학습한다. 인코더에서도 둘이 다르다(step 1: 전이 0.894 대 재학습 0.924). 따라서 "재학습 - 전이" 를 그대로 "판독기 전이 실패"로 읽으면 과대평가다. 인코더에서의 같은 차이를 빼서 봐야 한다.

### 중요-4. untrained predictor 기준선은 하한 역할을 못 한다 [확인]
- untrained 의 전이 R² 는 step 1 에서 약 -22 ~ -25, step 12 에서 약 -53 ~ -62 다(`RJ:121222-124620`, `min/max_over_untrained_seeds_and_runs`). 인코더로 학습한 probe 에 분포가 전혀 다른 latent 를 넣었을 때 나오는 스케일 붕괴일 뿐이다. "학습한 predictor 가 쓰레기보다 낫다"는 것 말고는 알려 주는 것이 없다. 자연스러운 하한(평균 예측, R² = 0)보다 한참 아래다.
- 공정한 하한이라면 untrained latent 에 재학습 probe 를 붙여 봐야 한다. 그러나 학습 행의 untrained latent 는 추출하지 않는다(`extract.py:245`, train pass 에 `untrained=None`). 그래서 이 실험의 데이터로는 계산할 수도 없다. 무작위 residual 구조가 입력의 크기 정보를 선형으로 남길 가능성(추정)도 확인하지 못한다.

### 중요-5. `dirty: true` 는 구조적으로 항상 true 라 코드 동일성의 근거가 되지 못한다 [확인]
- 로그는 실험 폴더 안 `logs/` 에 쓰인다. `base.resolve_paths` 의 `"logs": EXP_DIR / "logs"`(`base.py:95`)와 002 `common.start_file_log`(`common.py:184-192`)가 그렇게 한다. 로그 파일은 `run.py:86` 에서 만들어지고 git 정보는 그 뒤인 `run.py:117`(stage_info)과 `stages_agg.py:48` 에서 계산된다. 저장소 `.gitignore` 에는 `logs/` 가 없다. `code_version()`/`git_info()` 는 `git status --porcelain -- <EXP_DIR>` 로 판정한다(`base.py:191, 205`). 따라서 **어떤 단계든 실행된 순간 dirty 가 true 가 된다.** `RJ:13, 18` 과 parts 전부의 `dirty: true`(`RJ:4863` 등)는 이것만으로 설명된다.
- 이 사실이 코드가 수정되지 않았음을 보장하지는 않는다. 추적 파일의 수정 여부는 기록에서 구분할 수 없다. 대안 근거는 `snapshot_sha256 = 2ff30254...`(`RJ:22`, src/**/*.py + run.py + config.yaml 의 해시, `base.py:209-217`)와 `config_sha256 = 4588ef5a...`(`RJ:9`)다. 이 둘을 commit 01489ad 의 파일에서 다시 계산해 대조한 기록은 없다(미검증).
- 실행 단계의 로그(`logs/`)가 저장소에 없다. smoke 3회 실패, `rebuild_aux` 자기 점검 값(`extract.py:170-174`), Colab 셀 8 selftest 통과 여부를 1차 기록으로 확인할 수 없다(`notes/log.md:313` 의 2차 서술뿐).
- `requested_ref: "master"`(`RJ:20`)는 브랜치라 시점이 고정되지 않는다. 기록된 HEAD 01489ad 가 있어 실해는 적다.

### 중요-6. 사후 탐색의 자유도(forking paths) [확인]
- `results.json` 은 8.7 MB 이고 A-F 에 run x step x role x 판독기 x latent 종류 x 레벨별 수치가 수천 개 들어 있다. 사전에 정한 주 수치가 없다(README 7, 10절, `hypotheses.md:344`). 이미 `notes/log.md:316-320` 이 step 1/6/12 와 일부 항목만 골라 옮겼다. 이 선택은 사후에 이루어졌고 근거가 적혀 있지 않다.
- 위험: reporter 나 논문 단계에서 그림이 되는 곡선(예: TF 대 OL)만 인용될 수 있다. 중요-1, 3 과 겹치면 "누적 때문"이라는 이야기로 굳어질 위험이 크다.

### 중요-7. D(크기 무관 대조 속성)는 크기와 맞춘 대조가 아니다 [확인 + 추정]
- 크기 라벨은 episode 안에서 상수다. D 의 속성(마스크 중심/bbox, 행동 누적합)은 시간에 따라 변한다. R² 의 분모(SST)가 step 마다 바뀐다. 예: (b) 첫 블록 `mask_centroid_x|r2|all` 의 rollout R² 는 0.586(step 1) -> 0.853(step 5) -> 0.716(step 12)(`RJ:143789-143802`)로 **오른 뒤 내린다**. 이는 초기 프레임에서 속성 분산이 작기 때문일 수 있다(추정). 크기의 R²-vs-step 곡선과 모양을 비교해 "크기 특이적" 여부를 판단하면 안 된다.
- 행동 누적합은 predictor 에 입력되는 행동의 함수다. rollout 의 시각 latent 에서 이것을 읽을 수 있다는 것은 세계 상태 보존이 아니라 행동 조건화를 반영할 수 있다(추정).

## 3. 사소

- **재현 점검의 범위** [확인]: `stage_repro` 는 test 행의 open-loop 전이 예측만 002 와 대조한다(`stages_an.py:380-431`). C/F 가 쓰는 **학습 행 rollout**, TF latent, untrained latent 는 002 에 기준값이 없어 검증되지 않는다. TF 에 대한 점검은 step 1 이 OL 과 같다는 것(`RJ:546` 등 0.0)뿐이다. 행동 정규화 통계도 002 함수(`model_io.action_stats_for_run`) 대신 006 자체 구현(`extract.action_stats_local`)으로 계산한다. 재현 차이가 작아 실해는 작아 보인다.
- **재현 차이의 계통성** [확인 + 추정]: 최대 차이 5개가 모두 `exp002_multi_60_ind_160_s2` 의 `trained` role 에서 나왔고 부호가 모두 음수다(`RJ:1025-1090`). 무작위 부동소수점 잡음보다는 그 run 의 어떤 차이(GPU 종류, 배치, 정규화 통계)로 보인다(추정). 크기(1e-4)는 B-F 의 효과보다 훨씬 작다.
- **E 는 새 정보가 아니다** [확인]: E 는 002 가 저장한 셀을 다시 집계한 것이다. `consistency_with_results002_json` 은 002 내부의 자기 일관성 점검이다(인코더 차이 5.8e-15, `RJ:1017`). 독립 재현으로 인용하지 말 것.
- **재시도 예산** [확인]: smoke 가 같은 결정적 설정 오류(접두사 누락)로 3/3 실패한 뒤 수정해서 다시 실행했다(`CHANGES.md:3-7`, `notes/log.md:313`). CLAUDE.md 는 "3회 실패하면 멈추고 원인을 보고"를 요구한다. 수정 전에 사용자 보고/승인이 있었다는 기록은 찾지 못했다. 또 `run_with_retries`(`base.py:231-248`)는 결정적 오류(FileNotFoundError)도 3회 재시도해 예산을 낭비하는 구조였다(현재는 사전 점검으로 보완). 표현도 어긋난다. CHANGES 는 "smoke(셀 9)"라고 쓰고 log.md 는 "첫 extract 시도"라고 쓴다. 결과 수치에는 영향이 없다(smoke 는 `smoke_extract.json` 만 쓴다, `run.py:178-197`).
- **그림과 중간 산출물 부재** [확인]: `analysis/` 에 PNG 가 없다(`notes/log.md:314`: Drive 에 7장). `transfer_pred.npz`, `pooled_tokens.npy`, `extract/*` 는 Drive 에만 있다. 저장소만으로는 A(per-episode npz 있음)와 E(002 셀 필요) 밖의 재계산이 불가능하다.
- **(a) 대 (b) 의 데이터 구성 차이** [확인]: (a) 는 ind 900, (b) 는 세 크기 x 300 이다(002 `config.yaml:29-30`). `unseen` role 의 보간 레벨은 (b) 의 학습 크기 사이에 놓인다. `a_minus_b` 는 "다중 크기 학습"의 효과와 "보간 위치/데이터 다양성"을 구분하지 못한다(002 에서 물려받은 설계).
- **선형 pooled probe 만 사용** [확인]: README 2절이 밝혔다. 선형으로 읽히지 않는다고 해서 정보가 소실된 것은 아니다. C 의 (a) OL 재학습 R² 0.217(step 12, `RJ:260327`)을 "정보 소실"의 근거로 쓰면 과장이다.
- **시드 n=3, bootstrap 은 평가 episode 만** [확인]: README 에 밝혀져 있다. 재학습 probe 의 시드 5개는 alpha 선택에만 영향을 줘서 사실상 같은 예측이다(README 3절). "probe 시드 평균"이 변동을 반영한다고 오해하면 안 된다.
- **(b) 재학습 OL 이 step 2 에서 TF 보다 높다** [확인]: 0.916(`RJ:225899`) 대 0.909(`RJ:220163`). 정의상 TF 가 유리한데 반대다. step 별 비교의 잡음 크기가 0.01 수준일 수 있다는 신호다(추정).

## 4. 대안 설명 (같은 결과를 더 단순하게)

1. **"복사가 최선"**: 크기는 정적이므로 프레임 0 복사(persistence, 0.894)가 학습된 predictor 보다 모든 step 에서 낫다. TF 가 OL 보다 높은 것도 "입력이 실제 latent 라서 복사분이 많다"로 설명된다. 크기 정보에 대한 predictor 의 동역학적 기여를 따로 가정할 필요가 없다.
2. **"뒤 프레임이 어렵다"**: 천장이 step 에 따라 떨어지므로(0.894 -> 0.820) rollout 하락의 일부는 predictor 와 무관하다.
3. **"분포 이동과 스케일"**: 전이 probe 의 하락(특히 (a) step 1 의 0.686, `RJ:243108`)은 재학습으로 대부분 회복된다(0.918, `RJ:260316`). 그러나 인코더에서도 재학습이 전이보다 0.03 높으므로 그만큼은 probe 학습 방식 차이다.
4. **"in-sample probe"**: C/F 의 조건 간 차이 일부는 probe 학습 행이 predictor 의 in-sample 인지에 따라 생긴다(중요-2).

## 5. 이 결과를 믿으려면 추가로 필요한 실험 (최대 3개)

1. **proprio 재설정 open-loop + latent 오차 측정(F 보강)**: OL 에서 매 step proprio 부분을 실제 인코딩 상수로 바꾼 rollout(action 교체와 같은 방식)을 추가하고, TF/OL/재설정-OL 의 pooled latent 와 실제 프레임 k pooled latent 사이의 거리를 step 별로 보고한다. 아울러 "1-step persistence"(실제 프레임 k-1 latent 에 전이/재학습 probe 를 적용해 라벨 k 로 평가)를 TF 옆에 둔다. 그래야 TF 가 입력 복사를 넘어 무엇을 하는지, OL-TF 차이 가운데 proprio 표류 몫이 얼마인지 분리된다. 추가 GPU 는 extract 수준(run 당 약 4.5분, `RJ:522` 등 `elapsed_s` 264-286 s)으로 추정한다.
2. **probe 학습 행의 in-sample 효과 통제**: world model 이 보지 않은 probe 학습 episode(각 `_train` split 의 301번째 이후, 또는 `_test` 의 101번째 이후)로 C/F 의 재학습 probe 를 다시 학습해 현재 값과 비교한다. 쉽게는 world model 의 0.1 validation episode 만으로 학습한 probe 와 비교한다. (a)-(b) 차이가 유지되는지가 핵심이다.
3. **공정한 하한과 코드 동일성 확인**: 학습 행의 untrained latent 도 추출해 untrained 에 재학습 probe 를 붙인 R² 를 보고한다(중요-4). 같은 실행에서 commit 01489ad 의 파일로 `snapshot_sha256` 과 `config_sha256` 을 다시 계산해 `RJ:9, 22` 와 대조한다. `logs/` 를 `.gitignore` 에 넣거나 dirty 판정을 추적 파일로 한정해(`git status --porcelain --untracked-files=no`) 다음 실행부터 dirty 가 의미를 갖게 한다(CPU 작업).

## 6. 결론

- 계산 경로 자체는 깨끗해 보인다. test 누수는 찾지 못했고, 002 재현 차이는 1e-4 수준이며, TF step 1 과 OL step 1 은 정확히 같다(0.0). 수치는 "기술"로는 쓸 수 있다.
- 그러나 README 의 질문 (1) 정보 소실인가 전이 실패인가와 질문 (4) 1-step 손실인가 누적인가에 답하는 근거로 쓰기에는 설계상 결함이 있다. 천장이 상한이 아니고, TF 가 입력 복사와 분리되지 않으며, OL 과 TF 사이에 proprio 되먹임 차이가 섞이고, 재학습 probe 의 학습 행이 in-sample 이며, untrained 기준선이 퇴화했다. 지금 단계에서 안전한 문장은 "TF 와 OL 의 전이/재학습 R² 차이는 step 에 따라 커졌다(값)"와 "persistence 가 모든 step 에서 rollout 과 TF 보다 높았다(값)" 정도다. "하락은 누적 때문", "정보는 남아 있다/소실됐다" 같은 인과 문장은 위 후속 실험 전까지 쓰지 말 것을 권한다.
- 후속 제안: 5절의 1번(proprio 재설정 + latent 오차 + 1-step persistence)이 가장 비용 대비 효과가 크다. README 에 중요-2(in-sample probe 학습 행)를 한계로 추가하는 것은 실험자 몫이다. 이 리뷰는 실험 파일을 수정하지 않았다.

## 확신도: 중간

- 높음인 부분: 중요-2(002 `data.py` 주석과 선택 로직으로 확인), 중요-5(경로와 호출 순서, `.gitignore` 로 확인), 중요-4(값과 `extract.py:245` 로 확인), 인용한 수치(`RJ` 행 번호로 확인).
- 낮추는 이유: 코드를 실행하지 못했다. 중요-1 의 proprio 표류 크기, 중요-3 의 "예측 > 천장" 원인, 재현 차이의 계통성 원인, 중요-2 가 수치에 주는 방향은 모두 추정이다. dirty 가 logs 만으로 생겼는지, 추적 파일 수정도 있었는지는 기록으로 구분할 수 없다. 8.7 MB 의 results.json 가운데 일부 블록(F, B, C 의 seed_summary, reproduction, encoder_reference, D 의 일부)만 읽었고 A 의 레벨별 기울기 표와 D 전체는 자세히 보지 않았다.
