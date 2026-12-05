# 010 source_separation_ib: 통계/데이터 리뷰 (analyst-stats)

작성: 2026-11-11. 입력은 `experiments/010_source_separation_ib/results.json`, `results/ib_scores.csv`, `results/predictions/*.npz`, `results/tasks_ts*.npz`, `experiments/005_inductive_bias_probe/results/ib_scores.csv`.
계산 코드(재실행 가능, 원본 수정 없음):
- `experiments/010_source_separation_ib/analysis/stats_recompute.py` (재현 검증; 출력 `analysis/stats_recompute_check.json`)
- `experiments/010_source_separation_ib/analysis/stats_power_effect.py` (분산 성분, 검정력, 효과 크기, 005 비교, 다중 비교, 상관; 출력 `analysis/stats_power_effect.json`, `.txt`, `fig_power_hf.png`)
- 환경: `~/miniconda3/envs/lab07/bin/python` (numpy, matplotlib; scipy 없음이라 df=2 t 분위수/ p 는 닫힌 식으로 직접 계산).
이하 "SRC" 는 출처. 별도 표기 없으면 pair group `all`, 점수는 `ib_scores.csv` 의 `score` 열.

## 1. 핵심 판단

1. **재현성은 확인됨.** ib_scores.csv 로부터 TOST/pairwise 28건(H-f 4 + pairwise 24)의 평균, sd, 90% CI, 상태가 results.json 과 최대 절대차 0 으로 일치하고 상태 불일치 0건. predictions npz 에서 지표를 독립 구현으로 다시 계산하면 4200행 전부에서 raw 최대차 1.8e-7, score 최대차 3.4e-6 (float32 수준). 즉 results.json 의 숫자는 저장된 예측과 코드 경로상 일관된다.
2. **H-f(TOST)는 네 표현 모두 `refuted`** 이고 이는 계산상 맞다. 다만 df=2 에서의 결론이라 "ours/pred_out6 의 d 가 -Δ 밖"이라는 증거는 약하다(단측 p 0.03, 아래 3절). enc_k12/random 만 압도적(d=-0.302).
3. **"pred_out6 ours ≈ random" 은 Δ=0.05 기준으로 동등(`supported`)이지만, 방향이 있는 차이도 검출된다.** R-IB 는 ours 가 random 보다 +0.0321 높고(과제 시드 3개 모두 같은 부호, 비보정 p=0.0036), D-IB 는 -0.0162 (p=0.036). 즉 "차이 없음"이 아니라 "차이가 Δ 보다 작음"이다. 이 차이는 Δ=0.03 으로 줄이면 R-IB 에서 동등성이 깨진다(R-IB CI [0.0265, 0.0378]).
4. **encoder 쪽은 D-IB 에서 큰 분리가 있다.** enc_k12 ours - random: D-IB +0.154 (CI [0.116, 0.192], refuted), R-IB +0.0147 (CI [-0.004, 0.034], supported, p=0.15). 따라서 005 의 pred_out6 에서 ours≈random 인 것은 인코더 단계에서는 D-IB 차이가 있던 것이 predictor 출력에서 사라진 형태다(SRC: results.json `analysis.pairwise_differences`). 단, D-IB 는 포화 지표라 이 해석의 무게는 낮다(3절 D).
5. **검정력은 이 설계(n=3, df=2)에서 낮다.** "supported" 가 나오려면 d 의 sd 가 0.0297 미만이어야 하고(참 평균 0 일 때도), 관측 sd 0.0227 (pred_out6/ours)이면 참 평균 0 에서도 지지될 확률이 약 64%. 그래서 `supported` 는 유리하게 나오는 경우가 sd 가 작은 비교에 몰려 있고, 다중 보정(Bonferroni 28)을 하면 supported 16건 중 11건이 inconclusive 로 바뀐다.
6. **005 재현은 대체로 성공.** 과제 시드 2000 pred_out6 에서 baseline(area, oracle, oracle_linear, const, noninf)은 700행 비교에서 비트 단위로 동일, ours/random 은 raw 최대차 0.0067. |d| 0.0872(005) vs 0.0887(010)은 head 시드 쌍 비교에서 차이 -0.0015, paired se 0.0033, t=-0.44 로 잡음 범위다.

## 2. 근거

### 2.1 재현 (할 일 1)
| 항목 | 값 | SRC |
|---|---|---|
| CSV -> TOST/pairwise 재계산 vs results.json 최대 절대차 (mean, sd, CI 양끝) | 0 (상태 불일치 0, 28건) | `analysis/stats_recompute.py` 출력 (`stats_recompute_check.json: csv_tost_maxdiff`) |
| npz 예측 -> raw 지표 (4200행, 독립 구현: 쌍 마스크, 같음 비율, 정규화 oracle=oracle_mlp, D 는 const 기준, R 은 iid 기준, noninf 시드 6000+head) | raw 최대차 1.80e-7, score 최대차 3.41e-6, 최악 행 (ts2001, pred_out6, ours, D-IB_area=, all, head 4) | 같은 스크립트 (`preds_raw_maxdiff`, `preds_score_maxdiff`) |
| ib_scores.csv 구조 | 4200행 = 2 layer x 7 model x 5 metric x 4 group x 15 (과제 3 x head 5); score 결측 0 | 직접 집계 |

주의: layer 별 `area/oracle/oracle_linear/noninf/const` 행은 같은 값의 복제다(enc_k12 와 pred_out6 에서 동일, 예 area D-IB 1.0510). 독립 관측이 아니므로 행 수를 표본 수로 세면 안 된다. 재현 검증에서는 oracle 을 `oracle_mlp` 로 썼고 일치했으므로 이 기본값이 맞다.

### 2.2 검정력 (할 일 2)
설정: df=2, 단측 t 임계값 2.920 (코드 `src/exp010/stats.py` T95), Δ=0.05. 관측된 H-f d 의 과제 시드 간 sd(단위 sd) 와 head 시드 내 sd (SRC: `stats_power_effect.json: varcomp_d_area`).

| 표현 | d 평균 | 단위 sd (과제 시드 3개의 head 평균 d 의 sd) | head 시드 내 sd (과제 시드 평균) | head 내 sd/√5 | ICC 추정 |
|---|---|---|---|---|---|
| enc_k12/ours | -0.0880 | 0.0120 | 0.0170 | 0.0076 | 0.23 |
| enc_k12/random | -0.3025 | 0.0101 | 0.0207 | 0.0092 | 0.04 |
| pred_out6/ours | -0.0999 | 0.0227 | 0.0162 | 0.0072 | 0.64 |
| pred_out6/random | -0.0903 | 0.0162 | 0.0126 | 0.0056 | 0.59 |

해석:
- 단위 sd 는 (과제 시드 효과) + (head 잡음/√5) 의 합이다. pred_out6 에서는 과제 시드 간 변동이 우세(ICC 0.6), enc_k12 에서는 head 잡음이 우세. 분산 성분은 3x5 균형 설계의 one-way 추정이고 df=2 라 자체가 매우 불안정하다.
- sd 추정치 자체의 90% 신뢰 구간: s 에 [0.578, 4.415] 를 곱한 범위 (df=2, chi2 0.95=5.991, 0.05=0.1026; `sd_ci90_factor_df2`). 예를 들어 pred_out6/ours 의 sd 0.0227 은 참값이 0.013 에서 0.100 사이일 수 있다는 뜻이다. 사실상 sd 를 모른다.
- TOST `supported` 가 가능한 조건 (Monte Carlo 40000회, `power_equiv_n3`, 닫힌 식 `max_abs_mean_for_support_given_sd`):
  - 참 평균 0 에서도 sd > 0.0297 이면 지지 불가능 (CI 반폭 2.920 sd/√3 가 Δ 를 넘음).
  - sd 별로 지지 가능한 최대 |평균|: sd 0.005 -> 0.0416, 0.010 -> 0.0331, 0.012 -> 0.0298, 0.0227 -> 0.0117, 0.030 -> 음수(불가능).
  - 참 평균 0 에서 지지 확률: sd 0.010 -> 99.9%, 0.012 -> 98.8%, 0.0227 -> 64%, 0.030 -> 40%. 참 평균 0.02 일 때: sd 0.010 -> 93%, 0.0227 -> 44%.
  - sd=0.0227, 참 평균 0 일 때 단위 수(과제 시드)별 지지 확률: n=3 64%, 4 90%, 5 98%, 6 99.6%. 참 평균 0.02 일 때: n=3 44%, 5 78%, 8 95%.
- refuted(CI 전체가 -Δ 밖) 검출력: 참 평균 -0.088 이면 sd 0.012 에서 95%, sd 0.0227 에서 60%, sd 0.04 에서 30%. 참 평균 -0.06 이면 sd 0.012 에서도 26%.
- 정리: pairwise 에서 sd 가 작은 비교(예: R-IB enc/ours vs pred_out6/ours sd 0.0010, 두 표현이 같은 head/과제 잡음을 공유)는 검정력이 충분하지만, sd 가 0.02 대인 비교(D-IB enc 간)는 지지/반증 모두 약하다.
- H-f `refuted` 의 단측 p (H0: |d| ≤ 0.05, df=2): enc_k12/ours 0.016, enc_k12/random 0.0003, pred_out6/ours 0.031, pred_out6/random 0.025 (`hf_refute_p`). 네 개 중 세 개는 α=0.05 바로 안쪽이다.

### 2.3 이 불확실성이 포함하지 않는 것 (표본 단위 문제)
- 과제 시드 3개는 5-A 레벨 라벨과 D_k 만 바꾼다. **평가 입력(seed 1000, 900개), 인코더/predictor 학습 시드(seed 0 하나), random-init 시드(1234 하나)는 고정**이다 (SRC: config.yaml `seeds.eval`; README "알려진 한계"; hypotheses 010 절). 따라서 CI 는 "라벨 과제 + head 초기화" 변동만 반영하고, 모델 학습 변동, random-init 한 번의 추출, 평가 입력 표본 변동은 반영하지 않는다. 신뢰구간이 실제 모집단 CI 보다 좁다고 봐야 한다 (추정).
- 특히 "ours vs random(predictor)" 의 random 은 seed 1234 하나의 초기화다. random-init 의 변동이 ±0.03 급이면 pairwise 차이 부호가 바뀔 수 있으나 이 데이터로는 알 수 없다.
- head 시드 5개는 과제 시드 안의 반복이라 독립 단위가 아니다. 15개 셀을 단위로 쓰면 df=14 가 되지만 의사반복이므로 쓰지 않는 것이 맞다(사전 지정도 과제 시드 단위).

### 2.4 효과 크기 해석 범위 (할 일 3)
기준선 점수 (SRC: `ib_scores.csv` 재집계 `stats_power_effect.json: scores_all`, `H_f_d_by_model`; 모두 과제 시드 평균):

| 지표 | const | noninf | area | oracle_linear | oracle(mlp) | enc ours | enc random | out6 ours | out6 random |
|---|---|---|---|---|---|---|---|---|---|
| R-IB score | 1.000 | 0.000 | 0.768 | 1.000 | 1.000 | 0.716 | 0.701 | 0.750 | 0.717 |
| D-IB score | 0.000 | 1.609 | 1.051 | 0.776 | 1.000 | 1.034 | 0.881 | 1.019 | 1.035 |
| H-f d | 0 | +0.884 | -0.166 | -0.158 | 0 | -0.088 | -0.302 | -0.100 | -0.090 |

- 정규화: D-IB 는 const(raw 0)와 oracle_mlp(raw 0.311)를 기준으로 하므로 score = raw/0.311, **상한이 없다.** iid 무정보 모델이 D-IB 1.609, 면적만 쓰는 area 모델이 1.051 로 oracle(1.000)보다 높다. 즉 D-IB score 가 1 근처라는 것은 "물리 상태를 안다"가 아니라 "예측이 레벨 쌍에서 자주 갈린다"에 가깝다. 005 에서 H-e 가 `area_baseline_saturated` 로 평가 불가였던 것(005 results.json `verdicts`)과 같은 문제가 010 의 D-IB 에도 남아 있다 (area 점수 1.051 > 0.95 포화 임계).
- R-IB 는 [noninf 0, oracle 1] 안에 있고 area(0.768)가 천장에 가깝다. ours/random 모두 area 보다 낮고 0.70-0.75 에 모여 있다. ours-random 차이 0.032 는 oracle-area 간격(0.232)의 약 14%, 0.0147(enc)은 약 6%.
- H-f d 는 oracle=0 (정규화로 정의상 0), area=-0.166 이 "면적 단서만 쓰는 모델"의 기준점이다. Δ=0.05 는 area 기준 간격의 30%. pred_out6 ours d=-0.100 은 area 간격의 60%, random 54%, enc_k12 ours 53%. enc_k12 random -0.302 는 area 기준점의 1.8배로 area 모델보다도 더 area= 쌍에서 약하다 (random 인코더 -> 면적 외 정보 부족이라는 가설과 일관되나, 이 수치만으로 확정은 못 함).
- 따라서 **해석 가능한 범위 제안**: (a) 같은 표현 간 차이 |Δscore| < ~0.02 는 head 잡음(head 내 sd 0.01-0.05) 수준이라 "차이 없음"으로 둔다. (b) 0.02-0.05 는 방향은 말할 수 있으나 크기는 Δ 안이므로 "작은 방향성 차이". (c) 0.05 이상(예: D-IB enc ours-random 0.154, d 의 enc random -0.302)은 큰 차이. (d) H-f 는 d 를 oracle(0)과 area(-0.166) 사이의 위치로 보고하는 것이 Δ 판정보다 정보가 많다. 이 구간 설정은 데이터로부터의 제안이고 사전 확정값이 아니다(추정).
- pred_out6 ours - random 의 d 차이는 -0.0096 (과제 시드별 -0.0030, -0.0080, -0.0176; sd 0.0074; 90% CI [-0.0221, 0.0030]; p=0.16). 즉 면적 단서 의존도 면에서는 ours 와 random 이 구별되지 않는다 (SRC: `d_ours_minus_random_pred_out6`).

### 2.5 005 와의 재현성 (할 일 4)
SRC: `stats_power_effect.json: repro005*`. 비교 대상: 005 `results/ib_scores.csv` vs 010 의 task_seed 2000, layer pred_out6 (700행 대 700행, 키 완전 일치).
- baseline 5종(area, oracle, oracle_linear, const, noninf)은 raw 가 비트 단위 동일 (500 행 정확 일치 중 baseline 전부). 따라서 head 학습과 과제 생성은 결정적이고 시드/과제 시드 2000 이 같다.
- 차이는 ours/random 에만 있고 raw 최대차 0.00669, score 최대차 0.0221 (700행 전체). 원인은 010 이 004/005 특징 캐시를 Colab 에서 재생성했고 원래 파일과 비트 비교를 못 한 것(README "원래 파일이 없어 비트 단위 비교는 할 수 없다")과 GPU 비결정성이 가능하나 확정 못 함(추정).
- head 시드별 score 차이 (010-005) RMS: ours R-IB 0.0018, D-IB 0.0058, area= 0.0050, area≠ 0.0060; random R-IB 0.0030, D-IB 0.0052, area= 0.0076, area≠ 0.0051. 최대 0.0126 (random, area=).
- 질문하신 d: ours 005 -0.08718, 010 -0.08866 (차이 -0.00148, head 시드 쌍 sd 0.00745, se 0.00333, paired t=-0.44). random 005 -0.08800, 010 -0.08564 (차이 +0.00236, se 0.00122, t=1.92). 둘 다 head 시드 간 sd(0.0166, 0.0104)보다 작은 변화이고 Δ=0.05 의 4.7% 이하. 중요한 것은 재현의 결론("ours 의 d 는 약 -0.09, random 과 구별 안 됨")이 같다는 점이다.
- 그러나 같은 head 시드에 대해 d 는 ours 가 005 대비 5개 중 4개에서 더 음수(-0.0033, -0.0047, -0.0026, -0.0081, +0.0113)로 부호가 섞여 있어 체계적 편향이라 보기는 어렵다.
- 005 의 config_sha256 이 저장소 config 의 현재 sha 와 다르다는 기록(README)은 남아 있어 완전 동일 조건 보증은 아니다. `code_version.git_status_dirty=true` 이고 무엇이 dirty 였는지 미확인(results.json `code_version`)이며 `pilot=true` 로 본 실행됨.

### 2.6 다중 비교와 지표 간 의존성 (할 일 5)
**검정 개수:** results.json 에는 H-f 4건 + pairwise 24건 (6 쌍 x 2 지표 x 2 그룹) = 28건. 추가로 R-IB_fold, D-IB_area=, D-IB_area≠ 의 표현별 점수도 있으나 검정은 아니다. 사전 확정은 "H-f TOST 판정"과 "표현 간 비교 보고"뿐이고 pairwise 24건은 탐색적 보고로 취급하는 것이 안전하다.
- 보정하지 않은 90% CI 기준: pairwise supported 16, refuted 6, inconclusive 2 (SRC: `delta_sensitivity["0.05"]`).
- 28건 Bonferroni(단측 0.05/28 -> df=2 t 임계값 16.69, 닫힌 식 `tq(1-0.05/28)`)로 보정하면 pairwise: supported 16 -> 5 (11건 inconclusive), refuted 6 -> 0 (전부 inconclusive); 유지된 supported 5건. H-f: enc_k12/random 만 refuted 유지, 나머지 셋은 inconclusive (CI 예 pred_out6/ours [-0.318, 0.118]) (SRC: `pairwise_status_change_bonf28`, `hf_status_bonf28`). 이 임계값은 매우 보수적이고(df=2 에서 t 가 급증) 실질적으로 이 설계는 보정 하에서 판정력이 없다는 뜻이다. 12건(headline)으로 줄여도 임계값 10.89.
- **Δ 민감도** (`delta_sensitivity`): H-f 는 Δ≤0.05 에서 4/4 refuted, Δ=0.08-0.10 에서 enc_k12/random 만 refuted 이고 나머지 3개 inconclusive, Δ=0.15 에서는 3개 supported + enc random refuted. 즉 H-f 의 방향("refuted")은 Δ=0.05 선택에 의존한다(사전 확정은 Δ=0.05). 이것은 오해 소지가 있는 결과가 아니라 정상 동작이나, Δ 의 값이 결론을 결정한다는 점을 보고서에 명시해야 한다.
- **같은 데이터에서 온 지표들의 의존성:**
  - D-IB 계열: D-IB_area≠ 는 D-IB 와 15셀 상관 0.999-1.000 (pred_out6/ours 0.999, enc_k12/ours 1.000 등), D-IB_area= 와는 0.74-0.92. area≠ 쌍이 전체 레벨 쌍의 대부분이라 D-IB ≈ area≠ 이다. 따라서 d = area= - area≠ 는 사실상 area= 쌍 하나의 성분이 지배하며 D-IB 와 H-f 는 독립 증거가 아니다 (SRC: `corr15_metrics_*`).
  - R-IB 와 D-IB: 15셀 상관은 약함(-0.31~0.01, enc_k12/random 에서 -0.69~-0.82로 과제 시드 효과 영향 가능). 같은 예측에서 나오지만 쌍 집합이 서로소(같은 상태 vs 다른 상태)라 거의 독립이다.
  - 표현 간: 같은 (과제 시드, head 시드) 안의 4개 표현은 같은 oracle/const/noninf 정규화 분모와 같은 head 초기화를 공유한다. 15셀 상관 R-IB 0.50-0.81, D-IB 0.35-0.91. 과제 시드 효과를 제거해도 D-IB 에서 0.42-0.92(pred_out6 ours vs random 0.77, enc ours vs pred ours 0.87), R-IB 는 -0.32~0.54 로 약함 (`corr_within_ts_D`, `corr_within_ts_R`). 그래서 D-IB 의 쌍 비교는 공통 잡음이 상쇄되어 sd 가 작게 나오는 반면 R-IB pred_out6 ours-random 은 셀 수준 sd 0.0102 vs 독립 가정 0.0090 으로 상쇄가 없다.
  - 6개 쌍 차이는 4개 표현 평균에서 파생된 선형 결합이라 독립 6건이 아니다(자유 차이는 3개). group `all` 과 `ood_any` 도 중첩(`ood_any` 쌍은 `all` 의 부분집합)이라 결과가 비슷하게 나오는 것이 당연하며 독립 반복이 아니다.
  - 과제 시드 간 D-IB all 의 분산 성분 추정치는 음수(-0.00014 ~ -0.00030)로 0 으로 간주해야 한다. 즉 D-IB 점수의 과제 시드 간 변동이 head 잡음/√5 로 설명되고 과제 시드를 늘리는 것보다 head 시드를 늘리는 것이 sd 를 줄인다. R-IB 와 d 에서는 ICC 0.2-0.9 로 과제 시드 효과가 있다.

## 3. 가능한 대안 해석

A. **"우연/시드 운" 평가.** 결과의 큰 효과(enc_k12 random d=-0.302, D-IB enc ours-random +0.154, R-IB enc_k12 ours vs pred_out6 ours -0.0335 (sd 0.001, 과제 시드 3개 모두 같은 부호))는 우연으로 설명하기 어렵다(비보정 p ≤ 0.007 수준, 효과가 sd 의 6-30배). 반면 ours vs random(pred_out6) 의 작은 차이들(R-IB +0.032 p=0.004, D-IB -0.016 p=0.036, d 차이 -0.0096 p=0.16)과 Δ 근처의 H-f(pred_out6 ours -0.100 단측 p 0.031)는 df=2 에서 비보정 값이고, 다중 보정하면 전부 사라지므로 시드 운과 구분할 수 없다. 단위가 3 개이기 때문에 "3개 모두 같은 부호"조차 우연확률 2*(1/2)^3 = 0.25 이다.
B. **포화(ceiling) 때문에 ours≈random.** pred_out6 에서 D-IB score(1.02-1.04)는 area 모델(1.051)과 같고 oracle 위다. 지표가 모델 간 차이를 구별할 수 있는 영역에 있지 않다면 "같다"는 결과는 predictor 의 속성이 아니라 지표의 속성일 수 있다. R-IB 는 area(0.768)에 가깝게 포화하며 ours/random 은 그 아래에 모여 있다. 이 해석은 데이터와 양립한다.
C. **재생성 특징의 영향.** 010 은 캐시를 재생성했고(R2/R3, README) 원래 값과 비트 일치를 확인하지 못했다. 영향은 head 시드 쌍 비교에서 score RMS 0.002-0.008 로 Δ 의 16% 이하이며 결론을 바꿀 크기는 아니다.
D. **단일 학습 시드/random-init 시드.** ours-random 비교는 모델 한 개 vs random-init 한 개이다. predictor 학습 시드 변동이 크면 "ours≈random" 은 학습 시드 하나에서의 현상일 수 있다. 이 변동은 현재 CI 에 들어 있지 않다.
E. **Δ=0.05 의 의미.** 사전 확정이지만 근거는 "제안값"이다. oracle-area 간격(R-IB 0.232)과 area 의 d 간격(0.166)에 대해 22%와 30%이므로 "작은 차이"의 정의로는 느슨한 편이고, head 내 잡음(0.01-0.05)과 같은 크기다. Δ 가 잡음 크기와 비슷해서 TOST 가 잡음에 쉽게 걸린다.
F. **정규화 혼용.** R 은 iid 기준, D 는 const 기준이다(config `normalization`). 두 지표의 score 크기를 직접 비교하거나 합치면 안 된다. `score_alt` 열(반대 기준)로 민감도는 이 리뷰에서 확인하지 않았다.

## 4. 확신도

- **계산 재현성: 높음.** 두 경로(CSV, npz 예측)에서 독립 구현으로 일치(최대차 3.4e-6).
- **큰 효과(enc_k12 ours vs random 의 D-IB, enc random 의 d, R-IB 표현 간 부호)가 실재: 중간.** 효과/ sd 가 크고 일관되지만 단위가 3 이고 학습/평가 입력은 고정이다.
- **"pred_out6 에서 ours ≈ random(Δ=0.05)": 낮음-중간.** Δ 안인 점은 계산상 맞지만 검정력이 낮고(sd 가 0.02 대이면 참 평균 0 에서도 64%), Bonferroni 에서 일부 소실되며, 같은 비교에서 R-IB +0.032 방향 차이가 검출된다.
- **"H-f refuted": 낮음-중간.** 계산은 맞고 Δ≤0.05 에서는 4/4 이지만 단측 p 0.016-0.031(df=2), Δ≥0.08 에서는 enc_k12/random 외 inconclusive.
- 전체 결론 확신도: **낮음-중간.** 이유: 과제 시드 3개(df=2), 모델 학습 시드/평가 입력/random-init 고정, D-IB 포화, 28건 검정 미보정, 재생성 특징 비트 비교 불가, `pilot=true` 와 dirty git.

## 5. 사람에게 제안할 다음 단계

1. 결과를 확정 주장으로 쓰기 전에 H-f 와 pairwise 를 "탐색적, 낮은 검정력"으로 표시하고, 보고서에는 CI 와 단위 수 3, sd 의 불확실성(df=2 에서 0.58-4.4 배)을 같이 쓴다. `refuted`/`supported` 단어 단독으로 쓰지 않는다.
2. 가장 효율적인 보강은 **과제 시드를 3 -> 6 이상으로 늘리는 것**(n=6 이면 sd 0.0227, 참 평균 0 에서 동등성 지지 확률 99.6%; 평균 0.02 에서 87%). 다만 D-IB 는 과제 시드 분산이 0 에 가까워서 head 시드 증가(5 -> 10 이상)가 더 싸다. 둘 다 새 GPU 실행이라 사람 승인 필요(CLAUDE.md).
3. **ours vs random 비교의 학습 시드/random-init 시드 변동**을 넣는 별도 실험을 제안: 최소 predictor 학습 시드 2-3개와 random-init 시드 2-3개. 현 설계는 이 변동을 알 수 없다.
4. D-IB 포화 해소: D-IB 를 area 모델/noninf 를 기준으로 재정규화하거나, 포화 임계(0.95)를 통과하지 못하므로 D-IB 결론은 보조로만 쓰는 방침을 사람이 결정한다. R-IB 와 H-f d(oracle=0, area=-0.166 사이의 위치)를 주 지표로 하고 ours-random d 차이(-0.0096, CI [-0.022, 0.003])를 별도 보고하는 것을 제안.
5. Δ 선택은 사전 확정이므로 바꾸지 않되, 보고서에 Δ 민감도 표(0.02/0.03/0.05/0.08/0.10/0.15; `analysis/stats_power_effect.json: delta_sensitivity`)를 첨부한다. 다음 실험의 Δ 는 head 잡음 sd 와 기준선 간격(이 보고서 2.4절)에서 정당화하고 가설 확정 기록에 남긴다.
6. 재현 이슈 정리: `git_status_dirty=true` 의 원인을 확인(Colab 에서 dirty 가 무엇이었는지)하고 재생성 캐시 sha256 을 `cache_record.json` 과 비교한다. `pilot: true` 로 본 실행된 것은 사용자가 확인했으므로 results.json 해석 문서에 명기만 한다.
7. 분석가 간 의견이 갈리면 합치지 않고 그대로 보고(규칙). 이 리뷰는 prior/skeptic 파일을 읽지 않았다.

## 부록: 파일
- `experiments/010_source_separation_ib/analysis/fig_power_hf.png`: 좌 동등성 검정력 곡선(sd 0.010/0.0227/0.030), 우 표현별 d(과제 시드 점, 90% CI, Δ 밴드, area/oracle 기준선).
- `experiments/010_source_separation_ib/analysis/stats_power_effect.txt`, `.json`: 위 모든 수치의 원출력.
- 한계: Monte Carlo 검정력은 정규 가정, 균형 3x5 설계의 one-way 분산 성분 추정은 df 작아 불안정, 지표 간 상관은 15셀(비독립) 기준.
