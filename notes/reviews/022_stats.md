# 022_step_block_heatmap 통계 리뷰 (analyst-stats)

작성: 2026-11-25. 관점: 수치, 효과 크기, 시드/잡음. 입력: experiments/022_step_block_heatmap/{config.yaml, README.md, CHANGES.md, results.json, analysis/main/}, notes/hypotheses.md "후보 R", 006 results.json (F), 004 results.json/results/depth_r2.csv (pilot). 다른 분석가 파일은 읽지 않았다.
계산 코드와 산출물은 모두 `/home/jaekyungkim/mylab/experiments/022_step_block_heatmap/analysis/review_stats/` (아래 "코드 위치" 참조). 실험 코드/config 는 수정하지 않았다. GPU 사용 없음 (CPU, `~/miniconda3/envs/lab07/bin/python`).

표기: R2 = results.json 의 `r2_unseen` (기본), 3 학습 seed 의 평균 +- 표본 SD (ddof 1), n=3. "OL/TF/RST" = open_loop / teacher_forced / open_loop_proprio_reset. step 은 1..12, 노드 h0..h6, out. 별도 언급이 없으면 retrained probe, 평가 레벨은 unseen (a026 a040 a080 a125 a200 a248, 600 에피소드).

## 0. 한 문단 요약

- 수치는 results.json 과 일관되고 점검 4 는 재현된다 (최대 |022-006| = 7.26e-7, 허용 0.005 의 약 1/7000). pooled.npy 에서 독립 재계산한 16 칸이 저장 값과 1e-14 수준으로 일치한다 (alpha 는 저장된 값을 썼으므로 alpha 선택 자체는 재검증하지 않았다).
- TF 모드의 step 축 변화 (step 1 -> 12 에서 -0.11 ~ -0.12) 는 입력 노드 h0 (= 실제 프레임의 인코더 토큰, seed 와 무관) 에서 이미 같은 크기로 나타난다 (h0: -0.123, out: single -0.123, multi -0.109). 한 step 안의 노드 변화 (out-h0) 는 |평균| <= 0.022 (unseen), seed SD 0.001-0.013 수준이다.
- OL 모드는 큰 효과 (single_ind step 12 에서 R2 0.217, multi 0.613; TF 는 0.795, 0.805) 이고, 학습 seed 사이에서도 일관된다 (3/3). 단 OL 에서 "step 사이 변화" 와 "다음 step 안의 노드 변화" 는 같은 숫자다 (아래 3 절). 두 변화를 독립 효과로 비교하면 안 된다.
- 노드 사이 (인접 노드) 변화의 typical 크기 (TF 에서 중앙값 0.002-0.0035) 는 seed SD 중앙값 (0.0024-0.0026) 과 같은 규모다. 즉 TF 히트맵의 노드 방향 요철 대부분은 seed 3개로는 잡음과 구분되지 않는다.
- proprio 재설정 (RST) 은 OL 과 사실상 같다 (R2 차이 평균 |d| 약 3e-4, 최대 0.0095; seed SD 의 0.4 배 이하, 한 칸 제외).
- 재학습 / fixed_ruler / transfer probe 의 차이는 probe 가 맞춰진 자리 (칸 자신 / 같은 노드의 TF 12 step / 실제 인코더 토큰) 가 다르기 때문에 생기고, 레벨별 평균 예측의 기울기와 편향 (bias) 이 어떻게 달라지는지로 측정된다 (5 절). 어느 probe 가 "맞다" 는 이 데이터로 판정하지 않았다.
- seed 3개의 한계: 아래 8 절.

## 1. 데이터 구조와 유효 표본 (측정 사실)

- 행 1800 (학습 900 = a060/ind/a160 각 300, test 900 = 9 레벨 x 100). `data_facts` 에서 확인. 라벨 (log nominal area ratio) 은 에피소드 상수이고 모든 step 에서 같다. 따라서 라벨 값은 9개뿐이고 레벨당 100 에피소드는 같은 라벨의 반복이다. R2 의 분산 대부분은 레벨 평균 (아래 4 절: between-level) 에서 온다.
- 평가 에피소드 (test 900) 는 6 모델, 12 step, 8 노드, 3 모드 모두에서 같다. 칸들은 독립이 아니다.
- TF 의 h0 는 실제 프레임의 인코더 토큰 (z 앞 384) 이라 학습 seed 와 조건에 상관없이 같다: `r2_unseen` h0 TF 가 single_ind 와 multi 사이에서 최대 2.7e-5 차이 (probe seed 의 GroupKFold 만 다름). 따라서 TF h0 의 seed SD 는 0 에 가깝고, TF h0 에서 보이는 step 추세는 모델 성질이 아니라 데이터 (프레임) 성질이다.
- 분산 정의: role 별 R2 의 분모 (SST) 가 role 마다 다르다. 공통 라벨 분산 `common_label_variance_all_test_episodes` = 0.49999. trained role (3 레벨) 과 unseen role (6 레벨) 의 R2 는 직접 비교하면 안 된다 (아래 6 절).

## 2. 재현과 점검

| 항목 | 결과 | 계산 위치 |
|---|---|---|
| 점검 4 (out, unseen, transfer/retrained, OL/TF, 6 run x 12 step) | 직접 재계산: 최대 |022-006| = 7.257e-7, 비교 288 개 (24 조합 x 12 step), results.json 의 보고 값과 같음. 다른 role (trained, all) 도 최대 7.26e-7. MAE unseen 도 최대 7.55e-7 | `a7.py` |
| 허용 0.005 대비 | 실제 차이가 허용치의 약 1/7000 이다. 사실상 같은 특징을 같은 probe 로 다시 읽은 것이라 "독립 재현" 이 아니라 "파이프라인 동일성 확인" 이다 (같은 체크포인트, 같은 행, 같은 코드 경로. 추정: 같은 L4 GPU 종류) | |
| 점검 3 (step 1 에서 세 모드 동일) | results.json `check3_all_rows`: 6 run 모두 max abs diff 0.0. 점검 1, 2 는 extract_meta 에 있고 모두 통과 (rel 0.0 ~ 3.3e-7). 점검 1, 2 는 첫 배치에서만 실행 (CHANGES 2) | `a1.py` 등 / results.json |
| 독립 재계산 (pooled.npy 에서 내 ridge, 저장된 alpha 사용) | 16 칸 (single_ind s0, multi s1; retrained 10, fixed_ruler 6; OL/TF, h0/h3/out, step 6/12) 에서 probe seed 평균 R2 가 저장 값과 |차이| <= 3.1e-14 | `a5.py`, `recompute_cells.json` |
| mode_diff 재계산 | OL-TF (retrained, single, unseen) 를 cells 에서 재계산한 값과 seed_summary 가 정확히 일치 (최대 차 0.0) | `a7.py` |

## 3. 한 step 안의 노드 변화 (out - h0) 와 스텝 사이 변화

### 3.1 TF 모드

retrained, unseen (표본: seed 3개; "3/3" 은 세 seed 의 부호가 같은 수):

- single_ind: out-h0 = step 1 0.000, step 2 +0.020 (SD 0.013), step 6 +0.022 (0.003), step 9 -0.003, step 12 0.000 (SD 0.010). 전 step 의 |평균| <= 0.022. 부호 일관성 3/3 인 step 은 12 개 중 8 개.
- multi_60_ind_160: out-h0 = step 1 -0.005 (0.002), step 2 -0.015 (0.006), step 6 +0.011 (0.001), step 12 +0.010 (0.004). |평균| <= 0.015.
- trained role (참고, r2 분모가 다름): multi 의 out-h0 가 step 1 0.000 -> step 12 +0.051 (SD 0.003, 3/3) 로 step 과 함께 단조에 가깝게 커진다 (step 4 +0.014, 8 +0.014, 10 +0.022, 11 +0.031). single 은 반대로 음수 (-0.004 -> -0.044 까지, 3/3).
- step 축: out 의 step 12 - step 1 = single -0.123 (SD 0.014), multi -0.109 (SD 0.006); 같은 값이 h0 에서 -0.123 (SD 0.000). 즉 TF 에서 step 에 따른 하락의 대부분은 h0 (실제 프레임 인코더 토큰) 에 이미 있고, 블록이 더하거나 빼는 양 (out-h0) 은 그 1/5 이하다.
- 평가 에피소드 부트스트랩 (레벨 층화, 300 회, 3 seed 평균; `a9.py`): TF out-h0 step 6 single +0.022 [0.016, 0.028], multi +0.011 [0.006, 0.015]; step 2 single +0.020 [0.018, 0.023], multi -0.015 [-0.018, -0.012]. 에피소드 표집 잡음만 반영한 구간이고 seed 변동은 포함하지 않는다. 구간이 0 을 포함하지 않아도 효과의 크기는 0.01-0.02 다.

### 3.2 OL 모드 (retrained, unseen)

- single_ind: out-h0 = step 1 0.000, step 3 -0.010, step 4 -0.063 (SD 0.018), step 5 -0.130 (0.037), step 6 -0.219 (0.056), step 7 -0.119 (0.037), step 8 -0.062, step 9 -0.046, step 12 -0.019. 최대 하락이 step 6 에 집중. step 12 - step 1 (out) = -0.701 (SD 0.036; seed 값 -0.741, -0.672, -0.689).
- multi: out-h0 가 step 1 -0.005 에서 step 12 -0.050 (SD 0.011) 까지 거의 단조 (12 step 모두 3/3 같은 부호). step 12 - step 1 (out) = -0.300 (SD 0.045).
- seed SD 가 가장 큰 칸은 single OL 의 step 6-7 (SD 약 0.08-0.09, `fig1_heat_mean_sd.png`): 하락이 일어나는 step 이 seed 마다 약간씩 어긋나서 생기는 분산으로 보인다 (추정). 누적 블록 수 6(k-1)+n 에 대해 그리면 세 seed 가 하나의 시그모이드 모양을 따른다 (`fig2_ol_cumulative_depth.png`; single 은 누적 블록 약 25-45 구간에서 0.8 -> 0.4).

### 3.3 OL 에서 within-step 과 between-step 은 같은 숫자다 (중요)

retrained probe 에서 OL 의 h0(k+1) 칸 R2 와 out(k) 칸 R2 는 |차이| <= 4e-4 이다 (4 개 (조건, role) 모두; `a8.py` 말미 출력). 이유 (구조): 점검 2 에서 OL 의 step k+1 입력은 step k 출력과 같고, 라벨이 step 에 상관없이 같으며, retrained probe 는 표준화와 절편이 있어서 위치 임베딩 같은 상수 이동에 무감하다. 따라서 OL 에서 out(k+1)-out(k) 는 out(k+1)-h0(k+1) 과 같다. 즉 "스텝 사이 변화" 와 "한 step 안의 노드 변화" 가 따로 있는 두 효과가 아니고 같은 양을 두 방식으로 부르는 것이다. 표 1 의 "mean |out-h0| 대 mean |인접 step 변화|" 가 거의 같게 나온다 (single 0.062 / 0.067, multi 0.026 / 0.028) 는 것이 그 결과다. TF 에서는 h0(k+1) 이 실제 프레임 k 이므로 두 변화가 독립이다 (0.009 / 0.016, 0.009 / 0.014).
fixed_ruler 에서는 이 항등이 성립하지 않는다 (h0(k+1) 와 out(k) 의 차이 평균 0.05-0.13). 노드마다 다른 probe 를 썼기 때문이다 (config 의 fixed_ruler 정의).

## 4. 잡음 대비 크기

(`a3.py`, `a8.py`; retrained, unseen, 칸당)

| 잡음원 | single_ind | multi_60_ind_160 |
|---|---|---|
| 학습 seed SD, TF (칸 중앙값 / 최대) | 0.0032 / 0.0177 | 0.0024 / 0.0122 |
| 학습 seed SD, OL (칸 중앙값 / 최대) | 0.0259 / 0.0844 | 0.0150 / 0.0629 |
| probe seed SD (5 개; 학습 seed 평균) 중앙값 / 최대, OL | 0.0067 / 0.0316 | 0.0012 / 0.0137 |
| probe seed SD, TF 중앙값 / 최대 | 0.0000 / 0.0087 | 0.0000 / 0.0085 |
| 노드 요철 (h1..h6 의 선형 추세 잔차 SD) 중앙값 / p90 | 0.0048 / 0.0149 | 0.0034 / 0.0068 |
| 인접 노드 변화 |평균| 중앙값, TF | 0.0035 | 0.0020 |
| 인접 노드 변화 |평균| 중앙값, OL | 0.0059 | 0.0037 |

- probe seed 의 분산은 학습 seed 분산보다 작다 (중앙값 기준 TF 에서 0 대 0.003, OL 에서 0.0067 대 0.026 / 0.0012 대 0.015). 최대치는 비슷하다 (single OL: probe seed 0.032, 학습 seed 0.084). 즉 학습 seed (n=3) 가 지배적인 변동원이고, probe seed 5 개는 추가 정보가 적다 (retrained 의 probe seed 는 GroupKFold 와 alpha 선택에만 영향).
- 평가 에피소드 표집 잡음 (부트스트랩, 3 seed 평균): 절대 구간 폭 약 +-0.01-0.03 (예: single OL out step 12 R2 0.218 [0.196, 0.239]; multi 0.614 [0.599, 0.630]). 학습 seed SD (single OL step 12: 0.040, multi 0.046) 와 같거나 작다. 두 잡음은 서로 다른 것을 잰다 (에피소드 표집 대 모델 학습).
- TF 노드 방향: 인접 노드 변화 |평균| 의 중앙값이 seed SD 중앙값과 같은 규모다 (single 0.0035 대 0.0026, multi 0.0020 대 0.0024). |평균| > 2 SD 인 비율은 TF 에서 21-32%, OL 에서 13-24% (retrained). seed SD 를 n=3 에서 추정하면 모든 대비가 0 일 때도 df=2 t 분포에서 P(|t| > 3.46) = 0.074 (공식 1 - x/sqrt(x^2+2)) 이므로 약 7% 가 우연히 이 기준을 넘는다. 관측 비율이 이보다 높아서 일부 노드 변화는 우연만으로 설명되지 않을 가능성이 있으나, 칸들이 같은 행을 공유하여 독립이 아니고 (추정) 7% 는 대략의 기준일 뿐이다.
- 노드 요철 패턴이 seed 사이에서 재현되는가: TF 에서 h1..h6 의 잔차 패턴의 seed 쌍 상관 중앙값 single 0.81, multi 0.32 (retrained), fixed_ruler 는 0.10 (single), 0.62 (multi). 조건과 probe 에 따라 달라서 요철의 방향은 일반적으로 재현된다고 말하기 어렵다 (3 seed 의 쌍 상관 12 step 각 3 쌍, 표본 36 개).
- 004 pilot 과의 비교 (정성; 004 results.json 은 pilot: true): 004 depth_r2.csv 의 predictor (linear, fit new, control real, 'early', split all, 3 seed 평균) R2 는 depth 0 -> 6 에서 0.907 -> 0.916-0.927 (seed 별 +0.009 ~ +0.020) 로 깊이에 따라 소폭 올라가고, 022 의 TF step 1 multi r2_all 은 h0 0.927, out 0.923 (h6 0.923) 로 평평하다 (노드별 seed 평균 0.915-0.927). 004 pilot 과 행/시점/split 정의가 다르고 (depth 0 값 자체가 0.907 대 0.927), 004 depth 6 이 022 의 h6 인지 out 인지는 내가 확인하지 않았다. 차이가 0.02 이하여서 비교로 결론을 내릴 수 없다.

표 1. 같은 노드 (out) 의 척도 비교 (`fig5_scales.png`):

| 조건 | 모드 | 학습 seed SD 중앙값 | mean abs (out-h0), step 평균 | abs (step 12 - step 1), out |
|---|---|---|---|---|
| single | TF | 0.003 | 0.009 | 0.123 |
| single | OL | 0.026 | 0.062 | 0.701 |
| multi | TF | 0.002 | 0.009 | 0.109 |
| multi | OL | 0.015 | 0.026 | 0.300 |

## 5. OL 대 TF 차이, seed 일관성

out 노드, 3 seed (`a3.py`, `fig4_ol_minus_tf.png`). OL-TF 평균 (SD), 부호가 음인 seed 수; "CI 0 제외" 는 t 95% (df=2, 배수 4.303) 구간이 0 을 제외하는 step.

- retrained unseen, single: step 2 -0.007 (0.013), step 4 -0.068 (0.024; 3/3), step 6 -0.409 (0.079), step 9 -0.577 (0.030), step 12 -0.578 (0.050). CI 0 제외: step 4-12. step 2, 3 은 구간이 0 을 포함.
- retrained unseen, multi: step 4 -0.037 (0.011), step 6 -0.066 (0.014), step 12 -0.192 (0.051). CI 0 제외: step 4-12.
- fixed_ruler unseen: single step 2 부터 -0.154 (0.023, 3/3), step 12 -0.733 (0.015); multi step 2 -0.007 (0.003), step 3 -0.041 (0.005), step 12 -0.272 (0.028). transfer unseen: single step 2 -0.153 (0.029), step 12 -0.486; multi step 2 -0.006, step 12 -0.270.
- 같은 step 2 에서 retrained 는 거의 0 (single -0.007) 인데 fixed_ruler 와 transfer 는 -0.15 (single) 이다. 즉 OL 의 열화가 처음 나타나는 step 이 probe 종류에 따라 다르게 측정된다.
- trained role 에서 fixed_ruler/transfer (multi) 의 OL-TF 는 seed SD 가 매우 크다 (step 12: -0.517 SD 0.310, -0.520 SD 0.250; OL 값 자체가 seed 별로 0.595, -0.018, 0.335 (fixed trained) 로 흩어짐). t 구간이 0 을 포함하는 step 이 많다. 이 칸들은 3 seed 로는 값을 말하기 어렵다.
- 부호 일관성: n=3 에서 3/3 같은 부호의 양측 정확 부호검정 p = 0.25 가 최소값이다. 따라서 "3/3" 은 증거가 약하다. 큰 효과 (OL-TF step 6 이후 single -0.4 이하; multi -0.07 이하) 는 효과 크기 / SD 가 5 이상이고 (예: single step 9 -0.577/0.030) 조건 간 seed 값이 겹치지 않으므로 우연으로 보기 어렵지만, 이것도 평가 행과 모델 3개에 한정된 진술이다.
- 조건 비교 (single 대 multi; Welch t, 표본 3 + 3): OL step 12 retrained unseen single 0.217 (seed 값 0.172, 0.247, 0.234) 대 multi 0.613 (0.574, 0.664, 0.602) 로 두 집단의 seed 값 범위가 겹치지 않는다. TF step 12 는 0.795 대 0.805 로 겹친다 (Welch t 1.5). 차이는 OL 에서만 나타난다. 다만 두 조건 비교는 n=3 + 3 이고 분산 추정은 불안정하다.

## 6. 레벨별, trained 대 unseen, 학습 크기 대 안 본 크기

(`a4.py`, `a9.py`)

- unseen R2 를 키우는 것은 일부 극단 레벨이다. out, step 1 (TF=OL), 레벨 군별 MSE / 공통 분산 (seed 평균, retrained): single 은 extrap_low (a026, a040) 0.316, trained 0.000, interp (a080, a125) 0.003, extrap_high (a200, a248) 0.006; multi 는 0.329, 0.000, 0.003, 0.013. 즉 step 1 에서도 오차의 거의 전부가 가장 작은 두 레벨 (a026 a040) 에서 온다. 레벨 평균 예측 (OL step 1, single, retrained) 이 -0.83 (a026) 대 참값 -1.35 로 끌려 있다.
- OL step 12 (retrained): single 은 extrap_low 2.127, extrap_high 0.891, trained 0.245, interp 0.109 (MSE / 공통 분산); multi 는 1.109, 0.353, 0.112, 0.083. fixed_ruler 는 single 에서 extrap_high 1.556 으로 retrained (0.891) 보다 훨씬 크다.
- 오차의 between-level 성분 (레벨 평균 편차) 대 within-level 성분 (에피소드 사이 분산): R2 분해에서 SSE/SST 의 between-level 부분이 지배적이다 (single s0 OL step 12 out: between 0.800 대 within 0.028; TF step 12: 0.145 대 0.049; multi s1 OL step 12: 0.286 대 0.050). `recompute_cells.json`. 에피소드 사이 노이즈보다 레벨 평균의 압축/편향이 R2 를 정한다.
- 레벨 평균 예측의 보정: unseen 레벨 6개에 대한 평균 예측 대 참값의 기울기 (3 seed 평균; slope < 1 이면 압축): single retrained 기울기 TF step 1 0.79, OL step 6 0.37, OL step 12 0.15; 레벨 평균 사이 상관은 0.986, 0.978, 0.962 로 높게 남는다. 즉 단순한 순서는 대체로 남고 (추정: 상관이 레벨 6개 평균이라 순서 정보를 반영) 폭이 줄어든다. multi retrained 기울기 TF step 1 0.82, OL step 12 0.44, 상관 0.979.
- trained 대 unseen: R2 는 role 마다 분모가 다르다. retrained step 1 의 trained R2 는 1.000 (single, multi 모두) 이지만 이는 3 레벨을 같은 레벨 행으로 학습한 probe 의 held-out 에피소드 값이다. 공통 분산 R2 (r2c) 로 보면 OL step 12 에서 single 은 trained 0.754 대 unseen -0.043, multi 는 trained 0.887 대 unseen 0.485. role R2 (r2_unseen 0.217, r2_trained 0.236) 로는 같아 보이지만 r2c 로는 크게 다르다. 따라서 "학습 크기 대 안 본 크기" 비교에는 r2c 를 써야 하고, role R2 의 비교는 오해를 부른다. single_ind 의 predictor 는 ind 만 학습했으므로 a060/a160 은 predictor 에게도 안 본 크기이고, multi 는 60/ind/160 을 학습했다 (config 조건 이름과 006 limitation_a).
- 학습 크기 (trained role) 에서도 OL 은 크게 무너진다: single OL step 12 trained R2 0.236 (SD 0.028) 대 TF 0.746. fixed_ruler/transfer 의 trained R2 는 single 에서 음수 (-0.224 SD 0.097; -0.150 SD 0.057) 가 된다 (분산 설명이 아니라 예측이 분산보다 나쁨).

## 7. 재학습 probe 대 fixed_ruler 대 transfer 가 다른 이유 (측정 사실만)

probe 가 맞춰진 자리 (config / README / analysis.py 정의):
- retrained: 칸마다 학습 행 900 의 같은 칸 특징으로 적합 (칸 자신의 스케일과 절편에 맞춤).
- fixed_ruler: 노드마다 TF hidden 의 12 step 전체 (900 x 12 샘플) 로 한 번 적합, 모든 모드/step 칸에 그대로 적용.
- transfer: 실제 인코더 토큰 (프레임 0..11) 으로 한 번 적합 (out 노드에만).

같은 칸 (out, unseen) 의 R2 (seed 평균, `table_out_node.md`):
| 조건 | 모드, step | retrained | fixed_ruler | transfer |
|---|---|---|---|---|
| single | TF=OL, 1 | 0.918 | 0.927 | 0.686 |
| single | TF, 12 | 0.795 | 0.815 | 0.582 |
| single | OL, 12 | 0.217 | 0.083 | 0.096 |
| multi | TF=OL, 1 | 0.913 | 0.915 | 0.857 |
| multi | TF, 12 | 0.805 | 0.829 | 0.788 |
| multi | OL, 12 | 0.613 | 0.557 | 0.518 |

측정된 사실:
1. step 1 (모든 모드 같음) 에서 retrained 와 fixed_ruler 는 0.002-0.009 차이지만 transfer 는 single 에서 0.23 낮다 (0.686; 학습 seed SD 0.038, retrained 의 SD 0.005). 레벨 평균 예측의 기울기가 retrained 0.79, fixed_ruler 0.83, transfer 0.45 (single, unseen 레벨). 즉 transfer probe (인코더 토큰으로 맞춘) 는 single_ind 의 predictor out 특징에서 크기 폭을 반 정도로 압축해 읽는다. multi 에서는 0.71 이고 R2 차이가 작다 (0.857 대 0.913).
2. TF 모드의 fixed_ruler 와 retrained 는 거의 같다 (step 12: 0.815 대 0.795, 0.829 대 0.805; 차이 0.02). fixed_ruler 는 TF hidden 을 맞춘 자리와 같은 분포를 평가하는 셈이라 당연하다.
3. OL 에서는 fixed_ruler 와 transfer 가 retrained 보다 낮고, 낮아지는 양이 조건에 따라 다르다 (single OL step 12: 0.217 대 0.083 / 0.096; multi: 0.613 대 0.557 / 0.518).
   - single OL step 12: retrained 레벨평균 예측 기울기 0.15, 편향 +0.110; fixed_ruler 0.07, -0.005; transfer 0.06, -0.004. trained 레벨 (a060, ind, a160) 사이 상관: retrained 0.999, fixed_ruler -0.203, transfer 0.206. fixed_ruler/transfer 는 레벨 평균 예측의 순서까지 잃는다. 레벨 평균 예측 (transfer, OL step 12, single): -0.22, -0.14, -0.12, -0.11, -0.12, -0.12, -0.11, -0.08, -0.03 (a026..a248; 참값 -1.35..0.91).
   - multi OL step 12: 기울기는 비슷 (retrained 0.44, fixed_ruler 0.48, transfer 0.45), 상관도 비슷 (0.979, 0.985, 0.986), 편향 +0.100 대 +0.235 대 +0.248. 즉 R2 차이 (0.613 대 0.557 / 0.518) 는 기울기보다 레벨 평균의 편향 (약 +0.14 더 큼) 으로 설명된다 (R2 가 편향 제곱을 포함하므로; 단순 산술).
4. 정리: retrained 는 칸마다 스케일과 절편을 다시 맞추므로 OL 의 분포 이동 (드리프트) 을 일부 보정한다. 그래서 같은 칸의 retrained R2 가 fixed_ruler 와 transfer 보다 높거나 같다 (OL 열화 칸에서). 반대로 retrained 는 학습 행 900 으로 384 차원 ridge 를 칸마다 따로 맞추므로 (alpha 선택은 학습 행 안 GroupKFold) 정보가 약해도 "읽힌다" 고 나올 수 있는 방향의 편향이 있다 (추정; 이 편향의 크기는 이 데이터로 분리하지 않았다). 어느 probe 가 "진짜 정보량" 에 가까운지는 이 실험으로 판정할 수 없다.
5. alpha: retrained 의 선택 alpha 는 {0.1: 56, 1: 948, 10: 1142, 100: 1251, 1000: 873, 10000: 50} (single), {0.1: 27, 1: 821, 10: 2292, 100: 1180} (multi) 로 칸마다 다르게 선택된다 (probe seed x 칸 합). fixed_ruler 는 {1: 540, 10: 3204, 100: 576} (single), {10: 2556, 100: 1764} (multi). 규제 강도 차이가 retrained 와 fixed_ruler R2 차이의 일부일 수 있다 (추정; 분리 계산 안 함).
6. OL 에서 retrained 의 R2 는 후반 step 에서 평탄해진다 (single unseen 0.33 -> 0.22, step 9-12; 위의 레벨 평균 예측은 -0.15 ~ 0.18 로 좁음). r2c 로는 -0.043 (single OL step 12 unseen retrained) 즉 예측 MSE 가 전체 라벨 분산보다 크다. role R2 0.217 이 양수여도 공통 분산 기준으로는 평균 예측보다 나쁘다 (unseen 에 극단 레벨이 포함되어 unseen role 분산이 0.67 이라서 role R2 가 더 관대함; 0.5215 = 0.783 x 0.666 산술).

## 8. proprio 재설정 (RST) 대 OL

(`a7.py`; 3 학습 seed, 칸 12 step x 8 노드)
- r2_unseen 의 RST-OL: 최대 |d| 0.0055 (single retrained), 0.0072 (multi retrained), 0.0018 / 0.0010 (fixed_ruler), 0.0007 / 0.0006 (transfer); 평균 |d| 1.6e-4 ~ 8.2e-4. r2_trained 의 최대는 0.0095 (single retrained). 칸별 평균 |d| 를 OL 칸의 학습 seed SD 로 나눈 값의 최대는 0.01-0.41 (한 칸: fixed_ruler single unseen, step 12, 노드 h5 에서 2.34; 평균 |d| 0.0008 대 SD 0.0003, 절대 크기는 무시할 수준).
- 특징 수준: out 노드의 OL 대 RST 특징 차이의 행 RMS / OL 행 퍼짐 = 0.0019 - 0.0072 (step 2, 6, 12; single s0, multi s0), 같은 노드의 OL 대 TF 는 0.23 - 0.96. RST 의 영향은 OL 의 노드/step 효과 (R2 가 수십 %p 움직임) 에 비해 두 자리 수 이상 작다.
- 에피소드 부트스트랩: RST-OL out step 12 retrained unseen -0.0002 [-0.0002, -0.0000] (single), -0.0003 (multi); 구간이 0 을 거의 포함하지 않지만 효과 크기는 무의미 (<1e-3).
- 구조상 맥락 (README): 이 파이프라인의 proprio 입력은 0 자리표시자이고 실제 인코딩 값은 모든 행과 프레임에서 같은 벡터다. 그러므로 RST 는 "예측 proprio 가 상수에서 벗어나는 양" 만 되돌리는 대조다. 위 결과는 "OL 열화가 예측된 proprio 의 오염 때문이 아니다" 를 시사하지만, 이는 이 pipeline 의 상수 proprio 라는 특성에 의존하며 (추정) 다른 pipeline 으로 일반화하지 않는다.

## 9. 다중 비교와 seed 3개의 한계

- 칸 수: 모델 6 x 모드 3 x step 12 x 노드 8 = 1728 칸 (retrained, fixed_ruler 각각), transfer 216 칸, 각 칸에 role 3 x 지표 3. 사전 등록된 검정과 임계가 없다 (후보 R 은 기술용, 판정 없음). 이 문서의 모든 구간 (t df=2, 부트스트랩) 은 보정되지 않은 기술용 값이다. 1728 칸 중 일부가 우연히 크게 보이는 것은 예상된다. 이 문서는 개별 칸의 의미를 주장하지 않고 큰 패턴만 서술한다.
- 학습 seed 3개: SD 는 df=2 로 추정되어 95% 신뢰구간이 대략 [0.52 s, 6.3 s] 로 매우 넓다 (카이제곱 배수; 산술). 평균의 t 구간 배수는 4.303 이다. 3/3 부호 일치의 양측 정확 p 는 0.25 가 최소다. 따라서 +-0.01-0.02 크기의 노드 변화는 seed 3개로는 방향을 확정할 수 없다.
- 두 조건 (single 대 multi) 은 다른 학습 설정 (학습 크기) 이라 조건 차이는 "모델 종류 차이" 이지 무작위 표본의 대비가 아니다. 각 조건에 대해 3 seed 가 있을 뿐이다.
- 칸들은 같은 test 900 행과 같은 학습 900 행을 공유한다 (평가 행 표본 변동은 모든 칸에 공통으로 영향). 에피소드 부트스트랩 구간은 모델 seed 변동을 포함하지 않는다.
- 학습 행 (a060/ind/a160 의 probe 학습 900 행) 이 predictor 학습 데이터와 겹칠 수 있다 (006 skeptic 의 지적과 README). 이 효과는 이 분석에서 분리할 수 없다.
- spatial_maps (패치 지도) 는 이 통계 리뷰에서 수치로 검증하지 않았다 (assert 는 extract_meta 가 통과로 기록; 학습 seed 0 한 개, 레벨 3 x 에피소드 2 라 통계 표본으로는 매우 작다).

## 10. 우연 / seed 운으로 설명될 가능성

- OL 의 큰 하락 (single -0.70, multi -0.30 의 step 12 - step 1; OL-TF -0.58 / -0.19) 은 효과 크기가 seed SD 의 약 3.8-19 배 (OL-TF 평균/SD: single step 12 0.578/0.050 = 11.6, single step 9 0.577/0.030 = 19; multi step 12 0.192/0.051 = 3.8), 평가 에피소드 부트스트랩 폭의 10 배 이상이며, 세 seed 가 모두 같은 방향이고 single/multi seed 값 범위가 겹치지 않는다. seed 운으로 설명하기는 어렵다. 단 multi 의 step 12 효과/SD 는 3.8 배로 비교적 작다.
- 반대로 TF 의 노드 방향 요철 (0.002-0.02) 과 RST-OL 차이는 seed SD 이하 또는 같은 규모이며 우연과 구분되지 않는다.
- TF 의 step 축 하락 (-0.11 ~ -0.12) 은 h0 (인코더 토큰) 에서 같은 크기로 있고 seed 와 무관한 데이터 성질이다. 이것을 "predictor 의 효과" 로 읽으면 안 된다 (측정 사실).

## 11. 코드 위치와 산출물

모두 `/home/jaekyungkim/mylab/experiments/022_step_block_heatmap/analysis/review_stats/`:
- `load.py` (results.json 로더), `a1.py` (R2 표 출력), `a2.py` (3.1-3.2: out-h0 과 step 변화), `a3.py` (4, 5 절: 잡음과 OL-TF), `a4.py` (레벨 평균 예측 보정 기울기와 상관), `a5.py` (pooled.npy 에서 독립 재계산, 출력 `recompute_cells.json`), `a6.py` (pooled.npy 에서 retrained/fixed_ruler 예측 재계산, h0 와 out, 모든 모드, 모든 step; 산출은 scratchpad pkl, 이 파일 밖), `a7.py` (RST-OL, 점검 4, 004 요약), `a8.py` (노드/step 변화 요약), `a9.py` (부트스트랩 `bootstrap_cells.json`, 레벨 군별 MSE; 로그 `a9.log`), `figs.py` (그림), `table_out_node.md` (out 노드 표).
- 그림: `fig1_heat_mean_sd.png` (retrained unseen R2 의 seed 평균과 seed SD 히트맵), `fig2_ol_cumulative_depth.png` (OL 누적 블록 수 대 R2), `fig3_probe_kinds_out.png` (out 노드, 3 probe), `fig4_ol_minus_tf.png` (OL-TF 평균과 t 구간, seed 점), `fig5_scales.png` (잡음 대 within-step 대 across-step 크기).
- 실험 폴더의 다른 파일은 수정하지 않았다. a6.py 의 중간 pkl 은 scratchpad 에 둠 (재생성 가능, 약 13 분 CPU).

## 12. 확신도

- 수치 정확성 (results.json 이 pooled.npy 와 일치, 점검 4 재현, mode_diff 일치): 높음. 독립 재계산이 1e-14 로 맞음. 단 alpha 선택과 GroupKFold 는 재검증하지 않았고, 점검 4 가 거의 비트 동일이라 재현이 독립 증거는 아니다.
- OL 대 TF 의 큰 격차와 조건 (single 대 multi) 차이: 높음-중간. 효과가 크고 3 seed 가 일관되나, n=3 + 3 이고 모델 6개 한정.
- TF 안의 노드 변화 (out-h0 0.01-0.02), 노드 요철의 방향, OL 에서 노드 간 미세 차이: 낮음. seed SD 와 같은 규모, 사전 가설과 보정 없음.
- probe 종류 사이 차이의 "왜": 낮음-중간. 측정 사실 (기울기, 편향, 상관) 은 확실하지만 원인 귀속 (정보량 대 보정 능력) 은 이 데이터로 분리되지 않았다 (추정 표시).
- 전체 해석 (노드/블록이 크기를 만든다/잃는다): 이 리뷰는 하지 않는다. 기술용 실험이고 후보 R 이 판정을 두지 않았다.
