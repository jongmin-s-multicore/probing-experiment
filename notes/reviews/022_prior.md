# 022_step_block_heatmap 리뷰: 선행연구/이론 관점 (analyst-prior)

- 작성: 2026-11-25, analyst-prior. 다른 분석가의 022 리뷰는 읽지 않았다.
- 지위: 기술용 (후보 R, 판정 없음). results.json 의 `interpretation`, `verdict` 는 null 이다 (README 3행). 아래 "주장 가능/불가"는 이 지위를 전제한다.

## 0. 내가 실제로 읽은 것과 못 읽은 것

읽음:
- experiments/022_step_block_heatmap/README.md, config.yaml, CHANGES.md 전부.
- notes/hypotheses.md 의 "후보 R" 절 (639-649행), notes/log.md 의 022 항목 (538-548행).
- reports/006_size_readout_reanalysis.md 1-120행, reports/004_depth_truncation.md 1-100행. 6절 이하는 못 읽었다.
- analysis/main/plotted_values_022.json. 이 파일은 results.json `seed_summary` 의 학습 seed 3개 평균을 옮긴 것이다. 첫 칸 값 0.9180955578682365 가 results.json 의 `seed_summary.retrained.single_ind.r2_unseen.mean[0][0][0]` 와 문자열로 일치함을 grep 으로 확인했다. 인덱스 순서가 [모드][step][노드]인 것은 이 일치에서 추정했다.
- results.json: 6.3 MB 한 줄이라 grep 조각만 봤다. `checks` (패치 지도 assert: pooled 대 패치 평균 잠재 최대 차 0.0, 예측 최대 차 3.18e-7 / 2.66e-7, 허용 1e-5 / 1e-4, pass true)를 확인했다.

못 읽음 (미확인):
- results.json 의 seed SD, `fixed_ruler`, `transfer` 노드별 값, MAE, 공통 분산 R2 (`r2c`), 레벨별 예측 평균, alpha. 그림 PNG 20장도 열지 않았다. 그래서 아래 수치는 모두 학습 seed 3개의 평균이고 불확실성 정보가 없다. seed 간 분산은 stats 관점에 맡긴다.
- 점검 4 (006 재현, 최대 차 7.3e-7)는 log.md 546행의 기록을 인용한다. results.json 에서 직접 열지 못했다.
- 이 파일에 쓴 모든 R2 는 달리 표기가 없으면 `retrained`, `unseen` 역할이다. 위치는 plotted_values_022.json 의 `fig1_r2_unseen|<조건>|<모드>` (행 = h0..h6, out, 열 = step 1..12)이고, results.json 에서는 `seed_summary.retrained.<조건>.r2_unseen.mean` 이다.

## 1. 결과 요약 (기술만, 해석 아님)

표의 수치는 unseen R2, 학습 seed 3개 평균이다.

| 조건 / 모드 | 노드 | step 1 | step 6 | step 12 |
|---|---|---|---|---|
| single_ind OL | h0 | 0.9181 | 0.7349 | 0.2366 |
| single_ind OL | out | 0.9185 | 0.5157 | 0.2174 |
| single_ind TF | h0 | 0.9181 | 0.9022 | 0.7952 |
| single_ind TF | out | 0.9185 | 0.9242 | 0.7953 |
| multi_60_ind_160 OL | h0 | 0.9181 | 0.8746 | 0.6637 |
| multi_60_ind_160 OL | out | 0.9135 | 0.8465 | 0.6133 |
| multi_60_ind_160 TF | h0 | 0.9181 | 0.9022 | 0.7952 |
| multi_60_ind_160 TF | out | 0.9135 | 0.9129 | 0.8049 |

(1) out 노드는 006 F 와 재현된다. 006 보고서의 재학습 값 (a) OL 0.918 / 0.516 / 0.217, TF 0.918 / 0.924 / 0.795, (b) OL 0.913 / 0.846 / 0.613, TF 0.913 / 0.913 / 0.805 와 반올림 안에서 같다 (006 보고서 4.2절). 점검 4 가 통과한 것과 일치한다. 같은 코드와 체크포인트를 재사용한 재현이므로 독립 검증은 아니다.

(2) 단계 경계 항등이 수치로 보인다. single OL 에서 h0 step 7 은 0.5157 (0.5156651) 이고 out step 6 은 0.5157 (0.5156589) 이다. 한 step 의 입력 노드 값은 직전 step 의 출력 노드 값과 거의 같다.

(3) TF 에서 h0 은 조건과 무관하다. step 12 의 h0 은 single 0.7952256, multi 0.7952260 이다. h0 이 실제 프레임 인코더 latent 에 위치 임베딩을 더한 것이기 때문이다. TF 의 h0 R2 는 step 1 의 0.918 에서 step 12 의 0.795 로 떨어진다. predictor 를 거치기 전에 이미 떨어진 값이다. 006 의 인코더 천장 0.894 에서 0.820 으로의 하락과 같은 방향의 현상으로 읽힌다. 006 에서는 전이 probe 값이라 크기는 다르다.

(4) single TF 에서 블록 통과의 순변화는 거의 0 이다. step 12 에서 out 에서 h0 을 뺀 값은 +0.0001 이다. multi TF 는 +0.0097 (0.8049 - 0.7952)이다.

(5) single OL 의 하락은 step 4-8 에 몰려 있다. out 에서 h0 을 뺀 값은 step 4 -0.063, step 5 -0.130, step 6 -0.219, step 7 -0.119, step 8 -0.063 이고, step 9 이후는 -0.05 미만이다. 이 값은 plotted_values 의 행에서 내가 계산한 것이고 results.json 에 저장된 값이 아니다. step 6 안에서는 h0 0.735, h1 0.667, h2 0.632, h3 0.598, h4 0.551, h5 0.559, h6 0.518, out 0.516 으로 블록을 지나며 계속 낮아진다 (h5 에서 +0.008 반등). multi OL 은 완만하다. out 에서 h0 을 뺀 값이 step 12 에서 -0.050 이다. out 값은 step 6 0.847 에서 step 12 0.613 으로 후반에 가속한다.

(6) OL 에서 TF 를 뺀 값, out 노드: single 은 step 6 -0.409, step 12 -0.578 이다. multi 는 step 6 -0.066, step 12 -0.192 이다 (`mode_diff` 에 해당하는 plotted 키 `fig2_unseen|...|open_loop_minus_teacher_forced`).

(7) proprio 재설정은 OL 과 거의 차이가 없다. 내가 본 `open_loop_minus_proprio_reset` 값은 unseen 과 trained 모두 절대값 약 0.003 이하이다 (최대 trained single h3 step 10 = 0.0031, unseen multi h3 step 12 = 0.0026).

(8) 패치 지도 (fig4 의 패치 평균 예측, 학습 seed 0, 에피소드 1개): single a248 r0 에서 encoder_real 은 0.48-1.08, TF 는 0.15-0.46, OL 은 step 2 이후 -0.15-0.14 이다. multi a248 r0 에서 TF 는 0.52-0.95, OL 은 step 12 에 0.27 이다. 에피소드 두 개의 기술이고 통계가 없다.

(9) fig5 (레벨 x step 값) 는 단위를 확인하지 못했다 (미확인). 레벨 순서가 단조로우면서 크기가 거꾸로 (a026 이 가장 큼, 예: single retrained TF h0.. 2.49 대 a248 0.44) 나온다. 예측 평균/참값 같은 비율이라고 추정하지만 확인하지 못했다. 정의를 확인하기 전에는 인용하지 않는 것을 권한다. 레벨 간 값이 step 이 가면서 좁은 띠로 모인다는 모양은 006 의 "레벨 평균 압축" (006 보고서 4.2절)과 같은 방향이다.

## 2. 선행연구, 이론과의 정합성

논문별 확인 수준을 표시한다. "원문"은 내가 본문을 읽었다는 뜻이다. 이번 리뷰에서 원문을 읽은 논문은 없다.

### 2.1 DINO-WM 의 학습/추론 불일치와 롤아웃 오차 누적
- DINO-WM (Zhou et al., ICML 2025, arXiv:2411.04983). 확인 수준: 팀 노트(notes/lit_review.md 2.1절)가 옮긴 요지만 안다. 내가 원문은 읽지 않았다. 노트에 따르면 predictor 는 frozen DINOv2 패치 임베딩 위의 ViT 이고 프레임 단위 causal attention 을 쓰며 손실은 teacher forcing 아래의 1-step 예측이다. planning 은 autoregressive rollout 이고 CEM 으로 목표 latent 와의 MSE 를 최소화한다.
- 정합성: 022 의 TF 모드가 학습 때의 조건 (실제 프레임 입력), OL 모드가 planning 때의 조건이다. 그래서 OL 에서 TF 를 뺀 값은 학습-추론 불일치의 크기를 가리키는 자연스러운 측정이다. 이 방향은 노출 편향 문헌과 맞다 (2.2절). 다만 022 는 크기 라벨 판독만 보므로 "롤아웃 오차 누적"의 일반 지표와 직접 비교할 수는 없다.
- DINO-WM 이 horizon 에 따라 오차가 누적된다는 보고는 SG-JEPA Fig 4a 를 통한 간접 인용뿐이다 (lit_review 2절의 prior 전사). 원문 확인 못함. 이것은 이 팀의 DINO-WM 재현 모델과 다를 수 있다.
- 설정 차이 (추정): 002 의 num_hist 는 1, 시작 프레임은 0 인 반면, DINO-WM 원 구현은 여러 프레임의 history 를 쓴다고 기억하나 확인하지 못했다 (미확인). num_hist 1 이면 predictor 가 직전 한 프레임과 행동만 보므로 DINO-WM 의 일반적 사용과 다를 수 있고, 그 경우 OL 누적 양상도 달라질 수 있다. 문헌과 비교할 때 이 차이를 명시해야 한다.

### 2.2 teacher forcing 대 open loop
- Bengio, Vinyals, Jaitly, Shazeer, "Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks" (NeurIPS 2015, arXiv:1506.03099). 확인 수준: 검색 요약 (이번 세션에 검색 결과로 확인). 학습은 참 이전 토큰을 먹이고 추론은 자기 출력을 먹이므로 오류가 빠르게 누적될 수 있고, 학습을 점진적으로 자기 생성 입력으로 옮기는 방법을 제안한다. 검색 요약에는 "exposure bias" 라는 용어가 나오지 않았다. 이 용어는 후속 문헌의 표현이다 (내 지식, 미확인).
- Venkatraman et al. 2015 (006 보고서의 prior 전사). 확인 수준: 이번에는 확인하지 못함, 006 보고서가 초록 수준으로 확인했다고 적었다. 기억 기반의 그 밖의 문헌 (Professor Forcing, 모델 기반 RL 의 compounding error 계열)은 이번에 검색하지 않았으므로 인용하지 않는다.
- 정합성: single_ind 와 multi 모두 OL 이 TF 보다 낮고 step 이 갈수록 벌어진다. 방향은 일치한다. 다만 이 일치는 "되먹임 누적이 원인"이라는 인과를 보증하지 않는다. 대안 설명이 최소 두 개 있다. (a) single_ind 는 학습 데이터에 ind 크기만 있으므로 크기가 학습 분포 밖 입력이고, 크기 정보를 보존해야 할 손실 압력이 없다. OL 하락 차이가 조건 간에 큰 것 (step 12 에서 single -0.578 대 multi -0.192)은 되먹임 효과가 아니라 학습 데이터 차이일 수 있다. 002 의 조건 (a) 와 (b) 는 학습 데이터가 달라 교란이다 (006 stats 의견, 006 보고서 4.2절). (b) 크기 판독 R2 는 평균으로 끌리는 예측을 정보 소실처럼 보이게 만든다. L2 손실로 학습한 predictor 가 불확실한 입력에서 조건부 평균 쪽으로 예측하는 현상은 일반론이고 이 데이터에서의 증거는 없다 (추정).
- 022 에서 추가로 보인 점은 위 설명과 모순되지 않는다. 가장 중요한 것은 OL 에서 단계 경계가 항등이므로 (결과 (2)) "step 축의 하락"과 "블록 축의 하락"이 같은 양이라는 점이다. 경계에서 값이 변하지 않으므로 OL 하락은 전부 블록 통과 중에 생긴 것이다. 히트맵에서 계단처럼 보이는 모양은 한 사건의 두 표현이다. 따라서 "step 5-7 에서 블록 1-4 가 크기를 읽기 어렵게 만든다"는 식의 읽기는 가능하지만, "step 축 효과와 블록 축 효과가 독립이다"는 읽기는 안 된다.

### 2.3 블록별 표현과 층별 선형 probe
- Alain & Bengio, "Understanding intermediate layers using linear classifier probes" (arXiv:1610.01644, 2016). 확인 수준: 검색 요약. 중간층마다 선형 분류기를 붙여 선형 분리 가능성을 재고, Inception v3 와 ResNet-50 에서 깊이에 따라 단조 증가한다고 보고한다.
- 정합성: 022 의 TF 모드에서는 이 단조 증가 패턴이 없다. 블록 0-6 에서 크기 R2 가 거의 평평하다 (결과 (4)). 004 보고서의 predictor 깊이 곡선도 평평하다 (unseen 의미의 ALL 분모, train 0.834 에서 0.859, extrap 0.852 에서 0.852; 004 보고서 4.2절). 둘이 맞는 방향이다. 다만 분류 CNN 과 달리 이 predictor 는 잔차 연결을 가진 transformer 이고 입력이 이미 크기 정보를 담고 있다. 잔차 스트림이 입력을 거의 보존한다는 일반론은 기억에 있으나 이번에 문헌을 확인하지 않았다 (미확인). 004 의 random-init predictor 가 같은 평평한 곡선을 낸 것 (004 보고서 1절, m=6 interp 학습 0.5476 대 random-init 0.5084)은 "깊이에 따라 평평함"이 학습의 증거가 아님을 보여 준다.
- 022 는 random-init predictor 대조를 넣지 않았다 (config `controls.random_init_predictor: false`, 사용자 선택). 따라서 OL 의 블록별 감소가 "학습된 predictor 의 효과"인지 "어떤 transformer 든 입력 분포가 어긋나면 생기는 효과"인지 022 안에서는 구분되지 않는다. 004 에서 이 대조가 판독 곡선에 결정적이었으므로 빠진 기준선이다.
- 구조상의 사실 (README 43행, hypotheses 후보 R 46행)이 이론적 틀이다. num_hist 1 이므로 칸 (k, 노드)의 특징은 (z_{k-1}, a) 의 결정론적 함수이다. 그러므로 블록은 입력에 없는 크기 정보를 만들 수 없다 (행동 경로 제외). 데이터 처리 부등식의 직관과 같다. 선형 R2 가 오르는 것은 정보 생성이 아니라 재선형화이다. R2 가 내려가는 것은 정보 소실일 수도, 선형으로 읽기 어려운 형태로의 변환일 수도 있다. 이 구분은 선형 probe 로는 안 된다.

### 2.4 probe 해석의 한계
- Hewitt & Liang, "Designing and Interpreting Probes with Control Tasks" (EMNLP-IJCNLP 2019, pp. 2733-2743). 확인 수준: 검색 요약. selectivity (실제 과제 정확도 - control task 정확도)를 제안한다. MLP probe 는 selectivity 가 낮고 선형 probe 는 높다고 보고한다. 022 의 probe 는 ridge 선형이라 이 우려는 비교적 작다. 그러나 022 에는 control task (라벨 셔플)가 없다. 004 는 라벨 셔플 대조를 넣었으나 (004 보고서 3절) 022 는 아니다.
- Belinkov, "Probing Classifiers: Promises, Shortcomings, and Advances" (Computational Linguistics 48(1), 2022). 확인 수준: 검색 요약. probing 의 한계를 비판적으로 정리한다. 내가 요약으로 확인한 범위에서 쓸 수 있는 내용은 "probe 가 읽는 것과 모델이 쓰는 것은 다를 수 있다"는 일반 논점이다. 세부 논점은 미확인이다.
- Elazar et al. 2021 (amnesic probing)은 lit_review 4.1절이 skeptic 의 웹 검색 확인으로 옮겼다. 이번 리뷰에서 직접 확인하지 않았다.
- 022 에 적용하면: (a) R2 가 낮아도 정보가 없다는 뜻이 아니다 (README 41행이 이미 적었다). (b) 높은 R2 가 "사용"을 뜻하지 않는다. 특히 TF 의 out 이 h0 과 같다는 결과 (4)는 "블록이 크기를 보존했다"가 아니라 "입력의 크기 정보가 출력에 복사되어 있다"로 읽는 것이 보수적이다. 006 에서 persistence (프레임 0 토큰 복사) R2 0.894 가 TF 보다 모든 step 에서 높았다는 점 (006 보고서 4.3절)이 같은 방향의 증거다. (c) 재학습 probe 는 칸마다 새로 맞추므로 칸 사이 비교는 "각 칸에서 최선으로 읽었을 때"의 비교이고, 같은 눈금의 비교가 아니다. `fixed_ruler` 가 그 보완이나 이번에 값을 읽지 못했다 (미확인). (d) 패치 지도는 패치별 선형 판독값이 평균에서 합쳐지는 분해이므로 (패치 평균 예측 = pooled 예측을 assert 로 확인), "크기 정보가 어느 위치에 있다"는 위치화 주장의 근거로는 약하다. 학습 때 본 적 없는 패치 단위 입력에 pooled probe 를 적용한 것이므로 값 하나하나가 같은 의미를 갖는다는 보증이 없다. 이 우려는 일반론이고 이 데이터에서의 직접 증거는 없다 (추정).

## 3. 기존 보고와 일치/불일치

- 006 과: out 노드 재현 일치 (수치는 결과 (1)). 점검 4 허용 0.005 에 대해 최대 차 7.3e-7 이므로 사실상 같은 계산이다. 새로운 정보가 아니다.
- 006 과 추가로 얻은 것: (i) TF 의 하락이 h0 에서 이미 나타난다는 점 (결과 (3)). 006 에서 인코더 천장의 하락으로 보고된 것과 일관되는 관찰이고, 022 는 이를 predictor 입력 위치 (h0)에서 확인한다. 이전 006 은 TF 의 하락을 "predictor 의 1-step 사상" 탓인지 "프레임 k 대 k-1 의 인코더 차이" 탓인지 구분 못 했다 (006 보고서 5.1절 8). 022 의 TF h0 대 out 비교가 이를 어느 정도 분리한다. single TF 는 out - h0 ≈ 0 이므로 하락의 거의 전부가 입력 프레임 쪽에 있다. multi TF 는 out 이 h0 보다 약간 높다.
- 006 과: proprio 되먹임이 OL 과 TF 의 차이에 섞여 있다는 우려 (006 보고서 1절 skeptic)에 대해 022 의 proprio 재설정은 OL 과 거의 같은 값을 준다 (결과 (7)). 이 파이프라인에서 proprio 입력이 0 자리표시자이므로 (README 11행) 이 결과는 "예측 proprio 10차원의 표류가 크기 판독에 영향이 없다"까지만 말한다. 실제 proprio 가 의미 있게 들어가는 설정으로는 일반화할 수 없다.
- 004 와: TF 모드의 깊이 평평함은 004 와 같은 방향 (2.3절). 단 004 의 R2 는 split 별 분모이고 022 는 unseen 역할 R2 라 절대값 비교는 못 한다. 004 는 인코더 깊이도 포함했고 022 는 predictor 안만 본다.
- DINO-WM 원 논문 / LeWM 과: 직접 비교할 수치가 없다. DINO-WM 본문에 physical attribute probing 이 없고 (lit_review 2.1절), predictor 내부 층별 probing 선례를 팀 노트가 못 찾았다 (lit_review 3절 표, 이번에 재검색하지 않음). 따라서 022 는 외부와 맞출 기준이 없는 기술이다.

## 4. 빠진 baseline 과 인용

022 가 같은 그림에서 함께 보여 주지 않지만 해석에 필요한 비교는 다음과 같다.
1. persistence 기준선: 프레임 0 인코더 토큰을 step 마다 그대로 쓴 R2 (006 에서 0.894 로 상수). 022 의 OL 과 TF 곡선에 같은 눈금으로 넣어야 "TF 가 높다"가 의미를 얻는다. 006 에서 persistence 가 TF 를 모든 step 에서 이겼다.
2. 프레임 k 의 인코더 토큰 천장 (006 의 `encoder_reference`)을 step 별로 같은 재학습 방식으로 (022 는 transfer 만 out 노드에 적용). TF 의 h0 이 사실상 이 천장이다 (결과 (3)). 천장을 노드 축 맨 앞 열로 표시하면 TF 와 OL 의 비교가 명확해진다.
3. random-init predictor (사용자 결정으로 제외, 2.3절). 블록 축의 학습 효과 주장에는 필요하다. 기술 목적이라면 생략해도 되지만, 블록 축을 해석하려면 후속 실험으로 필요하다.
4. 라벨 셔플 control (selectivity, 2.4절).
5. 조건 교란: single_ind 와 multi 는 학습 데이터가 다르므로 "크기 다양성 효과"로 읽을 수 없다 (006 의견과 같음).
6. 정규화되지 않은 R2 의 분모 문제: `r2c` (공통 라벨 분산 R2)가 저장되어 있으나 이번에 값을 읽지 못했다 (미확인).

인용 제안: Bengio et al. 2015 (노출 편향 틀), Alain & Bengio 2016 (층별 선형 probe 의 원형), Hewitt & Liang 2019 와 Belinkov 2022 (probe 한계). 모두 검색 요약 수준이므로, 논문에 넣기 전에 원문 확인이 필요하다. DINO-WM 원문의 학습/추론 설정 (history 길이, rollout 방식)은 원문을 읽고 확인해야 한다.

## 5. 결과가 주장할 수 있는 것과 없는 것

주장할 수 있는 것 (이 파일이 본 범위, 기술 수준):
- 이 6개 체크포인트에서 크기 라벨의 선형 판독 R2 는 TF 모드에서 블록 0-6 사이에 거의 변하지 않고 (single 은 step 12 에서 +0.0001, multi 는 +0.0097), OL 모드에서는 블록을 지나며 낮아진다. 낮아지는 시점은 single 이 step 4-8, multi 가 후반 step 이다.
- OL 에서는 단계 경계가 항등이므로 step 축과 블록 축의 하락은 같은 양의 두 표현이다.
- out 노드의 값은 006 과 재현된다.
- proprio 재설정 (자리표시자 proprio 설정에서)은 OL 의 판독 R2 를 바꾸지 않았다 (절대 차 약 0.003 이하).

주장할 수 없는 것:
- "크기 정보가 소실된다 / 블록이 정보를 지운다 / predictor 가 크기를 사용한다 / 사용하지 않는다." 선형 판독만 본다 (README 41행과 같다).
- "하락의 원인은 되먹임 누적이다." 조건 교란과 평균으로의 끌림이 남아 있다 (2.2절).
- "블록 k 가 책임이다." random-init 대조와 개입 (소거, 패치)이 없다.
- "TF 에서 보존이 잘 된다." 입력 복사와 구분되지 않는다. persistence 가 더 높다 (006).
- 패치 지도로 "크기 정보의 위치"를 주장하는 것.
- 020 판정 변경, 가설 검증.
- seed 불확실성이 있는 정밀 수치. 내가 본 값은 평균뿐이다.

## 6. 문구 제안

- "TF 모드에서 predictor 블록을 지나도 크기 판독 R2 는 거의 변하지 않았다 (step 12, out 에서 h0 을 뺀 값이 single +0.0001, multi +0.0097; 학습 seed 3개 평균). 이 값은 입력의 판독 가능성이 출력에 그대로 있다는 것까지만 말한다."
- "OL 모드에서는 단계 경계가 항등이므로 step 방향의 하락과 블록 방향의 하락은 같은 사건이다. single_ind 는 step 4-8 의 블록 통과 중에 집중적으로 하락했고, multi_60_ind_160 은 후반 step 에서 완만하게 가속했다."
- "OL 과 TF 의 차이는 조건 간 학습 데이터 차이가 섞여 있어 되먹임 누적의 크기로 읽지 않는다."
- "proprio 입력이 0 자리표시자인 이 파이프라인에서 proprio 재설정은 판독 R2 를 바꾸지 않았다."
- 쓰지 말 것: "정보가 소실된다", "물리를 이해한다/보존한다", "블록 n 이 원인이다", "패치 지도가 크기 정보의 위치를 보여 준다".

## 7. 사람이 결정할 점

1. 이 실험을 후속 가설의 근거로 쓸 때, 판독 가능성만 말하는 지위를 유지할지 (후보 R 의 기술용 지위). 이 리뷰는 유지를 권한다.
2. random-init predictor 대조를 후속으로 따로 등록할지. 블록 축 주장을 할 계획이라면 필요하다. 이전에 사용자가 선택하지 않았으므로 재확인이 필요하다.
3. persistence 와 프레임별 천장을 022 의 같은 눈금 그림에 추가로 그릴지 (새 측정 없이 006 값 사용 가능, 단 비교 방식이 transfer 대 retrained 로 다르니 같은 방식으로 다시 계산해야 한다).
4. fig5 의 정의를 확인하고 인용 여부를 정할지 (이 리뷰는 정의를 확인하지 못했다).
5. num_hist 1 설정이 DINO-WM 의 일반적 사용과 다르다는 점을 논문에서 어떻게 다룰지. DINO-WM 원문 확인이 먼저다.
6. 위 문헌 4건의 원문 확인 시점. 지금은 검색 요약 수준이다.

## 8. 확신도

- 확신도: 중간.
- 높은 쪽: 수치와 구조 관찰 (단계 경계 항등, TF 에서 블록 통과의 순변화, out 노드의 006 재현)은 plotted_values 의 숫자에서 내가 직접 확인했고 results.json 첫 칸과 일치를 확인했다. 점검 통과도 log.md 와 config 가 일치한다.
- 낮은 쪽: (a) results.json 의 SD, fixed_ruler, transfer 노드 값, r2c, MAE, 그림을 읽지 못했다. (b) 문헌 4건은 검색 요약 수준이고 DINO-WM 원문, 노출 편향 후속 문헌, 잔차 스트림 문헌은 확인하지 못했다. (c) 원인에 대한 설명 (조건 교란, 평균으로의 끌림, 입력 분포 이탈)은 모두 추정이다. (d) fig5 정의 미확인이다.
