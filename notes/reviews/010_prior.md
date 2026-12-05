# 010_source_separation_ib 리뷰 (analyst-prior: 선행연구와 이론 관점)

- 작성: analyst-prior, 2026-11-11. 다른 분석가 파일(010_stats, 010_skeptic 등)은 읽지 않았다.
- 읽은 것: experiments/010_source_separation_ib/{results.json(전체 5242행 중 표현 점수 일부, H_f_tost, pairwise_differences, 환경 부분을 직접 읽음; 일부 baseline 모델 행은 첫 1627행만 확인), config.yaml, README.md}, notes/hypotheses.md 의 010 절과 확정 기록, notes/log.md 2026-11-11 010 항목, reports/005_inductive_bias_probe.md 1-248행(249행 이후 미열람). CHANGES.md, ib_scores.csv, cost.json, results/colab/*.json, logs/, 005 results.json 은 열지 않았다(미확인).
- 수치 표기: `rj:` = experiments/010_source_separation_ib/results.json 의 키 경로. "all" = pair_group all, 과제 시드 3개 평균(head 시드 5개 평균 후). 별도 표기 없으면 `rj: analysis.representation_scores[layer, model, metric, pair_group].mean` 이다.
- 문헌 지위: 아래 문헌 중 이 세션에서 존재를 웹 검색으로 확인한 것은 Vafa et al. 2025 와 Zhou et al. DINO-WM 둘뿐이다(그것도 초록 수준). 본문은 읽지 않았다. 나머지는 "기억 기반, 미열람"으로 표시한다.

---

## 1. 핵심 판단

1. **005 의 "ours ≈ random" 은 predictor 쪽에서 나온 것으로 읽힌다. 인코더 표현 차이가 아니다.** 인코더를 바꾸면(ours 대 random-init) D-IB 가 크게 달라지는데, 005 의 "random" 은 인코더는 진짜이고 predictor 만 새로 초기화한 것이라 인코더 정보가 그대로 통과한 것으로 보인다(상세 2.1). 따라서 005 의 random-init 대조는 "학습 없는 표현"이 아니라 "실제 DINOv2 특징을 거의 그대로 읽는 대조"였을 가능성이 높다(추정, 직접 증거는 2.1 의 pred_out6/random 대 enc_k12/ours 근접).
2. **이 결과로 "predictor 학습이 크기 정보를 만들지 못했다"고까지는 말할 수 없다.** 학습된 predictor 가 R-IB 를 +0.032 올리고(`rj: pairwise_differences[pred_out6/ours - pred_out6/random, R-IB, all].mean`), 이 효과는 TOST 신뢰구간 [0.0265, 0.0378] 이 0 을 제외한다. 단 크기가 작고 predictor 초기화 시드가 1개뿐이라 일반화할 수 없다(2.4).
3. **H-f 4개가 모두 refuted 인 것은 "크기 정보가 면적 휴리스틱이다/아니다"를 말해 주지 않는다.** 방향(area= 이 area≠ 보다 낮음)이 random-init 인코더, 면적 head, 선형 oracle 에서도 똑같이 나타난다. 005 에서 supported 였던 것이 010 에서 refuted 가 된 것은 데이터가 아니라 판정 규칙(허용폭)이 바뀐 결과다(2.2).
4. **Δ = 0.05 TOST 의 "supported" 는 약한 동등성이다.** R-IB 는 네 표현 점수가 0.701~0.750 에 모여 있어 Δ 0.05 가 전체 퍼짐과 비슷하다. 민감도 검증 없이 "같다"고 읽으면 안 된다(2.3).
5. `pilot: true`, 체크포인트 1개, predictor 랜덤 초기화 시드 1개, df = 2 이므로 위 판단은 모두 **탐색적 수준**이다.

---

## 2. 근거

### 2.1 원천 위치: 인코더 대조는 갈리고, predictor 대조는 안 갈린다

표현별 점수(all, 과제 시드 3 평균):

| 표현 | R-IB | D-IB | D-IB_area= | D-IB_area≠ |
|---|---|---|---|---|
| enc_k12 ours | 0.7160 | 1.0344 | 0.9508 | 1.0388 |
| enc_k12 random | 0.7014 | 0.8807 | 0.5933 | 0.8958 |
| pred_out6 ours | 0.7496 | 1.0190 | 0.9241 | 1.0240 |
| pred_out6 random | 0.7174 | 1.0352 | 0.9494 | 1.0397 |
| area head (참고) | 0.7677 | 1.0510 | 0.8932 | 1.0593 |

출처: `rj: analysis.representation_scores`, layer/model/metric/pair_group=all 의 `mean`. area head 는 layer enc_k12, model area (010 은 area/oracle 등 기준 모델 행을 enc_k12 layer 아래에 저장; pred_out6 아래에도 있는지는 미확인).

표현 간 차이(`rj: analysis.pairwise_differences`, a - b, all, 과제 시드 단위 평균, Δ 0.05):

| 비교 | 지표 | 평균 차 | 90% CI | status |
|---|---|---|---|---|
| enc ours - enc random | D-IB | +0.1537 | [0.1156, 0.1918] | refuted |
| enc ours - enc random | R-IB | +0.0147 | [-0.0042, 0.0335] | supported |
| enc ours - pred random | D-IB | -0.0008 | [-0.0099, 0.0083] | supported |
| enc ours - pred random | R-IB | -0.0014 | [-0.0075, 0.0047] | supported |
| pred ours - pred random | D-IB | -0.0162 | [-0.0254, -0.0070] | supported |
| pred ours - pred random | R-IB | +0.0321 | [0.0265, 0.0378] | supported |
| enc ours - pred ours | D-IB | +0.0154 | [0.0112, 0.0195] | supported |
| enc ours - pred ours | R-IB | -0.0335 | [-0.0353, -0.0318] | supported |

해석(추정 표시 있는 부분 외에는 위 표의 직접 서술):
- 인코더만 random-init 으로 바꾸면 D-IB 가 0.154 떨어지고 TOST 는 Δ 밖으로 확정된다(refuted). 반면 predictor 를 random-init 으로 바꿔도 D-IB 는 -0.016, R-IB 는 -0.032 정도만 움직인다. 이 지표와 이 설정에서 표현 품질을 좌우하는 것은 인코더 쪽이다.
- 005 의 random 은 "실제 인코더 z 를 입력받는 새로 초기화한 predictor"였다(005 보고서 3절 모델 행, `reports/005_inductive_bias_probe.md` 52행). pred_out6/random 이 enc_k12/ours 와 D-IB -0.0008, R-IB -0.0014 로 사실상 같다는 것은 random predictor 의 출력이 입력 인코더 특징을 거의 보존한다는 뜻으로 읽힌다. 이는 005 skeptic 이 제기한 "무작위 predictor 도 잔차 경로로 인코더 정보를 보존할 것"이라는 가설(005 보고서 5.2 표, 추정이었음)과 방향이 맞는다. 잔차 경로가 실제 원인인지는 이 실험이 보여 주지 않는다(추정; predictor 코드는 읽지 않음).
- 따라서 predictor 가 "무엇을 더했는가"를 보려면 비교 기준은 random predictor 가 아니라 **enc_k12 ours(입력 그대로)** 가 더 적절하다. 그 차이(pred ours - enc ours)는 R-IB +0.0335, D-IB -0.0154 로 작지만 CI 가 0 을 제외한다. 즉 학습된 predictor 는 R-IB 를 약간 올리고 D-IB 를 약간 낮춘다.
- 인코더의 학습 효과는 지표에 따라 다르다. D-IB 는 구분하는데(+0.154) R-IB 는 거의 구분하지 못한다(+0.0147, CI 가 0 포함). random-init ViT 의 R-IB 가 학습된 인코더의 약 98% 라는 뜻이다(0.7014/0.7160). R-IB 가 "입력이 비슷하면 비슷한 외삽" 같은 연속성에 민감하고 이는 무작위 특징도 가진다는 설명이 가능하다(추정; R-IB 정의 원문 확인 못 함, 005 보고서도 원문 App. B 미확인).
- 기준 모델과의 위치: 네 표현 모두 R-IB 에서 면적 head(0.7677)보다 낮고, D-IB 도 모두 면적 head(1.0510)보다 낮다. 005 에서 보고된 "ours 가 면적 head 보다 낮다"가 인코더 층에서도 유지된다. 단 005 보고서가 정리했듯 D-IB 점수 1 은 상한이 아니며, noninf(무정보)도 1.609 (`rj: representation_scores[enc_k12, noninf, D-IB, all]`)를 받으므로 1 을 넘는 값을 "oracle 보다 낫다"로 읽으면 안 된다.

### 2.2 H-f TOST: 모두 refuted, 의미는 제한적

`rj: analysis.H_f_tost[<표현>]`, d = D-IB_area= - D-IB_area≠ (all):

| 표현 | d 평균 | 90% CI | status |
|---|---|---|---|
| enc_k12/ours | -0.0880 | [-0.1082, -0.0678] | refuted |
| enc_k12/random | -0.3025 | [-0.3195, -0.2854] | refuted |
| pred_out6/ours | -0.0999 | [-0.1381, -0.0617] | refuted |
| pred_out6/random | -0.0903 | [-0.1176, -0.0630] | refuted |

기준 모델의 같은 d(표현 점수 표의 area=, area≠ 평균에서 내가 뺀 값, TOST 아님): area head -0.1661 (0.8932 - 1.0593), 선형 oracle -0.1583 (0.6253 - 0.7836; `rj: representation_scores[enc_k12, oracle_linear, ...]`), noninf +0.8842 (2.4489 - 1.5647).

- 모든 표현에서 부호가 같고(area= 이 낮음), random-init 인코더에서 가장 크다(-0.30). 이것은 005 CHANGES.md 12 가 이미 적은 교란과 맞는다: 레벨이 다르고 면적 분위 q 가 같은 쌍은 이웃 크기일 가능성이 높아서, 크기에 매끄러운 모델은 모두 area= 이 낮다(005 보고서 4.6, CHANGES.md 원문은 이 세션에서 직접 열지 않았고 005 보고서 인용). 면적 head 와 선형 oracle 도 같은 방향이라는 점이 이를 뒷받침한다.
- random-init 인코더가 가장 큰 격차를 보이는 것은 "이미지 유사도에 매끄럽게 반응하는 특징일수록 이웃 크기 쌍을 비슷하게 취급한다"는 설명과 맞는다(추정). 이 경우 d 는 크기 사용 여부가 아니라 특징의 입력 연속성을 잰다.
- 005 와의 불일치: 005 에서 H-f 는 `|d| ≤ 2 x max(sd_head)` 로 supported 였다(|d| 0.0872, 허용폭 0.0905). 010 은 같은 과제 시드 2000 에서 pred_out6/ours d = -0.08866 (`rj: H_f_tost[pred_out6/ours].per_task_seed_diff.2000`), 즉 데이터는 재현되었다(log.md 2026-11-11 의 005 0.0872 대 010 0.0887 대조와 일치). 판정이 supported 에서 refuted 로 바뀐 것은 허용폭이 head 시드 sd 에서 고정 Δ 0.05 로 바뀌었기 때문이다. 즉 "005 의 supported 가 기각되었다"가 아니라 "005 supported 는 허용폭 의존이었음이 확인되었다"가 정확하다.
- 따라서 H-f 의 refuted 도 "면적 휴리스틱"이라는 증거가 아니다. 이 지표는 005 때와 마찬가지로 교란되어 있고, 새 정보는 "random-init 인코더에서 이 격차가 3배 이상 크다"는 것이다.

### 2.3 TOST 설계의 문헌적/이론적 한계

- 단위 3개, df 2, t 임계값 2.920 (`rj: tost_*`, H_f_tost 의 `t_crit`). 결과가 Δ 에서 멀어서(예: enc ours - enc random D-IB CI 하한 0.116 > 0.05) 판정이 뒤집힐 가능성은 낮지만, `supported` 쪽은 CI 가 좁아야 하는데 과제 시드 간 sd 가 0.001~0.01 로 작다. 이 작은 sd 는 평가 입력이 고정이고 라벨/D_k 만 바뀐 결과다(README 한계 1번). 평가 입력, 체크포인트, random-init 시드 변동이 들어가 있지 않으므로 CI 가 실제 불확실성보다 좁을 가능성이 크다(추정).
- Δ 0.05 의 척도: R-IB 는 네 표현이 0.701~0.750, 최대 차이가 0.0483(enc random 대 pred ours, 이 쌍만 inconclusive, `rj: pairwise_differences[enc_k12/random - pred_out6/ours, R-IB, all]`)이다. 허용폭이 전체 퍼짐과 같은 크기이므로 R-IB 에서 supported 는 정보량이 거의 없다. D-IB 에서는 Δ 0.05 가 random 인코더 격차(0.154)보다 작아 민감도가 있다.
- 동등성 검정 일반론: TOST 는 Schuirmann 계열 동등성 검정이고 Δ 는 사전 정당화가 필요하다(일반 통계 상식, 문헌 미열람). 010 의 Δ 는 "제안대로"로 확정되었고 그 근거는 점수 단위의 관습값이다. 확정 기록(`notes/hypotheses.md` 395행)은 근거를 따로 적지 않았다.
- 다중 비교: 6쌍 x 2 pair group x 2 지표 = 24 개 TOST 와 H-f 4개를 보정 없이 보고했다(탐색적). 판정이 Δ 에서 먼 항목이 대부분이라 영향은 작을 것이나 inconclusive 항목은 해석하면 안 된다.

### 2.4 이론/문헌 맥락

- **inductive bias probe**(Vafa, Chang, Rambachan, Mullainathan, "What Has a Foundation Model Found? Using Inductive Bias to Probe for World Models", arXiv 2507.06952, ICML 2025; 존재와 초록은 검색으로 확인, 본문 미열람): 작은 합성 데이터에 적응시킨 모델의 외삽 함수를 world model 과 비교한다는 틀. 이 팀의 5-A/5-C 지표(R-IB, D-IB)는 이 틀을 줄인 구현이고 정규화식은 원문 App. B 를 확인하지 못했다(005 보고서 5.1 의 10번). 따라서 010 의 수치를 원문 수치와 비교할 수 없다. 원문이 보고하는 것은 궤도 예측 모델 등에서의 편향이며, DINO 특징 기반 world model 의 인코더/predictor 분해를 한 선행연구는 확인한 범위에서 찾지 못했다(체계적 검색 아님, 추정).
- **DINO-WM**(Zhou, Pan, LeCun, Pinto, arXiv 2411.04983, ICML 2025; 초록 수준 확인): 사전학습된 DINOv2 patch 특징 위에서 ViT 기반 transition model 이 미래 특징을 예측하고, 디코더는 따로 학습. 이 팀 설정에서 "ours 인코더"가 world model 학습으로 바뀐 것인지, 사전학습된 DINOv2 를 그대로 쓴 것인지는 이 세션에서 확인하지 못했다(기억으로는 인코더 고정이나 미확인). **고정이라면 enc_k12 ours 대 random 은 "world model 학습 효과"가 아니라 "DINOv2 사전학습 효과"이고, 2.1 의 +0.154 는 DINOv2 사전학습의 기여로 읽어야 한다.** 이 점은 반드시 확인이 필요하다.
- **probe 대조 과제와 선택성**: probe 결과를 해석할 때 control task/selectivity 로 보정해야 한다는 Hewitt & Liang (2019, EMNLP)이 있다(기억 기반, 미열람). 010 의 random-init 대조는 같은 정신이지만, 대조군이 인코더를 공유해서 "정보 통과"를 재는 대조가 되어 버렸다. random 인코더 표현(enc_k12/random)이 진짜 "정보 없는 대조"에 해당하고 이 값(D-IB 0.881)이 대조의 바닥으로 쓰일 수 있다.
- **DINO 계열 표현**: DINOv2(Oquab et al. 2023, 기억 기반, 미열람)가 patch 수준에서 기하/객체 정보를 담는다고 알려져 있어, 사전학습 인코더가 random 인코더보다 D-IB 에서 높은 것은 방향상 자연스럽다(추정). 반면 R-IB 가 random 에서도 거의 같은 것은 지표가 연속성 성질에 민감하다는 설명과 맞는다(추정).
- **random-init 대조의 일반 문제**: random 가중치 네트워크도 입력 구조를 상당히 보존한다는 보고가 있다(Saxe et al. 2011 류, 기억 기반, 미열람). 이 팀 결과에서도 random-init 인코더 R-IB 0.701 이 이 방향과 맞는다(추정).

---

## 3. 가능한 대안 해석

1. **잔차/통과 경로 해석(주 해석)**: random predictor 는 입력 특징을 거의 통과시킨다. 따라서 005 의 ours ≈ random 은 "predictor 가 아무것도 못 배웠다"가 아니라 "대조군이 약했다"이다. 반증 방법: random predictor 의 출력과 입력의 유사도(CKA 또는 선형 복원 R²)를 직접 재거나, 잔차 연결을 끈 predictor 를 대조군으로 쓴다.
2. **지표 둔감 해석**: 5-A 의 D-IB 가 레벨 3개 라벨, 약한 MLP oracle 때문에 상태 구분 능력을 단조적으로 재지 못한다(005 5.1 의 1번). 표현이 같게 나온 것은 지표가 둔감해서일 수 있다. 부분 반증: 같은 지표가 random 인코더(-0.154)는 구분했으므로 최소한 큰 격차는 감지한다. 그러나 predictor 학습 효과 같은 작은 격차(0.01~0.03)에 대한 감도는 positive control 이 없어 모른다.
3. **predictor 가 학습된 크기 정보를 실제로 더했지만 작다**: R-IB +0.032 의 CI 가 0 을 제외한다. 단 predictor 초기화 시드 1개(`random_init_seed 1234`, README 의 캐시 서술), 학습 시드 1개이므로 시드 변동으로 설명될 수 있다. 학습 시드 변동이 TOST 단위에 포함되지 않았다.
4. **교란: d 는 특징의 입력 연속성을 잰다**: 2.2 의 random 인코더 -0.30 이 근거. 이 경우 H-f 계열 지표는 어떤 표현에서도 "크기 사용"과 분리되지 않는다.
5. **분포/위치 불일치 가능성**: enc_k12 는 004 캐시의 현재 프레임 특징이고 pred_out6 은 predictor 출력(005 feat)이다. 두 특징이 같은 입력/프레임 위치를 가리키는지는 이 세션에서 확인하지 못했다(미확인). 같지 않다면 두 층의 비교(예: enc ours - pred ours)에 위치 효과가 섞인다.
6. **실행 신뢰도**: config `pilot: true`, 코드 d6b0366 에서 `git_status_dirty: true`(`rj: code_version.git_status_dirty`), 무엇이 dirty 였는지 미확인. 캐시를 재생성해서 썼고 4개 파일의 비트 동일성은 확인되지 않았다(README 52행; R4 는 로그 plan 줄만 비교). 과제 시드 2000 에서 005 와 d 가 거의 같게 나온 것(0.0887 대 0.0872)은 재생성 캐시가 대체로 동등하다는 약한 증거다.

---

## 4. 빠진 baseline 과 인용

빠진 baseline/대조:
- random predictor 의 **초기화 시드 여러 개**(현재 1개). 가장 싸게 가능하고 predictor 대조의 변동을 직접 줄 수 있다.
- **입력 그대로(identity) 대조**: 사실상 enc_k12 ours 가 이 역할을 한다. 보고서에서 이 해석을 명시하면 된다.
- **random-init 인코더 + 학습된 predictor 또는 random predictor** 조합(인코더 x predictor 2x2): 인코더 정보와 predictor 효과를 분해하는 완전한 설계. 현재는 인코더 층 2칸, predictor 층 2칸이라 상호작용을 못 본다.
- **크기 직접 probe**: 각 표현에서 log 면적비를 선형/비선형 회귀로 읽은 R²와 면적 head 대비 선택성(Hewitt & Liang 식). 5-A/5-C 가 교란된 지표임을 감안하면 직접 판독이 더 해석 가능하다.
- 지표 positive control: 크기를 의도적으로 넣은/뺀 합성 표현에서 R-IB/D-IB 가 얼마나 움직이는지.
- 학습 시드가 다른 체크포인트(002 조건 (b) 의 시드 1, 2). 009/012 가 이미 학습 시드 3개를 쓰는 것으로 보이나 010 에는 없다.

인용해야 하는데 빠진 것(내가 확인한 정도 표시):
- Vafa et al. 2025 (arXiv 2507.06952): 010 문서에 인용이 있는지 README 에서 확인되지 않았다(005 문서에 있음). 존재 확인됨, 본문 미열람.
- Zhou et al. DINO-WM (arXiv 2411.04983): 인코더 고정 여부 확인을 위해 필요. 초록 수준만 확인.
- Hewitt & Liang 2019, DINOv2(Oquab et al. 2023), Saxe et al. 2011: 기억 기반, 미열람. 쓸 경우 먼저 원문 확인 필요.

---

## 5. 확신도

- **중간(위치 판단) / 낮음(일반화와 H-f 의 의미) / 낮음(문헌 연결)**.
  - 중간: "인코더 대조는 갈리고(D-IB +0.154 refuted) predictor 대조는 안 갈린다"는 수치 사실은 results.json 에서 직접 읽었다. 그러나 이를 "random predictor 의 통과 때문"이라고 읽는 것은 predictor 코드와 특징 비교(CKA 등)를 확인하지 않은 추정이다.
  - 낮음: 체크포인트 1개, predictor 시드 1개, df 2, `pilot: true`, dirty 코드. 작은 sd 는 평가 입력 고정의 결과일 수 있다.
  - 낮음: 문헌은 Vafa 와 DINO-WM 의 초록만 확인했고 인코더 고정 여부, R-IB/D-IB 원문 정의는 확인하지 못했다. 나머지 인용은 기억 기반이다.
  - 이 리뷰의 한계: results.json 의 baseline 모델 일부(oracle 등)와 CHANGES.md, ib_scores.csv, cost.json, 005 results.json, 005 보고서 249행 이후는 읽지 않았다.

---

## 6. 사람에게 제안할 다음 단계

(제안이며 승인이 아니다. 가설 확정과 GPU 실행은 사람 결정.)

1. **보고서/로그의 서술 수정 제안**: "005 의 ours ≈ random 의 원인은 인코더가 아니라 predictor 대조의 설계(random predictor 가 실제 인코더 특징을 입력받음)로 보인다"를 가설 수준으로 쓰고, "predictor 가 크기를 배우지 못했다"는 주장은 하지 않는다. H-f 는 "refuted"를 쓰더라도 "교란된 지표, 면적 휴리스틱 증거 아님"을 함께 적는다.
2. **먼저 확인할 것(비용 거의 없음)**: (a) DINO-WM 설정에서 인코더가 고정인지, 002 학습에서 enc_k12 ours 가 갱신되는지; (b) enc_k12 와 pred_out6 이 같은 입력/프레임 위치인지; (c) `git_status_dirty` 의 원인; (d) `pilot: true` 처리 방침.
3. **CPU 로 가능한 보조 분석(추정, 실행 전 확인 필요)**: 저장된 특징이 있으면 pred_out6/random 과 enc_k12 ours 의 선형 복원 R²/CKA 를 구해 "통과" 가설을 직접 검증. 특징 파일은 Colab 쪽에 있어 로컬 가능 여부 미확인.
4. **GPU 가 필요한 후속(승인 대상)**: random predictor 초기화 시드 3개 이상 + 인코더 x predictor 2x2 + 학습 시드 3개로 변동을 포함한 비교. 비용은 이 세션에서 추정하지 않았다(010 본 실행 11568 s 는 `notes/log.md` 2026-11-11 항목에 기록됨).
5. **지표 쪽**: 크기 직접 probe(선택성 포함)와 D-IB 용 positive control 을 추가해 "지표가 0.01~0.03 격차를 감지하는가"를 먼저 정한 뒤 동등성 Δ 를 재논의. Δ 0.05 는 R-IB 에서 거의 무정보이므로 지표별 Δ 를 사전 정당화하는 것이 좋다. 단 사후에 Δ 를 바꾸면 값과 이유를 결과보다 먼저 기록해야 한다는 팀 규칙을 따를 것.
6. **인용 정리**: 위 4절의 문헌을 원문 확인 후에만 보고서에 넣는다.
