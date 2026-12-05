# 022_step_block_heatmap 실험 보고서

- 작성: 2026-11-25, reporter. 새 측정과 새 계산을 하지 않았다. 수치는 아래 출처 약어로 표기한다.
- 지위: 기술용 (notes/hypotheses.md "후보 R", 639-649행). 가설, 성공 기준, 판정이 없다. results.json 의 `interpretation`, `verdict` 는 null (README 3행).
- 출처 약어: [PRIOR] = notes/reviews/022_prior.md, [STATS] = notes/reviews/022_stats.md, [SKEP] = notes/reviews/022_skeptic.md, [CFG] = experiments/022_step_block_heatmap/config.yaml, [README], [CHANGES] = 같은 폴더 CHANGES.md, [LOG] = notes/log.md 538-548행, [HYP] = notes/hypotheses.md 639-649행. 괄호 안 숫자는 해당 파일의 절 또는 행.
- 이 보고서는 results.json (6.3 MB 한 줄) 을 직접 열지 않았다. results.json 의 값은 세 리뷰가 인용한 것을 옮긴 것이고, 각 수치에 리뷰 출처를 적었다. 리뷰가 results.json 의 어느 키에서 읽었는지 적은 곳은 그 키를 함께 적었다.

## 1. 요약

롤아웃 step 1..12 와 predictor 깊이 8개 노드 (h0, h1..h6, out) 에서 천 크기의 선형 판독 R2 를 기술했다. 모델은 002 의 single_ind, multi_60_ind_160 각 학습 seed 3개 (총 6개) 이고 학습은 없다. 점검 1-4 는 모두 통과했고 (최대 차 7.3e-7, 허용 0.005 [LOG 546]), 그 점검은 파이프라인 동일성을 확인할 뿐 독립 검증이 아니다 ([STATS] 2, [SKEP] 중요-4). 관측의 큰 줄기는 세 가지다. (1) teacher forcing (TF) 에서는 블록 0-6 을 지나도 R2 가 거의 변하지 않고, step 에 따른 하락 (-0.11 ~ -0.12) 은 입력 노드 h0 에 이미 있다 [STATS 3.1]. (2) open loop (OL) 에서는 R2 가 크게 떨어지고 (step 12 에서 single 0.217, multi 0.613 [STATS 5]) 이 하락은 학습 seed 간 일관된다. (3) OL 에서는 step 경계가 항등이라 "step 사이 하락" 과 "블록 안 하락" 은 같은 양이다 [STATS 3.3, SKEP 중요-2]. 반면 블록 축 방향 (스텝 안에서 오르는가 내리는가) 은 probe 종류에 따라 부호가 바뀌어 [SKEP 중요-1] 이 실험만으로는 "크기가 어느 블록에서 사라진다/되살아난다" 를 고를 수 없다. 패치 지도는 값이 포화되어 크기로 읽을 수 없다 [SKEP 중요-7]. 확신 수준은 수치 정확성은 높음, 블록/노드 단위 해석은 낮음 ([STATS 12], [PRIOR 8], [SKEP 7] 의 확신도를 따른다). 판정은 없다.

## 2. 배경과 가설

- 질문: 롤아웃 step k (1..12) 와 predictor 깊이 (입력 h0, 블록 1..6 출력 h1..h6, 최종 norm 출력 out) 에서 천 크기를 선형으로 읽을 수 있는 정도가 어떻게 생겼는가 [README 4, HYP 641].
- 가설과 성공 기준: 없음. 성공/실패 문턱과 판정을 두지 않았다 [README 3, HYP 642].
- 이 실험 전에 이미 본 결과: 006 (최종 출력의 step 곡선), 004 (실제 입력의 블록 축, (b) 만), 009/012/013, 006/004 로 그린 탐색 히트맵 [HYP 642]. 그래서 확증이 아니다.
- 구조상 알려진 사실: num_hist 1 이므로 칸 (k, 노드) 의 특징은 (z_{k-1}, a) 의 결정론적 함수이다 [README 42, HYP 646]. 블록은 입력에 없는 크기 정보를 만들 수 없다 (행동 경로 제외).
- 사전 등록 증거: 후보 R 등록문 (notes/hypotheses.md) 은 아직 커밋되지 않았다 (메인 세션 확인). 따라서 등록 시각의 git 이력 증거가 없다. 사용자 승인 문구는 [HYP 640] 에 기록되어 있다. [SKEP 사소-2] 도 같은 우려를 적었다 (추정으로 표시).

## 3. 설정과 방법 (config 기준)

[CFG] 와 [README 6-24] 에서 옮겼다.

- 모델 6개: 조건 {single_ind, multi_60_ind_160} x 학습 seed {0,1,2}, `model_latest`, 학습 없음 [CFG 9-11].
- 행: probe 학습 900 행 (a060/ind/a160 각 300), 평가 test 9 레벨 x 100 = 900 행 [CFG 12-13, README 7]. 라벨은 에피소드 상수이며 라벨 값은 9개 [STATS 1].
- 롤아웃: horizon 12, 시작 프레임 0, num_hist 1 [CFG 14-15, README 8]. 모드 3개: open_loop (OL), teacher_forced (TF), open_loop_proprio_reset (OL 과 같되 매 step 예측 proprio 를 실제 인코딩 값으로 교체) [CFG 16, README 9-11]. 이 파이프라인의 proprio 입력은 0 자리표시자이므로 실제 인코딩 값은 모든 행과 프레임에서 같은 벡터이다 [README 11].
- 노드 8개: h0 (위치 임베딩 뒤), h1..h6 (블록 출력), out (transformer.norm 뒤) [CFG 17]. 특징은 z 앞 384 차원, 패치 평균, fp16 캐스트 뒤 float32 평균 [CFG 18].
- probe: ridge 선형 (002 linear_pooled), probe seed 5개 [CFG 19-21]. 세 종류 [README 13-16]: `retrained` (칸마다 재학습), `fixed_ruler` (노드별로 TF hidden 의 12 step 전체로 한 번 적합), `transfer` (006 의 실제 인코더 토큰으로 맞춘 probe, out 노드만).
- 통제: proprio 재설정 롤아웃 포함, random-init predictor 는 사용자 결정으로 제외 [CFG 23-25].
- 패치 지도: out 노드, 레벨 a026/ind/a248, 레벨당 에피소드 2개, 학습 seed 0, transfer probe 를 패치마다 적용 [CFG 26-33].
- 사전 고정 점검 (결과 전 고정, 실패하면 results.json 을 쓰지 않음) [CFG 34-38]: 점검 1 out 노드 대 model.predict/rollout (rel 1e-3), 점검 2 step 경계 항등 (rel 1e-3), 점검 3 step 1 에서 세 모드 동일 (abs 1e-6), 점검 4 006 재현 (abs 0.005).
- 실행: Colab L4 (스모크 1회, 본 실행 6 모델), 분석과 그림은 로컬 CPU [CHANGES 21-23]. 모델당 extract 293-297 s, peak VRAM 0.877 GiB [LOG 546].
- 비용: 아래 4.1.

## 4. 결과

모두 기술이다. 별도 표기가 없으면 retrained probe, unseen 역할 R2, 학습 seed 3개의 평균이다. 이 값에는 SD 가 같이 나오는 곳과 [PRIOR] 처럼 평균만 본 곳이 있다. 표본 3개이므로 SD 와 구간은 거칠다 ([STATS 9]: SD 의 95% 구간이 대략 [0.52 s, 6.3 s]).

### 4.1 실행 사실과 비용

- 비용 (정정): 실험 전체 3.29 CU 이다. 내역은 스모크 1.08 CU (14.50 -> 13.42, [LOG 540, README 47]) 와 본 실행 세션 2.21 CU (13.42 -> 11.21, [LOG 547]) 이다. config 의 `compute.cap_cu: 3` [CFG 40] 을 실험 전체에 적용하면 3.29 로 초과한다. 본 실행만 보면 2.21 로 이내다. cap_cu 가 어느 범위를 뜻하는지는 config 에 적혀 있지 않다 [SKEP 사소-7]. 메인 세션이 앞서 본 실행만 "상한 안" 이라고 보고한 것을 정정한다. 본 실행 비용에는 권한 거부 대기 중 유휴 과금이 포함되어 있다 (그 사이 잔량 13.15 -> 12.76 CU, [CHANGES 21]). 또한 [CFG 8] 은 "상한 cap_cu 3 은 그대로" 라고 적었고, [CHANGES 15] 는 "컴퓨트 상한은 코드로 강제하지 못한다" 라고 적었다.
- 스모크 코드와 본 실행 코드: 스모크 커밋 872687e 와 본 실행 커밋 214db20 의 차이는 config 의 승인 플래그 2줄 (pilot false, approved.gpu_main true) 과 selftest.py 1곳, 그리고 문서/로그/스모크 산출물뿐이다 (메인 세션이 git diff 로 확인; 이 보고서는 diff 를 직접 열지 않았다). [SKEP 사소-4] 는 diff 를 열지 못해 확인 못 했다고 적었는데, 이것이 그 빈칸을 메운다. 번들 sha256 은 스모크 53ce0355..., 본 실행 ecc7af1b... 로 서로 다르다 [README 45, CHANGES 21, SKEP 사소-4].
- 권한 사고: 추출 6 모델 체인의 시작을 권한 분류기가 2회 거부했다 (사용자 재승인 "계쏙 승인" 뒤에도 같은 거부). 사용자가 `l.sh ext ...` 를 직접 실행했다. 실험자는 우회하지 않았다고 기록했다 [CHANGES 21, LOG 545]. [SKEP 사소-8] 는 `l.sh` 와 `launch.py` 가 저장소 밖 (scratchpad) 이고 터미널 기록이 없어 "누가 입력했는가" 와 명령 전문은 파일로 검증할 수 없다고 적었다. 로그 시각과는 모순이 없다 (pool 08:21:51 종료, extract 첫 로그 08:30:55).
- 재시도: attempts_vm.json 모두 0 [SKEP 사소-6]. 스모크에서 `colab exec` 연결 끊김 1회 재시도, 첫 스모크 세션 유휴 종료 (0.77 CU) [CHANGES 17].

### 4.2 점검 결과와 그 한계

| 점검 | 결과 | 출처 | 한계 |
|---|---|---|---|
| 1 out 대 predict/rollout | 상대차 0.0, 전 모델 | [LOG 546] | 첫 배치 8행만 실행 ([CHANGES 2], [SKEP 중요-4]). 같은 GPU 에서 같은 연산이라 0.0 |
| 2 step 경계 항등 | 최악 상대차 1.7e-7 ~ 3.3e-7 | [LOG 546] ([STATS 2] 는 "0.0 ~ 3.3e-7" 로 기록) | 첫 배치만. [SKEP 중요-4]: 여러 항이 같은 텐서를 비교하는 동어반복. 정보가 있는 항은 action 항과 OL/reset 의 visual 항 정도. `_rel` 은 텐서 최대값 기준이라 작은 차원의 어긋남을 허용하고, NaN 이면 통과하는 구조 (이번 결과에서 NaN 발생 흔적 없음) |
| 3 step 1 에서 세 모드 동일 | abs 0.0, 전 행, 전 모델 | [LOG 546, STATS 2] | 세 모드가 같은 입력을 넣으므로 결정론 검사 [SKEP 중요-4] |
| 4 006 재현 (out 노드, unseen, 288 비교) | 최대 abs 차 7.3e-7 (retrained OL 7.3e-7, TF 6.7e-7; transfer OL 8.0e-8, TF 8.4e-8), 허용 0.005 | [LOG 546, STATS 2] | 같은 체크포인트, 행, 코드 경로, 같은 종류 GPU (추정) 라 파이프라인 동일성 확인이지 독립 재현이 아니다 [STATS 2, PRIOR 1(1), SKEP 중요-4]. out 노드, unseen, OL/TF 만 범위이고 h0-h6, fixed_ruler, reset, 패치 지도는 범위 밖 |
| 패치 지도 assert | pooled 대 패치 평균 잠재 최대 차 0.0, 예측 최대 차 3.18e-7 / 2.66e-7 (허용 1e-5 / 1e-4) | [PRIOR 0 (results.json `checks`)] | 평균이 같다는 보장일 뿐 개별 패치 값의 의미는 보장하지 않는다 [SKEP 중요-7] |

추가 독립 확인: pooled.npy 에서 stats 가 16 칸을 다시 계산해 저장 값과 |차이| <= 3.1e-14 로 맞았다. 단 alpha 선택과 GroupKFold 는 재검증하지 않았다 [STATS 2]. results.json 의 `provenance` 의 commit 과 번들 sha 가 null 이다 (로컬 분석에 환경변수를 주지 않음). 체크포인트는 크기만 기록되고 sha256 이 없다 [SKEP 사소-5].

### 4.3 관측 (판정 없음)

표: unseen R2, 학습 seed 3개 평균, retrained [PRIOR 1, 값은 analysis/main/plotted_values_022.json 에서 옮김; PRIOR 는 첫 칸을 results.json `seed_summary.retrained.single_ind.r2_unseen.mean[0][0][0]` 와 문자열 일치로 확인]. STATS 의 out 노드 값과 일치한다 ([STATS 5, 7] 의 table_out_node.md).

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

관측 항목 (출처 표기):

1. TF 의 step 방향 하락: out 의 step 12 - step 1 = single -0.123 (SD 0.014), multi -0.109 (SD 0.006). 같은 하락이 h0 에서 -0.123 (SD 0.000) 이다 [STATS 3.1]. TF 의 h0 는 실제 프레임의 인코더 토큰 (+ 위치 임베딩) 이라 조건과 seed 에 무관하다 (single 과 multi 의 TF h0 최대 차 2.7e-5) [STATS 1, PRIOR 1(3), SKEP 중요-2].
2. TF 의 블록 통과: step 12 에서 out - h0 = single +0.0001, multi +0.0097 [PRIOR 1(4)]. step 별 |평균| 은 single 0.022 이하 (SD 0.001-0.013), multi 0.015 이하 [STATS 3.1]. 인접 노드 변화의 중앙값 (TF 0.002-0.0035) 은 seed SD 중앙값 (0.0024-0.0026) 과 같은 규모라 TF 히트맵의 노드 방향 요철 대부분은 seed 3개로는 잡음과 구분되지 않는다 [STATS 0, 4].
3. OL 의 하락 크기: out 의 step 12 - step 1 = single -0.701 (SD 0.036; seed 값 -0.741, -0.672, -0.689), multi -0.300 (SD 0.045) [STATS 3.2]. OL - TF (out, step 12): single -0.578 (SD 0.050), multi -0.192 (SD 0.051); single 은 step 4-12, multi 도 step 4-12 에서 t 구간 (df=2) 이 0 을 제외한다 [STATS 5]. step 12 의 OL 값에서 single 0.217 (seed 값 0.172, 0.247, 0.234) 과 multi 0.613 (0.574, 0.664, 0.602) 의 seed 값 범위는 겹치지 않고, TF step 12 (0.795 대 0.805) 는 겹친다 [STATS 5].
4. OL single 의 하락 위치: out - h0 가 step 4 -0.063, 5 -0.130, 6 -0.219 (SD 0.056), 7 -0.119, 8 -0.062, 9 -0.046, 12 -0.019 [STATS 3.2; PRIOR 1(5) 와 일치]. 가장 큰 seed SD 칸은 single OL 의 step 6-7 (0.08-0.09) 이고, 하락이 일어나는 step 이 seed 마다 어긋난 것으로 보인다 (추정, [STATS 3.2]). step 6 안에서 h0 0.735, h1 0.667, h2 0.632, h3 0.598, h4 0.551, h5 0.559, h6 0.518, out 0.516 [PRIOR 1(5)]. multi OL 의 out - h0 은 step 1 -0.005 에서 step 12 -0.050 (SD 0.011) 까지 거의 단조이며 12 step 모두 3/3 같은 부호 [STATS 3.2].
5. 항등: OL 에서 h0(k+1) 칸 R2 와 out(k) 칸 R2 의 차이는 4개 (조건, 역할) 모두 4e-4 이하 [STATS 3.3]. 예: single OL out step 6 0.5157 대 h0 step 7 0.5157 [PRIOR 1(2)]; multi OL out(1) 0.913491 대 h0(2) 0.913524 [SKEP 중요-2]. 따라서 OL 에서 "step 사이 변화" 와 "한 step 안의 노드 변화" 는 같은 양이다. TF 에서는 두 변화가 독립이다 (mean |out-h0| 대 |인접 step 변화|: OL single 0.062/0.067, multi 0.026/0.028; TF 0.009/0.016, 0.009/0.014) [STATS 3.3].
6. proprio 재설정 대 OL: r2_unseen 의 최대 |차이| 0.0055 (single retrained), 0.0072 (multi retrained), 평균 |차이| 1.6e-4 ~ 8.2e-4, r2_trained 최대 0.0095 [STATS 8]. out step 12 retrained unseen 의 부트스트랩: single -0.0002, multi -0.0003 [STATS 8]. PRIOR 가 본 범위의 최대는 약 0.003 [PRIOR 1(7)], SKEP 가 읽은 구간의 최대는 약 1.2e-3 [SKEP 중요-5] 이다 (읽은 범위가 다르다).
7. probe 종류 의존 (같은 칸, out, unseen) [STATS 7 표]: single step 1 (TF=OL) retrained 0.918, fixed_ruler 0.927, transfer 0.686; single OL step 12 retrained 0.217, fixed_ruler 0.083, transfer 0.096; multi OL step 12 retrained 0.613, fixed_ruler 0.557, transfer 0.518. 수준 정리는 [STATS 7] 의 레벨 평균 예측 기울기 (single OL step 12: retrained 0.15, fixed_ruler 0.07, transfer 0.06) 와 편향을 따른다.
8. 블록 축 방향의 probe 의존 [SKEP 중요-1, results.json `seed_summary.fixed_ruler.single_ind.r2_unseen.mean`, 모드 0]: single OL 에서 fixed_ruler 는 스텝 안에서 h0 -> out 이 상승 (k=2: 0.686 -> 0.772, k=3: 0.414 -> 0.578, k=4: 0.303 -> 0.434, k=5: 0.240 -> 0.332, k=6: 0.194 -> 0.257), retrained 는 같은 칸에서 하강 (k=4: 0.93 -> 0.86, k=5: 0.86 -> 0.73, k=6: 0.73 -> 0.52, k=7: 0.52 -> 0.40; 그림 값). fixed_ruler 는 스텝 경계에서 끊긴다 (out(1) 0.927 -> h0(2) 0.686). 이 둘 모두 현재 그림 (fig1-3) 에는 retrained 만 있다 [SKEP 중요-1]. [STATS 5]: OL 열화가 처음 나타나는 step 도 probe 에 따라 다르다 (step 2, single: retrained -0.007, fixed_ruler -0.154, transfer -0.153).
9. 레벨 구조: OL step 12 에서 single 의 R2 는 극단 레벨 쪽 오차가 지배한다 (MSE/공통 분산: extrap_low 2.127, extrap_high 0.891, trained 0.245, interp 0.109) [STATS 6]. 공통 분산 R2 (r2c) 로는 OL step 12 에서 single trained 0.754 대 unseen -0.043, multi trained 0.887 대 unseen 0.485. 같은 칸의 role R2 는 unseen 0.217, trained 0.236 으로 달리 보인다 [STATS 6]. 오차의 대부분은 레벨 평균의 압축/편향이다 (single s0 OL step 12 out: between-level 0.800 대 within 0.028) [STATS 6]. 레벨 평균 예측의 기울기 (single, unseen 레벨, retrained): TF step 1 0.79, OL step 6 0.37, OL step 12 0.15, 레벨 평균 사이 상관은 0.986, 0.978, 0.962 [STATS 6].
10. 학습 크기에서도 OL 은 무너진다: single OL step 12 trained R2 0.236 (SD 0.028) 대 TF 0.746 [STATS 6].
11. 패치 지도: 값이 색 범위 (log 0.26 ~ log 2.5) 를 넘어 포화한다. 맨 윗줄 (single_ind s0, a026 r0, k=1, encoder_real 14패치) 은 14개 전부 범위 밖, open_loop 첫 줄 14/14, 둘째 줄 13/14 [SKEP 중요-7]. 크기로 읽지 않는다. 전체 칸의 포화 비율은 아무도 세지 않았다 [SKEP 중요-7]. [PRIOR 1(8)] 은 패치 평균 예측의 값 범위를 적었으나 (예: single a248 r0 encoder_real 0.48-1.08) 에피소드 두 개의 기술이고 통계가 없으며 포화 문제를 고려하지 않았다. 이 보고서는 그 값을 인용하지 않는다.
12. fig5 (레벨 x step 값): 단위는 PRIOR 가 확인하지 못했다 [PRIOR 1(9)]. SKEP 는 retrained 의 OL step 12 레벨 평균을 a248 1.20 ~ a026 0.86 으로 읽어 레벨 평균 예측으로 본다 [SKEP 중요-3]. 그림 제목의 "fixed ruler" 는 config 의 fixed_ruler 가 아니라 transfer 를 가리킨다 [SKEP 중요-8, figures.py:193]. 정의가 확인되기 전에는 인용하지 않는다.

## 5. 분석가 의견 종합

### 5.1 세 명이 일치한 점

1. 수치는 저장 값과 일관되고 점검 4 의 재현은 실제이지만 (최대 차 7.3e-7), 같은 체크포인트/행/코드 경로를 쓰므로 독립 검증이 아니라 파이프라인 동일성 확인이다. [PRIOR 1(1), STATS 2, SKEP 요약 및 중요-4]
2. 판정 없는 기술용 지위를 유지해야 한다. 원인, "사용", 정보 소실, 블록 책임은 주장할 수 없다. [PRIOR 5, STATS 12, SKEP 4]
3. TF 의 step 방향 하락 (0.92 -> 0.80) 은 h0 (인코더 토큰) 에 이미 있고 모델 값이 아니다. [PRIOR 1(3), STATS 3.1/10, SKEP 중요-2]
4. OL 에서 h0(k+1) 은 out(k) 의 재표시라 step 축과 블록 축의 하락은 같은 양의 두 표현이고 독립 칸이 아니다. [PRIOR 2.2 말미, STATS 3.3, SKEP 중요-2]
5. proprio 재설정은 OL 과 사실상 같다. 단 proprio 입력이 0 자리표시자인 파이프라인에 한정되고 "proprio 가 무관하다" 로 일반화할 수 없다. [PRIOR 3 및 1(7), STATS 8, SKEP 중요-5]
6. role R2 (unseen/trained) 는 분모가 달라 비교하면 오해를 부른다. r2c 는 저장되어 있으나 그림에 없다. [STATS 6, SKEP 중요-8; PRIOR 는 r2c 값을 읽지 못했다고 적고 role 비교의 분모 문제는 4절 6번에서 언급]
7. TF 에서 블록을 지나도 R2 가 유지되는 것은 입력 복사나 잔차 skip 으로도 낼 수 있어 "블록이 보존했다" 로 읽으면 안 된다. random-init predictor 대조가 22 에는 없다. [PRIOR 2.3/2.4, SKEP 중요-6, STATS 는 이 점을 직접 다루지 않았다. 일치 범위는 PRIOR 와 SKEP 두 명, STATS 는 TF 하락이 데이터 성질이라는 것까지만]. 아래 5.3 에 다시 분류한다.
8. 패치 지도로 "크기 정보의 위치" 를 주장할 수 없다. [PRIOR 2.4(d)와 5, SKEP 중요-7; STATS 는 수치 검증을 하지 않았다고 명시 (STATS 9)]. 아래 5.3 에서 정정 분류한다.

위 7, 8번은 세 명이 모두 같은 말을 한 것이 아니라 두 명 일치이므로 엄밀히는 5.2/5.3 에도 걸린다. 세 명 모두의 일치로 확정할 수 있는 것은 1-6번이다.

### 5.2 의견이 갈린 점 (양쪽을 나란히 적는다. 어느 쪽도 고르지 않는다)

| 지점 | 한쪽 | 다른 쪽 |
|---|---|---|
| OL 에서 "블록 안에서 하락" 을 어떻게 읽을 수 있는가 | [PRIOR 2.2] "step 5-7 에서 블록 1-4 가 크기를 읽기 어렵게 만든다는 식의 읽기는 가능하다". 단 step 축과 블록 축을 독립 효과로 읽는 것은 안 된다 | [SKEP 중요-2, 4절] "하락이 모두 블록 안에서 일어난다" 는 발견이 아니라 항등식이다. "크기가 블록 N 에서 사라진다" 류의 문장은 막아야 한다 ([STATS 3.3] 도 두 변화가 같은 숫자라는 점을 강조하고 블록 책임 해석은 하지 않는다) |
| 블록 축 방향을 재학습 probe 값으로 기술해도 되는가 | [PRIOR 1(5), 6] retrained 값으로 "single_ind 는 step 4-8 의 블록 통과 중에 집중적으로 하락" 을 문구로 제안 | [SKEP 중요-1] fixed_ruler 에서는 같은 칸이 스텝 안에서 상승한다. 방향이 probe 선택으로 바뀌므로 "지운다" 도 "되살린다" 도 고를 수 없다. [STATS 7 말미] 도 어느 probe 가 "진짜 정보량" 에 가까운지 이 실험으로 판정할 수 없다고 적었다. STATS 는 문구 제안을 하지 않았다 |
| 재학습 probe 의 편향 방향 | [STATS 7(4)] 재학습은 OL 분포 이동의 일부를 보정해 fixed_ruler/transfer 보다 높거나 같게 나오고, 동시에 900 행으로 384 차원을 맞추므로 정보가 약해도 읽힌다고 나올 방향의 편향이 있다 (추정, 크기 미분리) | [SKEP 중요-3] 재학습 probe 는 조건마다 다른 문제를 푼다. (b) 는 대부분 predictor 의 in-sample rollout hidden 이고 (a) 는 ind 300 행만 그렇다. 영향의 방향은 모른다. PRIOR 는 이 in-sample 문제를 README 의 "겹칠 수 있다" 수준으로만 다뤘다 |
| single 대 multi 의 OL 격차 | [STATS 5, 10] 효과 크기가 seed SD 의 3.8-19 배, seed 값 범위가 겹치지 않아 seed 운으로 설명하기 어렵다 (단 n=3+3) | [PRIOR 2.2] 조건 간 학습 데이터 차이 교란이라 "되먹임 누적의 크기" 로 읽지 않는다. [SKEP 5절 1] 한 크기로만 학습된 predictor 의 학습 크기 쪽 수축으로 충분히 설명될 수 있다 (모두 추정). 격차의 실재는 이견이 없고, 원인 귀속만 갈린다 |
| TF 의 노드 방향 요철 | [STATS 4] 일부는 우연만으로 설명되지 않을 가능성 (|평균| > 2 SD 비율 21-32% 대 우연 기대 약 7%) 이나 칸이 독립이 아니라 대략의 기준일 뿐 | [STATS 10] 반대로 같은 문서가 0.002-0.02 크기의 요철은 seed SD 이하 또는 같은 규모라 우연과 구분되지 않는다고 적었다. [PRIOR 1(4)] 은 out - h0 를 +0.0001/+0.0097 로 "거의 변하지 않음" 으로 기술. 한 분석가 안에서도 단정하지 않았다 |
| 004 와의 비교 | [PRIOR 2.3, 3] TF 의 블록 축 평평함이 004 의 predictor 깊이 곡선 (평평함) 과 같은 방향 | [STATS 4] 004 pilot 의 predictor 곡선은 depth 0 -> 6 에서 0.907 -> 0.916-0.927 로 소폭 상승하며 022 TF step 1 multi r2_all 은 0.927 -> 0.923 평평. 정의가 달라 (행/시점/split) 차이 0.02 이하로 비교로 결론을 내릴 수 없다고 적었다. 두 분석가가 같은 004 를 달리 요약했다 (PRIOR 는 004 보고서 4.2절, STATS 는 depth_r2.csv) |

### 5.3 한 명만 지적한 점

- 선행연구/이론 (PRIOR 만): 노출 편향 문헌 (Bengio et al. 2015), 층별 선형 probe (Alain & Bengio 2016), selectivity (Hewitt & Liang 2019), probing 한계 (Belinkov 2022). 모두 검색 요약 수준이고 원문 확인이 안 됐다 [PRIOR 2, 4]. persistence 기준선 (006 에서 0.894, TF 보다 높음) 을 같은 눈금에 넣어야 한다는 점 [PRIOR 4]. 라벨 셔플 control 부재 [PRIOR 2.4]. num_hist 1 이 DINO-WM 의 일반적 사용과 다를 수 있다는 점 (DINO-WM 원문 미확인, [PRIOR 2.1]).
- 통계 (STATS 만): 학습 seed 3개의 한계 (SD 95% 구간 대략 [0.52 s, 6.3 s], 3/3 부호의 양측 정확 p 최소 0.25) [STATS 9]. 에피소드 부트스트랩 구간은 seed 변동을 포함하지 않는다 [STATS 3.1, 4]. alpha 선택 분포가 칸마다 다르다 [STATS 7(5)]. trained 역할에서 fixed_ruler/transfer 의 OL 값이 seed 별로 크게 흩어진다 (multi step 12: -0.517 SD 0.310) [STATS 5]. 칸 1728 개에 사전 등록 검정이 없고 구간은 보정되지 않았다 [STATS 9]. 후반 step 에서 single OL 의 retrained R2 가 평탄해진다 [STATS 7(6)].
- 회의론 (SKEP 만): transfer 는 fixed_ruler 의 h0 행과 사실상 같은 측정이라 "세 probe 가 일치한다" 고 쓰면 안 된다 (수치: transfer out(1..7) 0.68591, 0.41370, ... 대 fixed_ruler h0(2..8) 0.68604, 0.41383, ...) [SKEP 중요-2]. TF 의 같은 열 k 에서 h0 는 프레임 k-1, out 은 프레임 k 의 예측이라 행 축이 프레임도 바꾼다 [중요-2]. 라벨 값이 3개뿐이라 ridge 와 alpha 가 3 크기 안에서만 정해지고 unseen 6 크기 중 4개는 외삽 [중요-3]. 예측 proprio 와 상수의 차이를 저장하지 않았다 [중요-5]. 입력 404 차원 중 앞 384 만 읽어 나머지 20 차원으로 옮겨 간 크기를 놓칠 수 있다 [중요-6]. out 은 h6 에 LayerNorm 을 더한 것이라 h6->out 을 블록 효과로 읽으면 안 된다 [중요-6]. 패치 지도 포화와 그림 제목의 out 노드 표기 오류 (encoder_real 행) [중요-7]. 코드 결함: 점검 2 와 4 가 NaN 을 통과시킨다, `run.py:72` 가 종료 코드 3 (점검 실패) 도 성공으로 기록해 재시도 카운터를 0 으로 되돌린다 (이번 실행에서 이용된 흔적 없음) [중요-4, 사소-6]. 그림에는 seed 평균만 있고 SD 가 없다 [사소-9]. selftest 는 Colab 에서 76개, 로컬에서 77개 [사소-10].
- 위 5.1 의 7, 8번은 PRIOR 와 SKEP 두 명만 같은 말을 했다 (7: random-init 대조 부재와 입력 통과 가능성, 8: 패치 지도의 위치화 불가). STATS 는 해당 항목에서 의견을 내지 않았다. 반대 의견은 없다.

## 6. 쓸 수 있는 문구와 쓰면 안 되는 문구

쓸 수 있는 문구 (리뷰의 제안과 위 관측에서 범위를 좁혀 옮김. 전부 선형 판독 R2, 이 6개 체크포인트, 학습 seed 3개 평균, 기술 수준):

1. "TF 모드에서 predictor 블록을 지나도 크기 판독 R2 는 거의 변하지 않았다 (step 12, out 에서 h0 을 뺀 값이 single +0.0001, multi +0.0097). 이 값은 입력의 판독 가능성이 출력에 있다는 것까지만 말한다." [PRIOR 6, 4.3 의 2번]
2. "TF 에서 step 1 에서 12 로 R2 가 약 0.11-0.12 떨어지는데, 같은 하락이 predictor 입력 h0 (실제 프레임 인코더 토큰) 에 이미 있다." [STATS 3.1]
3. "OL 에서는 step 경계가 항등이라 step 방향 하락과 블록 방향 하락은 같은 양의 두 표현이다." [STATS 3.3, SKEP 중요-2, PRIOR 6]
4. "OL 의 out 노드 R2 는 step 12 에서 single 0.217, multi 0.613 으로 TF 의 0.795, 0.805 보다 낮았고 (OL-TF 평균 -0.578, -0.192), 학습 seed 3개가 같은 방향이었다. 원인은 이 실험으로 가리지 않는다." [STATS 5; 원인 유보는 PRIOR 2.2, SKEP 5절]
5. "proprio 입력이 0 자리표시자인 이 파이프라인에서 proprio 재설정은 OL 의 판독 R2 를 바꾸지 않았다 (r2_unseen 최대 |차이| 0.0072)." [STATS 8, PRIOR 6]
6. "out 노드의 OL/TF R2 는 006 과 최대 7.3e-7 안에서 같았다 (같은 체크포인트, 행, 코드 경로의 재실행)." [LOG 546, STATS 2]
7. "single_ind 와 multi 의 비교는 학습 데이터 차이가 섞여 있어 크기 다양성의 효과로 읽지 않는다." [PRIOR 6, STATS 9]

쓰면 안 되는 문구:

1. "크기 정보가 블록 N 에서 사라진다/지워진다/되살아난다", "정보가 소실된다" (선형 판독만 본다 [README 41]; 블록 축 방향이 probe 마다 반대 [SKEP 중요-1]; 하락 총량이 항등식 [SKEP 중요-2]).
2. "predictor 가 크기를 사용한다/보존한다/이해한다", "물리를 보존한다" [PRIOR 6, SKEP 4].
3. "하락의 원인은 되먹임 누적이다", "블록 k 가 책임이다" (조건 교란, 평균으로의 끌림, random-init 대조 없음) [PRIOR 5].
4. "TF 에서 크기가 잘 보존된다" (입력 복사와 구분되지 않는다. persistence 가 더 높다 [PRIOR 2.4, 5]).
5. "세 probe 가 일치한다", "여러 노드가 일치한다" (transfer 와 fixed_ruler h0 는 같은 측정) [SKEP 중요-2, 4절 3].
6. "패치 지도가 천 위치의 크기를 보여 준다". 패치 지도는 값 포화 때문에 크기로 읽지 않는다. 표본도 학습 seed 0, 레벨당 에피소드 2개뿐이다 [SKEP 중요-7, STATS 9].
7. "점검 4개 통과 = 독립 검증 4개" [SKEP 4절 6, STATS 2].
8. "proprio 는 중요하지 않다/되먹임은 무관하다" 의 일반화 [SKEP 중요-5, PRIOR 3].
9. "TF 히트맵의 노드 방향 작은 요철 (0.002-0.02) 이 의미 있다" (seed SD 와 같은 규모) [STATS 4, 10].
10. 정밀 수치 (소수 셋째 자리 이상) 를 seed 불확실성 없이 인용하는 것, 그리고 unseen R2 와 trained R2 의 role 간 직접 비교 [STATS 6, PRIOR 5].
11. 020 판정의 변경, 가설 검증 [README 41, PRIOR 5].
12. 사전 등록 주장: 후보 R 등록문이 커밋되지 않았으므로 "사전 등록된 설계" 라고 쓰려면 그 증거 한계를 같이 적어야 한다 (사용자 승인 문구는 [HYP 640] 에 있음).

## 7. 한계와 위험

- 독립 정보량: 288 칸이 독립이 아니다. OL h0(k+1) = out(k), TF h0 는 모델 무관, transfer 는 fixed_ruler h0 와 같은 측정, 칸들은 같은 test 900 행을 공유한다 [STATS 1, 9, SKEP 중요-2].
- 표본: 학습 seed 3개, 두 조건, 6 모델. SD 추정이 불안정하다. 칸 1728개에 보정 없음 [STATS 9].
- probe 선택: 재학습/fixed_ruler/transfer 결과가 칸에 따라 부호까지 다르다. 어느 쪽이 정보량에 가까운지는 판정할 수 없다 [STATS 7(4), SKEP 중요-1]. 그림 1-3 은 retrained 만이다 [SKEP 중요-1].
- 평가 지표: 라벨이 3개 값으로 학습된 ridge 이고 외삽 레벨이 unseen 에 4/6 이다 [SKEP 중요-3]. 오차는 레벨 평균의 압축/편향이 지배한다 [STATS 6].
- 학습 행과 predictor 학습 데이터의 겹침: (b) 는 대부분 in-sample, (a) 는 ind 300 행만 in-sample 이고 영향의 방향은 모른다 [SKEP 중요-3, STATS 9].
- 기준선 부재: random-init predictor (사용자 결정으로 제외), persistence, 프레임별 인코더 천장의 같은 눈금 비교, 라벨 셔플 control [PRIOR 4, SKEP 중요-6].
- 점검: 점검 1, 2 는 첫 배치만, 점검 2 의 여러 항은 동어반복, 점검 4 는 out 노드만 [SKEP 중요-4]. 코드 결함 (NaN 통과, 재시도 카운터 구멍) 이 잠재한다 [SKEP 중요-4, 사소-6].
- 재현성/출처: results.json 의 provenance commit, 번들 sha 가 null, 체크포인트 sha256 부재, GPU 이름이 meta 에 없음 [SKEP 사소-5]. Colab 구동 스크립트 (`l.sh`, `launch.py`) 가 저장소 밖에 있고 사용자 수동 실행의 터미널 기록이 없다 [SKEP 사소-8, CHANGES 22]. 큰 산출물 pooled.npy 6 x 796 MB 는 커밋하지 않고 ~/mylab_cache/exp022/main_dl/out022/ 에 있다 [CHANGES 23].
- 사전 등록: 후보 R 등록문의 git 이력 증거가 없다 (미커밋). 점검 항목과 허용오차는 코드와 15:45 check 로그에 있다 [SKEP 사소-1, 2].
- 비용: 실험 전체 3.29 CU 로 cap_cu 3 을 범위에 따라 초과한다 (4.1).
- 패치 지도: 값 포화로 크기로 읽지 않는다. 표본이 작다 (학습 seed 0, 레벨 3 x 에피소드 2).
- 외부 문헌 대조: 문헌 4건은 검색 요약 수준이고 DINO-WM 원문 대조는 하지 않았다 [PRIOR 2, 8]. 내부 수치로 외부 일반화를 하지 않는다.
- 이 보고서의 한계: results.json 을 직접 열지 않고 리뷰가 인용한 값을 옮겼다. 리뷰 사이에 읽은 범위가 달라 (PRIOR 는 평균만, SKEP 는 grep 부분 읽기, STATS 는 전체) 같은 양을 세 군데에서 서로 다른 정밀도로 인용한다.

## 8. 다음 단계 후보 (리뷰가 제안한 것. 어느 것도 승인되지 않았다)

1. 저장된 pooled.npy 로 (GPU 불필요) 노드 자를 통일하거나 전 노드 공동 적합으로 다시 계산해 fixed_ruler 의 톱니가 사라지는지 본다 [SKEP 6(1)]. 그림에 fixed_ruler 와 transfer 를 같은 눈금으로 같이 싣고 SD 와 r2c 를 넣는다 [SKEP 중요-1, 사소-9, STATS 6].
2. 지표 보강 (CPU 가능): 레벨 쌍 순서 정확도, Spearman, 기울기를 칸마다 보고하고, unseen 을 내삽 (a080, a125) 과 외삽으로 나눈다 [SKEP 6(2), STATS 6 의 기울기/상관 계산과 같은 방향]. 새 계산이므로 별도 등록 대상.
3. 기준선: random-init predictor 와 "h0 그대로 통과" [SKEP 6(1), PRIOR 4(3)]. random-init 은 사용자가 이번에 뺀 항목이라 재승인 필요 (GPU/비용). persistence 와 프레임별 인코더 천장은 비교 방식을 같게 다시 계산해야 한다 [PRIOR 7(3)].
4. predictor 가 학습하지 않은 새 에피소드로 probe 를 학습해 in-sample 효과를 분리 [SKEP 6(2)] (새 rollout 은 GPU, 승인 필요).
5. 예측 proprio 와 상수의 차이를 저장하고, 404 차원 전체로 같은 probe 를 돌린다. 점검 1/2 를 test 행의 임의 배치에서도 돌린다 [SKEP 6(3)].
6. 다른 문서 정리: fig5 의 정의와 라벨 ("fixed ruler" 가 transfer) 확인 [PRIOR 7(4), SKEP 중요-8], 점검 코드의 NaN 처리 [SKEP 중요-4], 재시도 카운터 규칙 [SKEP 사소-6].
7. 번들/provenance 기록을 results.json 에 남기는 방법과 cap_cu 의 적용 범위 명시 [SKEP 사소-5, 7]. 후보 R 등록문 커밋 여부.
8. 문헌 4건의 원문 확인, DINO-WM 원문의 학습/추론 설정 (history 길이) 확인 [PRIOR 7(5, 6)].

## 9. 사람이 결정해야 할 사항

1. 022 를 후속 가설의 근거로 쓸 때 "판독 가능성 기술용" 지위를 유지할지, 그리고 블록 축 문구를 허용할지 (PRIOR 는 허용 쪽 문구를 제안, SKEP 는 금지, 5.2 참조).
2. 비용 상한 cap_cu 3 의 범위 (실험 전체 3.29 CU 로 초과 / 본 실행만 2.21 CU) 를 어떻게 기록하고, 후속 실험 (random-init, 새 에피소드 probe 등 GPU 필요 항목) 을 등록할지.
3. 후보 R 등록문 (notes/hypotheses.md) 을 커밋할지, 사전 등록 증거의 한계를 논문 문구에 어떻게 적을지.

## 10. 문서 간 불일치 (이 보고서에서 고치지 않은 것)

- [HYP 649] 는 "본 실행 전에 사용자에게 다시 묻는다 (gpu_main: false)" 라고 적혀 있고 이후 갱신이 없다. [CFG 8] 은 gpu_main true. 문서 시점 차이로 보이며 수정하지 않았다.
- [LOG 547] 은 본 실행 세션 2.21 CU 만 적고 실험 전체 3.29 CU 와 cap_cu 3 대비 초과 여부를 적지 않았다. [CFG 8] 의 "상한 cap_cu 3 은 그대로" 도 범위를 적지 않았다.
- [LOG 546] 은 점검 2 최악 상대차를 1.7e-7 ~ 3.3e-7 이라 적고 [STATS 2] 는 0.0 ~ 3.3e-7 이라 적었다 (측정 단위 또는 범위 정의의 차이로 추정).
- [PRIOR 1(7)] 은 proprio 재설정 최대 차를 약 0.003 이하로 적었으나 [STATS 8] 의 최대는 0.0072 (unseen), 0.0095 (trained) 이다. 읽은 범위가 달랐다.
- [PRIOR 1(9)] 와 [SKEP 중요-3] 의 fig5 의미 (PRIOR: 단위 미확인, SKEP: 레벨 평균 예측) 는 서로 확인되지 않았다.
- [SKEP 사소-4] 는 번들 일치를 확인하지 못했다고 적었으나 메인 세션이 git diff 로 확인한 사실 (4.1) 과 어긋나지는 않는다 (빈칸을 메웠다).
