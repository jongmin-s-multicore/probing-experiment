# 009 양성 대조 통계 리뷰 (analyst-stats)

재계산 코드: `experiments/009_positive_control_depth/analysis/stats_recompute.py` (실행: `~/miniconda3/envs/lab07/bin/python`, numpy 만). 전체 출력은 `analysis/stats_recompute_out.txt`. 상수 예측기 MAE 는 `analysis/const_mae.py` (`const_mae_out.txt`). 입력은 `results/depth_r2_009.csv`, `results.json`, `004_depth_truncation/results/depth_r2.csv`, 라벨은 002 config `data_impl.area_ratio` 의 log. 아래 수치는 모두 이 출력에서 가져왔다. 실험 파일은 수정하지 않았다.

## 0. 먼저 알아야 할 데이터 구조
- 이 실험에서 독립 반복 단위는 학습 seed 3개뿐이다. linear probe 는 닫힌 형태라서 probe seed 0..4 의 R² 가 사실상 동일하다(기준선 깊이 6 에서 probe seed 간 SD: train 1.2e-16, interp 0, extrap 8e-17. 개입 단위의 깊이 m_int R² 도 SD 0.00000). 따라서 "시드 5개"는 반복이 아니다. 유효 시드 수 n=3 (학습 seed), 평가 episode 는 split 당 train 300 / interp 200 / extrap 400 (레벨당 100).
- 실행은 `pilot: true`, `code_version.git_status_dirty: true` (무엇이 dirty 인지 미확인, log.md 에도 같은 기록).

## 1. 판정 재계산 (results.json 대조)
- 블록 1..6 x 학습 seed 3 = 18 단위에서 split(train/interp/extrap)별 깊이 곡선(probe seed 평균; 깊이 < m_int 는 기준선, 이상은 개입)에 0.2 하락 규칙을 독립 구현으로 적용했다. 모든 단위에서 m* = m_int (세 split 모두 같은 깊이). results.json 의 `m_star`, `m_star_by_split` 과 18/18 일치. 블록별 3/3 검출, 판정 6블록 모두 `criterion_met` 과 일치. 허용 여유(m_int+1)는 쓰이지 않았다(m* 가 항상 m_int).
- 보조 A: random-init 004 행(학습 seed 별 140행)을 빼고 재계산한 m* 가 json 과 18/18 일치(모든 split 에서 m*=m_int).
- 보조 B: Var_all 을 002 라벨에서 다시 계산하니 0.49999293541 (json var_all 과 동일). r2_common 곡선의 json 과의 최대 절대차 1.98e-14. m* 는 18/18 일치. B 에서 interp 는 18 단위 모두 m* 없음(관측 안 됨), train/extrap 은 m_int. 단위 주 집계(`aux_rules_at_success_strength` B 3/3)는 min-over-split m* 라서 train/extrap 이 채운다. 즉 B 의 interp 는 소거 후에도 하락 규칙이 안 걸린다. 이유는 아래 3절(분모).
- 결론: json 은 CSV 와 일치한다. 정의 상 계산 오류 없음.

## 2. 소거 효과 크기와 임계값 여유
- 정의: 소거 블록 하락 = (깊이 < m_int 의 최고 R²) - (깊이 m_int 에서 개입 R²). 0.2 규칙이 보는 양이다. 학습 seed x split x 블록 54 셀 전체:
  - train 하락: 최소 0.802, 평균 0.825, 최대 0.858
  - interp 하락: 최소 0.489, 평균 0.535, 최대 0.571
  - extrap 하락: 최소 0.830, 평균 0.844, 최대 0.866
  - split 최댓값(m* 는 split 중 최솟값 깊이이므로 하나라도 넘으면 됨) 의 18 단위 범위 0.831..0.866. 임계 0.2 대비 최소 여유 +0.631. 가장 약한 split(interp)도 최소 0.489 로 0.2 의 2.4 배. 세 split 모두 18 단위에서 임계 초과.
- 개입 후 깊이 m_int 의 R²: train 0.017..0.023 (블록 평균), interp -0.010..0.001, extrap 0.005..0.010. 즉 0 부근. 학습 seed 1 이 다른 seed 보다 일관되게 약간 높음(train 0.032..0.037). 소거가 완전하지는 않은 잔여 선형 정보가 최대 0.04 R² 수준 있다는 뜻이다(probe 재학습 후).
- 변동: 하락의 학습 seed 간 SD 는 train 0.011..0.018, interp 0.010..0.029, extrap 0.003..0.018 (블록별, n=3). 최악 단위가 임계의 몇 배 위에 있어서 seed 운으로 판정이 갈릴 여지는 없다. probe seed 변동은 0.
- 자연 변동 대조: 기준선(무개입) 곡선에서 running max 대비 가장 큰 하락은 학습 seed 별 최대 0.015 (train 0.004, interp 0.015, extrap 0.013). 임계 0.2 는 자연 변동의 약 13 배, 소거 효과의 1/2.4..1/4 지점이다. 거짓 경보 가능성은 낮다.
- 근거 수준 제한: 이것은 "거의 전부 제거"한 극단적 효과(R² 0.8 급 하락)에 대한 검출이다. 규칙이 실제로 잡아내는 최소 효과 크기(예: 0.1~0.3 하락)는 이 실험으로 알 수 없다(강도 0.25/0.5 를 확정으로 제거함). 18/18 단위 검출의 단위별 검출률 95% Clopper-Pearson 하한은 약 0.81 이지만 단위들이 같은 episode/체크포인트를 공유해 독립이 아니므로 참고치일 뿐이다.

## 3. aux_recovery_r2_minus_r2_at_m_int
- 정의 확인(`src/exp009/stages.py` 294~308행 읽음 + 재계산): 강도 1.0, 학습 seed 별로 (개입 곡선 R²(d) - 개입 곡선 R²(m_int)), d > m_int, 를 구한 뒤 학습 seed 3개 평균. 곡선은 probe seed 평균(어차피 동일). 기준선을 뺀 값이 아님. 재계산과 json 의 최대 차 0 (정확 일치). 블록 6 은 "해당 없음".
- 값(깊이 6 까지, 블록 1..5, 학습 seed 평균): train +0.804..+0.813, extrap +0.826..+0.828, interp +0.468..+0.490. 학습 seed 간 SD(n=3): train 0.004..0.011, extrap 0.005..0.015, interp 0.004..0.044. 예: 블록 1 interp 0.471, 블록 3 interp 0.485 (SD 0.044 이면 t(2) 95% 반폭 ±0.11).
- 같은 구간의 무개입 기준선 증가량은 train 0.004..0.018, interp 0.007..0.033, extrap 0.005..0.019 로, 회복량은 기준선 증가분이 아니라 소거 영향이다.
- interp 가 작은 이유 점검:
  - 라벨 분산(log 면적비, 레벨당 n=100): Var_train 0.161, Var_interp 0.0493, Var_extrap 0.966, Var_all 0.5000. interp 라벨은 ±0.222 (a080, a125) 두 점뿐이라서 분산이 train 의 0.31 배, extrap 의 0.051 배.
  - 소거된 상태의 MAE 는 상수 예측기 MAE (split 평균 예측; 본인 계산: train 0.332, interp 0.222, extrap 0.968) 와 거의 같다. 실제 소거 MAE (블록 1..5 평균 범위): train 0.333..0.334, interp 0.2172..0.2184, extrap 0.949..0.951.
  - 깊이 6 에서 MAE: train 0.125..0.130, interp 0.121..0.124, extrap 0.303..0.308. 기준선 MAE (깊이 6): train 0.1141, interp 0.1112, extrap 0.2827.
  - 회복 MAE (깊이 6 - 깊이 m_int, 블록 1): train -0.204, interp -0.0945, extrap -0.643. interp 가 절대량으로도 작지만 오차 상한(상수 예측 오차 0.222)이 낮기 때문이다.
  - 오차 천장에 대한 회복 비율 (개입 깊이 6 에서 회복한 양 / 기준선 깊이 6 까지 회복했을 양) R² 기준(블록 1): train 0.961, interp 0.852, extrap 0.977. MAE 기준(블록 1, 평균 MAE 로 계산): train 0.926, interp 0.888, extrap 0.964. 블록 2..5 도 R² 기준 interp 0.845..0.889, train 0.958..0.970, extrap 0.979..0.983.
  - 판단: interp 의 작은 회복(0.47)은 대부분 분모(라벨 분산) 효과이고, 개입 R² 대신 오차 크기로 정규화하면 interp 회복 비율이 0.89 로 train/extrap 의 0.93/0.96 에 가까워진다. 다만 interp 에 남는 부족분이 약간 더 크다(깊이 6 에서 기준선 대비 R² -0.08, MAE +0.01 정도; train R² -0.03, extrap -0.02). 이 부족분은 학습 seed 3개로는 분산이 커서(SD 0.01..0.04) 다른 split 과 유의하게 다르다고 말할 수 없다. B 의 interp 에 대한 `관측 안 됨`은 같은 분모 효과가 원인이다(r2_common 으로 환산한 interp 회복은 +0.047, train +0.26, extrap +1.59).
- 주의: 회복은 개입 블록 이후 블록에서 크기 정보가 재구성되었다는 보조 관측일 뿐이고, 재구성 경로(비선형 잔여 정보인지 다른 토큰/행동 경로인지)는 이 데이터로 구분 불가. 해석하지 않는다.

## 4. baseline_vs_004 와 diagnostics
- baseline_vs_004 0.0: 009 기준선 2730 행(late+early, linear/new/real/ALL 및 레벨 행, 학습 seed 3 x 깊이 7 x 레벨/split x probe seed 5)이 004 `depth_r2.csv` 의 대응 행과 키가 모두 일치하고 R² 와 MAE 모두 최대 차 0.0, R² 문자열까지 2730/2730 동일. 의미: 같은 체크포인트/캐시/probe 가 비트 단위로 재현되어 파이프라인이 004 와 동일하다는 점검이다. 독립 복제는 아니다(같은 코드, 같은 episode, 닫힌형 probe 라 같은 입력이면 같은 값). 한계: 2730행이 정확히 같다는 것은 반복 실행 변동 추정이 불가함을 뜻하기도 한다. 또 이 일치는 "개입 경로의 α=0" 이 무변형임을 보여 주지만, 개입 단위 자체(α=1)의 정확성은 아래 diagnostics 가 부분적으로 보여 준다.
- diagnostics (18 항목): 소거 후 readout std / 적합 데이터의 소거 전 readout std 가 보류 train episode 에서 2.15e-7..4.49e-7, test 에서 2.19e-7..4.68e-7 (test/보류 비 0.95..1.04). 소거 전 적합 episode 에서 readout 과 라벨 상관은 0.965..0.973. 해석: 소거 방향 한 개의 readout 은 부동소수 정밀도 수준(약 1e-7)으로 0 이다. 다만 스칼라 LEACE 는 해당 방향을 투영해 없애는 연산이라 held-out 에서 0 이 되는 것은 구성상 당연하고 "일반화" 증거가 아니다. 소거 후 정보 소실의 실질 증거는 재학습한 probe R²가 0 부근(위 2절)이라는 것이다. corr 0.97 은 적합 episode 내 값이라 낙관적이다(held-out 상관은 기록되지 않음).

## 5. 우연/시드 운 가능성
- 극히 낮다. 하락 최소 0.489(interp)이고 임계 0.2, 자연 변동 최대 0.015, 학습 seed SD 0.03 이하. 판정은 임계 부근이 아니다.
- 다만 n=3 학습 seed, probe seed 는 반복이 아님, 한 데이터셋/한 체크포인트 조건 (b) 만이라는 점에서 일반화는 약하다. 모든 블록이 같은 방식으로 3/3 이므로 블록 간 비교로 얻을 정보도 없다(천장).
- 이 결과가 말해주는 것: 004 의 측정 파이프라인(깊이별 linear probe + 0.2 규칙)은 "linear 로 읽히는 크기 정보를 한 블록 출력에서 거의 완전히 제거"한 경우에는 항상 그 블록에서 하락을 낸다. 말해주지 않는 것: 부분적/비선형 정보 소실, 실제 모델이 크기를 어떻게 처리하는지.

## 6. 데이터/분석 위험 요약
1. 효과가 극단적(완전 소거)이라 검정력 증명이 아닌 "민감도 상한 없이 통과". 최소 검출 효과는 미측정.
2. 재학습 linear probe 만 쓰므로 비선형 잔여 정보는 보지 않음(README 에도 명시).
3. 유효 시드 3 (probe seed 는 중복).
4. 코드 dirty 상태(미확인), pilot true.
5. B 의 interp 불검출은 분모 인공물이라 보조 판정 B 의 split 별 해석에 주의.

## 확신도: 높음 (재계산 일치, 판정 부분) / 중간 (일반화와 interp 분모 해석)
이유: 판정(1~2절)은 CSV 에서 독립 재구현이 json 과 정확히 일치하고 효과가 임계의 2.4~4 배라서 시드 운으로 설명될 수 없다. 3절의 분모 설명은 MAE 정규화로 지지되지만 n=3 의 interp 분산이 커서 split 간 회복 비율 차이는 유의하다고 말할 수 없다. 이 실험이 극단 효과 한 점만 검증한다는 한계는 구조적이다.
