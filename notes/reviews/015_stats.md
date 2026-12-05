# 015_size_interchange 통계·데이터 리뷰 (analyst-stats)

작성 2026-11-18. 입력: experiments/015_size_interchange/{README.md, config.yaml, CHANGES.md, results.json} (results/colab_20261112/results.json 과 byte 동일, cmp 확인), results/colab_20261112/parts/*.json, notes/hypotheses.md 015 절과 결정/확정/구현선택 기록. 다른 분석가 파일은 읽지 않았다.
재계산 코드: notes/research/code/stats_015_recompute.py, notes/research/code/stats_015_tests.py (실행: ~/miniconda3/envs/lab05/bin/python). 출력: experiments/015_size_interchange/analysis/stats_015_recompute.txt, stats_015_tests.txt, stats_015_moved.png.
한계: parts/ 에는 npz 가 없고(json 요약만), episode 단위 원자료가 없다. 따라서 episode bootstrap 을 다시 돌리지 못했고, 쌍/seed 수준 수치만 재계산했다.

## 1. 판정 수치 재계산 (일치)
- 판정 지표 = (b) 학습 predictor, 6개 방향 쌍 평균 (moved − 크기 맞춘 가짜 교체). 쌍별 `diff_normmatched.point` 6개를 직접 평균한 값이 results.json 의 `stage1...gated_mean.diff_normmatched.point` 와 일치(소수 4자리, 전 12 조합).
- (b) seed 0/1/2 = 1.4514 / 1.4964 / 1.4773, seed 평균 1.4750 (verdict.cond2.seed_mean_b). (a) seed 평균 1.4628 (cond3.seed_mean_a). 판정 4개 조건 모두 재현되며 verdict.status = criterion_met.
- 관문: 6개 방향 모두 통과. 20회 분할 평균 split-half cosine 0.954-0.980 (fit.pairs.*.d_split_half_cosine_mean20), 최솟값 0.925. d 자체는 매우 신뢰할 수 있다(013 에서 우려한 낮은 신뢰도는 해당 없음).
- 불확실성 두 축: episode bootstrap 90% CI 는 (b) seed 별 [1.418,1.487], [1.464,1.531], [1.444,1.513] (폭 약 0.07). seed 3개 간 sd 는 (b) 0.023, (a) 0.022. seed 간 t 구간(n=3, 90%): (b) [1.437, 1.513], (a) [1.425, 1.501]. 판정은 이 값들이 0 및 0.10 에서 극히 멀어 노이즈로는 설명되지 않는다. 즉 "숫자가 우연이다"가 아니라 "숫자가 무엇을 재는가"가 문제다.

## 2. 핵심 발견: 판정 지표의 기준점(0)이 귀무 predictor 에서도 크게 양수
복사통과 진단값 ct = (m_T − m_S)·d/|d|² (fit.pairs.*.copy_through_real)는 6쌍 모두 −2.17 ~ −2.64 (큰 음수). moved = [(p1 − p0)·d/|d|²] − ct 이므로 predictor 가 주입한 shift 를 부분만 통과시키면(출력이 shift 의 g 배만 이동) moved = (1 − g)(−ct) > 0 이 된다. 이 구조에서:
- 값이 큰 양수라는 사실은 "예측 움직임이 T 쪽으로 갔다"를 뜻하기보다 "예측이 입력의 shift 를 100% 복사하지 않았다"를 뜻한다(Δ̂ 를 편집된 입력 기준으로 정의했기 때문).
- random-init predictor(학습 안 된 모델)의 같은 지표 = 1.5115/1.5196/1.5144 (b), (a) 도 같은 값(results.json random_init_gated_mean...reference; 같은 초기화 seed 라 (a),(b) 차 ≤ 1e-4). 판정 문턱 0.10 의 약 15배. 즉 **기준 predictor 가 기준을 통과한다.** 이 판정 규칙은 거짓 양성에 대한 검정력이 없다(귀무 모델이 criterion_met).
- 학습된 predictor 는 random-init 보다 오히려 낮다: (b) 학습−random-init = −0.060/−0.023/−0.037 (평균 −0.040, 90% t-CI [−0.072,−0.009], 쌍측 t p=0.065, n=3 이라 약한 증거); (a) 평균 −0.052 (p=0.050). 쌍×seed (b) 18칸 중 14칸에서 학습 moved < random-init moved. 해석: 학습 predictor 가 shift 를 조금 더 통과시킨다(g 큼). 추정: 이것은 "크기 사용"과 방향이 반대인 증거는 아니고, 단지 지표가 g 에 지배된다는 신호다.
- 암시된 통과율 g = 1 − moved/(−ct), (b) 학습 6쌍: 0.41, 0.50, 0.32, 0.35, 0.40, 0.36 (평균 0.39); random-init 0.33-0.36. 6쌍에서 −ct 와 moved 의 상관: (b) 0.78, (a) 0.76, random-init 0.99. 쌍 간 moved 변동의 대부분이 데이터 기하(ct)로 설명되고, random-init 은 거의 완전히 설명된다(스크립트 stats_015_recompute.py 출력).
- 왜 가짜 교체는 0 근처인가: 크기를 맞춘 가짜 shift 는 ct_fake 의 평균이 ≈ 0 (−0.23~0.06), sd 0.73-1.07 이라 같은 g 모델로 예측한 moved_fake 평균(−0.03~0.15)이 관측(−0.21~0.07)과 대체로 맞는다. 실제 shift 의 ct 는 가짜 ct 분포의 −2.0 ~ −3.0 sd 에 있다. 즉 가짜/무작위 대조가 잡는 것은 "방향이 d 와 정렬되었는가"의 데이터 기하이고, 그 정렬(레벨 평균 차와 레벨 움직임 차가 반대 방향)이 실제 shift 에만 있어서 diff 가 커진다. 이는 predictor 에 크기 사용이 있는지와 무관하게 나오는 양이다(random-init 이 증명).
- 결론: 판정 "검출: 교체한 레벨 쪽으로 예측 움직임 이동" 은 지표의 의미를 잡지 못한다. 위 효과 크기 1.45 는 "T 의 평균 움직임으로 145% 이동"으로 읽으면 안 된다(1 이 완전 이동으로 정의되는데 1 을 넘고, 쌍 a060>ind 의 (b) 값도 1.5-1.8 로 1 초과 → 정의역 밖이라는 점 자체가 단서).

## 3. 조건 (a) 대 (b)
- 가설의 핵심 예측은 "(b) > (a)". (b)−(a) seed 별 = +0.0120, +0.0318, −0.0069; 평균 +0.0123, 90% t-CI [−0.020, +0.045], 짝 t 검정 p=0.39 (n=3, dz=0.64). 상대 크기 0.83%. 조건 (3) "엄격한 >"은 형식상 충족이나 0 과 구별되지 않는다. 통과가 증거가 아니다.
- 쌍별 (b)−(a) 는 seed 마다 부호가 섞인다(예: a060>ind −0.091~+0.076, a060>a160 −0.096~+0.056). 일관된 쌍 하나는 a160>ind(+0.032,+0.078,+0.078)뿐인데 6쌍 × 3 seed 에서 하나 고른 것이라 다중비교로 해석 불가(추정: 우연 범위).
- seed 수 3 이라 seed 간 분산 추정 자체가 불안정(자유도 2).

## 4. 판정 조건별 평가
1. CI 하한 > 0 인 seed 3/3: bootstrap 이 episode 만 재표집, predictor/seed 분산은 별도. 하한이 1.4 대라 형식적으로 항상 통과. random-init 도 3/3 통과(CI ±0.002, 결정적 함수).
2. seed 평균 ≥ 0.10: 문턱이 1.45 와 1.51 (null) 에 비해 무의미하게 낮다. 문턱을 정할 때 null 값을 몰랐다 (결과 전 확정).
3. (b)>(a): 위 3 참고. 차 0.012 vs seed sd 0.022.
4. 6쌍 양방향 (b) > 0: 6/6 이나 random-init 도 6/6 (1.41-1.76; stats_015_recompute 출력). 동일하게 무정보.
- 크기를 맞춘 가짜는 20회 반복 평균인데 반복 간 sd 가 0.47-0.66 (쌍별, b seed 0, fake_normmatched_repeat_means.sd)이라 평균의 표집 SE 는 쌍 평균 기준 약 0.05(독립 가정) ~ 0.13(완전 상관 가정) (stats_015_tests.py). 이 불확실성은 bootstrap CI 에 포함되지 않지만(가짜 추첨은 고정) 1.45 에 비해 작아 결론을 바꾸지 못한다.
- 무작위 방향 대조(보고만): moved−rand 1.39 (b seed 0 gated_mean.diff_rand), 가짜와 같은 이유로 ≈ 0 근처 기준점. 재스케일 전 가짜(실제 shift 의 0.08-0.21 배 frob, fit.pairs.*.fake_unscaled_over_real_frob)도 ≈ 0.

## 5. 우연/seed 운 가능성
- 수치 자체(1.45)는 seed 운이 아니다(seed sd 0.02). (b)−(a) 차이는 seed 운과 구별되지 않는다. "학습 predictor 가 random-init 보다 낮다"도 n=3 으로 약한 증거(p≈0.05-0.07, 다중 보정 없음).
- 이 결과로 지지되는 가장 강한 주장은 "판정 규칙이 정의대로 충족되었다"이고, "predictor 가 크기 정보를 동역학에 사용한다는 증거"는 아니다. 사전 등록된 해석("검출")과 지표의 기하가 충돌한다.

## 6. 권고 (분석만, 실험은 수정하지 않음)
- 판정 지표를 기준점 보정형으로 바꿔 재분석 가능: moved_adj = moved − moved_randominit(같은 쌍) (이미 results.json 에 있음), 또는 g 자체(= 1 − moved/(−ct))의 학습 대 random-init, (b) 대 (a) 비교. 지금 값으로 (b) 학습−random-init 은 음수라 어떤 보정에서도 "검출" 근거가 없다.
- 크기 사용 검정에는 shift 가 d 와 직교(ct≈0)하도록 구성된 교체(예: shift 에서 d 성분 제거)나 입력 shift 를 출력에서 빼지 않는 지표 pred(z')−pred(z) 가 필요하다(추정). 이 경우도 (b) 와 (a) 차이를 seed 수 더 늘려 추정해야 한다.
- 파일 요건: episode 단위 npz 가 저장되지 않아 episode 단위 재분석(쌍 간 상관, 보정 지표 CI)이 불가. 후속 시 per-episode 값 저장을 권한다.
- 이 결과를 notes/hypotheses.md 후보 S2("기준점 재분석")가 다루는 문제와 동일하다고 본다(내용은 그 후보 정의만 보고 판단, 별도 분석가 파일은 읽지 않음).

## 확신도: 높음(수치 재현·기준점 문제) / 중간(해석)
- 높음: 판정 수치 12개 조합 재현, random-init 이 같은 지표로 판정 기준을 통과한다는 사실(results.json 직접 값), ct 가 −2.2~−2.6 이라는 사실.
- 중간: moved = (1−g)(−ct) 모형은 선형 부분 통과 가정(추정)이며 episode 단위 자료가 없어 검증은 쌍 평균 수준이다. g 의 값과 학습 vs random-init 차이는 seed 3개 기준이라 약하다.
