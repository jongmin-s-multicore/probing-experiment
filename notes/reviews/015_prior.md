# 015_size_interchange 리뷰 (선행연구/이론 관점)

작성 2026-11-18. 읽은 것: experiments/015_size_interchange/{README.md, CHANGES.md, results.json}, notes/hypotheses.md 015 절과 끝의 결정/확정/구현선택 기록. results.json 은 6113 줄 중 1-1706, 5940-6113 만 읽음(중간의 seed별/쌍별 trained·random_init 블록 대부분은 미확인). 013/014 README·log 는 읽지 않음(hypotheses.md 의 요약 인용만). 이번 리뷰에서 외부 논문을 새로 열어 확인하지 않았다. 아래 문헌 언급은 일반 지식이고, 구체 수치·세부는 "미확인"이다.

## 1. 결과 요약 (results.json 기준)
- verdict.status = `criterion_met` (results.json:verdict). 4개 조건 모두 met.
  - cond1: per_seed_b 0/1/2 metric 1.4514 / 1.4964 / 1.4773, CI 하한 모두 > 0 (1.4175, 1.4639, 1.4437).
  - cond2: seed_mean_b 1.4750 (문턱 0.10).
  - cond3: seed_mean_b 1.4750 > seed_mean_a 1.4628. 차이 0.0123.
  - cond4: 6개 방향 쌍 모두 seed 평균 > 0 (1.31 ~ 1.82).
- 관문: 6쌍 전부 통과. d split-half cosine mean20 = 0.954 ~ 0.980 (fit.pairs.*.d_split_half_cosine_mean20). 문턱 0.5 에 비해 매우 높아 관문은 사실상 걸러내는 기능이 없었음.
- 통제:
  - random-init 기준선(`random_init_gated_mean_moved_minus_fake_normmatched_reference.multi_60_ind_160`): 1.5115 / 1.5197 / 1.5144. 평균 약 1.515(위 세 값의 단순 평균, 계산).
  - 학습된 (b) 의 1.4750 은 random-init 보다 낮다.
  - 크기 맞춘 가짜 교체 평균은 거의 0(single_ind seed 0 gated_mean.fake_normmatched_mean = -0.0736).
  - 무작위 방향 평균도 거의 0(rand_mean = -0.0095).
- `interpretation: null`. 해석은 아직 안 쓰였다.

## 2. 지표 기하 문제 (선행연구 관점에서 가장 중요한 점)
- moved 정의(results.json:metric_definitions): moved = sum((p1 - p0 - sh)·d)/sum(d·d), Δ̂(x) = pred(x) − x. README 는 "0 = 이동 없음, 1 = T 의 평균 움직임으로 완전 이동"이라 설명한다.
- 그런데 관측값은 trained 1.37 ~ 1.76(single_ind seed 0 쌍별), random-init 1.41 ~ 1.71 로 모두 1 을 넘는다. "1 = 완전 이동" 척도로는 해석 불가능한 값이다.
- 원인(추정이 아니라 fit.json 과 CHANGES #7 에서 읽히는 것): CHANGES #7 은 "입력과 무관하게 고정 출력을 내는 predictor 는 moved = −(복사통과 진단값)"이라고 쓴다. fit.json 의 copy_through_real 은 -2.17 ~ -2.64(쌍별). 즉 shift 가 d 와 반대로 정렬되어 있다. 고정 출력 predictor 의 moved 는 +2.2 ~ +2.6 이고, 입력을 그대로 복사하는 predictor 는 0 이다.
- 따라서 trained moved 1.0 ~ 1.8 은 "복사(0)와 고정 출력(약 2.2 ~ 2.6) 사이 어딘가"의 수치다. 크기 정보를 읽어서 움직임을 옮긴다는 증거가 아니라, 입력 shift 를 부분적으로만 출력에 전달한다는 뜻이라고 읽는 것이 더 자연스럽다. 이 해석 가능성은 기존 보고된 013 결과(블록 1 이 입력 삭제를 되돌림, hypotheses.md 015 배경)와도 일관되는 방향이다(013 원문은 이번에 미확인).
- 결정적 대조는 random-init 이다. 학습되지 않은 predictor 가 학습된 것보다 같거나 큰 값(약 1.515 vs 1.475)을 낸다. 크기 사용 가설이 맞다면 학습된 쪽이 더 커야 한다. 이는 verdict 에 쓰인 통제(크기 맞춘 가짜 교체)가 이 기하 문제를 잡지 못함을 보여준다. 가짜 교체는 d 와 거의 직교(copy_through_fake ≈ 0, sd 약 0.7 ~ 1.0)라서 기준점이 0 근처이고, 실제 shift 는 d 와 강하게 반대 정렬이라 기준점이 +2.2 ~ +2.6 이다. 둘의 차이는 크기 사용 여부와 무관하게 크게 양수가 나오도록 설계상 편향되어 있다.
- 결론: `criterion_met` 는 사전 등록된 기준을 기계적으로 만족한 것이지, "예측 움직임이 T 레벨 쪽으로 이동했다"는 README 의 문장을 뒷받침하지 않는다. verdict.reading("검출: 교체한 레벨 쪽으로 예측 움직임 이동")은 과하다(추정이 아니라 위 random-init 수치로 직접 반박 가능).
- cond3 (b > a) 의 차이 0.0123 은 CI 와 seed 간 산포(per_seed_b 범위 0.045)에 비해 작다. (a) 에 대한 seed별 값과 (a)-(b) 차이의 CI 는 내가 읽은 범위에 없었다(미확인). 이 조건이 통과한 것은 문턱이 "엄격한 >" 뿐이기 때문이며, 효과 크기로서는 거의 의미가 없다.

## 3. 문헌과의 정합성
(주의: 논문 본문을 이번에 새로 확인하지 않았고 아래는 일반 지식 수준이다.)
- Interchange intervention / activation patching(Geiger 등의 causal abstraction 계열, Meng 등 ROME 의 causal tracing, Vig 등의 mediation 분석): 표준 절차는 (i) 짝 입력(원천과 반사실이 한 변수만 다름)에서 활성을 통째로 바꿔 넣고, (ii) 출력이 반사실 쪽으로 바뀌는지를 본다. 015 는 짝 에피소드가 없어 레벨 평균 차이를 더하는 "mean-difference steering" 이다(활성 덧셈 계열, 예: activation addition / representation engineering 류). 이 방식은 (1) 편집 방향이 변수 하나만 바꾼다는 보장이 없고(레벨 평균 차이에는 크기 외에 외관·위치 분포 차이도 섞임), (2) 출력 이동의 기준점(복사/고정)이 불명확하다는 약점이 있다. 선행 문헌에서는 보통 "편집한 입력에 대한 출력 변화"를 반사실 짝의 실제 출력과 직접 비교하므로 이 기준점 문제가 생기지 않는다. 015 는 Δ̂ 를 편집된 입력 기준으로 잡아 이 문제를 만들었다.
- 따라서 015 의 moved 는 interchange intervention accuracy 에 해당하는 양이 아니고, 문헌의 "인과 효과가 있다"는 주장과 같은 수준으로 인용하면 안 된다.
- DINO-WM(Zhou 등, 2024; 동결 DINOv2 패치 특징 위에서 predictor 를 학습, 행동 조건부 다음 프레임 특징 예측): 내가 아는 범위에서 물리 속성(크기·질량 등)을 명시 입력으로 쓰지 않고, 속성은 특징과 이력에서 암묵적으로 추론되어야 한다. 015 의 질문(predictor 가 입력의 크기 단서를 쓰는가)은 이 설계가 제기하는 자연스러운 질문이다. 다만 DINO-WM 원 논문이 크기 일반화를 어떻게 보고했는지는 이번에 확인하지 않았다(미확인).
- Physics-aware / 물리 속성 추정 계열(예: 시스템 식별을 world model 에 넣는 접근, 문맥에서 물리 파라미터를 추론하는 모델): 이들은 보통 속성을 명시 잠재 변수로 두고 반사실 개입으로 인과성을 검증한다. 015 는 명시 변수가 없는 모델에 평균 이동을 가하는 것이라 근거 수준이 한 단계 낮다. 구체 논문명은 이번 리뷰에서 확인하지 않아 인용하지 않는다.
- 부정 대조의 부재: 문헌의 patching 연구는 보통 "무관한 활성 교체" 대조와 "학습 전 모델" 대조를 둔다. 015 에는 후자(random-init)가 있었고 그 결과가 가설과 맞지 않는 방향이다(2절). 이 점은 verdict 문장과 별도로 보고되어야 한다.

## 4. 빠진 baseline / 인용 후보
1. d 투영을 맞춘 가짜 shift: shift·d / |d|² 가 실제 shift 와 같도록(= copy_through_real 와 같게) 구성한 대조. 크기만 맞춘 대조로는 기준점 차이를 못 잡는다(hypotheses.md 후보 S2 가 같은 방향을 제안한다. 나는 그 후보 문서의 세부는 읽지 않았다).
2. 고정 출력 기준선과 완전 복사 기준선을 실제 predictor 와 같은 척도에 그리기. 즉 moved 의 두 극값(0 과 -copy_through_real)을 표에 같이 보이고 trained/random-init 이 그 사이 어디인지로 보고.
3. 학습된 predictor 의 입력 편집 없음 대비 출력 변화 resp(results.json 의 `resp`)를 shift norm 과 비교. 예: single_ind seed 0, a060>ind 의 resp 71.77 vs shift_frob 72.76(fit.json), 즉 Δ̂ 차이의 크기가 shift 크기와 거의 같다 = 출력이 입력 변화를 거의 따라가지 않는다는 뜻으로 읽힌다(추정). random-init 의 같은 값은 49.29.
4. 짝 반사실이 있는 합성 설정(예: 시뮬레이터에서 같은 초기 상태·행동으로 크기만 바꾼 쌍)에서의 실제 interchange. hypotheses.md 의 "짝 에피소드 점검"에 따르면 현 데이터에는 없다(013 절, 미확인).
5. 레벨 외 성분을 제거한 편집: 레벨 평균 차이에서 패치 위치 외관 성분을 투영 제거한 방향, 또는 크기 판독 프로브(012 계열)의 방향만 사용한 편집(프로브 방향 steering).

## 5. verdict 가 주장할 수 있는 것 / 없는 것
- 주장 가능:
  - 사전 등록된 4개 조건이 기계적으로 충족되었다(results.json:verdict).
  - 레벨 평균 차이 편집에 대해 학습된 predictor 의 출력은 편집을 완전히 복사하지도, 완전히 무시하지도 않았다(복사통과 지표 기준 중간값, 추정이 아닌 수치 비교).
  - 크기 맞춘 가짜 교체와 무작위 방향 대조보다 moved 가 크다(diff_normmatched 1.44 등).
- 주장 불가:
  - "크기 단서를 사용한다"/"교체한 레벨 쪽으로 이동했다": random-init 이 같거나 더 크고, moved 가 1 을 넘으며 기준점이 불명확.
  - "(b) 가 (a) 보다 크기를 더 쓴다": 차이 0.0123, 불확실성 미보고.
  - 인과성: 평균 shift 이며 패치 배치는 S 그대로(README 한계 자체가 인정).
- 사전 설계의 "양성 결과만 정보가 있음"이라는 단서가 이번에는 양성이 나왔으나, 그 양성이 지표 기하로 설명되기 때문에 단서가 오히려 그대로 적용된다.

## 6. 후속 실험 제안
1. (CPU, 기존 part 파일로 가능할 가능성, 추정) moved 를 기준점으로 정규화: m_norm = (moved − 0)/(−copy_through_real) 같이 완전 복사(0)와 고정 출력(1)의 위치로 환산하고, trained vs random-init vs (a)/(b) 를 비교. 이 환산이 trained ≈ random-init 이면 "크기 사용" 주장은 접는다.
2. d 투영이 실제 shift 와 같은 가짜 shift(방향은 무작위, d 방향 성분만 일치)를 추가 대조로 두고 moved 를 다시 계산(GPU 필요, 약 2.8 h 규모의 측정 단위 재실행 필요, 추정).
3. 편집을 d 와 직교 성분과 평행 성분으로 분해해서 각각에 대한 응답을 보면 "복사통과"와 "의미 있는 이동"이 분리된다.
4. 가능하면 합성 시뮬레이터에서 크기만 다른 짝 궤적 생성 후 실제 interchange(편집 후 예측 vs 반사실 궤적의 실제 다음 프레임 특징 거리). 이쪽이 문헌의 표준 형태와 같다.
5. 해석 문장은 보고서 전에 "지표 기하 확인 후"로 미룸을 권고. 분석 결과를 볼 때까지 논문 주장으로 확정하지 말 것(CLAUDE.md 사람 승인 지점).

## 7. 한계/미확인
- results.json 중 trained/random-init 쌍별 블록 상당수와 (a) 조건 요약은 읽지 않았다. 위 수치는 읽은 범위의 값이다.
- 013/014 보고와 로그, 외부 논문 원문은 이번에 확인하지 않았다.
- moved 의 기준점 해석(2절)은 CHANGES #7 의 selftest 설명과 fit.json 의 copy_through 값에서 추론한 것이다. 실제 predictor 에서 고정 출력/복사 기준점의 moved 값을 직접 측정한 결과는 없다.

## 확신도
- 중간. 이유: 지표 기하 문제(moved > 1, random-init ≥ trained)는 results.json 수치로 직접 확인되어 확신이 높다. 반면 문헌 대비 위치는 이번 세션에서 논문 원문을 열지 않은 일반 지식 기반이라 낮고, results.json 일부(특히 (a) 조건 세부)는 읽지 못했다.
