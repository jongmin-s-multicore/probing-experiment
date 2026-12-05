# 015_size_interchange 리뷰: 회의론자 관점 (analyst-skeptic)

작성 2026-11-18. 다른 분석가의 015 리뷰(015_prior.md, 015_stats.md)는 읽지 않았다.
읽은 것: experiments/015_size_interchange/{README.md, config.yaml, CHANGES.md, run.py 는 stages 경유로, src/exp015/{lib,core,stages,base}.py, logs/colab_20261112/*, results.json, results/colab_20261112/{code_version.json, attempts.json}}, notes/hypotheses.md 015 절(501-520행)과 S2 후보(533-538행), notes/log.md 015 관련 줄.
코드는 실행하지 않았다. 아래 수치는 모두 results.json 또는 로그에서 그대로 가져왔고, "손 계산"이라고 표시한 것은 그 수치로 산술만 한 것이다.

## 요약

verdict 는 `criterion_met`(results.json `verdict.status`)이지만, 판정 지표는 predictor 의 학습된 동역학이 아니라 지표의 기하 구조(실제 교체 shift 가 d 와 반대 방향으로 정렬됨)에 좌우되는 것으로 보인다. 근거는 두 가지다. random-init predictor 의 판정 지표가 학습된 predictor 보다 모든 seed, 두 조건 모두에서 크다. 그리고 results.json 의 값으로 손 계산하면 random-init predictor 도 판정 조건 4개를 모두 통과한다. 따라서 "검출: 교체한 레벨 쪽으로 예측 움직임 이동"(`verdict.reading`)을 크기 정보 사용의 증거로 읽으면 안 된다.

---

## 치명

### C1. 판정 지표가 복사통과 기하에 지배되고, 주 대조군(크기를 맞춘 가짜 교체)은 그 기하를 맞추지 않는다 (확인됨: 코드와 results.json)

- 정의(src/exp015/core.py:6, lib.py:9): moved = ((p1 − p0) − sh)·d/|d|². 정리하면 moved = (p1 − p0)·d/|d|² − CT 이고, CT = sh·d/|d|² 는 predictor 와 무관하게 fit 에서 정해지는 상수다(`fit.pairs.*.copy_through_real`).
- 실제 교체의 CT 는 큰 음수다. a060↔ind −2.640, a060↔a160 −2.221, ind↔a160 −2.173(results.json `fit.pairs.<pair>.copy_through_real`, logs/colab_20261112/fit_20261112-091827.log:5-10). 손 계산하면 cos(sh, d) = CT·|d|/|sh| 는 a060>ind −2.640×11.305/72.764 ≈ −0.41, a060>a160 ≈ −0.28, ind>a160 ≈ −0.34 이다. 레벨 평균 차이가 레벨 움직임 차이와 상당히 반대 방향이다.
- 따라서 입력을 무시하는 predictor(p1 = p0)는 moved = −CT ≈ +2.2~2.6 을 받는다. 이 성질은 코드 작성자가 selftest 로 확인했다(logs/colab_20261112/selftest_20261112-091609.log:64 "predictor that ignores its input entirely: moved == -(copy-through diagnostic)"; CHANGES.md:12). 입력을 그대로 복사하는 predictor 는 0 이다. 그러므로 moved 는 사실상 "d 방향에서 predictor 가 shift 를 얼마나 덜 통과시키는가" × |CT| 이다. "예측 움직임이 T 쪽으로 이동"이라는 동역학적 해석은 이 지표에서 나오지 않는다.
- 주 비교값인 크기를 맞춘 가짜 교체는 패치별 norm 만 맞추고 d 방향 성분은 맞추지 않는다. 그 CT 평균은 −0.234~+0.056(`copy_through_fake_normmatched_mean`, 6쌍)으로 0 근처다. 실제 교체의 −2.17~−2.64 와 다르다. 그래서 같은 "부분 통과" predictor 라도 가짜 교체 moved ≈ 0 이고 실제 교체 moved ≈ (1 − 통과율)·|CT| 이다. 판정 차이(moved − fake)는 predictor 가 크기를 쓰는지와 무관하게 커진다.
- 이 위험은 사전에 예견되어 있었다. hypotheses.md:516 은 "Copy-through of the added shift could raise moved if m_T − m_S aligns with d; controls (i), (ii) are meant to catch this" 라고 적었다. 그런데 크기를 맞춘 가짜 교체도 무작위 방향도 CT 를 맞추지 않으므로 이 위험을 잡을 수 없는 설계다. 무작위 방향의 CT 는 fit.json 에 기록조차 되지 않았다(lib.py:152-154 에는 real/fake 만 있음).
- 손 계산으로 위치를 보면 이렇다. 관문 통과 6쌍의 |CT| 평균은 (2.640 + 2.221 + 2.173)/3 = 2.345 이고, 이것이 "입력 무시" 기준점이다. 학습된 (b) seed 0 의 gated moved 1.4027(results.json 3940행)은 그 0.60배, random-init (b) seed 0 의 1.5302(4330행)는 0.65배다. 두 predictor 모두 "복사(0)"와 "무시(2.345)" 사이 중간쯤에 있고, 차이는 작다.

### C2. random-init predictor 가 학습된 predictor 보다 크고, 판정 4조건을 모두 통과한다 (손 계산, results.json 값)

- 판정 지표(gated mean of moved − 크기를 맞춘 가짜, `random_init_gated_mean_moved_minus_fake_normmatched_reference`):
  - random-init (a) seed 0/1/2: 1.5115 / 1.5196 / 1.5143. (b): 1.5115 / 1.5197 / 1.5144 (results.json 6030-6069행).
  - 학습된 (a): 1.4395 / 1.4646 / 1.4842 (1572, 2368, 3164행). 학습된 (b): 1.4514 / 1.4964 / 1.4773 (`verdict.per_seed_b`).
  - 여섯 개의 학습된 값은 모두 random-init 값보다 작다.
- random-init 에 같은 판정 규칙(lib.py:197-237)을 적용하면 다음과 같다(손 계산).
  - (1) CI 하한 > 0 인 seed 3/3: 하한 1.5095/1.5177/1.5122.
  - (2) seed 평균 1.5152 ≥ 0.10.
  - (3) (b) 평균 1.515203 > (a) 평균 1.515147. 차이 약 5.6e-5 이지만 엄격한 > 를 만족한다.
  - (4) (b) random-init 의 쌍별 diff_normmatched 는 모두 양수다(1.28~1.85, 예: 4006-4291행).
  - 따라서 random-init 도 `criterion_met` 이 된다. 판정 규칙은 학습되지 않은 무작위 네트워크와 구별하지 못한다.
- 013 의 사전 기대는 "random-init 은 약 0"(hypotheses.md:434)이었다. 015 는 random-init 을 보고만 하는 기준선으로 두었고(config.yaml:33, README.md:13), 판정에 넣지 않았다. 이 설계 선택 때문에 C1 의 인공물이 판정을 그대로 통과했다.
- 쌍별 순서도 학습 여부와 무관하게 같다. 학습된 (b) s0 의 diff_normmatched(3616-3901행)는 a060>ind 1.593, a060>a160 1.284, ind>a060 1.815, ind>a160 1.283, a160>a060 1.313, a160>ind 1.421 이다. random-init (b) s0(4006-4291행)는 1.730, 1.519, 1.765, 1.294, 1.348, 1.413 이다. 두 경우 모두 ind>a060 이 가장 크다. fit 기하(쌍별 CT)가 크기를 정한다는 설명과 맞는다(추정).

---

## 중요

### I1. 조건 (3) (b) > (a) 의 여유가 seed 간 변동보다 작다 (확인됨)
- 학습된 (b) 평균 1.47505, (a) 평균 1.46276(`verdict.cond3_b_greater_than_a`)이고 차이는 0.0123 이다. seed 범위는 (a) 1.4395-1.4842, (b) 1.4514-1.4964 로 겹친다. (b) s0 1.4514 는 (a) s2 1.4842 보다 작다. 차이의 CI 나 검정은 없고 점추정 비교(lib.py:224)뿐이다.
- 조건 (a) `single_ind` 는 ind 레벨로만 학습했는데도 1.46 이다. "크기 다양한 학습이 크기 사용을 만든다"는 해석과 맞지 않고, C1 의 "지표 기하" 설명과 맞는다.

### I2. 조건 (4) 역방향 부호 검사는 독립된 증거가 아니다 (확인됨: 코드)
- S>T 와 T>S 는 d, sh, CT 가 부호만 뒤집히므로 CT 값이 같다(a060>ind 와 ind>a060 이 모두 −2.640, `fit.pairs`). 관문 cosine 은 비트까지 같다(CHANGES.md:9). 기하 인공물은 두 방향에서 똑같이 양의 moved 를 만들므로, 조건 4 는 인공물을 걸러내지 못한다.

### I3. 척도 해석("0 = 이동 없음, 1 = T 의 평균 움직임으로 완전 이동")이 맞지 않는다 (확인됨)
- README.md:12 와 hypotheses.md:513 은 1 을 "완전 이동"으로 정의했다. 그런데 실측 moved 는 1.0~1.85 이다(예: 학습된 (a) s0 ind>a060 1.7604, results.json 1319행; random-init (a) s0 a060>ind 1.7136, 1595행). "완전 이동을 넘는 과이동"이 무작위 네트워크에서도 나온다는 것 자체가 이 척도가 동역학 이동을 재지 않는다는 신호다.
- 문턱 0.10(config.yaml:44)은 0~1 척도를 전제로 정한 값이다. 실제 기준점(입력 무시 ≈ 2.2~2.6)과 비교하면 의미 있는 문턱이 아니다.

### I4. 편집이 분포 밖 입력일 가능성과 응답 크기 (읽어서 의심, 추정)
- 실제 shift 의 패치당 norm 평균은 4.24~8.94 이고(`shift_patch_norm_mean`), 레벨 내 반반 차이(재스케일 전 가짜)는 0.72~0.97 이다. 실제 shift 는 레벨 내 표집 변동의 5~12배다(`fake_unscaled_over_real_frob` 0.082~0.207). 패치 배치는 S 그대로이므로, 천이 없는 패치에도 평균 차이가 더해진 "유령" 입력이 된다. predictor 반응은 크기 해석보다 분포 밖 입력에 대한 일반 반응(정규화층의 감쇠 등)일 수 있다(추정).
- 학습된 predictor 의 resp(= ||p1 − p0 − sh||)는 |sh| 와 거의 같다. 예: (a) s0 a060>ind resp 71.77, |sh| 72.76(1240행, 58행); a160>a060 153.82 대 150.62. 출력 변화 p1 − p0 가 shift 에 비해 작거나 직교한다는 뜻으로 읽힌다(추정). random-init 의 resp 49.29 는 오히려 입력을 더 따라간다. 어느 쪽이든 "크기 → 동역학" 경로를 가리키는 수치는 아니다.

### I5. 재현성과 기록 (확인됨)
- Colab selftest 가 2개 실패한 상태에서 본 실행이 진행됐다. logs/colab_20261112/selftest_20261112-091609.log:232-233 은 "passed=94 failed=2" 이고, 실패 원인은 pilot 플래그가 true 라는 가정이다. README.md:36 은 "모두 오류 없이 끝나야 한다"고 적었다. 실패 원인 자체는 config pilot: false 변경과 맞는 무해한 것으로 보이지만, 절차 위반과 그 판단이 기록되지 않았다.
- `code_version.git_status_dirty: true`(results.json 6108행)인데 diff 가 남아 있지 않다. 원인 후보는 checkout 안에 쓰인 logs/ 파일(로그 경로 /content/mylab015/experiments/015_size_interchange/logs/..., measure_20261112-092244.log:1)이다. .gitignore 에 logs/results 규칙도 없다. 다만 코드 수정 여부를 배제할 수 없다(추정).
- 첫 measure(09:19)는 DINOv2 가중치 다운로드의 SSL 인증서 만료로 실패했다(measure_20261112-091911.log:13-14). 3분 뒤 재실행(09:22)은 성공했지만, 무엇을 바꿨는지(인증서 검증 우회 여부 등) 기록이 없다. 인코더 지문은 캐시와 일치하므로(`encoder_matches_cache: true`) 가중치 자체는 같다고 보이지만, 조치 내용은 재현 정보에서 빠져 있다.
- 결과가 커밋되지 않았다. git status 에서 experiments/015_size_interchange/results.json, results/, logs/colab_20261112/ 가 모두 untracked(??)이다.
- README.md:3 의 상태 줄은 "GPU 실행 미승인·미실행 ... 결과 수치 없음 ... `pilot: true` ... 유지" 이고, CHANGES.md:3-4 도 같다. 실제 config 는 `pilot: false`(config.yaml:4)이고 결과도 있다. notes/log.md 에 015 실행 항목이 없다(log.md:410 이 이 사실을 스스로 적고 있음). CLAUDE.md 의 "실험이 끝나면 notes/log.md 에 추가" 규칙 위반이다.
- 실행 주체 기록이 엇갈린다. config.yaml:4 주석은 "Claude 가 colab CLI 로 실행", hypotheses.md:519 는 "the user runs it on Colab; the experimenter ... does not run GPU stages" 이다. GPU 실행 승인 기록은 커밋 메시지 "user instruction 2026-11-12"(5de36fb) 외에 hypotheses.md 에서 찾지 못했다.

---

## 사소

- M1. fit(m_L, d, 가짜 shift)은 fp16 캐시 토큰으로, 평가는 새로 인코딩한 토큰으로 했다. 첫 배치 최대 절대 차이는 0.0478 이다(`first_batch_max_abs_diff_encoder_vs_cache`, stages.py:76-79 대 202-210). 효과 크기에 비해 작지만 두 출처가 섞여 있다.
- M2. bootstrap 은 평가 episode 만 재표집한다(lib.py:165-185). m_L, d 의 적합 불확실성과 가짜 교체 20회 추첨 변동은 빠져 있다. 크기를 맞춘 가짜 교체의 반복별 평균 sd 는 0.44~0.64(`fake_normmatched_repeat_means.sd`)로 CI 폭(약 ±0.03)보다 훨씬 크다. CI 가 지나치게 좁게 보인다. 결론을 바꾸지는 않는다.
- M3. 관문은 d 의 신뢰도(split-half cosine 0.954~0.980)만 본다. d 가 크기 때문인지는 보지 않는다. 레벨마다 행동 seed 와 초기 위치가 다르므로(hypotheses.md:437), d 에는 크기 외 차이가 섞일 수 있다(추정). 관문 0.5 는 모든 쌍이 크게 넘었다.
- M4. 판정 문구 자동 생성: `verdict.reading` 이 "검출: 교체한 레벨 쪽으로 예측 움직임 이동" 이다. 보고서나 노트에 그대로 인용되면 C1/C2 맥락 없이 크기 사용 증거로 오독될 위험이 크다.
- M5. selftest 의 toy 모델(합성 데이터)에서도 "toy trained real moved (a060>ind) mean 1.139, norm-matched fake mean -0.176"(selftest 로그 204행)이 나왔다. 합성 데이터 설계에 따라 다르므로 증거로 쓰지는 않는다. 다만 큰 moved 가 쉽게 생긴다는 점과 맞는다(추정).

---

## 대안 설명

1. 부분 통과 + 기하(가장 단순): predictor 는 입력 shift 의 일부만 출력으로 전달한다. 실제 레벨 평균 차이는 레벨 움직임 차이와 반대 방향이다(cos ≈ −0.3~−0.4). 그래서 Δ̂ = pred − 편집입력 이 자동으로 d 방향으로 움직인다. 학습 여부, 학습 데이터 다양성과 무관하다. C2 와 I1 의 수치가 이 설명과 맞는다.
2. 데이터 수준의 평균 회귀(추정): 평균 잠재가 큰 레벨일수록 잠재가 줄어드는 쪽으로 움직이는 구조가 데이터에 있으면, 즉 레벨 간 m 과 Δz 가 음의 상관이면 C1 의 음의 CT 가 생긴다. 이 경우 "T 쪽 움직임"은 "입력이 커졌으니 덜 커지는 출력"과 구별되지 않는다.
3. 분포 밖 입력에 대한 일반 감쇠(추정): 정규화층이나 attention 이 큰 평균 이동을 감쇠시키면, 무작위 네트워크든 학습된 네트워크든 부분 통과가 생긴다.

## 이 결과를 믿으려면 추가로 필요한 실험 (최대 3개)

1. 기준점 정규화와 random-init 대비 검정(CPU, 기존 parts npz 로 가능). Drive 의 unit_*.npz 에서 episode 별 통과율 f = (p1 − p0)·d/|d|² ÷ CT = (moved + CT)/CT 를 구한다. 그다음 학습된 (b) 와 random-init 의 차이, 학습된 (b) 와 (a) 의 차이를 seed 짝지어 CI 로 본다. 판정 문턱은 결과를 보기 전에 정한다. hypotheses.md S2 후보와 같은 방향이다.
2. CT 를 맞춘 대조와 d-직교 교체(GPU). (i) d 방향 성분은 실제 shift 와 같고 직교 성분만 무작위인 shift 를 대조로 쓴다. (ii) 실제 shift 에서 d 방향 성분을 뺀 sh⊥ = sh − (sh·d/|d|²)d 로 교체해 CT = 0 을 만든다. (ii) 에서도 moved 가 가짜 대비 양수이고 random-init 보다 클 때만 "크기 단서가 움직임 예측을 바꾼다"고 말할 수 있다.
3. 크기를 모르는 기준 예측기(CPU). 레벨을 구분하지 않는 단순 선형 예측기(예: ind 만으로 적합한 패치별 ridge z_t → z_{t+1})에 같은 교체와 moved 를 적용한다. 이 예측기가 약 1.4 를 재현하면 015 의 수치는 크기 사용과 무관한 감쇠로 설명된다.

## 확신도

- C1, C2: 높음. 코드에서 moved 의 정의와 CT 의 관계를 확인했고, selftest 로그가 "입력 무시 → moved = −CT" 를 직접 보여 준다. random-init 이 4조건을 통과한다는 것은 results.json 값으로 한 단순 산술이다(judge 함수를 실제로 돌리지는 않았음).
- I1-I3, I5: 높음. 파일의 값과 상태를 직접 확인했다.
- 대안 설명 2, 3 과 I4 의 해석: 낮음~중간. 수치와 맞지만 이를 직접 검증하는 측정은 없다(추정).
- 반대 가능성: 학습된 predictor 가 random-init 과 다른 경로로 비슷한 값을 낼 수는 있다(예: 크기를 실제로 쓰지만 통과율이 비슷한 경우). 이 경우에도 현재 지표와 대조로는 둘을 구별할 수 없으므로, "검출" 판정은 이 실험으로 뒷받침되지 않는다는 결론은 유지된다.
