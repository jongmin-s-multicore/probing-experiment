# 실험 015_size_interchange 보고서

- 작성: reporter, 2026-11-18
- 지위: **사전 판정 기준이 있는 개입(레벨 평균 교체) 실험. 사전 판정은 `criterion_met` 이지만, 세 분석가 모두 이 판정이 "크기 단서를 사용한다"의 증거가 아니라고 본다.** 판정 규칙 4조건, 관문, 대조, 문턱은 결과를 보기 전(2026-11-12)에 사용자가 확정했다(`hyp:` 015 절 Decision/Confirmation/Implementation-choice record, 모두 "no 015 results seen"). 크기를 맞춘 가짜 교체를 주 비교값으로 바꾼 것(#5)과 관문의 20회 분할 평균(#4)도 결과 전 사용자 결정이다.
- `pilot: false`, `pilot_reasons: []`, `missing_units: []`, `episodes_per_level_override: null`(`rj` 직접). 단 `code_version.git_status_dirty: true`, 원인 미확인(7절).
- 입력: experiments/015_size_interchange/{README.md, config.yaml, CHANGES.md, results.json, logs/colab_20261112/*, results/colab_20261112/attempts.json, analysis/stats_015_*.txt(이름만 확인, 본문 대조에 쓰지 않음)}, notes/hypotheses.md 015 절(510-520행)과 후보 S2(533-538행), notes/reviews/015_prior.md, 015_stats.md, 015_skeptic.md, notes/log.md(399-411행), 형식은 reports/013_size_use_erasure.md.
- 이 보고서는 새 측정이나 재계산을 하지 않았다. 출처 표기:
  - `rj:` = results.json. **리포터가 직접 연 범위**: 1-150행(최상위 필드, 관문, fit.pairs 앞 4쌍 일부), 5930-6113행(`verdict` 전체, `random_init_gated_mean...reference`, environment, code_version). 나머지 `rj` 값은 분석가가 읽었다고 밝힌 값이다.
  - `cfg:` = config.yaml, `chg:` = CHANGES.md, `readme:` = README.md, `hyp:` = hypotheses.md, `log:` = 실험 로그 파일(logs/colab_20261112), `nlog:` = notes/log.md.
  - `prior:` / `stats:` / `skel:` = 해당 리뷰의 보고값. `stats:` 의 재계산은 stats 가 `notes/research/code/stats_015_*.py` 로 한 것이며 리포터는 실행하거나 열지 않았다. `skel:` 의 "손 계산"은 skeptic 이 results.json 값으로 산술만 한 것이고 judge 함수를 돌린 것은 아니다.
  - 열지 않은 것: results.json 6113행 중 약 6000행(쌍별 trained/random-init 블록), `src/exp015/*`, `fit.json`, parts json, analysis 본문. 코드 줄 번호는 skeptic 인용이다.
- 표기: "추정"/"미확인" = 분석가 또는 리포터가 확인하지 못한 주장. 세 분석가는 서로의 파일을 읽지 않고 독립 작성했다. prior 의 문헌 언급은 이번에 원문을 열지 않은 일반 지식 수준이라고 prior 가 밝혔고, 이 보고서는 문헌을 근거로 쓰지 않았다.
- 용어: `criterion_met` 은 사전 규칙이 붙인 이름이다. `rj: verdict.reading` 의 자동 문구 "검출: 교체한 레벨 쪽으로 예측 움직임 이동"은 아래 분석에 비추어 과하다는 것이 세 분석가의 공통 의견이다(5.1절). 이 보고서는 그 문구를 결론으로 쓰지 않는다.
- 이 보고서의 어떤 제안도 승인이 아니다. 사람이 결정할 사항은 8절.

---

## 1. 한 문단 요약

predictor 입력의 크기 단서를 다른 레벨의 패치별 평균으로 교체(z' = z + (m_T − m_S))했을 때 예측된 움직임이 그 레벨의 실제 움직임 쪽으로 이동하는지를 6개 방향 쌍, 조건 (a) `single_ind` / (b) `multi_60_ind_160`, 학습 seed 3개로 쟀다. 관문은 6쌍 모두 통과했다(split-half cosine 20회 평균 0.954-0.980). **저장된 판정은 `criterion_met` 이고 4조건 모두 충족이다**(`rj` 직접): (b) seed 별 판정 지표 1.4514 / 1.4964 / 1.4773(90% CI 하한 모두 > 0), 평균 1.4750(문턱 0.10), (b) 평균 1.4750 > (a) 평균 1.4628, 6쌍 모두 양수(1.31-1.82). **그러나 세 분석가는 이 판정이 크기 사용을 뜻하지 않는다는 데 일치한다.** (i) moved 는 실제 shift 의 복사통과 진단값 CT(−2.17 ~ −2.64, 큰 음수)에 지배되어, 입력 shift 를 100% 복사하면 0, 입력을 무시하면 약 +2.2 ~ +2.6 이 되는 척도이므로 값 1.4-1.8 은 "부분 통과"로 읽히고 "1 = 완전 이동" 척도로는 읽을 수 없다. (ii) **학습 안 된 random-init predictor 의 같은 지표가 1.5115 / 1.5197 / 1.5144((b))로 학습된 값보다 크고, 같은 규칙으로 4조건을 통과한다**(skeptic 손 계산, stats 도 같은 값 보고). (iii) (b) − (a) = +0.0123 은 seed 간 sd(약 0.022)와 구별되지 않는다(stats 90% t-CI [−0.020, +0.045]). 분석가 사이에서 갈리는 것은 주로 이 결과의 "그럼 무엇을 말하는가"의 서술 강도, random-init 대비 차이(학습 < random-init)의 증거 수준, 원인(부분 통과 / 평균 회귀 / 분포 밖 감쇠), 다음 실험의 선택이다. 읽을 수 있는 것은 "사전 규칙이 기계적으로 충족되었다"까지이며, "크기 단서를 사용한다"와 "(b) 가 (a) 보다 더 쓴다"는 이 설계로 뒷받침되지 않는다. 확신 수준: 판정 재현, 지표 기준점 문제, random-init 이 판정 기준을 통과한다는 점은 높음(results.json 직접 값, 세 분석가 일치), 원인 설명은 추정이며 낮음-중간, 전체 해석은 중간.

---

## 2. 배경과 가설

- 배경(`hyp:` 511행): 013 에서 입력 소거는 블록 1 에서 회복되고, Δ_use 의 귀무가 0 이 아니며, 부호가 지표(motion/total)에 의존했다. 013 stage 2 (기술적): (b) 에서 레벨 평균 예측 Δẑ 와 실제 Δz 의 상관 0.46-0.56, (a) 약 0(`hyp:` 인용, 013 원문은 이번에 열지 않음). 데이터에 짝 반사실 episode 가 없어 레벨 평균으로 교체한다.
- 질문(`hyp:` 512행): predictor 입력의 크기 단서를 다른 레벨의 것으로 바꾸면 예측된 움직임이 그 레벨의 실제 움직임 쪽으로 이동하는가.
- 사전 예측(`hyp:` 515행): 크기를 동역학에 쓰면 (b) 에서 moved > 0 이고 대조보다 크고, (b) > (a), 역방향(T→S)도 같은 부호.
- 사전 확정 기록(2026-11-12, 결과 전): 6방향 전부; 주 비교값 = 크기를 맞춘 가짜 교체(#5); 관문 = d 의 split-half cosine 20회 분할 평균 ≥ 0.5, 미달 쌍은 보고만(#4); 판정 지표 = (b), 관문 통과 쌍 평균 (moved − 크기를 맞춘 가짜 교체 평균); 판정 4조건(`readme:` 16행); 관문 통과 0쌍이면 본 실행 안 함(#11). 무작위 방향 20개와 random-init predictor 는 **보고만**(판정 아님; `cfg:` controls).
- `readme:` 가 스스로 적은 한계: 평균만 바뀌고 패치 배치는 S 그대로라 moved ≈ 0 의 해석은 모호하며 "양성 결과만 정보가 있다". `hyp:` 516행은 "Copy-through of the added shift could raise moved if m_T − m_S aligns with d; controls (i), (ii) are meant to catch this" 라고 사전에 적었다. skeptic 은 이 사전 통제(가짜 교체, 무작위 방향)가 CT 를 맞추지 않으므로 이 위험을 잡지 못하는 설계라고 지적한다(C1).
- `hyp:` 에 사전 기록된 random-init 의 기대값은 015 에는 없다(013 의 "약 0" 기대는 015 에 적용된다고 명시되지 않았다). random-init 은 015 에서 판정에서 제외된 기준선이다(`cfg:` 33행).

---

## 3. 설정과 방법 (config 기준)

| 항목 | 값 | 출처 |
|---|---|---|
| 조건 | (a) `single_ind`, (b) `multi_60_ind_160`; 학습 seed 0, 1, 2; `model_latest` | `cfg:` base, predictor |
| random-init | `random_init_predictor(model, 1234 + 학습 seed)` | `cfg:` |
| 레벨 쌍 | [a060,ind], [ind,a060], [ind,a160], [a160,ind], [a060,a160], [a160,a060] (6 방향) | `cfg:` interchange.pairs |
| 평가 | S 의 test split episode 100, episode 당 12 전이, 한 step teacher-forced 예측 | `cfg:` data; `readme:` 11행 |
| 편집 | z' = z + (m_T − m_S), z 부분 384 전 토큰(위치 임베딩 전), 행동/proprio 좌표 불변. m_L 은 학습 레벨 train split episode 300(`rj: fit.n_train_episodes_by_level`)의 입력 프레임 0..11 패치 위치별 평균 | `cfg:`; `readme:` 9-11행 |
| 지표 | Δ̂(x) = pred(x) − x; moved = (Δ̂(z') − Δ̂(z))·d/|d|²(패치 x 384 를 펴서), episode 당 12 전이 평균. d = Δz̄_T − Δz̄_S(train split 평균 실제 움직임) | `readme:` 12행; `chg:` 7 |
| 주 대조 | 크기를 맞춘 가짜 교체: S 의 train episode 무작위 반반 평균 차이 20회(seed 15000)를 쌍마다 패치별로 \|m_T − m_S\| 에 재스케일. 재스케일 전 가짜는 보고만 | `cfg:` controls; `chg:` 5 |
| 보고만 대조 | 무작위 방향 20개(seed 13000, 패치별 norm 일치), random-init predictor | `cfg:`; `chg:` 6 |
| 관문 | d 의 split-half cosine 를 20회 분할(RandomState(seed+1)) 평균 ≥ 0.5, 통과 쌍 0개면 measure 거부 | `cfg:` gate; `chg:` 4, 11 |
| 판정 | 4조건(1) CI 하한 > 0 인 seed ≥ 2/3 (2) seed 평균 ≥ 0.10 (3) (b) 평균 > (a) 평균 (4) 통과 쌍마다 S→T, T→S 모두 (b) seed 평균 > 0 | `cfg:` success; `chg:` 10 |
| 불확실성 | episode bootstrap 2000회, 90% CI, seed 14000, 원천 레벨 층화 | `cfg:` success.bootstrap |
| 시드/재시도 | 전역 seed 0, 학습 seed [0,1,2], max_attempts 3; attempts 모두 0(`stage:fit/measure/aggregate`) | `cfg:`; `attempts.json` 직접 |
| `pilot` | false, `pilot_reasons: []` | `rj` 직접 |
| 코드 버전 | `git_head` 5de36fba…, `git_status_dirty` **true**, config sha256 93044fdc… | `rj` 직접 |
| 실행 환경 | Colab, NVIDIA L4(23.66 GB), `/content/venv015/bin/python` 3.9.25, torch 2.0.1+cu117, `CONDA_DEFAULT_ENV` null | `rj: environment` 직접 |

실행 사실(`log:` colab_20261112, 모든 시각은 로그 기록 그대로이며 시간대는 미확인):
- 실행일 **2026-11-12**. check 09:15:59, selftest 09:16:09-09:16:25, fit(본 실행용) 09:21:59-09:22:42, measure 09:22:44 시작, 단위 6개 각 1692-1701 s(첫 단위 09:50:56 완료, 마지막 12:12:33 완료), aggregate 12:12:59-12:13:01(`verdict criterion_met`).
- 같은 날 이전 시도: fit 2회(09:16:30, 09:18:27), measure 1회(09:19:11)는 DINOv2 가중치 다운로드의 `SSL: CERTIFICATE_VERIFY_FAILED ... certificate has expired` 로 실패(`log: measure_20261112-091911.log`). 09:22:44 의 재실행은 성공했다. 이 사이에 무엇을 바꿨는지는 기록이 없다(skel I5).
- measure 합계 약 10,190 s(단위 6개 합산, 리포터 산술) = 약 2.8시간. `readme:` 의 추정(약 2.8시간, 범위 2.5-4시간)과 같은 규모다.
- Colab selftest 는 `passed=94 failed=2`(`log: selftest_20261112-091609.log` 232행). skeptic 은 실패 원인을 pilot 플래그 true 가정이라고 읽었고 무해해 보이나 판단이 기록되지 않았다고 지적한다. 리포터는 실패 항목을 열어 확인하지 않았다(미확인).

---

## 4. 결과

판정 split = (b) 학습된 predictor, 관문 통과 6방향 평균(moved − 크기를 맞춘 가짜 교체 평균). 별도 표시가 없으면 `rj` 직접 또는 세 분석가가 같은 값을 보고한 것이다.

### 4.1 관문 (`rj: gate`, `rj: fit.pairs`)

- 6쌍 모두 통과(`gated_pairs` 6개, `rj` 직접).
- d 의 split-half cosine 20회 평균: a060>ind 0.9545, a060>a160 0.9801, ind>a160 0.9643(`rj` 직접); 전체 범위 0.954-0.980, 최솟값 0.925(`stats:` 1절). 문턱 0.5 에 비해 매우 높아 관문은 걸러내는 기능이 사실상 없었다(`prior:` 1절).
- 복사통과 진단 CT = (m_T − m_S)·d/|d|²(`copy_through_real`): a060>ind = ind>a060 = −2.640, a060>a160 = −2.221(`rj` 직접), ind>a160 −2.173(`skel:`). 6쌍 모두 −2.17 ~ −2.64. S→T 와 T→S 는 부호만 뒤집혀 CT 값이 같다(`skel:` I2, `chg:` 4).
- 크기를 맞춘 가짜 shift 의 CT 평균: a060>ind −0.040, a060>a160 +0.056(`rj` 직접), 6쌍 범위 −0.234 ~ +0.056(`skel:`), 반복 간 sd 0.73-1.07(`stats:`). 실제 CT 는 이 분포의 −2.0 ~ −3.0 sd 에 있다(`stats:` 2절).
- 재스케일 전 가짜의 실제 대비 frob 비: 0.082-0.207(`rj` 직접 일부: 0.169 / 0.082 / 0.207).
- 크기를 맞춘 가짜의 패치 가드 개수: 0(`rj` 직접, 해당 쌍들).

### 4.2 판정 (`rj: verdict`, 직접)

| 조건 | 값 | 충족 |
|---|---|---|
| (1) CI 하한 > 0 인 seed | 3/3(필요 2) | 예 |
| (2) (b) seed 평균 ≥ 0.10 | 1.4750 | 예 |
| (3) (b) > (a) | 1.4750 vs 1.4628(차이 0.0123) | 예 |
| (4) 6방향 모두 (b) seed 평균 > 0 | 1.633 / 1.309 / 1.822 / 1.341 / 1.319 / 1.426 (a060>ind / a060>a160 / ind>a060 / ind>a160 / a160>a060 / a160>ind) | 예 |
| **판정** | `criterion_met`, `reading`: "검출: 교체한 레벨 쪽으로 예측 움직임 이동" | |

- (b) seed 별 [90% CI]: seed 0 = 1.4514 [1.4175, 1.4872], seed 1 = 1.4964 [1.4639, 1.5307], seed 2 = 1.4773 [1.4437, 1.5129](`rj` 직접).
- (a) seed 별: 1.4395 / 1.4646 / 1.4842(`skel:` I1, results.json 줄 인용). (b) − (a) seed 별 = +0.0120 / +0.0318 / −0.0069, 평균 +0.0123, 90% t-CI [−0.020, +0.045], 짝 t 검정 p = 0.39(n=3)(`stats:` 3절). (b) seed 0 값 1.4514 는 (a) seed 2 값 1.4842 보다 작다(`skel:` I1).
- stats 가 쌍별 `diff_normmatched.point` 를 직접 평균해 `gated_mean` 과 소수 4자리로 일치함을 12조합 모두에서 확인했고 판정 4조건도 재현했다(`stats:` 1절).
- 불확실성 두 축: episode bootstrap CI 폭 약 0.07; seed 간 sd (b) 0.023, (a) 0.022; seed 간 t 구간(n=3, 90%) (b) [1.437, 1.513], (a) [1.425, 1.501](`stats:` 1절).
- 가짜 교체 반복 간 sd(쌍별) 0.44-0.66(`skel:` M2 0.44-0.64, `stats:` 0.47-0.66)은 CI 폭보다 훨씬 크지만 고정 추첨이라 CI 에 반영되지 않았다. stats 는 평균의 표집 SE 를 약 0.05(독립 가정) ~ 0.13(완전 상관 가정)으로 추정했고 1.45 에 비해 작아 결론을 바꾸지 못한다고 본다(추정, `stats:` 4절).

### 4.3 대조: 가짜 교체, 무작위 방향, random-init

- 크기를 맞춘 가짜 교체 평균과 무작위 방향 평균은 0 근처다. 예: single_ind seed 0 gated_mean `fake_normmatched_mean` −0.0736, `rand_mean` −0.0095(`prior:` 1절, results.json 해당 단위; 리포터는 해당 줄을 열지 않음). random-init (b) seed 2 의 `fake_normmatched_mean` +0.0185, `rand_mean` −0.0213(`rj` 직접), `diff_unscaled` 1.5231, `diff_rand` 1.5542(`rj` 직접). 학습된 (b) seed 0 의 `diff_rand` 1.39(`stats:` 4절, 보고만).
- **random-init predictor 의 판정 지표**(`rj: random_init_gated_mean_moved_minus_fake_normmatched_reference`, 직접):

| 조건 | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| (b) random-init | 1.5115 [1.5095, 1.5134] | 1.5197 [1.5177, 1.5215] | 1.5144 [1.5122, 1.5166] |
| (a) random-init | 1.5115 | 1.5196 | 1.5143 |
| (b) 학습됨 | 1.4514 | 1.4964 | 1.4773 |
| (a) 학습됨 | 1.4395 | 1.4646 | 1.4842 |

  (b) random-init 은 `rj` 직접, (b) 학습됨은 `rj: verdict` 직접. (a) random-init 과 (a) 학습됨은 `skel:` 인용(results.json 줄 인용; (a) random-init 은 `stats:` 도 같은 값). random-init (a) 와 (b) 의 차이는 최대 약 1e-4(같은 인코더와 init seed; `stats:` 2절).
- 학습된 6개 값(조건 2 x seed 3)은 모두 같은 조건/seed 의 random-init 값보다 작다(`skel:` C2).
- skeptic 의 손 계산: random-init 도 (1) CI 하한 3/3, (2) seed 평균 1.5152 ≥ 0.10, (3) (b) 평균 1.515203 > (a) 평균 1.515147(차이 약 5.6e-5), (4) 6방향 (b) diff 1.28-1.85 모두 양수이므로 **`criterion_met` 이 된다**(`skel:` C2). stats 도 "기준 predictor 가 기준을 통과한다"고 적었다(`stats:` 2절). judge 함수를 실제로 돌린 값은 아니다.
- 학습 − random-init 차이(stats): (b) −0.060 / −0.023 / −0.037(평균 −0.040, 90% t-CI [−0.072, −0.009], 양측 t p = 0.065, n=3), (a) 평균 −0.052(p = 0.050). (b) 쌍 x seed 18칸 중 14칸에서 학습 moved < random-init moved(`stats:` 2절). 다중 보정 없음, n=3 이라 약한 증거라고 stats 가 표시했다.

### 4.4 지표의 기하 (판정을 읽는 데 필요한 구조)

- 정의: moved = (p1 − p0)·d/|d|² − CT, CT 는 predictor 와 무관한 상수(fit 에서 결정)(`skel:` C1, `stats:` 2절이 같은 항등식 사용). 복사 predictor 는 moved = 0, 입력 무시 predictor 는 moved = −CT ≈ +2.2 ~ +2.6(selftest 로그 64행과 `chg:` 7이 이 성질을 기록; `skel:` C1, `prior:` 2절).
- 따라서 값 1.0-1.85 는 "복사(0)와 입력 무시(약 2.2-2.6) 사이"에 있다. 실측 moved 범위: 학습 (a) seed 0 ind>a060 1.7604, random-init (a) seed 0 a060>ind 1.7136(`skel:` I3), 학습 (b) 쌍별 1.37-1.76 / random-init 1.41-1.71(`prior:` 2절). `readme:` 12행의 "1 = T 의 평균 움직임으로 완전 이동" 척도의 정의역을 넘는다.
- 6쌍 |CT| 평균 중 3개 무방향 쌍 평균 = (2.640 + 2.221 + 2.173)/3 = 2.345(`skel:` C1 손 계산). 학습 (b) seed 0 gated moved 1.4027 은 그 0.60배, random-init (b) seed 0 1.5302 는 0.65배(`skel:` C1).
- 암시된 통과율 g = 1 − moved/(−CT)(stats 의 선형 부분 통과 모형, 추정): (b) 학습 6쌍 0.41, 0.50, 0.32, 0.35, 0.40, 0.36(평균 0.39), random-init 0.33-0.36. 6쌍에서 −CT 와 moved 의 상관 (b) 0.78, (a) 0.76, random-init 0.99(`stats:` 2절).
- 쌍별 순서: 학습 (b) seed 0 의 diff_normmatched 는 a060>ind 1.593, a060>a160 1.284, ind>a060 1.815, ind>a160 1.283, a160>a060 1.313, a160>ind 1.421; random-init (b) seed 0 는 1.730, 1.519, 1.765, 1.294, 1.348, 1.413. 두 경우 모두 ind>a060 이 최대(`skel:` C2).
- 출력 응답 크기 `resp`(= ‖p1 − p0 − shift‖): 학습 (a) seed 0 a060>ind 71.77 대 shift frob 72.76(`rj`: shift_frob 72.764 직접), a160>a060 153.82 대 150.62; random-init 49.29(`skel:` I4, `prior:` 4절 3번). 두 분석가 모두 "출력이 shift 를 거의 따라가지 않는다"로 읽었다(추정).

### 4.5 무엇이 성립/불성립하는가 (분석가 일치, 5.1절 참조)

- 성립: 사전 규칙의 계산(stats 재현), 관문 통과, 관문 d 의 높은 신뢰도, 학습 predictor 의 moved 가 크기를 맞춘 가짜와 무작위 방향 대조보다 크다는 점.
- 불성립: moved 의 "1 = 완전 이동" 해석, 판정 규칙이 학습 안 된 predictor 와 구별된다는 점, (b) > (a) 의 유의성.

---

## 5. 분석가 의견 종합

세 분석가는 서로의 파일을 읽지 않고 독립 작성했다. 판정 계산은 세 명이 같고, 해석 방향도 크게 겹친다.

### 5.1 세 명이 일치한 점

1. **판정 수치는 재현되며 `criterion_met` 이다.** 세 명 모두 results.json 의 verdict 수치(1.4514 / 1.4964 / 1.4773, 1.4750 vs 1.4628)를 같게 인용했고 stats 가 12조합을 재계산해 일치했다(`stats:` 1절).
2. **moved 의 값 1.0-1.85 는 "T 쪽으로 이동"이 아니라 부분 통과 + 기준점(CT) 기하로 읽힌다.** 세 명 모두 CT −2.17 ~ −2.64 를 인용했고 입력 무시 기준점이 약 +2.2 ~ +2.6 이라는 점을 든다(`prior:` 2절, `stats:` 2절, `skel:` C1).
3. **random-init predictor 의 판정 지표가 학습된 predictor 보다 크거나 같고(1.51 대 1.45-1.50), 판정 문턱 0.10 을 훨씬 넘는다.** 세 명 모두 같은 값을 인용했다. 따라서 이 판정 규칙은 귀무 모델을 걸러내지 못한다.
4. **"검출: 교체한 레벨 쪽으로 예측 움직임 이동"이라는 `verdict.reading` 은 과하다.** prior("과하다"), stats("지표의 의미를 잡지 못한다"), skeptic(M4 "오독 위험")이 같은 방향이다.
5. **(b) > (a) 의 차이 +0.0123 은 의미 있는 증거가 아니다.** seed 간 sd(약 0.022)보다 작고 두 조건의 seed 범위가 겹친다(`prior:` 2절 끝, `stats:` 3절, `skel:` I1).
6. **관문 0.5 는 사실상 걸러내지 못했다.** d 의 split-half cosine 이 0.954-0.980 이다(prior 1절, stats 1절, skeptic M3). stats 는 d 의 신뢰도 문제는 해당 없다는 쪽, skeptic M3 은 d 의 신뢰도와 별개로 d 가 크기 때문인지는 이 관문이 보지 못한다는 쪽이다(5.2절).
7. **가짜 교체/무작위 방향 대조가 잡는 것은 d 와의 정렬(데이터 기하)이지 크기 사용이 아니다.** 실제 shift 만 d 와 반대 방향으로 정렬되어 있어, 크기 사용과 무관하게 diff 가 크게 나온다(`prior:` 2절, `stats:` 2절, `skel:` C1).
8. **이 결과로 지지되는 가장 강한 주장은 "사전 규칙이 정의대로 충족되었다"까지다.** prior(5절), stats(5절 마지막), skeptic(요약) 모두 크기 사용을 뒷받침하지 않는다고 본다.
9. **다음 단계로 기준점/통과율을 보정한 CPU 재분석이 필요하다.** 세 명 모두 제안한다(5.2절의 세부 차이 있음). hyp 후보 S2 와 같은 방향이라는 데도 stats, prior(내용은 읽지 않음), skeptic 이 일치한다.
10. **인과 해석 한계.** 평균만 바뀌고 패치 배치는 S 그대로라는 `readme:` 한계(prior 5절, skeptic I4)와, 짝 반사실 없이는 문헌의 interchange 와 같은 수준으로 인용하면 안 된다(prior 3절).

### 5.2 의견이 갈린 점 (하나로 합치지 않음)

| 쟁점 | analyst-prior | analyst-stats | analyst-skeptic |
|---|---|---|---|
| **학습 < random-init 의 의미** | "크기 사용 가설이 맞다면 학습된 쪽이 더 커야 한다. 학습 predictor 가 random-init 보다 같거나 큰 값을 내지 못한다는 점은 가설과 맞지 않는 방향"으로 서술(`prior:` 2절). 통제가 이 기하 문제를 잡지 못함을 보인다고 봄 | 차이 −0.040(p = 0.065, n=3)은 **약한 증거**. 해석: 학습 predictor 가 shift 를 조금 더 통과시킨다. "크기 사용과 방향이 반대인 증거는 아니고 지표가 g 에 지배된다는 신호"(추정). 어떤 보정에서도 "검출" 근거가 없다고 결론 | 모든 seed, 두 조건에서 학습 < random-init(6개 중 6개)로 기술. 해석은 "판정 규칙이 학습 predictor 와 random-init 을 구별하지 못한다"에 초점. 학습된 predictor 가 random-init 과 다른 경로로 비슷한 값을 낼 가능성(예: 크기를 쓰지만 통과율이 비슷)은 열어 둠(확신도 절) |
| **원인의 후보** | 복사(0)와 고정 출력 사이의 부분 통과(추정이 아닌 수치 비교라고 표현), 013 의 블록 1 회복과 일관된 방향(013 원문 미확인) | 선형 부분 통과 모형 moved = (1 − g)(−CT)(추정). 쌍 간 변동의 대부분이 데이터 기하(CT)로 설명됨 | 대안 3가지: (1) 부분 통과 + 기하 (가장 단순), (2) 데이터 수준의 평균 회귀(추정; 레벨 평균과 Δz 의 음의 상관), (3) 분포 밖 입력에 대한 정규화층/attention 감쇠(추정; shift 가 레벨 내 표집 변동의 약 5-12배). 이 두 가지(2, 3)는 skeptic 만 제시 |
| **불확실성의 평가** | 자체 불확실성 서술은 적음. (a) seed 별 값과 (a)−(b) CI 는 읽은 범위에 없어 미확인 | CI 가 episode 재표집만 반영함을 서술, 가짜 추첨 SE(0.05-0.13)는 결론을 바꾸지 못한다고 봄. seed 3개라 자유도 2 | M2: CI 가 가짜 추첨 변동(반복 sd 0.44-0.64)과 m_L, d 적합 불확실성을 반영하지 않아 지나치게 좁게 보임. "결론을 바꾸지는 않는다" |
| **d 의 의미(관문)** | 관문이 걸러낸 것이 없다 | d 신뢰도는 매우 높아 013 의 우려는 해당 없음 | M3: 관문은 d 의 반복 가능성만 보고 d 가 크기 때문인지는 보지 않는다. 레벨마다 행동 seed 와 초기 위치가 달라 크기 외 차이가 섞일 수 있음(추정) |
| **쌍별 (b) − (a) 의 일관성** | 언급 없음 | 쌍별 (b) − (a) 는 seed 마다 부호가 섞임. a160>ind 만 3 seed 일관(+0.032, +0.078, +0.078)이나 6쌍 x 3 seed 에서 고른 것이라 다중비교로 해석 불가(추정: 우연 범위) | I1: (a) single_ind 도 1.46 이라 "크기 다양한 학습이 크기 사용을 만든다"와 맞지 않고 지표 기하 설명과 맞는다. 쌍별 분해는 제시하지 않음 |
| **조건 (4) 와 (1) 의 증거 가치** | 서술 없음 | 조건 4 는 random-init 도 6/6 통과해 무정보, 조건 1 도 random-init 3/3 통과(CI ±0.002, 결정적 함수) | I2: 역방향 부호 검사는 독립 증거가 아니다(S>T 와 T>S 의 CT 가 같아 인공물이 양방향에서 같이 양수를 만든다) |
| **판정 문턱 0.10 의 의미** | 서술 없음(문턱 언급 없음) | 문턱이 1.45 와 1.51(귀무)에 비해 무의미하게 낮다. 문턱 설정 시 귀무 값을 몰랐다 | I3: 0.10 은 0-1 척도를 전제로 정한 값이며 실제 기준점(2.2-2.6)과 비교하면 의미 있는 문턱이 아니다 |
| **재현성/절차 지적** | 지적 없음 | parts 에 npz 가 없어 episode 단위 재분석 불가(따라서 episode bootstrap 재실행 불가) | I5: selftest 2개 실패 상태에서 본 실행 진행, git dirty, SSL 오류 후 재실행 내용 미기록, 결과 미커밋, README/CHANGES 낡은 상태 문구, 실행 주체 기록 엇갈림, 015 항목이 log.md 에 없었음 |
| **다음 실험** | (1) CPU: moved 를 (moved − 0)/(−CT) 로 환산해 trained vs random-init vs (a)/(b) 비교, trained ≈ random-init 이면 크기 사용 주장 접음. (2) d 투영을 실제 shift 와 맞춘 가짜 shift(GPU, 약 2.8 h 규모, 추정). (3) shift 를 d 와 직교/평행 성분으로 분해. (4) 합성 시뮬레이터에서 크기만 다른 짝 궤적으로 실제 interchange. (5) 해석 문장은 지표 기하 확인 후로 미룸 | moved_adj = moved − moved_random-init(같은 쌍; 이미 results.json 에 있음), 또는 g 자체의 학습 대 random-init, (b) 대 (a) 비교. 크기 사용 검정에는 shift 가 d 와 직교(CT ≈ 0)하도록 구성하거나 입력 shift 를 출력에서 빼지 않는 지표 pred(z') − pred(z) 가 필요(추정). seed 수 증가, per-episode 값 저장 권고 | (1) CPU: parts npz 로 episode 별 통과율 f = (moved + CT)/CT 를 구해 학습 (b) 대 random-init, (b) 대 (a) 를 seed 짝지어 CI 로 비교(문턱은 결과 보기 전 설정). (2) GPU: CT 를 맞춘 대조 + d-직교 교체 sh⊥. (3) CPU: 레벨을 구분하지 않는 단순 선형 예측기(예: ind 만으로 적합한 패치별 ridge)에 같은 교체 적용, 약 1.4 를 재현하면 감쇠로 설명됨 |
| **전체 확신도** | 중간 (지표 기하 문제는 높음, 문헌 대비 위치는 낮음, results.json 일부 미읽음) | 높음(수치 재현, 기준점 문제) / 중간(해석) | C1, C2 높음; I1-I3, I5 높음; 대안 설명 2, 3 과 I4 해석은 낮음-중간 |

참고: prior 는 후속 (2)에 "GPU 필요, 약 2.8 h 규모, 추정"이라고 적었고 skeptic 도 (2)를 GPU 로 표시했다. 비용은 둘 다 실측이 아니다.

### 5.3 한 명만 지적한 점

- prior 만:
  - 문헌 정합: interchange intervention / activation patching(Geiger 계열, ROME, Vig 등), activation addition 계열과의 대응, DINO-WM 이 속성을 명시 입력으로 쓰지 않는다는 서술. 모두 일반 지식 수준이고 원문을 열지 않았으며 구체 수치는 "미확인"이다(`prior:` 3절, 7절). 이 보고서는 근거로 쓰지 않았다.
  - 015 의 moved 는 문헌의 interchange intervention accuracy 에 해당하는 양이 아니며, 문헌의 "인과 효과" 주장과 같은 수준으로 인용하면 안 된다. 문헌 patching 연구는 보통 "무관한 활성 교체"와 "학습 전 모델" 대조를 두는데, 015 에는 후자가 있었고 결과가 가설과 맞지 않는 방향이다(`prior:` 3절).
  - 빠진 baseline 후보: 프로브 방향만 쓰는 편집, 레벨 외 성분(패치 위치 외관)을 투영 제거한 편집(`prior:` 4절 5번).
  - moved 의 두 극값(0 과 −CT)을 표에 함께 보이고 trained/random-init 이 그 사이 어디인지 보고하는 방식(`prior:` 4절 2번).
- stats 만:
  - 암시된 통과율 g(0.32-0.50)와 쌍 간 상관(−CT 와 moved: 0.78 / 0.76 / 0.99). 선형 부분 통과 모형은 추정이며 episode 단위 자료가 없어 쌍 평균 수준에서만 검증됨.
  - 학습 − random-init 차이의 t-CI 와 p, 18칸 중 14칸.
  - 쌍 x seed 단위의 다중비교 경고(a160>ind 만 일관).
  - 가짜 교체 추첨 SE 추정(0.05-0.13).
  - 재스케일 전 가짜(실제 frob 의 0.08-0.21 배)와 무작위 방향 대조도 ≈ 0 근처 기준점이라는 서술.
- skeptic 만:
  - I4: 실제 shift 의 패치당 norm 4.24-8.94 가 레벨 내 반반 차이(재스케일 전 가짜 0.72-0.97)의 5-12배이고 천이 없는 패치에도 평균 차이가 더해진 "유령" 입력이 된다. 분포 밖 입력 반응 가능성(추정). `resp` 가 shift 크기와 거의 같다(학습) / random-init 은 49.29(입력을 더 따라감).
  - I5(재현성): Colab selftest `passed=94 failed=2`; git dirty 원인 후보(checkout 안의 logs/ 파일, `.gitignore` 에 logs/results 규칙 없음, 코드 수정 배제 불가; 추정); SSL 인증서 만료 후 3분 뒤 재실행 시 변경 내용 미기록(`encoder_matches_cache: true` 이므로 가중치는 같다고 보임); 결과 untracked(`git status ??`); README 3행, CHANGES 3-4행의 "미실행/pilot: true" 문구가 낡음; `cfg:` 4행 주석은 "Claude 가 colab CLI 로 실행", `hyp:` 519행은 "the user runs it on Colab; the experimenter does not run GPU stages"; GPU 승인 기록은 커밋 5de36fb 메시지의 "user instruction 2026-11-12" 외에 hypotheses.md 에서 찾지 못함. notes/log.md 에 015 실행 항목이 없었다(`nlog:` 410행이 스스로 적음).
  - M1: fit 은 fp16 캐시 토큰, 평가는 새로 인코딩한 토큰, 첫 배치 최대 절대 차이 0.0478(`first_batch_max_abs_diff_encoder_vs_cache`). 효과 크기에 비해 작다고 평가.
  - M5: toy 모델 selftest 에서도 "toy trained real moved (a060>ind) mean 1.139, norm-matched fake mean −0.176"(selftest 로그 204행)이 나와 큰 moved 가 쉽게 생긴다(추정, 증거로는 쓰지 않음).
  - 무작위 방향의 CT 는 fit.json 에 기록되지 않았다(lib.py 152-154 에 real/fake 만; 줄 번호는 skeptic 인용).

---

## 6. 한계와 위험

- **이 설계로는 "크기 사용" 질문을 검정하지 못했을 가능성이 높다.** 세 분석가 모두 학습 안 된 predictor 가 같은 판정을 통과한다는 사실(4.3절)을 확인했다. 결과 값이 우연이라는 문제가 아니라 값이 무엇을 재는가의 문제다(`stats:` 1절).
- **사전 통제가 의도한 위험을 잡지 못했다.** `hyp:` 516행이 사전에 기록한 복사통과 위험을 가짜 교체와 무작위 방향 대조가 잡지 못했다(skel C1). 실제 shift 의 CT 는 가짜의 약 −2 ~ −3 sd 에 있다(stats).
- **random-init 이 판정에서 빠져 있다.** `cfg:` 33행, `readme:` 13행에서 random-init 은 보고만이다. 이 설계 선택 때문에 기하 인공물이 판정을 그대로 통과했다고 skeptic 은 본다(C2).
- **지표 기하와 척도.** README 의 "0 = 이동 없음, 1 = 완전 이동" 척도를 값이 벗어난다. 문턱 0.10 은 그 척도를 전제로 정해졌다.
- **인과 해석의 한계.** 평균만 바뀌고 패치 배치는 S 그대로(`readme:`), 짝 반사실 episode 없음(`hyp:` 511행), d 에 크기 외 차이(행동 seed, 초기 위치)가 섞일 수 있음(skel M3, 추정).
- **원인 설명은 모두 추정.** 부분 통과(stats 선형 모형), 평균 회귀, 분포 밖 감쇠(skeptic)는 수치와 맞지만 직접 검증한 측정이 없다. skeptic 도 반대 가능성(학습 predictor 가 크기를 쓰되 통과율이 비슷)을 열어 두었다.
- **표본 단위.** 학습 seed 3개(자유도 2), 레벨 3개, bootstrap CI 는 episode 재표집만 반영(m_L, d 적합과 가짜 추첨 변동 제외; skel M2, stats). parts 에 npz 가 없어 episode 단위 재분석 불가(stats). part 파일 형식(json 요약)은 리포터도 열지 않았다.
- **절차 위험(미해결, 5.3절 skeptic I5 참조).**
  - `git_status_dirty: true`, 원인 미확인(`rj` 직접; 후보는 skeptic 추정). 실행 코드가 커밋 5de36fb 와 같은지 확인할 수단이 없다.
  - Colab selftest 94/96, 실패 2개의 내용은 리포터가 확인하지 못했다.
  - SSL 오류 후 재실행의 조치 내용 미기록.
  - README 3행, CHANGES 3-4행의 상태 문구가 실행 후 갱신되지 않았다. 이 보고서는 상태의 근거로 인용하지 않았다(`rj`, `log:` 를 근거로 사용).
  - 실행 주체와 GPU 승인 기록이 문서마다 다르다(5.3절).
  - 결과/로그가 untracked 이고 `.gitignore` 규칙이 없다(skel I5).
- **리뷰 범위의 한계.** prior 는 results.json 6113줄 중 1-1706, 5940-6113 만 읽었고(쌍별 trained/random-init 블록, (a) 조건 세부 대부분 미확인) 013/014 로그와 문헌 원문을 열지 않았다. stats 는 parts 의 json 요약만 썼다. skeptic 은 코드를 실행하지 않았다. 리포터는 results.json 대부분과 src/exp015 를 열지 않았다.
- **미확인 목록**: git dirty 원인; Colab selftest 실패 2개의 정확한 내용; SSL 재실행 사이의 조치; GPU 승인 기록과 실행 주체(사용자 직접 vs Claude colab CLI); 로그 시각의 시간대; random-init (a) 값 표의 쌍별 값; 무작위 방향의 CT; 문헌 인용 전부; prior 가 읽지 못한 (a) 세부.

### 정정/표시 사항 (원문 수정 없음)

1. README.md 3행과 CHANGES.md 3-4행("GPU 실행 미승인·미실행 ... 결과 수치 없음 ... pilot: true")은 실행 후 갱신되지 않았다(`cfg:` 4행 `pilot: false`, `rj` 에 결과 있음).
2. `cfg:` 4행 주석("Claude 가 colab CLI 로 실행")과 `hyp:` 519행("user runs it on Colab")은 서로 다르다.
3. 2026-11-16 notes/log.md(410행)의 "015 실행 완료 항목이 없음"은 이번 보고서와 함께 추가되는 log 항목으로 해소된다.
4. prior 는 학습 predictor 의 moved 를 "1.37 ~ 1.76"((b) 쌍별), skeptic 은 "1.0~1.85"(전체 조건)로 범위가 다르게 적혔다. 대상 집합(조건, seed 범위)이 달라서 생긴 차이이며 이 보고서는 출처별 범위로 인용했다.
5. 실행 로그의 첫 batch encoder 대 캐시 최대 차이는 skeptic 의 0.0478 이다. 013 의 0.099(013 보고서 인용)와 다른 값이며 이는 서로 다른 실험의 값이다.

---

## 7. 다음 단계 후보 (제안만, 사전 등록 값은 바꾸지 않는다)

015 는 확정 설정의 실행이 끝났다. 아래는 모두 새 사전 등록과 사람 승인을 전제로 하며 015 의 판정을 바꾸자는 제안이 아니다. 출처는 분석가이며 합의된 우선순위는 없다. `hyp:` 후보 S2("015 판정값의 기준점 재분석", CPU)와 연결된다.

**CPU (기존 parts 의 npz 가 필요할 수 있음; 존재 여부 미확인, 로컬 parts 는 json 요약만 있음 — stats)**
1. 통과율/기준점 보정 재분석(prior 후속 1, stats 권고, skeptic 추가 실험 1): moved 를 (moved)/(−CT) 로 환산, 또는 moved − moved(random-init), 또는 episode 별 통과율 f 의 학습 (b) 대 random-init, (b) 대 (a) 를 seed 짝지어 CI 로 비교. **결과를 본 뒤 정하는 지표이므로 문턱을 보기 전에 사전 등록하고 탐색으로 표시.** 로컬 parts 에 npz 가 없어 Drive 의 `unit_*.npz` 를 받아야 할 수 있다(skel; stats 는 npz 없음을 확인).
2. 크기를 모르는 기준 예측기(skeptic 추가 실험 3): 레벨을 구분하지 않는 선형 예측기에 같은 교체를 적용해 약 1.4 가 재현되는지.
3. 보고 방식 정리(stats): 판정표와 함께 CT, random-init, g, (b) − (a) CI 를 병기.

**GPU (승인 대상, 비용은 분석가가 실측하지 않음)**
4. CT 를 맞춘 대조 또는 d-직교 교체(skeptic 추가 실험 2, prior 후속 2·3, stats 권고): d 방향 성분을 실제 shift 와 같게 둔 가짜 shift, 또는 shift 에서 d 성분을 제거한 교체, 또는 입력 shift 를 출력에서 빼지 않는 지표 pred(z') − pred(z). prior 는 "약 2.8 h 규모"를 추정으로 적었다(015 measure 실측 약 10,190 s, 리포터 산술).
5. 짝 반사실 합성 설정(prior 후속 4): 시뮬레이터에서 같은 초기 상태/행동으로 크기만 바꾼 쌍으로 실제 interchange. 현 데이터에는 짝이 없다(`hyp:` 511행).
6. 프로브 방향만 쓰는 편집, 위치 외관 성분 투영 제거 편집(prior 빠진 baseline 5).
7. 학습 seed 증가와 per-episode 값 저장(stats 권고). 구체 수치 제안 없음.

**저비용 정리**
8. 보고서/논문 문구: `criterion_met` 를 단독으로 쓰지 않고 random-init 이 같은 규칙을 통과한다는 점, CT 기준점, (b) − (a) 의 불확실성을 함께 적는다(세 분석가 공통 지점). `verdict.reading` 문구의 인용 금지 또는 주석(skeptic M4).
9. 문서 정리: README/CHANGES 상태 문구 갱신, git dirty 원인 확인(7절 후보는 skeptic 추정), 결과/로그 커밋 여부와 `.gitignore`, selftest 실패 2개와 SSL 재실행 조치 기록. 이번 보고서는 코드/설정을 수정하지 않았다.
10. 문헌은 원문 확인 후에만 인용(prior 가 일반 지식 수준이라고 명시).

---

## 8. 사람이 결정해야 할 사항

1. **verdict 의 해석과 주장 확정**: 사전 판정 `criterion_met` 을 그대로 보고할지, random-init 이 같은 규칙을 통과하고 CT 기준점 때문에 "검출" 문구(`verdict.reading`)를 크기 사용 주장으로 쓰지 않는다는 분석가 일치 의견을 받아들일지(논문에 들어갈 주장 확정은 사람 승인 사항). 학습 < random-init(p = 0.065, n=3)을 어떤 지위로 둘지.
2. **후속 선택과 GPU 승인**: CPU 재분석(7절 1, 2번; 가능하면 hyp 후보 S2 로 사전 등록, npz 확보 여부 포함)을 먼저 할지, CT 를 맞춘 대조/d-직교 교체/짝 반사실 등 GPU 실험(7절 4-6번)을 승인할지.
3. **재현성 정리**: `git_status_dirty: true`, Colab selftest 94/96, SSL 오류 후 재실행 기록, 실행 주체/GPU 승인 기록 보완, README/CHANGES 낡은 문구, 결과의 커밋 여부.
