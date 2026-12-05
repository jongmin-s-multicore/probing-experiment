# 실험 006_size_readout_reanalysis 보고서

- 작성: reporter, 2026-11-10
- 지위: **사후 탐색.** 성공 기준, 임계값, pass/fail, p 값 기반 주장이 없다. results.json 의 `status` 는 `exploratory_post_hoc`, `interpretation` 은 null 이다(`rj:` 5, 7행). 이 계획은 002 결과와 리뷰를 본 뒤에 세워졌다(hypotheses.md 후보 J, config.yaml 4행). 따라서 이 보고서의 어떤 수치도 가설 검증이나 확증 근거로 쓰지 않는다. 002 의 판정은 바꾸지 않는다.
- 입력: experiments/006_size_readout_reanalysis/{config.yaml, CHANGES.md, results.json, README.md}, notes/hypotheses.md ("후보 J / 실험 006" 절, "후보 J 추가 (2026-11-10)" 절), notes/log.md (2026-11-10 006 "Colab 본 실행 완료, 결과 복사" 항목과 기록된 실행 사실), notes/reviews/006_prior.md, 006_stats.md, 006_skeptic.md, reports/009_positive_control_depth.md (형식).
- **README.md 는 결과 상태의 근거로 인용하지 않았다.** README 3행은 "GPU 실행 ... 하지 않았다. 이 문서에 실험 결과 수치 없음", 133행은 "결과: 아래 검증 기록 참조", 167행은 "노트북 전체는 Colab 에서 실행해 보지 못했다" 라고 적고 있어 실행 후 갱신되지 않았다. 방법의 의도를 말하는 부분만 config.yaml 과 대조해 썼다.
- 이 보고서는 새 측정을 하지 않았다. 출처 표기:
  - `rj:` = results.json. **리포터가 직접 연 범위는 매우 좁다**: 1-30행(메타, git, 환경 앞부분), 107590-107605행(B persistence 의 unseen R² 앞부분), 200760-200776행(F `encoder_reference` 전이 R² unseen), 202948-202967행(F `seed_summary` (b) `transfer|teacher_forced|r2|unseen` 평균 앞부분). 8.7 MB, 약 27.7만 줄 중 나머지는 열지 않았다.
  - `log:` = notes/log.md 006 항목. 이 항목은 results.json 의 `*.seed_summary` 에서 step 1/6/12 를 옮겨 적은 것이다. 이 중 리포터가 `rj` 와 직접 대조한 값은 아래 4절에서 "대조" 로 표시했다. 나머지는 log 의 전사를 그대로 옮긴 것이고, prior 와 stats 가 results.json 에서 읽었다고 밝힌 값과 일치하는 경우에만 표 안에 썼다.
  - `(prior/stats/skeptic n절)` = 해당 분석가가 계산했거나 확인했다고 밝힌 값. 별도 표시가 없으면 리포터가 대조하지 않았다. 코드 줄 번호 인용은 skeptic 의 인용이다.
  - 열지 않은 것: results/ 하위 파일(`A_per_episode_*.npz`, `F_per_episode_mean_pred.npz`, parts), 소스 코드(`src/exp006/*`), 그림(저장소에 없음), 실행 로그.
- 표기: "추정" 또는 "미확인" = 분석가 또는 리포터가 확인하지 못한 주장. 세 분석가는 서로의 파일을 읽지 않고 독립 작성했다. prior 의 문헌 인용은 두 건(Bengio 2015, Venkatraman 2015)만 초록/요약 수준으로 확인되었고 나머지는 이전 리뷰에서 가져온 미확인 인용이다(prior 0절). 리포터는 문헌을 근거로 쓰지 않았다.
- 이 보고서의 어떤 제안도 승인이 아니다. 사람이 결정할 사항은 8절에 모았다.

---

## 1. 한 문단 요약

002 의 6개 체크포인트(조건 (a) `single_ind`, (b) `multi_60_ind_160` x 학습 seed 3)를 다시 돌려 rollout 크기 판독 R² 가 step 1 에서 12 로 가며 떨어지는 양상을 A-F 여섯 가지 방식으로 기술했다. 가장 새로운 부분인 분석 F 는 같은 체크포인트와 episode 에서 open-loop rollout 과 teacher forcing(TF, 매 step 실제 인코더 latent 를 입력) 을 나란히 놓는다. unseen 역할, 전이 probe, 학습 seed 3개 평균으로 step 12 에서 (b) 는 open-loop 0.518, TF 0.788, 인코더 천장 0.820 이고 (a) 는 open-loop 0.096, TF 0.582 이다(`log:`, prior 1절, stats 2-3절; (b) TF 0.788 과 천장 0.820 은 `rj` 대조). 네 조합(조건 x 판독기) 모두 TF 가 open-loop 보다 높다(prior 7절, stats 4절). 재현 점검에서 002 저장값과의 rollout R² 최대 차는 1.46e-4 이다(stats 가 저장된 per-episode 예측에서 독립 재계산해 일치 확인, 1절). **세 분석가는 수치의 계산과 방향이 맞고 TF > open-loop 가 시드 운이 아니라는 데 일치하지만, "하락이 1-step 손실이 아니라 되먹임 누적 때문이다" 로 읽는 데는 의견이 갈린다.** prior 는 (b) 에서 노출 편향 문헌과 방향이 같다고 읽고(추정), stats 는 "단일 step 예측 손실보다 open-loop 누적 효과가 크다는 패턴(원인 주장은 약하게)" 이라 하며, skeptic 은 TF 가 입력 복사와 분리되지 않고 persistence(0.894)가 TF 보다 모든 step 에서 높으며 OL 과 TF 사이에 proprio 되먹임 차이가 섞여 있어 설계가 그 질문을 분리하지 못한다고 본다. 세 사람이 같이 지적한 약점은 학습 안 한 predictor 기준선이 퇴화했다는 것(R² -23 ~ -55), 인코더 천장이 step 에 따라 떨어진다는 것, seed 3개(df=2)라 정밀 수치가 불안정하다는 것이다. 절차상 `git_status_dirty: true` 이고 그림 7장과 실행 로그가 저장소에 없다. 확신 수준: 수치 재현과 효과 방향은 높음, "누적 때문" 이라는 원인 해석은 낮음, "정보 소실 대 판독기 전이 실패" 구분은 낮음. 분석가별 전체 확신도는 세 명 모두 "중간" 이다.

---

## 2. 배경과 가설

- 배경: 002 는 rollout step 이 늘수록 크기 판독 R² 가 떨어지는 것을 보였고, 그 리뷰는 원인을 미정으로 남겼다(hypotheses.md 후보 J 목적). 사용자가 2026-11-05 재분석 진행을 지시했다.
- 질문(hypotheses.md 후보 J 목적, README 5행): (1) rollout R² 하락이 크기 정보 소실인가 판독기 전이 실패인가, (2) 예측이 특정 크기로 몰리는가, (3) 하락이 크기 특이적인가, (4) (2026-11-10 추가) 하락이 매 step 의 1-step 예측 손실인가 자기 출력을 되먹이며 생기는 누적인가. (4) 를 다루는 것이 분석 F 이다. hypotheses.md 의 추가 절은 이 동기를 "리드 종합, 추정, 분석가 리뷰 전" 이라고 적었다.
- 검증할 가설: 없음. 성공 기준도 없다. `interpretation` 은 null 이다.
- 이 실험이 보고하려는 것(README 8행): 어떤 값이었는지의 수치. 원인(정보 소실, 판독기 전이 실패, 압축 등)에 대한 주장은 하지 않는다.
- 실행 승인: 사용자가 Colab 에서 009 와 병행 실행하기로 했고 이를 GPU 실행 승인으로 기록했다(hypotheses.md "후보 J 추가").

---

## 3. 설정과 방법 (config 기준)

| 항목 | 값 | 출처 |
|---|---|---|
| 대상 모델 | 002 의 6개 체크포인트: 조건 (a) `single_ind`, (b) `multi_60_ind_160` x 학습 seed 0, 1, 2. 새 학습 없음 | `cfg:` runs; README 6행 |
| 주 타깃 | `log_nominal_area_ratio` (episode 안에서 상수인 라벨) | `cfg:` task |
| rollout | horizon 12, `num_hist_expected` 1, 시작 프레임 t = 0 (context 는 프레임 한 장) | `cfg:` task |
| 판독기 | `linear_pooled` (패치 평균 후 표준화 ridge). 학습 행 900(a060, ind, a160 각 300), 프레임 0..11, 인코더 토큰으로 학습. 평가는 002 와 같은 test episode(9레벨 x 100) | `cfg:` task; README 3절 공통 정의 |
| 분석 | A 레벨별 예측 평균, 기울기, 절편, MAE / B persistence 와 untrained predictor / C 예측 latent 로 재학습한 probe / D 크기 무관 속성(마스크 중심 등) / E 시드 단위 요약 / F teacher forcing 대 open-loop | README 3절; `cfg:` analysis |
| 분석 F 정의 | open-loop = predictor 가 자기 이전 출력을 context 로 쓴 step k latent. TF = step k 에서 실제 인코더 latent(프레임 k-1) 한 장으로 predictor 를 한 번 호출한 프레임 k 예측. step 1 은 두 경로가 같은 연산. step 1..12 전부 가능 | README 3절 F |
| 역할 | `unseen`(보간+외삽 6레벨), `trained`(3레벨), `all` | `cfg:` analysis |
| 시드 | 전역 0, probe [0..4], untrained predictor [0, 1, 2], bootstrap 0, retrain_probe [0..4] | `cfg:` seeds |
| 시드 단위 요약 | 학습 seed n=3, 평균, 표본 SD, 95% t-CI (df=2, t=4.3027). 에피소드 bootstrap 은 평가 episode 만 반영 | README 7절 |
| 판정 | 없음. 임계값, pass/fail, p 값을 만들지 않음 | `cfg:` 3-4행; README 7절 |
| 실행 환경 | Colab NVIDIA L4, Python 3.9.25, torch 2.0.1+cu117, venv(conda 아님) | `rj:` 23-30행; log |
| 코드 버전 | `git_head` 01489ad574f61c962948ff1ed30118e3bd0dfe4c, `git_status_dirty` **true**, `requested_ref` master. config sha256 4588ef5a...; `snapshot_sha256` 2ff30254... | `rj:` 9, 17-22행 |
| 결과 파일 | results.json (log 기록 sha256 a92d11a8..., 리포터가 계산하지 못함: 미확인) | log |

실행에 관한 기록(`log:`):
- 첫 extract 시도(10:27 UTC)는 config `extract.smoke.run` 의 `exp002_` 접두사 누락으로 3/3 실패 후 멈췄다. 01489ad 로 수정(이름 사전 점검 추가)한 뒤 재실행했다(CHANGES.md 1절도 같은 원인과 수정을 기록). 이후 extract(6 run, 10:35-11:03), pool, labels, transfer, repro, analyze_a-f, aggregate(11:19), figures 모두 1회 시도로 완료. analyze_a 는 transfer 전후 두 번 돌았고 두 번째가 part 를 덮어썼다. aggregate 에 missing 없음.
- 실패 표현의 불일치(skeptic 사소): CHANGES.md 는 "smoke(셀 9)" 라 쓰고 log 는 "첫 extract 시도" 라 쓴다. 결과 수치에는 영향이 없다고 skeptic 은 본다(smoke 는 `smoke_extract.json` 만 쓴다).
- CLAUDE.md 는 3회 실패하면 멈추고 원인을 보고하라고 한다. 수정 전에 사용자에게 보고하거나 승인받은 기록을 skeptic 은 찾지 못했다(skeptic 사소). 리포터도 이 입력들에서 찾지 못했다(미확인).
- 그림 7장은 Drive `exp006_work/figures` 에 있고 저장소에 없다(log).

---

## 4. 결과

모든 수치는 지위가 탐색이라 기술이다. CI 가 아니라 학습 seed 평균이다. **독립 반복 단위는 학습 seed 3개이다.** 선형 ridge 에서 probe seed 5개는 alpha 선택에만 영향을 주어 사실상 같은 예측이므로(예: F.encoder_reference `probe_seed_spread_max` 1.1e-16, stats 2절) 반복이 아니다. 평가 episode 는 레벨당 100개로 고정이고 6개 run 이 공유한다(stats 2절).

### 4.1 재현 점검 (`rj: reproduction`, 분석가 확인)

- 002 저장값 대비 rollout R² 최대 |차| 1.46e-4(평균 2.3e-5, n=144), 인코더 probe 최대 |차| 5.8e-15(prior 1절이 `reproduction.summary` 를 인용; log 도 같은 값). stats 는 저장된 per-episode 예측(`A_per_episode_reproduced.npz`)에서 E 의 per-run R² 를 직접 재계산해 최대 절대차 1.46e-4(rollout 에서만, 인코더는 약 1e-14), 시드 단위 평균과 CI 반폭의 최대차는 각각 3.7e-5, 6.6e-5 로 일치함을 확인했다(stats 1절). 예측값 자체의 최대차는 2.2e-3 이다(stats 1절).
- skeptic 은 이 점검의 범위가 test 행의 open-loop 전이 예측에 한정됨을 지적한다(`stages_an.py:380-431`). C/F 가 쓰는 학습 행 rollout, TF latent, untrained latent 에는 002 기준값이 없어 검증되지 않았다. TF 점검은 step 1 이 open-loop 와 같다는 것(최대 절대 차 0.0)뿐이다(skeptic 사소). 최대 차 5개가 모두 `exp002_multi_60_ind_160_s2` 의 `trained` 역할에서 나왔고 부호가 모두 음수라는 계통성도 지적한다(원인은 추정, 크기는 1e-4 로 효과보다 훨씬 작음).

### 4.2 핵심 수치: 크기 판독 R², unseen 역할, 학습 seed 3개 평균

출처 표기: "대조" = 리포터가 `rj` 에서 직접 읽어 일치 확인, 그 외는 `log:` 전사이며 prior(1절 표)와 stats(2, 3절)가 같은 값을 보고한다.

| 항목 | step 1 | step 6 | step 12 | 출처 |
|---|---|---|---|---|
| 인코더 천장 (전이 probe, 프레임 k 토큰) | 0.894 | 0.895 | 0.820 | `rj:` 200764, 200770, 200776행 대조 (0.8938, 0.8953, 0.8203) |
| persistence (프레임 0 토큰 복사) | 0.894 | 0.894 | 0.894 | `rj:` 107592-107603행 대조 (12개 step 모두 0.89360) |
| (b) 전이 open-loop | 0.857 | 0.730 | 0.518 | log; prior 1절; stats 2절 |
| (b) 전이 TF | 0.857 | 0.858 | 0.788 | `rj:` 202954, 202959, 202965행 대조 (0.8572, 0.8576, 0.7882) |
| (b) 재학습 open-loop | 0.913 | 0.846 | 0.613 | log; prior 1절 |
| (b) 재학습 TF | 0.913 | 0.913 | 0.805 | log; prior 1절 (stats 는 0.806 으로 적음, 반올림 차) |
| (a) 전이 open-loop | 0.686 | 0.163 | 0.096 | log; prior 1절; stats 2절 |
| (a) 전이 TF | 0.686 | 0.606 | 0.582 | log; prior 1절; stats 3절 |
| (a) 재학습 open-loop | 0.918 | 0.516 | 0.217 | log; prior 1절 (stats 는 0.218 로 적음) |
| (a) 재학습 TF | 0.918 | 0.924 | 0.795 | log; prior 1절; stats 3절 |

- 학습 seed 단위 변동(step 12, 전이 open-loop, stats 2절): (a) seed별 0.082, 0.114, 0.091, 평균 0.096, SD 0.0168, 95% t-CI [0.054, 0.138]. (b) 0.529, 0.525, 0.500, 평균 0.518, SD 0.0159, CI [0.479, 0.557]. TF step 12(stats 3절): (a) 0.583, 0.585, 0.578(평균 0.582, SD 0.003), (b) 0.793, 0.799, 0.773(평균 0.788, SD 0.014). 인코더 천장은 동결 DINO 라 학습 seed 와 조건에 무관하며 SD=0 이다(stats 2절). 천장에 CI 를 붙여 읽으면 안 된다(stats 5절 1번).
- 레벨 평균 기울기(F 전이, 참값 1이면 보존; `log:`, prior 1절): open-loop (b) 0.705 -> 0.594 -> 0.451, (a) 0.454 -> 0.094 -> 0.065. TF (b) 0.705 -> 0.744 -> 0.661, (a) 0.454 -> 0.383 -> 0.374 (step 1 -> 6 -> 12).
- (a) 대 (b) 차이(stats 3절 `E.a_minus_b`): step 12 rollout R² unseen 의 (a)-(b) 평균 차 -0.422, Welch 95% CI [-0.459, -0.385], 짝지은 CI [-0.476, -0.368]. TF R² unseen step 12 차 -0.206 (Welch CI [-0.238, -0.175]). stats 는 두 조건의 학습 데이터가 다르다(single_ind 대 3개 크기)는 교란 때문에 이를 "크기 다양성 효과" 로 읽지 말고 관찰 차로만 보고하라고 한다(stats 4절). 표준화 효과 크기(d)는 n=3 에서 불안정하니 원 단위로 보고하라고 한다(stats 5절 5번).
- 학습 안 한 predictor (B, 두 변형, 전이 probe): R² 약 -23 (step 1), 약 -55 ~ -57 (step 6, 12)(log). **세 분석가 모두 이 기준선이 하한으로 쓸 수 없다고 본다**(5.1절).
- prior 의 파생 산술(`rj` 에 없는 값, 추정): step 12 천장 대비 손실 open-loop (b) 0.302, (a) 0.724, TF (b) 0.032, (a) 0.238. open-loop 손실 중 TF 로 설명되지 않는 몫은 (b) 약 89%, (a) 약 67%(prior 1절). skeptic 은 이 해석의 전제를 문제 삼는다(5.2절).
- 다른 분석 (읽은 범위가 좁음):
  - A (stats 3절): 3 seed 평균 예측으로 전 9레벨 기울기, (a) step1 0.463 -> step6 0.090 -> step12 0.058, 레벨 평균은 step 12 에 -0.22~-0.03 으로 압축(참값 -1.35~0.91). (b) 0.721 -> 0.619 -> 0.469. unseen 만 본 시드별 step 12 기울기 (a) 0.055, 0.077, 0.062 / (b) 0.395, 0.489, 0.471. 기울기 1 미만과 절편의 조합은 회귀 희석에서 흔한 형태라 "특정 크기로 몰림" 의 기계적 증거는 아니다(stats, 추정). prior 는 레벨별 편향 배열의 step/조건을 확정하지 못해 인용하지 않았다(prior 0절).
  - D (prior 3절, stats 3절, skeptic 중요-7): 5.2절 참조. stats 가 보고한 값: all 역할 R² step 1 -> 6 -> 12, (a) mask_centroid_y 0.898 -> 0.135 -> 0.422, centroid_x 0.491 -> 0.850 -> 0.684, (b) 0.947 -> 0.845 -> 0.747. `cum_action` 속성의 step 1 R² 는 -5 ~ -45 로 폭발하며 분산이 0 에 가까운 라벨 때문이라 평균에 쓰지 말라고 한다(stats, 추정). D 값은 log 가 옮기지 않았고 리포터도 열지 않았다.
- 보고하지 않는 것: 레벨별 편향(A per_level_bias) 개별 값, E 의 MAE 와 순서 정확도, D 의 속성별 값. 리포터가 열지 않았고 분석가들도 요약에서 인용하지 않았다.

### 4.3 TF 와 persistence 의 관계 (skeptic 중요-1, prior 2.2절, stats B 절)

- (b) TF 전이 R² 는 천장보다 step 1 에서 약 0.037, step 12 에서 약 0.032 낮고 그 간격이 거의 일정하다(skeptic 중요-1; `rj` 대조 수치 TF 0.8572/0.7882 와 천장 0.8938/0.8203 로 리포터 산술 0.0366/0.0321 일치).
- persistence 0.8936 은 모든 step 에서 (b) TF 보다 높다(`rj:` 202954-202965행의 12개 평균 중 최댓값이 0.8724 로 0.8936 보다 낮음, 리포터 대조). prior 와 skeptic 은 이 점을 같이 지적한다: 학습된 predictor 의 1-step 출력이 입력을 복사한 것보다 크기를 덜 판독하게 만든다. stats 는 persistence 상수의 원인을 "라벨이 episode 안에서 시간 불변" 이라는 구조로 설명한다(stats B 절).
- 이 비교는 해석 없이 기록만 한다. 의미는 5.2절에 갈리는 입장으로 정리했다.

### 4.4 절차 사실

- `git_status_dirty: true` (`rj:` 13, 18행, parts 전부에도 있음: skeptic). 원인은 세 분석가 모두 확정하지 못했다(5절).
- `snapshot_sha256` 2ff30254... 가 results.json 에 남아 있다(`rj:` 22행). 현 노트북은 스냅샷을 임베드하지 않는다(README 9절, CHANGES.md). 이 필드의 의미를 prior 는 불분명하다고 보고, skeptic 은 `base.py:209-217` 에서 src/**/*.py + run.py + config.yaml 의 해시로 정의되어 있다고 읽는다. 01489ad 의 파일에서 다시 계산해 대조한 기록은 없다(skeptic, 미검증).

---

## 5. 분석가 의견 종합

### 5.1 세 명이 일치한 점

1. **수치 재현과 효과 방향.** results.json 수치는 저장된 예측과 일치하고(stats 재계산), 002 대비 재현 차이는 1.5e-4 이내이며(prior, stats, skeptic), 코드 경로에서 test 누수를 찾지 못했다(skeptic, prior 와 stats 는 해당 점검을 하지 않음). TF > open-loop 는 네 조합 모두 같은 방향이고(prior 7절), 6개 run 모두 같은 부호라 시드 운 가능성은 낮다(stats 4절).
2. **학습 안 한 predictor 의 전이 probe R²(-23 ~ -55)는 하한 역할을 못한다.** 예측 스케일이 probe 기저와 어긋난 신호일 가능성이 크다(prior 2.4절, stats 3절 B, skeptic 중요-4). 학습 안 한 predictor 에 재학습 probe 를 붙인 값이 없다는 점도 세 명이 같다(prior 미확인으로 표시, stats 확인 필요, skeptic 은 학습 행 untrained latent 를 추출하지 않아 계산 불가라고 코드로 확인: `extract.py:245`).
3. **TF 는 쉬운 시험일 수 있다.** 크기 라벨이 episode 안에서 상수이므로 입력을 복사하기만 해도 TF 점수가 높게 나올 수 있다. "TF 에서 손실이 작다 = 크기를 능동적으로 보존한다/물리를 이해한다" 로 읽으면 안 된다(prior 2.2절, stats F 절, skeptic 중요-1).
4. **seed 3개(df=2)라 정밀 수치(SD, CI 폭, 효과 크기 d)는 불안정하다.** 방향과 대략의 규모는 신뢰하되 정밀 폭은 신뢰하지 말라(stats 2, 4절; prior 4절 5번과 7절; skeptic 사소). probe seed 5개는 반복이 아니다(stats, skeptic).
5. **선형 pooled probe 만 썼다.** 선형으로 읽히지 않는다고 정보가 소실된 것은 아니다. 재학습 probe 값은 "정보가 남아 있다" 의 상한 성격이 있고 통제(무작위 라벨, 학습 안 한 predictor 의 재학습)는 없다(prior 2.3절, skeptic 사소).
6. **dirty 플래그와 그림/로그 부재를 해소하기 전에는 논문 수치로 확정하지 말라.** prior 5절(clean commit 에서 재실행 또는 git diff 필요), stats 5절 6번(snapshot_sha256 로 대조), skeptic 중요-5(대안 근거로 두 해시를 대조하라).
7. **사후 탐색이므로 판정/확증 표현을 쓰지 않는다.** prior 5절, stats 4절(다중 비교 보정 없음, 사후에 골라 주장하지 말 것), skeptic 중요-6.
8. **인코더 천장은 step 에 따라 변한다.** 인코더 천장은 0.894 -> 0.820 으로 내려간다(`rj` 대조). skeptic 은 이를 이유로 "천장 대비 하락" 을 정보 소실량으로 읽을 수 없다고 하고(중요-3), prior 는 천장 대비로만 읽으면 TF 손실이 1-step 사상 때문인지 프레임 k 와 k-1 의 인코더 차이 때문인지 분리되지 않는다고 적는다(4절 1번). stats 는 천장의 SD=0 만 짚었고 이 점은 논평하지 않았다.

### 5.2 의견이 갈린 점 (하나로 합치지 않음)

| 쟁점 | analyst-prior | analyst-stats | analyst-skeptic |
|---|---|---|---|
| **TF 대 open-loop 차이를 무엇으로 읽는가 (질문 4)** | (b) 의 rollout 하락은 "매 step 의 1-step 정보 소실" 보다 "자기 출력 되먹임에 따른 누적" 과 합치(추정). 노출 편향 문헌(Bengio 2015, Venkatraman 2015; 초록/요약 수준 확인)과 방향이 같고 새롭지 않은 고전 문제의 한 사례이며 신규성은 정적 크기 속성의 판독 관점이라고 본다(2.1절, 8절). | TF 가 open-loop 보다 높아 "단일 step 예측 손실보다 open-loop 누적 효과가 크다는 패턴" 이지만 "원인 주장은 약하게" 해야 한다. 이유: TF context 에 실제 proprio 가 들어감, 라벨 시간 불변이라 복사만 해도 높음(F 절, 6절). | 이 설계는 질문 4를 분리하지 못한다. "TF > OL" 은 불완전한 모든 모델에서 기대되는 결과라 정보가 적고, 할 수 있는 말은 "TF 와 OL 의 차이가 step 에 따라 커진다" 라는 기술까지다. "하락은 누적 때문" 같은 인과 문장은 후속 실험 전까지 쓰지 말 것(중요-1, 6절). |
| **persistence(0.894) 가 TF 보다 높다는 점의 의미** | TF predictor 가 자기 입력(프레임 k-1 토큰)보다 크기 판독이 나쁜 latent 를 낸다. 한 step 짜리 사상도 크기 판독을 완전히 보존하지 않는다. 잔차 연결 때문에 보존되기 쉽다는 구조적 주장(Elhage 2021, 미확인)과 정합하지만 완전 보존은 아니다(2.2절). | persistence 상수는 라벨 시간 불변 구조의 산물이며 상한에 가깝다. rollout 과 공정한 비교는 아니다. 보고서에 이 점을 명시하라(B 절, 5절 2번). | 학습된 predictor 의 1-step 출력이 입력 복사보다 못하다. 대안 설명 "복사가 최선": 프레임 0 복사가 모든 step 에서 낫고, TF 가 OL 보다 높은 것도 입력이 실제 latent 라서 복사분이 많기 때문이므로 predictor 의 동역학적 기여를 따로 가정할 필요가 없다(중요-1, 대안 1). |
| **(a) 의 손실 원인** | TF 에서도 큰 손실이 남고(step 12 에서 0.582 대 천장 0.820, step 1 에서 이미 0.686) 누적만으로 설명되지 않는다. 크기 변동을 학습하지 않은 효과(보존 압력 없음, prior 가설 3, 추정)와 방향이 같지만 이 실험이 원인을 시험하지는 않는다. (a) OL 재학습 0.217 이 낮아 판독기 전이만의 문제가 아니라 선형 판독 가능 정보가 줄었을 여지가 있다(추정)(2.3절, 8절). | (a) 의 TF-OL 차 +0.486 대 (b) +0.270. 하락은 기울기 압축을 동반한다. (a)-(b) 차는 학습 데이터 구성이 다른 교란이라 "크기 다양성 효과" 로 해석하지 말 것(3절, 4절). | (a) 의 a060/a160 학습 행은 predictor 가 못 본 크기이고 (b) 와 (a)-ind 의 학습 행은 in-sample rollout 이다(`data.py:4-7, 76-88, 158-170`). 이 차이가 조건마다 다르므로 C/F 의 `retrained` 값과 `a_minus_b` 는 "latent 정보" 외에 in-sample 대 out-of-sample 차이도 반영한다. 방향은 단정 불가(추정)(중요-2, 대안 4). |
| **정보 소실 대 판독기 전이 실패 (질문 1)** | (a) TF 에서 재학습 0.795 대 전이 0.582 이므로 크기 정보는 선형으로 남아 있으나 인코더 토큰으로 학습한 probe 방향으로는 덜 읽힌다. 004 의 logit lens 대 tuned lens 구도와 같은 패턴(Belrose 2023 미확인). (b) OL 은 재학습 0.613 대 전이 0.518 로 차 약 0.095(2.3절). | 재학습이 전이보다 높으나 인코더 재학습 천장(step 별 약 0.92)에는 못 미친다. "하락의 일부는 판독기 전이 불일치, 상당 부분은 latent 자체의 정보 손실로 보이는 숫자 패턴" 이라는 해석은 reporter/타 리뷰 몫으로 남기고 추정이라 표시(C 절). | "재학습 - 전이" 를 "판독기 전이 실패" 로 읽으면 과대평가다. 전이 probe 는 프레임 0..11 전체로, 재학습 probe 는 해당 step 하나로 학습하므로 인코더에서도 둘이 다르다(step 1: 전이 0.894 대 재학습 0.924). 인코더의 같은 차이를 빼서 봐야 한다. 또 예측 latent 의 재학습 R² 가 같은 step 인코더 재학습 R² 보다 높은 경우가 여럿(예: (a) TF step 2 0.944 대 0.927)이라 R² 차이를 정보 소실량으로 읽으면 안 된다. 그리고 (a) OL 재학습 0.217 을 "정보 소실" 근거로 쓰면 과장(중요-3, 사소). |
| **D (크기 무관 속성) 의 의미 (질문 3)** | (a) 의 붕괴(크기 R² 0.096)는 위치 정보(mask_centroid_x 0.832 -> 0.664)에 비해 크기에 특이적으로 보인다. 약한 단서이며 D 인코더 천장을 읽지 않았고 step 1 값이 낮아(0.50/0.40) 정규화가 같지 않은 비교다(3절 마지막). | 속성마다 천장이 다르고 (a) 는 비단조 변동이 커서 "크기 특이적이다/아니다" 의 결론을 내기엔 속성 10개, seed 3개로 부족하다. (b) 에서 비크기 속성도 step 1->12 에 0.1~0.2 하락하므로 하락이 크기에만 있지는 않다는 정도만 말할 수 있다(D 절). | D 는 크기와 맞춘 대조가 아니다. 크기 라벨은 상수이고 D 속성은 시간 변동이라 SST 가 step 마다 바뀐다(예: (b) mask_centroid_x all R² 0.586 -> 0.853 -> 0.716, `rj:` 143789-143802행). R² 곡선 모양으로 "크기 특이적" 을 판단하지 말 것. 행동 누적합은 입력 행동의 함수라 세계 상태 보존이 아니라 행동 조건화를 반영할 수 있다(중요-7). |
| **dirty 플래그의 의미** | 원인 미확인. 추정으로 노트북이 만든 untracked 파일이나 `__pycache__` 일 수 있으나 코드 변경 가능성도 배제 못한다. clean commit 에서 재실행하거나 git diff 를 남겨야 한다. `snapshot_sha256` 의 의미가 불분명(5절). | snapshot_sha256 로 코드 버전을 대조하라(5절 6번). | **구조적으로 항상 true 라서** 코드 동일성의 근거가 되지 못한다. 로그가 실험 폴더 안 `logs/` 에 쓰이고 `.gitignore` 에 `logs/` 가 없으며 판정이 `git status --porcelain -- <EXP_DIR>` 이므로(`base.py:95, 191, 205`; `run.py:86, 117`) 어떤 단계든 실행된 순간 true 가 된다(코드로 확인). 추적 파일 수정 여부는 구분 불가하므로 두 해시(`config_sha256`, `snapshot_sha256`)를 01489ad 에서 다시 계산해 대조할 것(중요-5). |
| **전체 확신도** | 중간 | 중간 (재현과 방향은 높음, 해석 수준 주장은 낮음) | 중간 (중요-2, 4, 5 높음 / proprio 표류 크기, "예측 > 천장" 원인, 중요-2 의 방향은 추정) |

리포터 주: 위 두 번째 행(persistence 의미)에서 prior 와 skeptic 은 사실 관찰이 같고(학습된 predictor 가 복사보다 못하다), 그 위에서 prior 는 잔차 구조 문헌과의 정합을 덧붙이고 skeptic 은 predictor 기여 가정이 불필요하다는 대안 설명으로 간다. 두 해석은 서로 배타적이지 않을 수 있으나 어느 쪽도 선택하지 않았다.

### 5.3 한 명만 지적한 점

- prior 만:
  - 선행연구 연결: Bengio 2015(scheduled sampling), Venkatraman 2015(DaD)는 초록/요약 수준으로 확인했다. 정적 물리 파라미터가 잠재 rollout 에서 보존되는지를 다룬 선행연구는 찾지 못했다(미확인, 검색 범위 좁음)(2.1절, 6절).
  - (a) 의 낮은 전이 기울기(step 1 에서 0.454)가 분포 밖 상수 회귀 보고(Kang et al. 2024)와 방향이 같다는 연결. 그쪽은 단발 예측이고 기제가 같다는 증거는 아니다(추정)(2.3절).
  - 빠진 baseline: TF 용 1 step 지연 persistence(프레임 k-1 인코더 토큰에 전이 probe), 학습 안 한 predictor 의 재학습 probe 와 무작위 라벨 통제, 다단계 학습 또는 노이즈 주입 후 같은 F 측정(4절).
  - 후보 가설 G1(되먹임 누적, 다단계 학습 후 OL 이 TF 쪽으로 붙음), G2(1-step 에서 시작하는 (a) 의 수축), G3(잔차 경로 통과 대 predictor 사용). 가설 확정 아님(6절).
- stats 만:
  - 시드 단위 CI 표와 (a)-(b) Welch/짝지은 CI. 표준화 효과 크기 d≈-26 은 불안정(n=3).
  - 다중 비교: A-F 에서 12 step x 3 역할 x 수십 지표를 보정 없이 보고한다(4절).
  - 변동의 두 층: 학습 seed 간 SD(평가 episode 고정)와 평가 episode bootstrap(학습 seed 변동 미반영)을 구별하라(2절).
  - C 의 trained 역할 재학습 R² 가 step 1 에서 1.000 인 것은 3레벨이라 포화 구간이다(C 절).
  - untrained B 의 재학습, C 한계 (a) 의 영향은 직접 재계산하지 못했다(재추출 latent 가 npz 로 저장되지 않음)(7절).
- skeptic 만:
  - **proprio 되먹임 교란** (중요-1): `model_io.rollout` 은 예측된 404차원 전체를 되먹이고 action 부분만 교체한다(`002 model_io.py:134-139`). 의미 없는 자리표시자인 proprio 예측값이 OL 에서 표류할 수 있고 TF 에서는 매번 실제 인코딩 값이 들어간다. 이 몫은 재지 않았다. stats 는 같은 사실을 "TF context 에 실제 proprio 가 들어간다" 로 더 약하게 언급했다.
  - latent 공간 오차(예측 latent 와 실제 프레임 k latent 의 거리)를 재지 않았다(중요-1).
  - (b) 재학습 OL 이 step 2 에서 TF 보다 높다(0.916 대 0.909). 정의상 TF 가 유리한데 반대이므로 step 별 비교 잡음이 0.01 수준일 수 있다(사소, 추정).
  - **사후 탐색의 자유도** (중요-6): results.json 이 8.7 MB 이고 사전에 정한 주 수치가 없다. log 가 step 1/6/12 와 일부 항목만 골랐고 그 근거가 적혀 있지 않다. 그림이 되는 곡선(TF 대 OL)만 인용되어 "누적 때문" 이야기로 굳을 위험.
  - E 는 002 셀의 재집계라 새 정보가 아니며 독립 재현으로 인용하지 말 것(사소).
  - `requested_ref: master` 는 브랜치라 시점이 고정되지 않으나 기록된 HEAD 가 있어 실해는 적다(중요-5).
  - 재시도 예산: smoke 계열 실패가 같은 결정적 설정 오류로 3/3 이었고(3절), `run_with_retries`(`base.py:231-248`)가 결정적 오류도 3회 재시도하는 구조였다(현재는 사전 점검으로 보완).
- 두 명만:
  - prior, skeptic: 학습된 predictor 가 persistence 보다 낮다(5.2절 2행).
  - stats, skeptic: probe seed 는 반복이 아니다.

---

## 6. 한계와 위험

- **지위의 한계.** 사후 탐색이고 판정이 없다. 수치는 기술일 뿐 가설 검증이나 확증 근거가 아니다(세 분석가 일치). 안전한 문장은 skeptic 이 제안한 "TF 와 OL 의 전이/재학습 R² 차이는 step 에 따라 커졌다(값)" 와 "persistence 가 모든 step 에서 rollout 과 TF 보다 높았다(값)" 수준이다(skeptic 6절). 이는 skeptic 의 권고이고 prior 와 stats 가 같은 문장 범위를 직접 지지한다고 쓴 것은 아니다.
- **질문 (1)-(4) 에 답했는가.** 이 데이터로 질문 4(누적 대 1-step)와 질문 1(정보 소실 대 전이 실패)에 확정적으로 답할 수 없다는 쪽(skeptic)과, 방향성 단서는 있다는 쪽(prior, stats, 조건부)이 갈린다(5.2절). 질문 2(특정 크기로 몰림)는 기울기 압축과 절편 증거가 있으나 기계적 증거는 아니라고 stats 가 한정한다. 질문 3(크기 특이성)은 D 의 대조가 맞춰져 있지 않아 세 분석가 모두 약한 단서로 본다.
- **비교 기준 문제.** 인코더 천장이 움직이고(0.894 -> 0.820), persistence 가 상한이 아니며, untrained 기준선이 퇴화했다. 따라서 어떤 기준 대비 손실량도 "정보 소실량" 으로 읽으면 안 된다(skeptic 중요-3, 4).
- **TF 의 설계 한계.** `num_hist=1` 이라 context 가 프레임 한 장이고 라벨이 시간 불변이라 TF 는 복사만으로도 높다. OL 과 TF 는 입력 분포, 되먹임 횟수, proprio 되먹임이 함께 다르다(README 168-169행에도 인정; skeptic).
- **교란.** 조건 (a), (b) 는 학습 데이터가 다르다(stats). 재학습 probe 의 학습 행은 조건별로 in-sample 정도가 다르다(skeptic). 둘 다 (a)-(b) 차이의 해석을 제한한다.
- **통계.** 독립 단위 학습 seed 3개(df=2). 평가 episode 는 레벨당 100개로 고정이며 다른 task seed 나 데이터로의 일반화는 말해 주지 않는다(stats 4절). 다중 비교 보정 없음.
- **재현성/절차 위험.**
  - `git_status_dirty: true`. 원인이 로그 폴더 생성만인지(skeptic, 코드로 확인했으나 Colab 상태 미확인) 코드 수정도 있었는지는 기록으로 구분되지 않는다(prior, skeptic). 해시 대조 기록 없음.
  - 그림 7장과 중간 산출물(`transfer_pred.npz`, `pooled_tokens.npy`, `extract/*`)이 Drive 에만 있다(log, skeptic). 저장소만으로는 A(per-episode npz 있음)와 E 밖의 재계산이 불가능하다. 이 때문에 stats 도 B untrained 재학습과 C 한계 영향을 재계산하지 못했다.
  - 실행 로그(`logs/`)가 저장소에 없어 smoke 실패, `rebuild_aux` 자기 점검값, selftest 통과 여부를 1차 기록으로 확인할 수 없다(skeptic).
  - README 가 실행 후 갱신되지 않았다(문서 머리말). results.json 의 `snapshot_sha256` 필드 의미가 불분명하다(prior).
  - conda 가 아닌 venv(Colab)에서 실행(`rj:` 25-28행). CLAUDE.md "Conda 환경" 규칙과 다른 점은 004, 009 보고서에도 기록된 사항이다.
  - results.json 의 sha256 은 리포터가 계산하지 못했다(미확인). log 의 a92d11a8... 만 확인했다.
- **리뷰 범위의 한계.** prior 는 results.json 의 극히 일부만 읽었다(A 레벨별 편향, D 전 속성, E, a_minus_b 미독). stats 는 저장된 per-episode npz 로 재계산했으나 재추출 latent 는 없어 일부를 재계산하지 못했다. skeptic 은 코드를 실행하지 못했고 results.json 중 F, B, C seed_summary, reproduction, encoder_reference, D 일부만 읽었다. **리포터는 results.json 의 몇 개 블록만 열었고 코드, npz, 로그는 열지 않았다.** 보고서의 수치 대부분은 log 전사와 분석가 인용에 의존한다.
- **미확인 목록**: dirty 의 원인; 두 해시(`config_sha256`, `snapshot_sha256`)와 01489ad 파일의 일치; results.json sha256; 학습 안 한 predictor 의 재학습 probe 값; proprio 표류의 크기; 레벨별 편향 배열의 정의; D 와 E 의 개별 수치; 그림 7장의 내용; 수정 전 사용자 보고/승인 여부(smoke 3회 실패); prior 의 문헌 인용 중 Bengio 2015, Venkatraman 2015 이외 전부.

### 정정 및 표시만 하는 불일치 (고치지 않음)

1. **log.md 와 분석가 수치의 반올림 차이.** (b) TF 재학습 step 12 는 log 와 prior 가 0.805, stats 가 0.806. (a) OL 재학습 step 12 는 log 와 prior 가 0.217, stats 가 0.218. 원 json 값을 리포터가 열지 않아 어느 쪽이 정확한 반올림인지 미확인. 이 보고서 표에는 log/prior 값을 썼다.
2. **log.md 항목의 "dirty 이유 미확인" 대 skeptic 의 "구조적으로 항상 true".** log 는 "무엇이 dirty 였는지 미확인" 이라 적었고 skeptic 은 코드 경로로 설명이 된다고 본다. 두 기록은 모순이 아니라 확인 수준의 차이다. 리포터는 skeptic 의 코드 인용을 열지 않았다.
3. **README 의 낡은 상태 문구**(문서 머리말). 수정하지 않았다.
4. **CHANGES.md "smoke(셀 9)" 대 log "첫 extract 시도"** (3절).
5. **prior 의 "SG-JEPA(arXiv 2609.10464)" 등 002 리뷰에서 가져온 인용**은 원문 미확인이며 이 보고서에서 근거로 쓰지 않았다.

---

## 7. 다음 단계 후보 (제안만, 사전 등록 값은 바꾸지 않는다)

모두 새 사전 등록을 전제로 하며 006 의 지위나 002 판정을 바꾸자는 제안이 아니다. 진행 여부와 순서는 사람 결정이다.

**skeptic 의 추가 실험 3개 (원문 요약)**
1. **proprio 재설정 open-loop + latent 오차 + 1-step persistence** (skeptic 5절 1번, 비용 대비 효과가 가장 크다고 평가): OL 에서 매 step proprio 부분을 실제 인코딩 상수로 바꾼 rollout 을 추가하고, TF/OL/재설정-OL 의 pooled latent 와 실제 프레임 k pooled latent 사이의 거리를 step 별로 보고한다. 실제 프레임 k-1 latent 에 전이/재학습 probe 를 적용해 라벨 k 로 평가한 "1-step persistence" 를 TF 옆에 둔다. 추가 GPU 는 extract 수준(run 당 약 4.5분, `elapsed_s` 264-286 s)이라 skeptic 이 추정(실측 없음).
2. **in-sample 효과 통제** (5절 2번): world model 이 보지 않은 episode(각 `_train` split 의 301번째 이후, 또는 `_test` 의 101번째 이후, 또는 0.1 validation episode)로 C/F 의 재학습 probe 를 다시 학습해 현재 값과 비교한다. (a)-(b) 차이가 유지되는지가 핵심.
3. **공정한 하한과 코드 동일성 확인** (5절 3번): 학습 행의 untrained latent 도 추출해 재학습 probe R² 를 보고한다. 같은 실행에서 01489ad 의 파일로 `snapshot_sha256` 과 `config_sha256` 을 다시 계산해 대조한다. `logs/` 를 `.gitignore` 에 넣거나 dirty 판정을 추적 파일로 한정(`git status --porcelain --untracked-files=no`)한다(CPU 작업).

**prior 의 제안 (추정, 가설 확정 아님)**
4. TF 용 1 step 지연 persistence, 학습 안 한 predictor 의 재학습 probe, 무작위 라벨 통제(prior 4절 1, 2번). skeptic 의 1, 3과 겹친다.
5. G1: 다단계(롤아웃) 학습 손실이나 scheduled sampling 류를 적용한 predictor 에서 같은 F 를 재측정하면 OL 이 TF 쪽으로 붙는다는 예측. 기각 조건은 사전에 정해야 한다(prior 6절). 이 팀의 predictor 가 다단계 학습 손실을 쓰는지는 prior 가 확인하지 못했다(미확인).
6. G2: ind 외 단일 크기들로 학습한 predictor 간 기울기 비교, 또는 크기 방향 소거/주입 개입(002/009 의 개입 설계 재사용)(prior 6절).
7. G3: 잔차 경로 통과 대 predictor 사용의 분리(TF 항등 기준선 + 재학습 probe 통제 + amnesic probing 결합; Elazar 2021 은 이번 세션 미확인)(prior 6절).

**stats 의 보고 방식 제안 (실험이 아닌 정리)**
8. 효과 크기를 d 가 아닌 R² 차의 원 단위와 CI 로, 천장은 CI 없이, persistence 의 시간 불변 구조를 명시, untrained 전이 R² 는 "척도 비교 불가", `cum_action` step 1 값은 평균에서 제외(stats 5절 1-5번).

**저비용 정리**
9. 그림 7장을 저장소에 가져올지, 실행 로그와 attempts 기록을 보관할지. 반입 시 그림이 results.json 의 어느 수치를 보여 주는지(skeptic 중요-6 의 선택 문제)를 함께 정할 필요(리포터 정리).
10. README 상태 문구 갱신(실험자 몫). skeptic 은 README 에 중요-2(in-sample probe 학습 행)를 한계로 추가하라고 한다(skeptic 6절 후속 제안).

**009 와의 연결 (리포터 정리, 분석가 합의 아님)**
11. reports/009 7절 7번은 006 분석 F 를 "009 의 어느 결과도 예측하지 않는다" 고 정리했고, F 에서 TF 의 step 별 R² 가 안정적이고 open-loop 만 감소하면 시간 축 누적 가설과 일치한다는 사전 서술을 인용했다. 006 의 실제 결과는 (b) TF 가 0.857 -> 0.788(`rj` 대조 0.8572 -> 0.7882)로 완만히 내려가고 open-loop 는 0.518 까지 내려간 형태이며, (a) 는 TF 도 0.582 까지 내려간다. 이 사전 서술은 "둘 다 감소하면 매 step 의 1-step 손실로 본다" 도 함께 가진다. 이 서술을 적용할지는 skeptic 중요-1(TF 가 복사와 분리되지 않음)과 함께 사람이 정할 사항이다. 009 리뷰 3건은 006 을 논평하지 않았고 이 006 리뷰 3건도 009 를 논평하지 않았다.

---

## 8. 사람이 결정해야 할 사항

1. 인용 범위: 006 을 "기술적 탐색(TF 와 OL 의 R² 차이가 step 에 따라 커졌음, persistence 가 TF 보다 높음)" 으로 한정할지, "되먹임 누적" 해석(prior, stats 조건부)을 보고서/논문에 쓸지, 쓴다면 skeptic 의 이의(중요-1)를 함께 밝힐지, 그리고 (a)-(b) 차이를 어디까지 쓸지.
2. dirty/재현/기록 처리: `git_status_dirty` 를 해시 대조 전까지 "미확인" 으로 둘지, 01489ad 에서 `snapshot_sha256`, `config_sha256` 을 다시 계산해 대조할지 또는 clean 재실행할지, 그림 7장·로그 반입 여부, smoke 3회 실패 후 수정에 대한 승인 기록 보완, README 낡은 문구 갱신.
3. 후속 실험: skeptic 3종(특히 1번 proprio 재설정 + latent 오차 + 1-step persistence, 2번 in-sample 통제)과 prior G1(다단계 학습) 중 무엇을 어떤 순서로 사전 등록할지, GPU 승인 여부.
