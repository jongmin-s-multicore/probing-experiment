# 006_size_readout_reanalysis 통계·데이터 리뷰 (analyst-stats)

지위: 006 은 사후 탐색이며 성공 기준·임계값·pass/fail 이 없다(hypotheses.md 후보 J, config.yaml `status: exploratory_post_hoc`, results.json `interpretation: null`). 따라서 "기준 판정과 results.json 일치 여부"는 해당 없음이고, 대신 results.json 수치가 저장된 per-episode 예측에서 재현되는지와 효과 크기·시드 변동의 신뢰성을 점검했다. 다른 분석가 파일은 읽지 않았다.

재계산 코드: `/tmp/claude-1000/-home-jaekyungkim-mylab/79bf656b-3cce-43ec-a304-3838b415cc8a/scratchpad/recalc.py` (conda lab07). 입력은 `experiments/006_size_readout_reanalysis/results.json`, `results/A_per_episode_stored.npz`, `A_per_episode_reproduced.npz`, `F_per_episode_mean_pred.npz`. 실험 폴더는 수정하지 않았다. scipy 가 환경에 없어 t 임계값은 results.json 의 4.302653(df=2)을 썼고 p 값은 계산하지 않았다(탐색이라 불필요).

## 1. 수치 일치 확인 (재계산)
- E per_run R²(`results.json` E.per_run) 를 `A_per_episode_reproduced.npz` 에서 R²=1-SSE/SST(역할 = unseen 6레벨 / trained a060,ind,a160) 로 재계산: 12 step x 2 역할 x 6 run x {encoder, rollout} 최대 절대차 1.46e-4 (rollout 에서만 발생; encoder 는 ~1e-14). 저장된 002 predmean(`A_per_episode_stored.npz`)과 재현 rollout 의 R² 차도 최대 1.46e-4. 이는 results.json `reproduction.summary` (rollout max 1.459e-4, mean 2.33e-5, n=144) 와 일치한다.
- 시드 단위 평균/SD/t-CI(`E.seed_summary`): 내 재계산과 평균 최대차 3.7e-5, CI 반폭 최대차 6.6e-5. 일치.
- 재현 오차(1.5e-4)는 관찰 효과(수십 %p)에 비해 3 자릿수 작다. B untrained, C, D, F 가 재추출 latent 에 의존해도 재현성 문제는 작다. 단 이는 R² 에 대한 것이고, 예측값 최대차는 2.2e-3 (`reproduction.summary.rollout_vs_results_json.max_abs_prediction_diff`).

## 2. 핵심 수치와 시드 변동 (n=3 학습 시드, unseen 역할, 전이 probe)
| 조건 | step1 R² | step12 R² (시드별) | SD(ddof1) | 95% t-CI (df=2) |
|---|---|---|---|---|
| (a) single_ind | 0.686 | 0.082, 0.114, 0.091 → 평균 0.096 | 0.0168 | [0.054, 0.138] |
| (b) multi_60_ind_160 | 0.857 | 0.529, 0.525, 0.500 → 평균 0.518 | 0.0159 | [0.479, 0.557] |
| 인코더 천장 | 0.894 → 0.820 | 0.820 (3 시드 동일) | 0 | 해당 없음 |

출처: `results.json` E.seed_summary, 위 재계산. 인코더 천장은 동결 DINO 라 학습 시드·조건과 무관해 SD=0 이다(시드 변동 없는 값에 CI 를 붙이면 안 된다; 천장의 불확실성은 episode 샘플링뿐).
- (a)-(b) step12 rollout R² 차: 평균 -0.422, Welch SE 0.0133, t=-31.7; JSON Welch 95% CI [-0.459, -0.385], 짝지은 CI [-0.476, -0.368] (`E.a_minus_b.values["r2|rollout|unseen"]`). 표준화 효과 크기 Cohen d 약 -26 (SD 가 매우 작아 의미가 약한 숫자이며 n=3 에서 d 추정은 매우 불안정, 추정). CI 가 0 과 크게 떨어져 시드 운으로 설명하기 어렵다. 단 n=3 이라 SD 자체가 불확실하며(df=2 에서 SD 의 신뢰구간은 대략 0.5배~6배), 방향과 큰 규모(0.4 근방)는 신뢰하되 정밀한 폭은 신뢰하지 않는다.
- 변동의 두 층을 구별해야 한다: (i) 학습 시드 간(위 SD, 평가 episode 고정), (ii) 평가 episode 샘플링(bootstrap CI, 학습 시드 변동 미반영, `config.analysis`/B.definition.ci). 한 시드의 평가 episode 는 레벨당 100개로 고정이며 같은 episode 를 6개 run 이 공유한다.
- probe 시드 5개는 선형 ridge 에서 alpha 선택에만 영향(F.encoder_reference `probe_seed_spread_max` 1.1e-16)이라 독립 반복이 아니다. n 으로 세면 안 된다.

## 3. 분석별 점검
**A (레벨별 예측 평균/기울기).** 3 시드 평균 예측(`A_per_episode_reproduced.npz` 재계산), 전 9 레벨에 대한 episode OLS 기울기(참값 1 이면 보존): (a) step1 0.463 → step6 0.090 → step12 0.058, 레벨 평균은 step12 에 -0.22~-0.03 범위로 압축(참값 -1.35~0.91). (b) step1 0.721 → step6 0.619 → step12 0.469, 레벨 평균 -0.35~0.61. 시드별 step12 기울기(unseen 만): (a) 0.055, 0.077, 0.062 / (b) 0.395, 0.489, 0.471. 즉 하락은 R² 감소이면서 기울기 압축(분산 수축)이며, 한 방향으로 몰림(절편 (a) -0.11, (b) +0.18)도 있다. 시드 간 일관성은 좋다. 주의: 기울기 1 미만 + 절편은 회귀 희석과 레벨 평균 회귀에서 흔한 형태라 "특정 크기로 몰림" 의 기계적 증거는 아니다(추정). 외삽 레벨(a026, a248) 쪽 압축은 외삽 R² 가 mask baseline 에 가까운 002 결과와 함께 봐야 한다.

**B (기준선).** persistence R² 는 모든 step 에서 0.894 로 상수(`B.persistence.r2.unseen`, bootstrap CI [0.890, 0.897]). 이유는 라벨(log 명목 면적비)이 episode 안에서 시간 불변이므로 첫 프레임이 전 step 라벨을 그대로 답한다는 구조 때문이다. 따라서 persistence 는 "정보 보존" 대조로는 강하지만 rollout 과 공정한 비교가 아니다(rollout 이 이 정보를 잃은 것은 맞지만 time-invariant 라벨에서는 persistence 가 상한에 가깝다). 학습 안 한 predictor 의 전이 probe R² 는 약 -23 ~ -55 (`B.seed_summary.*.untrained.pred_only.r2|unseen`, SD 약 0.03-0.28)로 사실상 예측 스케일이 probe 분포 밖이라는 뜻이며, "크기 정보가 없다"는 증거로 쓰기 부적절하다(비교 불가한 척도, 추정). C 의 재학습 probe 를 써야 정보 유무를 말할 수 있는데 untrained 에 대해 재학습 결과는 B 에 없는 것으로 보인다(확인 필요).

**C (재학습 probe).** unseen R² step12 (시드 평균 / SD): (a) 전이 0.096 / 0.017 → 재학습 0.217 / 0.040; (b) 전이 0.518 / 0.016 → 재학습 0.613 / 0.046 (`C.seed_summary`). 재학습이 전이보다 높으나 인코더 재학습 천장(step 별 약 0.92)에는 못 미친다. 따라서 하락의 일부는 판독기 전이 불일치, 상당 부분은 latent 자체의 정보 손실로 보이는 숫자 패턴이다(해석은 reporter/타 리뷰 몫, 추정). trained 역할의 재학습 R² 가 step1 에서 1.000 (SD 0)인 것은 3 레벨 분류가 사실상 완전히 되기 때문이며 R² 로는 포화 구간이다. (a) 에서 probe 학습 행의 2/3 가 predictor 가 못 본 크기의 rollout 이라는 한계는 results.json limitations 에 있고, 이 때문에 (a)-(b) 의 재학습 R² 차는 순수한 predictor 정보 차이가 아니다.

**D (크기 외 속성).** all 역할 R² 가 step 1 → 6 → 12 에서 (a) mask_centroid_y 0.898 → 0.135 → 0.422, centroid_x 0.491 → 0.850 → 0.684 로 비단조적이고 (b) 는 0.947 → 0.845 → 0.747 (`D.seed_summary`). cum_action 속성은 step1 에서 R² -5 ~ -45 로 폭발(분산이 거의 0인 누적합 라벨을 SST 로 나눈 결과; 척도 문제이므로 step1 값은 무시해야 함, 추정). 속성별 감쇠 비교는 속성마다 천장이 다르고 (a)는 단일 크기만 학습한 predictor 라 비단조 변동이 커서, "하락이 크기 특이적이다/아니다" 의 결론을 내기에는 속성 수(10)와 시드(3)로 부족하다. (b) 에서 비크기 속성도 step1→12 에 0.1~0.2 하락하므로 하락이 크기에만 있는 것은 아니라는 정도만 말할 수 있다.

**F (teacher forcing 대 open-loop, 핵심 신규 결과).** unseen 전이 R² step12 (시드별): (a) open-loop 0.082, 0.114, 0.091 vs teacher-forced 0.583, 0.585, 0.578 (평균 0.582, SD 0.003); (b) open-loop 0.529, 0.525, 0.500 vs TF 0.793, 0.799, 0.773 (평균 0.788, SD 0.014). TF-OL 차 평균: (a) +0.486 (0.582-0.096), (b) +0.270. step1 은 정의상 동일(`latent_identity_step1_max_abs_diff_all_rows`=0.0). 재학습 probe 에서도 TF 는 step12 에 (a) 0.795, (b) 0.806 로 두 조건이 거의 같고 open-loop 은 0.218 / 0.614. TF 와 OL 모든 시드가 같은 방향이며 3/3 시드에서 TF>OL. a_minus_b 의 TF R²(unseen) step12 차는 -0.206 (Welch CI [-0.238,-0.175]), TF-OL 차의 (a)-(b) 는 +0.216 (CI [0.182, 0.250]). 해석상의 통계적 주의: (1) TF 는 같은 episode, 같은 프레임 라벨을 쓰지만 context 에 실제 proprio 가 들어가므로(limitations) TF-OL 차에 proprio 되먹임 효과가 섞인다; (2) TF 는 step k 의 입력이 실제 프레임 k-1 이라 horizon 이 1 로 고정된 예측이어서, 라벨이 시간 불변인 이 과제에서 "프레임 k-1 정보를 거의 복사"만 해도 높은 점수가 나온다(추정). 따라서 TF 높음 = "1-step 예측 능력 보존"이지 "물리 이해"의 증거가 아니다.

## 4. 우연/시드 운 가능성 평가
- 주요 효과(step12 rollout R² 의 a-b 차 -0.42, TF vs OL 차 +0.27~+0.49)는 시드 SD(0.003-0.05)의 8배 이상이고 6개 run 모두 같은 부호라 시드 운 가능성은 낮다.
- 그러나 독립 단위가 학습 시드 3개(조건당)뿐이라 SD, CI 폭, 효과 크기 수치(d≈-26 등)는 불안정하다. 평가 episode 는 고정(레벨당 100)이라 다른 task seed/데이터에 대한 일반화는 이 실험이 말해 주지 못한다.
- 다중 비교: A-F 에서 12 step x 3 역할 x 수십 지표를 보고하며 보정이 없다. 탐색이므로 문제가 되지 않지만, 이 중 일부를 사후에 골라 주장하면 안 된다. 이 계획 자체가 002 결과·리뷰를 본 뒤 세워졌다(사후).
- 비교 대상 두 조건은 학습 데이터가 다르다(single_ind 대 3개 크기)는 교란이 있다. (a)-(b) 차는 "크기 다양성" 효과로 해석하면 안 되고(학습 시드 3개씩, 학습 스텝·데이터량 교란 가능성 미확인) 관찰 차로만 보고해야 한다.

## 5. 지적 사항 (수정 요청 아님, 실험 폴더 수정 금지)
1. 인코더 천장의 SD=0, CI 폭 0 은 시드 변동이 없기 때문이므로 표/그림에서 CI 로 해석하지 말 것.
2. persistence R² 상수 0.894 는 라벨 시간 불변 구조의 산물임을 보고서에 명시할 것.
3. untrained 전이 probe R² (-23 ~ -55)는 척도 비교 불가로 표기할 것.
4. cum_action step1 의 R² -5 ~ -45 는 분산 0 근처 라벨 문제이며 평균에 쓰지 말 것.
5. 효과 크기를 표준화(d)로 보고하지 말고 R² 차의 원 단위(%p)와 CI 로 보고할 것(n=3).
6. 재현 차이 1.5e-4 는 무시할 만하나, 코드 `git.dirty: true` (results.json `stage_info.git`)이므로 snapshot_sha256 (`2ff30254...`)로 코드 버전을 대조하라.

## 6. 짧은 결론
- results.json 수치는 저장된 per-episode 예측에서 재계산해 일치(최대 R² 차 1.5e-4). 성공 기준이 없으므로 판정은 없다.
- 관찰: step12 rollout R² 는 (a) 0.096 [0.054, 0.138], (b) 0.518 [0.479, 0.557] (n=3, t-CI), 인코더 천장 0.820. 하락은 기울기 압축을 동반한다. teacher forcing 은 같은 step12 에서 (a) 0.582, (b) 0.788 로 회복 → 단일 step 예측 손실보다 open-loop 누적 효과가 크다는 패턴(원인 주장은 약하게: proprio 되먹임 교란, 시간 불변 라벨 구조).
- 방향과 규모는 시드 운으로 설명되기 어렵지만, 정밀 수치(SD, d)는 n=3 이라 불안정하고 사후 탐색이므로 확증 근거로 쓰면 안 된다.

## 7. 확신도
중간. 수치 재현성과 효과 방향은 높음(재계산 일치, 6 run 일관). 반면 시드 n=3(df=2), 두 조건의 학습 데이터 교란, 라벨 시간 불변 구조, 사후 탐색 지위, D·untrained 척도 문제 때문에 해석 수준 주장의 확신은 낮다. 분석 B untrained 재학습 여부와 C 한계 (a) 영향은 직접 재계산하지 못했다(재추출 latent 가 npz 로 저장되지 않음; 저장된 것은 per-episode 예측뿐).
