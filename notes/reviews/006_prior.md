# 006_size_readout_reanalysis 리뷰 (선행연구 관점)

작성: analyst-prior, 2026-11-10. 다른 분석가의 006 리뷰는 읽지 않았다.

## 0. 읽은 것과 확인 수준
- 읽음: experiments/006_size_readout_reanalysis/README.md, config.yaml, CHANGES.md, results/results.json (8.7 MB, 27.7만 줄; **전부 읽지 않았다.** 아래 표시한 블록만 줄 번호로 읽음), notes/hypotheses.md 후보 J, notes/log.md 006 항목. 이전 내 리뷰 002-005_prior 는 문헌 출처 재사용용으로만 참조.
- 안 읽음: results/parts/*.json, npz 파일, 소스 코드(src/exp006/*), 그림(repo 에 없음). 레벨별 편향(A per_level_bias)은 배열이 어느 step/조건인지 확정하지 못해 인용하지 않는다. D 는 rollout R² 만 읽었고 같은 속성의 인코더 천장 값은 읽지 않았다.
- 문헌: 웹 검색 요약 수준으로 확인한 것은 Bengio et al. 2015 와 Venkatraman et al. 2015 두 건뿐이다. 나머지는 이전 리뷰에서 가져온 것이며 확인 수준을 같이 적는다. 본문 정독은 하나도 없다.
- 이 실험은 지위가 "사후 탐색, 임계값 없음"이다(config.yaml `status: exploratory_post_hoc`, results.json `interpretation: null`). 아래 해석은 모두 내 추정이며 확증이 아니다.

## 1. 핵심 수치 (모두 results/results.json 의 F.seed_summary 와 B, 시드 3개 평균, 역할 `unseen`, step 1 -> step 12)
경로: F.seed_summary.{multi_60_ind_160, single_ind}["transfer|open_loop|r2|unseen"] 등 (줄 208688, 203 부근, 243106, 237370, 220160, 225896, 254578, 260314), B.ceiling_encoder (줄 107296), B.persistence (줄 107590).

| 조건 | 판독기 | open-loop (OL) | teacher forcing (TF) |
|---|---|---|---|
| (b) multi_60_ind_160 | 전이 probe | 0.857 -> 0.518 | 0.857 -> 0.788 |
| (b) | 재학습 probe | 0.913 -> 0.613 | 0.913 -> 0.805 |
| (a) single_ind | 전이 probe | 0.686 -> 0.096 | 0.686 -> 0.582 |
| (a) | 재학습 probe | 0.918 -> 0.217 | 0.918 -> 0.795 |

- 인코더 천장(같은 전이 probe, 프레임 t+k 인코더 토큰): 0.894 -> 0.820 (B.ceiling_encoder.r2.unseen). persistence(프레임 0 토큰 복사): 모든 step 에서 0.8936 (B.persistence.r2.unseen). 이 둘은 조건에 무관한 인코더 값이다.
- 전이 probe 기울기(episode OLS, unseen; F.seed_summary `slope_episode|unseen`): OL (b) 0.705 -> 0.451, (a) 0.454 -> 0.065. TF (b) 0.705 -> 0.661, (a) 0.454 -> 0.374.
- 학습 안 한 predictor(B.seed_summary, (b) 의 pred_only, 줄 121102): R² unseen 이 step 1 에서 -23.3, step 12 에서 -55.2.
- 재현 점검(results.json `reproduction.summary`, 줄 1009): rollout R² 와 002 results.json 의 차이는 최대 1.46e-4, 평균 2.3e-5 (n=144). 인코더 probe 는 최대 5.8e-15. 즉 L4 에서 재계산한 latent 는 002 의 저장값을 R² 4자리 수준까지 재현했다. 이 정도면 B(untrained)/C/D/F 가 재추출 latent 를 쓰는 데 문제는 없다고 본다(허용오차 판정은 실험이 하지 않았으므로 이것은 내 판단).
- 내가 계산한 파생값(위 표의 산술, results.json 에 없음): step 12 에서 천장 대비 OL 손실 (b) 0.820-0.518 = 0.302, (a) 0.820-0.096 = 0.724. 천장 대비 TF 손실 (b) 0.820-0.788 = 0.032, (a) 0.820-0.582 = 0.238. 단순 비율로 보면 OL 손실 중 TF 로 설명되지 않는 몫은 (b) 약 89%, (a) 약 67%. 시드 3개(SD 는 results.json 에 있음, TF (b) step 12 의 SD 0.0135)라 이 비율의 불확실성은 크다. 추정.

## 2. 선행연구와의 정합

### 2.1 누적 오차(노출 편향) 관점: 결과와 방향이 일치한다
- Bengio, Vinyals, Jaitly, Shazeer, "Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks", NIPS 2015, https://arxiv.org/abs/1506.03099 [확인-초록 수준]: 학습은 정답 이전 토큰으로 조건화하고 추론은 모델 자신의 출력에 의존해 오류가 빠르게 쌓인다는 문제 설정(노출 편향).
- Venkatraman, Hebert, Bagnell, "Improving Multi-Step Prediction of Learned Time Series Models", AAAI 2015, https://ojs.aaai.org/index.php/AAAI/article/view/9590 [확인-요약 수준]: 1-step 오차를 최소화한 모델을 자기 출력에 반복 적용하면 오차가 쌓이고 입력 분포가 학습 분포에서 벗어난다. DaD(Data as Demonstrator) 로 완화.
- 연결(추정): 006 의 F 는 이 문헌이 말하는 두 조건을 정확히 분리한 측정이다. TF step 12 가 천장에 가까운 (b) 0.788 대 0.820, OL 은 0.518 이다. 즉 (b) 의 rollout 하락은 "매 step 의 1-step 정보 소실"보다 "자기 출력 되먹임에 따른 누적"과 합치한다. 이 결과 자체는 새롭지 않고 고전 문제의 한 사례다. 신규성은 "크기라는 정적 속성이 되먹임에서 줄어든다"는 판독 관점에 있다.
- 다만 (a) 는 방향은 같지만 TF 에서도 큰 손실이 남는다(step 12 에서 0.582 대 천장 0.820, step 1 에서 이미 0.686 대 0.894). 누적만으로 설명되지 않는다. 아래 2.3 참고.

### 2.2 이 실험 설정에서 TF 가 "쉬운 시험"일 수 있다는 점 (이론적 지적, 추정)
- num_hist = 1 이고 크기 라벨은 episode 내 상수다. TF 는 매 step 실제 프레임 k-1 의 latent 를 받으므로 크기 정보가 항상 입력에 완전히 들어 있다. predictor 가 입력을 거의 그대로 통과(항등에 가까움)시키기만 해도 크기 판독은 유지된다. persistence R² 0.8936 이 TF step 12 의 0.788 (b) 보다 높다는 사실(둘 다 results.json)은, TF predictor 가 자기 입력(프레임 k-1 의 인코더 토큰)보다 크기 판독이 나쁜 latent 를 낸다는 뜻이다. 한 step 짜리 사상조차 크기 판독을 완전히 보존하지 않는다. 이는 잔차 연결이 있으니 보존되기 쉽다는 002 리뷰의 구조적 주장(Elhage et al. 2021 로 기억, 미확인)과 정합하지만, 완전 보존은 아니다.
- 따라서 "TF 에서 손실이 작다 = 정보를 안다"가 아니라 "입력에 이미 있는 정보를 크게 안 깎는다" 정도로만 읽어야 한다. 크기를 능동적으로 보존/추론한다는 증거로 쓰면 안 된다.

### 2.3 (a) single_ind: 수축과 분포 밖 판독, 전이 대 재학습
- (a) 의 predictor 는 ind 만 학습했다. 전이 probe 기울기가 step 1 에서 이미 0.454 이고 OL step 12 에서 0.065(거의 상수 예측)다. 003/005 리뷰가 인용한 분포 밖 상수 회귀 보고, Kang et al. 2024 "Deep Neural Networks Tend To Extrapolate Predictably", ICLR 2024, https://arxiv.org/abs/2310.00873 [확인-요약, 이전 리뷰]와 방향이 같다. 그러나 그쪽은 단발 예측이고 이쪽은 선형 probe 에 의한 파생 판독이라 같은 기제라는 증거는 아니다(추정).
- 재학습 probe 의 TF 값이 (a) 에서 step 12 까지 0.795 로 유지되는 반면 전이 probe 는 0.582 다. 즉 (a) 의 TF latent 에는 크기 정보가 선형으로 남아 있지만 인코더 토큰으로 학습한 probe 의 방향으로는 덜 읽힌다. 004 리뷰의 "fit=new 로 읽히지만 exp1 probe 로 안 읽힌다"(logit lens 대 tuned lens 구도; Belrose et al. 2023 tuned lens 는 미확인)와 같은 패턴이다. 반면 (a) OL 에서는 재학습 probe 도 0.217 로 낮아 이 경우는 판독기 전이만의 문제가 아니라 실제 선형 판독 가능 정보가 줄었다고 볼 여지가 있다(추정). (b) OL 에서는 재학습 0.613 대 전이 0.518 로 둘의 차이가 약 0.095 다.
- 주의: 재학습 probe 는 학습 행 900개를 같은 종류 latent 의 해당 step 에서 적합한다. 이 probe 는 크기 이외의 상관 신호(예: 마스크 면적, 단서)를 쓸 수 있어 "정보가 남아 있다"의 상한이다. 004 리뷰의 Hewitt & Liang 2019 (https://arxiv.org/abs/1909.03368 [확인-요약]) 선택도 논지(통제 과제 없이 높은 probe 정확도를 표현 정보로 단정 못 함)가 여기에도 적용된다. 재학습 probe 의 통제(무작위 라벨, 학습 안 한 predictor 의 재학습 값)는 이 결과에 없다.

### 2.4 학습 안 한 predictor 대조의 가치가 낮다
- 전이 probe 를 학습 안 한 predictor 의 출력에 적용한 R² 가 -23 ~ -55 로 극단적이다(B.seed_summary). 이는 크기 정보가 없다는 것보다 출력 스케일/방향이 probe 기저와 크게 달라 R² 가 폭주한다는 신호일 가능성이 크다(추정). 표준화 ridge 의 전이는 기저가 어긋나면 R² 가 의미를 잃는다. 이 기준선은 "학습이 정보를 더한다"를 보이지 못한다. 재학습 probe 를 학습 안 한 predictor 에도 적용한 값(C 와 동형)이 있는지는 내가 읽은 범위에서 **미확인**이다. 있으면 그쪽이 의미 있는 대조다.

## 3. 기존 문헌/내부 결과와의 일치 여부 (요약)
- 일치: (i) 노출 편향/누적 오차 보고 방향(2.1). (ii) 002 리뷰가 적은 "SG-JEPA(arXiv 2609.10464, 원문 미확인)의 DINO-WM 오차가 horizon 에 따라 누적(Fig 4a)"와 방향이 같다. 단 SG-JEPA 의 DINO-WM 은 원 구현과 달라 직접 비교 불가(002_prior). (iii) 002 의 (a) 대 (b): 크기 분산 없이 학습한 (a) 가 훨씬 나쁘다. 006 은 이 차이가 OL 에서 커지는 것(step 12 에서 0.096 대 0.518)을 재확인했고 TF 에서도 (a) 가 (b) 보다 낮음(0.582 대 0.788)을 추가했다. 크기 변동을 학습하지 않으면 보존 압력이 없다는 가설(prior.md 가설 3, 추정)과 방향이 같지만, 이 실험은 그 원인을 시험하지 않는다.
- 크게 다른 점: 없음. 002 와 재현 차이가 1.5e-4 이내라 같은 측정을 반복했을 뿐이고, 신규 정보는 F, C, D 이다.
- D(크기 무관 속성): 마스크 중심 x 의 rollout R² unseen 이 (b) 0.843(최고) -> 0.698(step 12), (a) 0.832 -> 0.664 (F 가 아니라 D.seed_summary `mask_centroid_x|r2|unseen`, 줄 143551, 149503). 같은 (a) 에서 크기 R² 는 step 12 에 0.096 이라, (a) 의 붕괴는 위치 정보에 비해 크기에 특이적으로 보인다. (b) 에서는 크기(-0.34)와 위치(-0.15, 최고점 기준)가 다르게 줄었다. 단 D 의 인코더 천장 값을 읽지 않았고 D 의 step 1 값은 낮아(0.50/0.40) 정규화가 같지 않은 비교다. 약한 단서일 뿐이다.

## 4. 빠진 baseline / 빠진 선행연구 지적
1. **TF 용 항등(복사) 기준선**: 프레임 k-1 의 인코더 토큰에 전이 probe 를 적용한 값(1 step 지연 persistence). TF 가 "입력을 얼마나 보존하는가"를 정량화한다. 현재 persistence 는 프레임 0 고정 복사라 TF 의 직접 기준선이 아니다. 인코더 천장 대비로만 읽으면 TF 손실(0.032 등)이 1-step 사상 때문인지 프레임 k 와 k-1 의 인코더 차이 때문인지 분리되지 않는다.
2. **학습 안 한 predictor 의 재학습 probe 값**(2.4) 및 **무작위 라벨 통제**(2.3의 Hewitt & Liang 구도).
3. **되먹임 완화 학습과의 비교 문헌**: scheduled sampling(Bengio 2015), DaD(Venkatraman 2015) 등은 누적 오차를 줄이는 학습 방법이다. 이 팀의 predictor 가 다단계 학습 손실을 쓰는지 여부는 내가 확인하지 못했다(미확인). DINO-WM 이 teacher forcing 으로만 학습하는지는 원문 미독이라 단정하지 않는다(003_prior 에서 DINO-WM 요약만 봄). 누적이 주요 원인이라면 "다단계 학습/노이즈 주입 후 같은 F 측정"이 자연스러운 개입 실험이다.
4. **크기 정보의 비교 가능한 척도**: R² 는 역할 내 분산에 의존한다(unseen 6레벨 대 trained 3레벨). 레벨 수/분산이 다른 역할을 직접 비교하지 말 것. 이 팀 008 리뷰도 같은 척도 문제를 지적했다고 log 에 있으나 내가 확인한 것은 아니다(미확인).
5. 시드 3개의 t 구간은 df=2, 폭이 넓다. (a) 대 (b) 차이는 Welch 와 짝짓기 병기라고 README 에 있으나 a_minus_b 값은 이번에 읽지 않았다.

## 5. 재현성 / 기록상 문제
- results.json `git.dirty: true`, `code_version.git_status_dirty: true`, `git_head` 01489ad574f61c962948ff1ed30118e3bd0dfe4c, `requested_ref: master`. 이 head 는 로컬 git log 상 d6b0366 이전 커밋이다. Colab 에서 clone 한 작업 트리가 더러웠다는 뜻인데, 무엇이 달랐는지는 이 파일들로 알 수 없다(추정: 노트북이 실행 중 만든 untracked 파일이나 __pycache__ 일 가능성. 코드 변경이었을 가능성도 배제 못 함, 미확인). results.json 에는 노트북 스냅샷 해시 필드 `snapshot_sha256` 이 남아 있는데 현 노트북은 스냅샷을 임베드하지 않으므로(README 9절, CHANGES) 이 필드의 의미가 불분명하다. 수치를 논문에 쓰려면 clean 상태의 commit 에서 재실행하거나 git diff 를 남겨야 한다.
- 그림 7장이 repo 에 없다(log 006 항목: Drive exp006_work/figures). 이 리뷰는 그림을 보지 못했다. 수치 인용은 results.json 으로만 했다.
- 재현 점검이 002 대비 1.5e-4 이내인 것은 코드 경로가 같다는 좋은 증거이지만, dirty 문제와 별개로 GPU 종류가 다를 때(002 학습 GPU 가 시드마다 L4/A100 혼재라고 log 가 적음) 같다는 점은 결과 신뢰에 긍정적이다.
- 사후 탐색이므로 판정 표현은 쓰면 안 된다. 위 수치를 "가설 검증"으로 인용하지 말 것.

## 6. 연구 공백과 후보 가설 (이 팀이 검증해 볼 만한 것, 확정 아님)
- G1: (b) 의 rollout 크기 R² 하락은 대부분 되먹임 누적이다. 다단계(롤아웃) 학습 손실이나 scheduled sampling 류를 적용한 predictor 에서 같은 F 를 재측정하면 OL 이 TF 쪽으로 붙는다. 예측: OL step 12 가 (b) 0.52 에서 TF 수준 0.79 쪽으로 이동. 기각 조건은 사전에 정해야 한다.
- G2: (a) 의 손실은 누적 이전에 1-step 에서 시작된다(step 1 전이 R² 0.686 대 천장 0.894). 크기 변동을 본 적 없는 predictor 는 분포 밖 입력에서 크기 방향을 수축한다. 시험: ind 외 단일 크기들로 학습한 predictor 간 기울기 비교, 또는 크기 방향 소거/주입 개입(002/009 의 개입 설계 재사용).
- G3: 크기 정보 보존이 predictor 의 사용인지 잔차 경로의 구조적 통과인지: TF 항등 기준선(4-1)과 재학습 probe 의 통제를 더해 분리. 인과 개입(amnesic probing, Elazar et al. 2021 [이번 세션 미확인])과 결합.
- 공백: 정적 물리 파라미터(크기)가 잠재 rollout 에서 보존되는지를 다룬 선행연구를 이번 검색에서 찾지 못했다(미확인; 검색 범위가 좁았다).

## 7. 확신도: 중간
- 이유(높일 수 있는 점): 인용한 모든 수치는 results.json 줄에서 직접 읽었고, 재현 점검이 1.5e-4 이내여서 측정 신뢰도가 높다. TF 대 OL 의 방향성은 4가지 조합 모두에서 같다.
- 이유(낮추는 점): results.json 의 극히 일부만 읽었다(A 의 레벨별 편향, D 전 속성, E, a_minus_b 미독). 문헌은 두 건만 웹 요약으로 확인했고 본문 정독이 없으며, 정적 속성 보존에 대한 직접 선행연구는 못 찾았다. 시드 3개, dirty git, 그림 부재. 파생 비율(89%, 67%)은 내 산술이다.

## 8. 결론 (짧게)
- 006 의 F 는 (b) 에서 rollout 크기 R² 하락이 매 step 1-step 손실보다 자기 출력 되먹임 누적과 합치함을 보인다(unseen R² step 12: OL 0.518, TF 0.788, 천장 0.820). 이는 노출 편향/누적 오차 문헌(Bengio 2015, Venkatraman 2015)과 방향이 같다. 새로운 것은 아니며 정적 크기 속성 판독에 적용한 사례다.
- (a) 는 TF 에서도 손실이 남고(0.582, step 1 부터 0.686) OL 재학습 값도 0.217 로 낮아 누적만으로 설명되지 않는다. 크기 변동을 학습하지 않은 효과와 일관되나 이 실험이 원인을 시험하지는 않는다.
- TF 는 입력에 크기가 이미 있어 쉬운 시험이고 persistence(0.894)가 TF(0.788)보다 높다는 점을 같이 써야 한다. 빠진 baseline: TF 항등 기준선, 학습 안 한 predictor 의 재학습 probe, 무작위 라벨 통제. git dirty 와 그림 부재를 해소하기 전에는 논문 수치로 확정하지 말 것.
