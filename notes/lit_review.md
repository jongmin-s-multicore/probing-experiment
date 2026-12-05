# 문헌 종합: DINO-WM의 physical attribute 보존(H1) 및 활용(H2)과 구분 검증 방법

- 작성: reporter, 2026-10-30. 실험은 하지 않았다. 가설은 미확정이다.
- 입력: notes/research/analyst-prior.md, analyst-stats.md, analyst-skeptic.md, sources.md
- 표기 규칙
  - (prior), (stats), (skeptic)은 해당 주장을 한 분석가를 뜻한다. 여러 명이 같은 내용을 쓴 경우 함께 적었다.
  - 분석가가 붙인 [추정], [미확인], [검색 요약만], [기억 기반], [읽음], [확인] 표시는 그대로 유지했다.
  - 이 문서의 수치는 모두 분석가 파일에서 옮긴 것이다. reporter는 PDF를 직접 대조하지 못했다(PDF 추출 도구를 쓸 수 없었다). 따라서 모든 논문 수치는 "분석가 전사, reporter 원문 대조 안 함"이다. 둘 이상의 분석가가 같은 값을 적은 경우는 "일치"로 표시했다.
  - 분석가들의 읽은 범위는 본문 위주이며 일부 부록은 읽지 않았다.

---

## 1. 요약

1. 기존 문헌에는 H1(희석)과 H2(보존되나 비활용)를 직접 가르는 실험이 없다. DINO-WM predictor 내부 layer별 probing 선례도 없다. (prior, stats 모두 "미발견/없음"으로 기록. skeptic은 이를 직접 말하진 않았으나 predictor 수준 증거로 VoE 하나만 있다고 적었다.)
2. LeWM Table 1(PushT)의 DINO-WM 행은 위치와 각도를 높게 복원한다. Linear r 0.977~0.997, MLP r 0.995~0.999이다. 세 분석가 모두 이것을 "frozen encoder 출력 단계의 보존은 높게 보고됨"으로 읽었다. 다만 이 행이 어떤 표현(patch 전체, pooled, CLS, predictor 출력)을 probe한 것인지 원문에 불명확하다는 점도 세 명 모두 지적했다.
3. 세 분석가 모두 H1의 "transformer layer"가 frozen DINOv2 encoder인지 학습되는 6층 predictor인지 먼저 정해야 한다고 썼다. 구분 방식의 세부는 서로 다르다(5절).
4. 세 분석가 모두 probing은 "읽을 수 있음"만 보이고 "사용함"은 보이지 않으므로 H2에는 개입 실험이 필요하다고 썼다. 이 점은 외부 문헌(Amnesic probing 등)에 의존하며 그 문헌은 검색 요약 또는 기억 기반이다.
5. 판정 임계값, 시드 수, 해석 틀(예: 어떤 층 비교를 H1의 증거로 볼지)에서 분석가 의견이 갈린다. 합치지 않고 5절에 나란히 적었다.

---

## 2. 관련 논문별 정리

### 2.1 DINO-WM (Zhou, Pan, LeCun, Pinto; ICML 2025; arXiv:2411.04983)
- 구조: frozen DINOv2 patch embedding z_t 위에 학습되는 ViT predictor를 둔다. frame 단위 causal attention을 쓰고 action은 각 patch 벡터에 concat한다. 손실은 teacher forcing 하의 L_pred (prior [읽음], skeptic [확인], DINO-WM Sec 3.1, Eq.1).
- predictor 규모: depth 6, 16 heads, MLP dim 2048, 약 19M parameters (stats, 부록). SG-JEPA가 쓴 DINO-WM 설정은 H=20, 6 layers, 16 heads, MLP 2048, dropout 0.1 (stats).
- planning: CEM으로 MSE(ẑ_T, z_g)를 최소화 (prior). planning은 autoregressive rollout이다 (skeptic, DINO-WM 3.2).
- encoder ablation (DINO-WM Table 2, prior·skeptic 일치): PushT SR에서 DINO patch 0.90, DINO CLS 0.44 등. prior는 저자 해석("patch가 공간 정보를 보존")을 가설 수준으로 기록했다.
- physical attribute probing은 본문에 없다(prior, stats 일치). decoder 복원 지표(LPIPS 등, Table 4)만 있다(prior). decoder 복원은 보존의 증거이긴 하나 미세한 physical attribute 보존의 증거는 아니다(prior).
- 저자 명시 한계: 데이터 커버리지, action label 의존, 계층적 제어 부재. predictor가 무엇을 쓰는지는 분석하지 않았다 (prior).

### 2.2 LeWM / LeWorldModel (Maes et al.; 2026; arXiv:2603.19312)
- 구조: ViT-tiny encoder(약 5M, 192-d 단일 latent) + 6-layer predictor. action은 AdaLN으로 주입 (prior). DINO-WM과 표현 형태가 다르다(프레임당 벡터 1개 대 patch 토큰 다수) (prior, skeptic 일치).
- probing 설정(stats, LeWM Sec 5.1·App F.2): linear와 MLP 둘 다, 지표는 MSE와 Pearson r. 샘플 수, probe hyperparameter, 분할 방식, probe 시드 수는 stats가 "미확인", skeptic이 "내가 읽은 범위에서 적혀 있지 않음"이라고 적었다. 표의 ± 의미도 불명(stats는 샘플 std로 추정 [추정]).
- 선택성 대조군(random-init, shuffled-label)은 표에 없다 (stats [미확인]).
- 수치 (stats 전사, 논문 Table 1, PushT, DINO-WM 행; prior도 r 값 일치):

| 속성 | Linear MSE | Linear r | MLP MSE | MLP r |
|---|---|---|---|---|
| Agent Location | 1.888 ± 0.500 | 0.977 | 0.003 ± 0.022 | 0.999 |
| Block Location | 0.006 ± 0.007 | 0.997 | 0.002 ± 0.003 | 0.999 |
| Block Angle | 0.050 ± 0.101 | 0.979 | 0.009 ± 0.052 | 0.995 |

  비교 행 예: Block Angle Linear r은 PLDM 0.745, LeWM 0.902 (stats, prior 일치). Agent location Linear MSE는 LeWM 0.052, r 0.974 (stats).
- Table 3 (TwoRoom, agent position, stats·skeptic 일치): DINO-WM Linear r 0.824, MLP r 0.999. LeWM과 PLDM은 Linear r 0.996. 즉 DINO-WM은 정보가 있으나 선형으로는 덜 읽힌다 (skeptic).
- Table 4 (OGBench-Cube, DINO-WM 행, stats): Joint Velocity Linear r 0.763, End-Effector Position 0.996, End-Effector Yaw Linear 0.828 / MLP 0.917, Block Quaternion Linear 0.257 / MLP 0.411, Block Yaw Linear 0.176 / MLP 0.304, Overall Linear 0.725 / MLP 0.799. skeptic도 Overall 0.725 / 0.799를 적었고, 같은 표에서 LeWM Overall은 0.477 / 0.584라고 적었다(skeptic만 기재; stats는 LeWM/PLDM 행을 "파일 참조"로 남김). 논문 본문은 "All three methods struggle to recover block orientation"이라 서술한다 (stats 인용).
- Table 5 (PushT 성공률, 학습 시드 3개, stats·skeptic 일치): DINO-WM 92.0 ± 1.63, PLDM 78.0 ± 5.0, LeWM 96.0 ± 2.83.
- 저자 해석(Table 1 캡션): DINO-WM의 강한 probing은 foundation-model 사전학습 덕일 수 있다. 사전학습 규모를 캡션은 "~124M images"로 적었다 (prior, stats, skeptic 일치). skeptic은 DINOv2 원 논문이 LVD-142M으로 알려져 있다고 적었으나 [미확인]이다. 어느 쪽 수치도 reporter가 대조하지 못했다.
- Table 3 캡션 (skeptic [확인]): TwoRoom의 planning gap은 "덜 informative한 표현" 때문이 아니라 dynamics model이나 planning procedure 같은 다른 요인 때문이라고 저자가 해석한다.
- VoE (Fig.14, skeptic [확인]): DINO-WM의 surprise는 TwoRoom과 PushT에서 teleport에 반응하지만 색 변화에도 비슷하게 반응한다. Cube에서는 두 교란 모두 유의한 반응이 없다.
- 그 밖: LeWM의 DINO-WM 비교에서는 proprioception을 제거했다(prior, skeptic 일치). Fig 7에서 end-effector angle 같은 세부는 완전히 보존되지 않는다고 서술(prior).

### 2.3 G-JEPA (Man, Chen, Guo; 2026; arXiv:2610.28483)
- 방법: observed state(S), nuisance invariance(I), predicted state(P) 보조 손실로 physical grounding. 진단이 아니라 개선책이다 (prior, stats 일치). Intro에서 frozen encoder가 task-specific physical structure 학습을 막는다고 DINO-WM 등을 겨냥한다 (prior).
- Table 3 (PushT-Ada / OGBench Cube 성공률 %, stats 전사): 기준 56.90±2.35 / 72.80±2.53, S만 55.73±1.58 / 75.40±1.65, S+I 79.43±0.90 / 76.20±2.57, S+I+P 79.43±1.58 / 78.60±4.12. prior·skeptic도 PushT-Ada의 56.90, 55.73, 79.43을 동일하게 적었다.
- Table 5 (skeptic [확인]): action prior(AD) 추가 시 Cube 72.80에서 100. prior는 PushT-Ada 최종 87.11(AD 포함)을 적었다(prior만 기재).
- 통계 설정 (stats): 주요 설정은 training seed 1개이고 ± 는 planning seed 간 표본 std. skeptic도 training seed 1개로 일치.
- 데이터 분할 (skeptic [확인], G-JEPA p.6): PushT는 window 단위 90/10 분할이고 Cube와 TwoRooms는 episode 단위이다. 누수 위험을 skeptic이 지적했다.
- DINO-WM과 직접 비교하지 않는다 (prior).

### 2.4 SG-JEPA / Semigroup-JEPA (Liu et al.; 2026; arXiv:2609.10464)
- 평가 틀 (prior, stats, skeptic 일치): frozen 표현 위에 MLP probe(2-layer MLP, NMSE)를 학습하고, rollout latent의 probe 오차에서 GT 인코딩 latent의 probe 오차를 뺀 "excess NMSE"(Eq.4)를 정의한다. 세 분석가 모두 이 지표를 차용할 만하다고 봤다.
- probe 프로토콜 (stats, App C.2): LayerNorm → GELU 512 → GELU 256 → linear, dropout 0.05, AdamW lr 1e-3, wd 1e-5, batch 256, 최대 50 epoch.
- 통계 관행 (stats): Fig 5(b) predictor seed 3개와 95% bootstrap CI, Fig 5(c) 2,800 paired OOD episode의 95% simultaneous interval. 일부 sweep은 1 seed.
- DINO-WM baseline은 원 구현과 다르다. frozen DINOv2 encoder + LeWM 방식 action conditioning (prior, skeptic 일치). control에서는 mean-pooled frozen DINOv2 patch를 쓴다 (prior, skeptic 일치).
- 결과 (prior 전사): 2D square에서 DINO-WM 대비 오차 31~48% 감소, 3D Approach Ball에서 약 34% 감소, Arm Catcher SR 9.5% (DINO-WM) 대 23.3% 등. DINO-WM은 horizon이 길어지면 오차가 누적(Fig 4a)한다 (prior). stats는 teacher-forced far-OOD 중력에서 국소 오차 약 32% 감소(논문 서술)라고 적었다.
- encoder 고정 + predictor 교체 설계 (stats, Fig 5, "fresh predictor"): fresh GRU 1.376 대 1.555, fresh Transformer 1.269 대 1.453. 단위와 어느 쪽이 어느 조건인지는 stats 기록에 명시되지 않아 해석 보류.
- 서술 충돌 (skeptic [확인], prior [미확인]으로 인지): p.2에서는 encoder 재학습은 성능 불변이고 predictor 재학습은 성능을 떨어뜨린다고 쓰고 "이득은 GRU predictor가 배운 것과 관련"이라 쓴다. abstract와 p.10에서는 "most of the gain comes from the encoder learning better features"라고 쓴다. 이 논문을 "encoder 대 predictor 분리"의 근거로 인용할 때 주의가 필요하다.
- skeptic [확인]: Fig.5c에서 teacher-forced 차이는 작고 free-rollout 차이는 크다.
- 한계: 합성 MuJoCo 환경, 부록 미확인 (prior).

### 2.5 T2-z (Zhou et al.; 2026; arXiv:2610.22364)
- 관측되지 않는 환경 요인(마찰, 질량 등)을 learnable environment latent로 추정. 백본은 Wan2.2-TI2V-5B 기반 BWM으로 DINO-WM 계열이 아니다 (prior).
- 수치 (prior 전사, Table 1): 평균 physical error 12.86에서 4.80, action success 37.9%에서 74.2%. Friction에서 Standard 32.0% 대 T2-z 72.0%. stats는 Table 1에 DINOv2 Context baseline이 있다고 적었다. PCA 정성 결과(Fig 1b)의 정량 지표는 stats가 [미확인].
- 세 분석가 모두 같은 함의를 뽑았다. 단일 프레임에서 관측 불가능한 속성(마찰, 질량)은 H1/H2와 다른 문제이므로 attribute를 분류해야 한다.

---

## 3. H1·H2에 대한 기존 근거

### 3.1 H1 (희석/소실)
| 구분 | 근거 | 출처 | 한계 |
|---|---|---|---|
| encoder 출력 단계의 보존 | LeWM Table 1의 DINO-WM 행 (2.2절) | prior, stats, skeptic | probe 대상 표현 불명, 시드/CI 없음, 선택성 대조군 없음. stats: 이 표가 predictor 통과 후인지 불명하므로 H1 근거로 쓰면 안 된다. |
| 보존이 약한 속성 | Cube의 회전 계열(Block Yaw, Quaternion)은 DINO-WM도 r이 낮다 (Table 4) | stats, skeptic | stats: "소실"이 아니라 encoder 단계 부재일 가능성 [추정]. |
| predictor 수준 | DINO-WM의 horizon에 따른 오차 증가 (SG-JEPA Fig 4a) | prior | prior: rollout 누적 소실과 일치하나 인과 구분은 안 됨 [추정]. |
| predictor 수준 | VoE에서 DINO-WM이 teleport와 색 변화에 모두 반응 (LeWM Fig.14) | skeptic | skeptic: 물리 특이성이 없음. 기존의 유일한 predictor 수준 증거이나 H1을 가르지는 못함. |
| 이론적 배경 | rank collapse (Dong et al. 2021), layer별 정보 (Skean et al. 2025) | prior | [검색 요약만]. skip connection이 있는 실제 ViT에서는 collapse가 H1의 근거가 되지 않을 것으로 prior가 [추정]. |
| 직접 근거 | DINO-WM predictor 내부 layer별 probing | 없음 | prior, stats가 "문헌에서 미발견/선행 수치 없음". |

### 3.2 H2 (보존되나 비활용)
| 근거 | 출처 | 한계 |
|---|---|---|
| G-JEPA Table 3에서 상태 supervision(S)만 추가 시 PushT-Ada 56.90에서 55.73으로 개선 없음 | prior, stats, skeptic 모두 인용 | stats: training seed 1개, 차이가 1 sd 미만이라 약함. skeptic: nuisance invariance(I) 효과가 섞인 비교. prior: "정보 주입이 곧 활용이 아님"을 시사하나 해석은 [추정]. |
| LeWM Table 3 캡션: planning gap의 원인이 표현이 아니라 dynamics model/planning 쪽 | skeptic [확인] | 저자 해석이며 DINO-WM에 대한 개입 검증은 아님. |
| G-JEPA Table 5: action prior 추가로 Cube 72.80에서 100 | skeptic [확인] | 병목이 world model 표현이 아니라 action 탐색일 수 있다는 간접 근거 (skeptic). |
| SG-JEPA의 encoder-predictor 교체 실험 | prior, stats, skeptic | skeptic: 서술이 충돌하므로 인용 주의. prior: 보존과 활용을 연결해서 보는 입장에 가깝다. |
| 직접 근거 (DINO-WM에서 attribute 개입 검증) | 없음 | prior: "world model이 latent의 attribute 정보를 무시/복사 shortcut" 연구도 이번 검색에서 미발견. |

---

## 4. 검증 방법 후보

세 분석가의 제안을 방법별로 묶었다. 어느 분석가의 제안인지 병기한다.

### 4.1 Probing
- linear와 MLP를 모두 사용한다 (prior, stats, skeptic 일치). 근거: LeWM도 둘 다 사용하고 Block Angle에서 격차가 있다 (prior).
- 대조군/기준선
  - label shuffle 또는 control task의 selectivity (prior, stats, skeptic). Hewitt & Liang 2019는 prior가 [검색 요약만(서지 미확인)], stats가 기억 기반, skeptic이 [미확인]으로 표시했다.
  - random-init predictor/encoder 기준선 (prior, stats, skeptic).
  - 시간 index probe (skeptic), raw 입력/단순 풀링 기준선과 PCA로 차원을 맞춘 probe (stats). skeptic도 PCA k=192 등으로 차원 통일 제안.
  - GT z_{t+1}(encoder 출력)에 같은 probe를 적용한 상한 (prior).
- 분할: episode 단위 (stats, skeptic). prior도 train/val을 episode 단위로 분리하도록 제안.
- 지표: Pearson r 단독을 쓰지 말고 R²와 MSE를 함께 (stats). LeWM Table 1에서 DINO-WM agent location이 Linear MSE 1.888인데 r 0.977인 불일치를 stats와 skeptic이 모두 지적했다. 원인은 둘 다 [추정]이다.
- 교란: 속성 간 상관(agent 위치, block 위치, 시간 index, action)이 높아 probe가 대리 변수를 읽을 수 있다 (stats, skeptic). 입력 pooling 방식이 결론을 좌우한다 (stats, skeptic, prior 일치). skeptic은 pooling을 바꾸면 "정보를 잃는다"는 결론이 인위적으로 만들어질 수 있다고 썼다.
- 다양한 속성 분류: 단일 프레임 관측 가능(위치, 각도) / 시간 창 필요(속도) / 상호작용으로만 드러남(질량, 마찰) (prior, stats, skeptic 일치).

### 4.2 레이어별 분석
- 측정 지점
  - prior: DINOv2 중간 layer에서 최종 layer, predictor 입력(action concat 직후), predictor 각 block, 출력 ẑ_{t+1}.
  - stats: R0(frozen DINOv2 patch, predictor 입력 직전), R_l (l=1..6, predictor 각 layer 출력), R_pred(예측 latent). 현재 y_t 복원은 보존(H1 축), 미래 y_{t+k} 복원은 활용(H2 축)으로 분리.
  - skeptic: GT 인코딩 z_{t+k}, teacher-forced ẑ_{t+1}, open-loop ẑ_{t+k}, predictor 각 layer.
- 레이어 효과 정의
  - stats: ΔR²(l) = R²(R_l) − R²(R0). SG-JEPA식 차감으로 레이어별 소실량 정의.
  - skeptic: 수정된 H1은 excess error(Eq.4 방식)가 무작위 부분공간 또는 외형 속성(색 등)의 excess error 기준선보다 큰지로 판정.
- 보조 지표: effective rank, participation ratio, 토큰 간 cosine similarity (prior, stats). stats는 rank가 물리 정보량 자체가 아니므로 보조지표로만 쓰라고 경고. y-정렬 부분공간 에너지(CCA/PLS) (stats).
- 외부 근거: Zhan et al. 2024(layer별 frozen feature probe)와 Skean et al. 2025는 prior가 [검색 요약만]으로 표시했다.

### 4.3 개입
- 선형 제거 (INLP/LEACE 계열): 입력 또는 중간 layer에서 속성 방향을 투영 제거하고 예측 오차 변화를 본다. 동일 차원 무작위 부분공간 제거와 비교 (prior, stats, skeptic 일치). 비선형으로 중복 저장되면 선형 제거만으로는 불완전하다 (skeptic). skeptic은 제거 후 MLP probe로 정보가 실제로 사라졌는지 먼저 확인하고, 사라지지 않았으면 H2에 대한 결론을 내리지 않는다는 조건을 둔다.
- 조작/steering: probe 방향으로 이동시켰을 때 예측의 probe 값이 일관되게 바뀌는지 (stats 기울기, skeptic Δ 이동).
- Activation patching, 반사실 쌍: 시뮬레이터에서 한 속성만 다른 쌍을 만들어 출력 차이를 본다 (prior, stats, skeptic). stats는 이 환경이 쌍 생성을 허용하는지 [미확인].
- Fresh predictor: frozen encoder 위에 predictor를 새로 학습해 비교 (stats, SG-JEPA Fig 5 설계 차용).
- 보조 supervision: predictor에 물리 상태 보조 head/손실을 추가했을 때 개선 여부 (stats, G-JEPA 유사). 개선 없으면 한계가 다른 곳에 있다는 간접 증거 (stats).
- 그 밖: action ablation(0/랜덤), identity(마지막 프레임 복사) baseline 비교 (prior만 제안; shortcut을 다룬 world-model 문헌은 미발견). planning 수준 확인(goal 프레임의 속성만 바꿔 CEM이 구분하는지, prior; planning SR 측정, skeptic).
- 외부 근거: Amnesic probing(Elazar et al. 2021)은 skeptic이 웹 검색으로 서지와 요지 확인 [확인], prior는 [검색 요약만]. INLP/LEACE는 stats가 기억 기반이라 표시. 모두 NLP 맥락이며 world model latent에 그대로 옮겨도 되는지는 [추정] (skeptic).

### 4.4 통계 설계
- 단위와 CI: 에피소드 단위 cluster bootstrap (B ≥ 2,000), heavy-tail 때문에 median, trimmed mean, log-MSE 병행 (stats). LeWM 표의 sd가 mean보다 큰 셀이 많다는 점은 stats가 지적.
- 시드 종류 분리: probe 초기화, 분할, world model 학습 시드 (stats). G-JEPA처럼 planning seed만 반복하면 학습 분산이 빠진다 (stats, skeptic이 G-JEPA의 training seed 1개를 같이 지적).
- 등가성 검정(TOST): "보존됨"은 귀무가설 채택이므로 "유의하지 않음"을 "같다"로 읽지 않도록 사전 정의한 ε로 검증 (stats만 제안).
- 다중비교: 속성 × 레이어 × probe 종류로 비교 수가 많으므로 가족을 사전 정의(레이어 기울기 하나로 묶기)하거나 Holm/BH 보정 (stats만 제안).
- 사전 고정: 물리량 목록, 측정 위치, probe 종류/정규화/분할, control, 효과 크기 기준, 시드 수 (skeptic, stats 일치 취지). skeptic은 config.yaml에 DINOv2 체크포인트(크기, register 유무), 사용 layer, pooling, 분할 seed, 체크포인트 출처도 고정하라고 적었다.
- 파일럿: LeWM Table 1 DINO-WM 행의 probe 대상 확인, learning curve로 n 결정, 시드 분산 사전 측정 (stats). skeptic도 공개 DINO-WM 체크포인트로 PushT에서 GT DINOv2 feature를 probe해 LeWM Table 1과 맞는지 재현 확인을 제안.

---

## 5. 의견 차이

### 5.1 세 분석가가 일치한 점
1. "transformer layer"가 frozen DINOv2 encoder인지 학습되는 predictor인지 먼저 정의해야 한다.
2. LeWM Table 1은 DINO-WM 표현이 높은 probing 성능을 가진다고 보고하며, 그 표현이 정확히 무엇인지는 원문에 불명확하다.
3. probing은 활용을 증명하지 못하므로 H2는 개입으로 검증해야 한다.
4. attribute를 단일 프레임 관측 가능 / 시간 필요 / 관측 불가로 분류해야 한다 (T2-z 근거).
5. 선택성 대조군(label shuffle 등)과 random-init 기준선, episode 단위 분할이 필요하다.
6. SG-JEPA의 excess error 지표는 차용할 만하다.

### 5.2 의견이 갈리거나 강조가 다른 점

**(a) H1을 어떻게 구분하는가**
- prior: H1a(DINOv2 layer를 지나며 소실)와 H1b(predictor layer를 지나며 소실)로 나눈다. LeWM Table 1을 근거로 H1a는 약하다고 본다(확신도 "중간", Table 1 한 건에 의존). H1b에서는 probe 정확도가 layer를 따라 단조 감소하면 지지, 거의 일정하면 기각이라는 해석을 제시한다.
- skeptic: (a) DINOv2 내부, (b) predictor 중간 layer, (c) predictor 출력의 세 해석으로 나눈다. (c)로 고정하고 teacher-forced 1-step과 open-loop k-step을 분리하라고 제안한다. (b)는 중간 layer가 DINOv2 feature 공간에 있을 의무가 없어서 probe 성능 저하가 "계산 중"인 정상 현상일 수 있으며 기준선이 없다고 본다. 즉 prior가 단조 감소를 H1b의 증거로 쓰는 것에 대해 skeptic은 중간 layer의 하락만으로는 희석이라 부르기 어렵다는 입장이다. DINOv2 내부(a)는 H1'로 분리한다.
- stats: 지점을 R0, R_l(1..6), R_pred로 정의하고 H1을 "I(R_l; y_t)가 l 증가에 따라 감소 또는 R_pred 복원이 R0보다 유의하게 낮음"으로 쓴다. stats의 운용 정의는 predictor 쪽만 다루며 DINOv2 내부 layer는 포함하지 않는다. H1과 H2는 배타적이지 않다고 보고 2축 표(정보량 곡선 × 인과 기여도)를 권장한다.

**(b) 어떤 증거를 보존의 증거로 인정하는가**
- prior: LeWM Table 1을 근거로 H1a에 불리하다고 판단하되 "probe 설정 불명"이라는 단서를 둔다. 불일치하면 probe 설정 차이를 점검하라고 한다.
- stats: 그 표가 predictor 통과 전인지 후인지 불명이므로 확인되기 전에는 H1의 근거로 쓰면 안 된다고 한다.
- skeptic: LeWM 자료는 DINO-WM의 보존을 지지하지만 이것이 frozen encoder 출력에 대한 것일 가능성이 높고 [추정], 그렇다면 predictor에 관한 H1(c)에는 정보를 주지 않는다고 본다. 또한 LeWM Table 1과 4의 MSE-r 불일치를 근거로 probe 인공물(A4) 가능성을 크게 본다.

**(c) 희석의 대안 설명**
- skeptic만 다음을 대안 설명으로 명시했다. A1 손실 가중([추정]: patch MSE가 분산 큰 외형 방향을 우선), A2 오차 누적, A3 planner 병목, A4 probe 인공물, A5 관측 불가능성. prior는 rollout 누적을 H3로, copy shortcut을 H4로 제시했고 stats는 대안 설명 목록을 두지 않았다.

**(d) 시드 수와 판정 기준**
- stats: 모델 학습 시드 최소 5(가능하면 8~10), probe 시드 레이어×속성당 5 이상. 시드 3 이하는 탐색적으로 표시. 정규근사 손계산이며 코드 검증은 하지 않았다 [추정]. 예시 임계값은 ε1 = 0.10(ΔR²), 선택성 게이트 0.1, 부분공간 에너지 50% 감소 등이다. 모두 "예시, 사람 확정 필요".
- skeptic: 시드 최소 3개. 임계값을 수치로 제시하지 않고 무작위 부분공간 또는 외형 속성 기준선 대비로 판정한다.
- prior: 예시 임계 0.05(probe r 상대 감소), "팀 합의 필요". 구체적 시드 수는 제시하지 않았다.

**(e) H2 판정의 틀**
- prior: 개입에 둔감하면 H2 지지. 보존 유지 + 개입에 민감하나 rollout 오차 누적이면 둘 다 아님(누적 오차 문제).
- stats: H1 기각(TOST) + 무작위 대비 제거 효과 차이 없음 등 4개 비활용 조건(제거, patching, steering, fresh predictor/보조 supervision) 중 하나 이상을 H2 지지 조건으로 제시.
- skeptic: H2를 "제거해도 오차가 커지지 않는다"는 주장으로 정의하고, 제거 후 MLP probe로 정보가 사라졌는지 확인되지 않으면 결론을 내리지 않는다. 또한 "predictor가 활용하지 못해서 planning이 실패한다"는 주장은 planner, 비용 함수, 데이터 coverage를 통제하기 전에는 과장일 수 있다고 사전 경고.

**(f) SG-JEPA 해석**
- prior: 초록의 "encoder가 predictor가 carry forward할 feature를 더 잘 보존"을 "보존 ↔ 활용이 연결된 입장"으로 읽고, 서론 설명의 방향이 다르게 읽혀 부록 확인이 필요하다고 [미확인] 표시.
- skeptic: p.2와 abstract/p.10의 서술이 충돌함을 구체적으로 인용하고 "encoder 대 predictor 분리"의 근거로 인용하는 것에 주의하라고 권고.
- stats: 이 교체 설계 자체를 H2 검증(fresh predictor 대조)에 재사용하자는 입장이며 서술 충돌은 언급하지 않았다.

### 5.3 한 명만 지적한 점
- prior만: identity(copy) predictor baseline과 action ablation, rank collapse 이론과 skip connection 논의, Hewitt & Liang·Zhan 등 추가 문헌 표(검색 요약), PSG-JEPA·POKEWORLD 등 관련 후속 연구 소개.
- stats만: 샘플 독립성과 cluster bootstrap, TOST 등가성 검정, 다중비교 보정, 검정력 계산, MI/MDL 대안, learning curve로 필요 데이터 양 결정, G-JEPA의 ± 는 planning seed 변동이라는 점.
- skeptic만: G-JEPA PushT의 window 단위 분할에 따른 누수 위험, LeWM F.2의 분할 방식 미기재, DINO-WM 이름이 논문마다 다른 모델을 가리킨다는 점의 상세 표(proprio, epoch, frameskip 등), VoE의 색 변화 반응, G-JEPA Table 5의 action prior 효과, 환경에 따라 LeWM 대 DINO-WM 우열이 바뀐다는 점(PushT 96 대 92, Cube와 TwoRoom은 DINO-WM 우세), 가설 정의의 "치명/중요" 등급 평가.

---

## 6. 미확인·한계

- reporter는 PDF 대조를 하지 못했다. 이 문서의 모든 논문 수치는 분석가 파일에서 옮긴 것이다.
- LeWM Table 1의 DINO-WM 행이 어떤 표현을 probe했는지: prior [미확인], stats [미확인], skeptic "읽은 범위에서 명시 없음". 샘플 수, 분할, 시드 수, ± 의미 불명(stats).
- Table 1/4의 MSE-r 불일치 원인: skeptic은 코드를 보지 않아 확정할 수 없다고 했고 stats도 [추정]으로 표시.
- 읽지 않은 부록: LeWM F.2 일부(prior는 부록 미확인, skeptic은 부록 p.1-26 읽음으로 읽은 범위가 다름), DINO-WM 부록, SG-JEPA 부록, G-JEPA·SG-JEPA·T2-Z 부록(skeptic).
- DINOv2 사전학습 규모: LeWM 캡션 ~124M images 대 skeptic 기억의 LVD-142M [미확인]. 어느 쪽도 대조되지 않음.
- 외부 문헌 상태: Zhan 2024, arXiv:2401.00463(제목/저자 미확인), Garrido 2025, Tan 2026, Yan 2026(PSG-JEPA), Dong 2021, Skean 2025, Elazar 2021(prior는 검색 요약만; skeptic은 웹 검색으로 확인), Hewitt & Liang 2019(서지 미확인), Voita & Titov, Ravfogel, Belrose, Belinkov, Ravichander(stats·skeptic 기억 기반/[미확인]). 인용 전 원문 확인 필요.
- 분석가가 본 확신도: prior는 5편 정리 "높음", 추가 문헌 "낮음~중간", 설계 "중간", H1a 약하다는 판단 "중간". stats는 "중간-낮음". skeptic은 "중간".
- 정량 기준(임계값, 시드 수, 표본 수)은 전부 분석가의 예시이며 근거 수치가 아니다. 표본 수식과 검정력은 stats가 코드로 검증하지 않았다 [추정].
- 이 폴더 5편에는 DINO-WM predictor 내부 layer별 probing, "보존과 활용을 분리한" world-model 연구, 관측 불가/가능 attribute를 구분한 DINO-WM 계열 평가가 없다 (prior 연구 공백 4항, stats "공통 공백").
- 5편 외의 범위(sources.md B~E)는 읽지 않았다. DINOv3 등 B 분류 파일은 분석 대상이 아니었다.

---

## 7. 다음 단계 제안 (실험 아님)

1. 사람 결정: H1의 정의를 encoder 단계(DINOv2)와 predictor 단계(layer별, 출력, rollout)로 나눌지, 어느 쪽부터 다룰지 (5.2(a)에 세 분석가의 입장이 갈려 있다).
2. 문서 확인 작업: LeWM 부록 F.2 및 공개 코드에서 Table 1 DINO-WM 행의 probe 대상 표현, 분할 방식, ± 의미, 시드 수를 확인한다. 이 확인이 끝나기 전에는 Table 1을 H1의 근거로 쓰지 않는다 (stats 권고와 일치).
3. 인용 정리: SG-JEPA 부록에서 encoder-predictor 교체 실험의 방향을 확인하고, 외부 문헌(Hewitt & Liang 등) 서지를 원문으로 대조한다.
4. 사전 고정 목록 작성: 속성 목록(단일 프레임 / 창 / 상호작용 분류), 측정 위치, probe 종류와 정규화, 분할 단위, control, 시드 수를 hypotheses.md의 성공 기준에 반영하기 전에 사람이 확정한다 (skeptic, stats 권고).
5. 위 사항이 정해지면 notes/hypotheses.md의 후보 3개 중 사람이 고른 것에 대해 /new-experiment 단계로 넘어간다. GPU/비용이 큰 실행 전에는 사람 승인이 필요하다 (CLAUDE.md).

---
---

# [두 번째 종합] acwm-phys(Cloth Move)에서 DINO-WM의 천 크기 수축: probing 선행연구와 원인/해결 방향

- 작성: reporter, 2026-10-31. 실험은 하지 않았다. 가설은 미확정이다.
- 위쪽 내용(2026-10-30, PushT의 H1/H2 종합)은 다른 주제이며 보존했다. 이 절은 별개 주제다.
- 입력: notes/research/prior.md, notes/research/stats.md, notes/research/skeptic.md (세 분석가가 독립적으로 작성).
- 표기: (prior), (stats), (skeptic)은 주장한 분석가다. 분석가의 [추정], [확인], [검색확인], "미확인" 표시는 그대로 유지했다. 논문 수치는 분석가 파일에서 옮긴 것이며 reporter는 원문과 대조하지 않았다.

## 1. 읽기 전 주의 (반드시 반영할 한계)

1. 문헌 목록의 신뢰도가 분석가마다 다르다. stats는 웹 검색 없이 기억에 의존해 문헌 목록을 썼고, 저자/연도/arXiv 번호는 인용 전에 검증이 필요하다고 명시했다 (stats 범위 주의, 8절). prior는 초록/스니펫 위주로 확인했고 2026년 preprint 수치는 2차 요약이라 원문 확인이 필요하다고 했다 (prior 범위 주의). skeptic은 [검색확인]한 문헌도 서지와 요지만 보고 본문 수치는 대조하지 않았다 (skeptic 확신도).
2. acwm-phys 논문(arXiv 2605.08567)이 평가한 모델은 DINO-WM이 아니라 pixel-space 비디오 DiT(ACWM-DiT)다 (prior 1.1, 5절 3항). 논문의 Cloth Move 수치(InD MSE 10.667, OoD 23.820 등)는 우리 DINO-WM 현상의 직접 증거가 아니다. 저자들은 probing을 하지 않았다 (prior).
3. skeptic은 acwm-phys 브랜치 코드를 직접 읽지 못했다. 원격 ref만 있고 checkout이 없다. skeptic이 acwm-phys에 관해 쓴 내용(학습 크기 분포, 조건화 입력, 정규화)은 main 브랜치 코드에 근거한 추정이다 (skeptic 서두). 반면 stats는 `git show upstream/hanbin5/acwm-phys:<경로>`로 해당 브랜치의 README/SETTINGS를 읽었다 (stats 0절). 두 분석가의 코드 접근 범위가 달라 근거의 층위가 다르다.
4. stats가 인용한 현상 수치는 모두 upstream README 서술이며 재계산이 아니다. 로컬에 데이터와 체크포인트가 없다 (stats 0절, 8절). 단일 시드, 단일 설정이다.

## 2. 배경

- 현상: acwm-phys의 Cloth Move에서 작은(학습 크기) 천으로 학습한 DINO-WM이 큰 천을 받으면 학습 크기로 수축한다. stats가 옮긴 README 수치: 마지막 프레임 천 픽셀이 큰 천 real 4,475 대 model 1,836, InD 1,819 / 1,888 (real / model), 작은 천 real 404 대 model 1,129. 단일 시드이고 에피소드 단위 bootstrap CI를 쓴다 (stats 0절). 출처: stats.
- 수축은 크기가 큰 쪽만의 문제가 아니라 작은 천에서도 학습 크기 쪽으로 커진다는 점이 수치상 보인다(404 대 1,129). 이 해석은 reporter가 stats의 숫자를 읽은 것이며 stats가 직접 쓴 문장은 아니다.
- 데이터 규모: stats(README)는 학습/검증 1800/200, InD test 100, OoD test 100(면적 0.26x 50개, 2.5x 50개)이라 적었다. prior는 논문 Table 8 기준으로 학습 1,987 / InD 100 / OoD 100이라 적었다. 두 값(1800+200 대 1,987)은 같은 버전의 수치인지 확인되지 않았다 (미확인).
- OoD 정의: prior는 논문 서술상 OoD split이 "천 크기와 초기 배치 변경"이라 크기 단일 효과가 분리되지 않는다고 했다. stats가 읽은 README는 면적 0.26x / 2.5x라고 적는다. 두 서술이 어떻게 맞물리는지(초기 배치도 바뀌는지)는 어느 분석가 파일에도 정리되어 있지 않다 (미확인).
- 크기 라벨 문제: metadata의 cloth_dimx/y는 보이는 크기와 상관이 r ≈ 0.02라서 라벨로 쓸 수 없다. 현재는 색 마스크로 센 천 픽셀 수가 대리 지표다 (stats 0절, 마스크 IoU 0.92는 README 서술).
- 학습 데이터의 크기 분산은 0이다 (학습과 InD의 천 크기가 하나뿐, 프레임 3 천 픽셀 13,980-14,330 @512², stats). 따라서 크기 probe는 OoD 3점(0.26x, 1x, 2.5x)에서만 가능하다 (아래 7절).

## 3. 분석가별 핵심 주장

### 3.1 prior (선행연구/이론)
- 크기 정보는 patch 위치/개수로 인코딩되므로 인코더 단계 손실 가능성은 낮고, predictor가 학습분포(작은 천)의 prior로 끌려가는 쪽이 더 의심된다 (추정, 1.2).
- 가장 유력하다고 본 원인(추정): 학습에서 크기 분산이 0이면 predictor가 크기를 보존할 압력이 없다 (3절 3항).
- 그 밖의 원인 후보(모두 추정): MSE 회귀의 학습분포 평균으로의 수축, teacher forcing 오차 누적, 행동 표현(공유 3-D 대 팔별 8-D)의 영향 (ACWM-Phys에서 OoD MSE 23.8 → 6.9, 요약 페이지 기준).
- probing 설계: 인코더 출력과 predictor 출력(rollout 후 t+k)을 분리 probe, linear/MLP/attentive 병용, 층별 curve, 대조군(random-init predictor, 풀링 baseline, 픽셀 면적 같은 handcrafted feature).
- 해결 방향 후보: 크기/extent 보조 supervision(G-JEPA), 조건화(SG-JEPA), 데이터 다양성 (H3). 
- 연구 공백: DINO-WM류 동결 인코더 world model에서 연속 물리 파라미터를 인코더/predictor 별로 probing한 연구를 찾지 못했다 ("없다"의 단정은 불가, 검색 한계).
- 확신도: 중간-낮음.

### 3.2 stats (통계/데이터)
- README 수치로부터: 디코더가 실제 프레임 feature로는 큰 천을 그린다 (큰 천 decoder-on-real 4,352, real 4,475, model 1,836). 크기 정보가 인코더 feature에 존재한다는 간접 증거이며 probe로 확정한 것은 아니다 (0절).
- 학습량을 8배로 늘려도 큰 천 1,836 → 1,923으로 변화가 없고 검증 손실은 계속 하락 (0.166 → 0.150). 
- OoD 에피소드 약 2.7%(50개)를 학습에 넣으면 큰 천 마지막 프레임 1,645 → 3,524(real 4,723), rollout MSE -49% [-56, -42], 25/25 에피소드 개선. 작은 천은 오차 -39%이나 크기는 1,189 → 1,223(real 365)으로 거의 안 풀렸다. InD 오차는 +25% [+16, +34]. 
- 1-step에서 model/copy 오차비가 InD 0.31 → OoD 0.74-0.77로 커지고, 큰 천은 rollout 안에서 InD 크기로 수렴한다 (README 서술, 3절). 12 스텝 후 retention -0.09 (6절).
- 해석(추정): 크기 분산 0이므로 predictor에 크기를 쓸 신호가 없다 (underspecification). 인코더에 크기가 있어도 predictor가 전달할 이유가 없다.
- probing 설계: 인코더(A), 1-step(B), k-step rollout(C), 통제(D)의 4지점. 선형(ridge)과 소형 MLP 병용, control task(에피소드 단위 라벨 permute, 랜덤 ViT/raw pixel, 상수 평균 R²=0), 에피소드 단위 분할(GroupKFold, leave-one-group-out), cluster bootstrap, 기울기 지표(1이면 보존, 0이면 학습 크기로 붕괴), probe 시드 5 이상, 모델 학습 시드 3 이상(현재 1).
- 검정력(stats 자체 계산, Fisher z 근사): 검출 가능한 최소 |r|이 n=50에서 0.387, n=100에서 0.277, n=400에서 0.140. n은 프레임이 아니라 에피소드 수다.
- 해결 문헌 정리: 데이터 다양성(Tobin 2017, Peng 2018), 파라미터/맥락 조건(UP-OSI, CaDM, RMA), 적응(Nagabandi 2019). 모두 기억 기반이며 저상태 RL 위주라 픽셀/patch-token world model에서 형상 파라미터에 같은 효과가 있다는 직접 근거는 없다 (추정).
- 확신도: 중간-낮음. 문헌은 기억 기반이고 현상 수치는 단일 시드 README에 의존.

### 3.3 skeptic (회의론)
- 가장 먼저 배제할 원인은 디코더(A)다. rollout 영상은 VQ-VAE 디코더가 만들며 이 디코더는 학습 분포(작은 천)만 보고 학습됐다 (main 브랜치 `visual_world_model.py:207-218`, 확인). "큰 천이 latent에 남아 있는데 디코더가 작게 그린다"를 배제하기 전에는 인코더/predictor 문제라고 말할 수 없다. 같은 코드베이스의 Rope/Granular에서 decoder 병목이 이미 관찰되었다 (thread0 README 인용).
- 가장 단순한 설명(B)은 학습에서 크기가 안 변해 predictor가 복사할 이유가 없다는 것이다. 이는 "물리 인식 부족"이 아니라 shortcut/case-based generalization이며 후자 해석은 과장이다 (Kang et al. ICML 2025, Geirhos 2020, 검색확인; Kang은 픽셀 비디오 생성 모델 결과라 DINO-WM 적용은 추정).
- 그 밖의 대안 원인(모두 추정 포함): C 절대 위치 임베딩 기반 patch 위치 prior (`vit.py:110, 117`, 코드 확인, 효과는 추정), D 자기회귀 오차 누적 (teacher forcing, `train.yaml:58-59`), E 전처리/해상도/시야 잘림/시뮬레이터 자체의 수축, F 정규화 통계(std에 1e-6을 더함, `deformable_env_dset.py:72-73`)와 조건화 입력의 OOD. F는 acwm-phys 코드를 봐야 확정되며 skeptic은 "잠재적 버그"로만 표기했다 (추정).
- probing 함정: 정보가 있어도 사용하지 않을 수 있다 (Ravichander 2021, Elazar 2021, Belinkov 2022, Vafa 2025, 모두 검색확인). frozen DINOv2에 크기 정보가 있을 가능성은 매우 높다 (추정). 따라서 probing만으로 "인코더는 문제없고 predictor가 문제"라는 결론은 낼 수 없고 개입 실험(입력 latent의 크기 방향 조작 후 예측 크기가 따라 바뀌는지)이 필요하다. 선례: Othello-GPT 개입 (Li 2023, Nanda 2023).
- 이중 외삽: 학습 크기 분산이 0이면 학습 데이터로 크기 probe를 학습할 수 없고, 다른 크기 범위로 학습한 probe를 쓰면 probe 자체가 외삽한다 (Xu 2021). 예측 latent에서 probe 값이 작게 나와도 "표현이 작아졌는지 probe 외삽 실패인지" 구분되지 않는다.
- probe 용량/선택성 (Hewitt & Liang 2019): 고용량 probe의 높은 정확도는 probe가 배운 것일 수 있다.
- 질량/마찰 probing의 함정: 단일 프레임에서 관측 불가, 그리고 main의 cloth_scene에서 stiffness와 dynamicFriction이 같은 난수 sf 하나의 함수라 구분 불가 (`scenes.py:203-207`, 확인). acwm-phys가 이를 풀었는지는 미확인.
- 과장 경고: "DINO-WM은 물리 파라미터 일반화에 실패한다"(크기 하나, 데이터셋 하나, 디코더를 거친 관찰 하나), "인코더에는 있는데 predictor가 버린다", "physics-aware 모듈로 해결"(같은 데이터 다양화 baseline 없이는 구분 불가), "붕괴"라는 용어가 representation collapse와 혼동됨.
- 최대 3개의 선행 실험: (1) 단계 분리 진단(Real / encode→decode / teacher-forced 1-step / open-loop k-step), (2) 크기 probe + 개입, (3) 데이터 다양화 대조군(GPU 비용이 커 사람 승인 필요).
- 확신도: 중간.

## 4. 합의점

1. 학습 데이터에서 크기가 변하지 않아 predictor가 크기를 유지할 신호를 받지 못했다는 설명이 유력 후보라는 점: prior(3절 3항, "가장 유력", 추정), stats(해석 메모, underspecification, 추정), skeptic(B, "가장 단순한 설명", 추정). 세 명 모두 추정으로 표시했다. 확정된 원인이 아니다.
2. 크기는 관측 가능한 외형 속성이라 동결 DINOv2 인코더에 정보가 있을 가능성이 높다: prior(추정), stats(간접 증거 + 추정), skeptic(추정). 어느 쪽도 probe로 확인하지 않았다.
3. 크기 probe는 인코더 / predictor 출력(및 rollout)을 나누어야 한다: prior 4절, stats 3절(A-D), skeptic 6절 실험 1-2.
4. 선형 하나로는 부족하다. 용량을 올리면 probe가 외우는 문제가 생기므로 control task/selectivity가 필요하다: prior(2.1, 2.3), stats(1절), skeptic(2.2).
5. 에피소드 단위 분할이 필수다: stats(2절), skeptic(2.5). prior는 분할 단위를 명시하지 않았고 OoD 포함 학습 probe와 InD만 학습 probe의 비교를 제안.
6. 정보 존재(probing)와 사용 여부는 다르다. stats(1절 7항)와 skeptic(2.1)은 개입을 명시 요구한다. prior도 "정보가 (a)에 있고 (b)에서 사라지는지"로 구분하되, 개입을 명시 요구한 것은 아니다.
7. 학습 데이터 다양화가 가장 단순한 해결 후보이자 대조군이다: prior(H3), stats(6절, README 혼합 실험이 같은 방향), skeptic(3절 표).
8. 해결 방향 문헌(RMA, CaDM, UP-OSI 등)의 직접 근거는 이미지 latent world model에서의 천 크기에는 없다: stats(추정), skeptic(단서), prior(기억 기반, 미검증).
9. 어떤 문헌도 DINO-WM의 크기 OoD 수축을 직접 분석하지 않았다: prior(확신도 절), stats(5절 마지막), skeptic(위 DINO-WM 서술).

## 5. 의견이 갈리는 점

### 5.1 수축의 유력 원인 위치 (핵심 차이)
- 디코더 (skeptic): 디코더 원인(VQ-VAE가 작은 천으로만 학습)을 가장 먼저 배제해야 하며, 배제 전에는 인코더/predictor 결론을 보류한다. 순서가 곧 주장이다.
- 인코더 보유 + predictor 수축 (prior, stats): prior는 "인코더 손실 가능성 낮음, predictor 쪽이 더 의심"(추정). stats는 README의 decoder-on-real 수치(큰 천 4,352 / real 4,475)를 디코더 원인에 불리한 간접 증거로 쓴다.
- 이 차이는 다음과 같이 읽힌다(reporter 정리, 어느 분석가의 문장도 아님). skeptic이 요구한 진단 (b) encode→decode는 stats가 옮긴 README 수치와 같은 종류의 측정으로 보이는데, skeptic은 해당 README를 읽지 못했다. 다만 이 수치가 어떤 체크포인트/디코더로 얻어졌는지, 작은 천 쪽(real 404 대 decoder-on-real 388)도 포함해 같은 조건인지, 그리고 stats 자신이 단일 시드 README 서술이라고 한 한계는 그대로 남는다. 따라서 "디코더 원인이 배제되었다"고 이 문서에서 결론 내리지 않는다. 사람이 판단한다.
- prior는 디코더를 원인 후보로 따로 다루지 않았다(위 prior 파일에 디코더 항목 없음).

### 5.2 학습 설정 서술 차이
- stats(upstream README): num_hist 1, 15 epoch, frameskip 5, 시드 1개, DINOv2 ViT-S/14.
- skeptic(main 브랜치 conf/train.yaml): num_hist 3, num_pred 1, img_size 224.
- 이 둘은 서로 다른 브랜치의 설정이므로 충돌인지 단순한 브랜치 차이인지 판정하지 못한다 (미확인). rollout 오차 누적(D)의 해석은 num_hist에 따라 달라질 수 있다 (stats 6절 2항은 num_hist 1이라 속도/역사로 파라미터를 추정할 수 없다고 봄).

### 5.3 수축 시점의 해석 (D 대 B/C)
- skeptic: 수축이 1-step에서 바로 나타나면 B/C, 몇 step 뒤 급변이면 D가 유력하다. "갑자기"의 의미가 모호하다.
- stats: README에서 1-step model/copy 오차비가 InD 0.31 → OoD 0.74-0.77로 이미 커지고, rollout에서 큰 천이 InD 크기로 수렴한다고 옮겼다. 즉 1-step에서도 증상이 있다는 서술이지만 크기가 1-step에서 수축하는지는 stats 파일에 명시되지 않았다. 해석은 열려 있다.
- prior: 오차 누적(SG-JEPA 근거)도 후보에 두었으나 DINO-WM 학습 방식은 구현 확인이 필요하다고 한다.

### 5.4 probe 학습 프로토콜
- stats: InD + OoD(0.26x, 2.5x)를 합쳐 에피소드 단위, 군집 층화 5-fold 또는 leave-one-group-out으로 probe를 학습/평가하고, A에서 학습한 probe를 예측 feature에 적용하는 방식과 B/C에서 새로 학습하는 방식을 모두 쓰라고 한다. 분포 이동으로 probe가 틀릴 수 있음을 인정한다.
- skeptic: probe는 크기 전 범위를 덮는 데이터로 frozen DINOv2 GT 인코딩에만 학습하고, 그 probe를 예측 latent에 적용해야 probe 외삽과 predictor OOD가 분리된다고 한다. 크기가 다양한 probing 데이터는 predictor 입장에서 OOD라는 점도 지적.
- prior: OoD 크기를 일부 포함해 학습한 probe(상한)와 학습분포만으로 학습한 probe를 비교.
- 세 방식은 완전히 같지 않다. 어느 쪽을 쓸지는 정해지지 않았다.

### 5.5 해결 방향의 적합성
- prior: 환경 latent 추론(T2-Z, RMA류), 보조 supervision(G-JEPA), 조건화(SG-JEPA)를 후보로 둔다.
- skeptic: 크기는 숨은 파라미터가 아니라 보이는 속성이므로 context 추론을 처방하는 것은 문제와 어긋날 수 있다(추정). SG-JEPA는 g를 명시 입력으로 주며 픽셀에서 추론한 것이 아니다. 데이터 다양화 대조군을 넘지 못하면 "physics-aware 구조"의 필요성 주장이 약해진다.
- stats: 보조 손실로 파라미터 예측을 붙일 수 있다고 하되 직접 근거는 없다고 인정(추정).

### 5.6 지표와 표본 규모 권고
- stats: 시드 probe 5 이상, 모델 학습 시드 3 이상, 에피소드 200-400개 연속 샘플링 OoD sweep이 정보량이 가장 크다(추정). R² 대신 MSE/RMSE, 상대오차, Spearman, 기울기 병기.
- skeptic: 시드와 임계값에 숫자를 두지 않고 여러 에피소드/시드의 통계와 빈도(몇 개 중 몇 개에서 축소)를 요구.
- prior: 구체 임계값은 팀 합의로 둔다.

### 5.7 확신도 자기평가 차이
- prior 중간-낮음, stats 중간-낮음, skeptic 중간. 인용 근거의 확인 수준이 서로 다르다는 점(1절)을 고려해 읽을 것.

## 6. 한 명만 지적한 점
- prior만: acwm-phys가 DINO-WM이 아니라 ACWM-DiT를 평가했다는 점(5절 3항), 행동 표현이 OoD에 미치는 영향(3 → 8차원, MSE 23.8 → 6.9, 요약 페이지), PhyIP(Observer Effect)의 비침습 probing 시사점, POKEWORLD의 identifiability 결과(요약 페이지 기준 수치 미검증), Video FM probing의 attentive/MLP probe 필요성(2차 요약).
- stats만: README의 정량 현상 수치 전체와 OoD 2.7% 혼합 실험, 검정력 표, cluster bootstrap/GroupKFold, metadata cloth_dimx/y와 보이는 크기의 낮은 상관 r ≈ 0.02, 크기 연속 샘플링 sweep 제안, 마스크 기반 지표의 디코더 천장(decoder-on-real) 동반 보고 권고.
- skeptic만: 디코더 우선 배제, 절대 위치 임베딩 기반 patch 위치 prior(C), 정규화 std 1e-6 문제(F, 잠재적 버그, 추정), 전처리/시야 잘림/시뮬레이터 자체 수축(E), 질량-마찰 결합(sf 하나), Vafa 2025, Kang 2025, 과장 경고 목록, FleX bit 재현 불가(thread0 README), 골라 뽑은 영상 금지, 체크포인트 epoch 고정.

## 7. 연구 공백
1. DINO-WM류 동결 foundation 인코더 world model에서 연속 물리 파라미터(크기)를 인코더/predictor 별로 probing한 연구: 세 분석가 모두 직접 선행연구를 찾지 못했다 (prior 5절 1항, stats 5절, skeptic). "없다"의 단정은 불가.
2. 관측 가능한 파라미터가 OOD일 때 인코딩 손실과 동역학 수축을 정량 분해한 연구 (prior 5절 2항, 추정).
3. acwm-phys는 DINO-WM류 latent 모델을 평가하지 않았다 (prior 5절 3항).
4. 크기 probe의 데이터 한계: 학습 데이터에 크기 분산이 0이라 크기 probe는 OoD 3점(0.26x, 1x, 2.5x)에서만 가능하다 (stats 5절 5항, skeptic 2.4). 3점뿐이라 전체 R²는 군집 간 분산이 지배하고 단조 여부 이상의 곡선을 볼 수 없다. 군집 내 효과 검출은 군집당 50 에피소드로 검정력이 제한된다(n=50에서 최소 |r| 0.387, stats 자체 계산). 중간값(예: 0.5x, 1.5x)이나 연속 샘플링 OoD sweep은 새 데이터 생성이 필요하다 (stats, 추정).
5. 질량/마찰 같은 숨은 속성: 단일 프레임에서 관측 불가이며 acwm-phys에 해당 파라미터 라벨이 있는지 미확인이다 (prior 4절 마지막, stats 0절 "물리 파라미터 라벨 쓰는 코드 없음").

## 8. 미검증 항목
- 문헌 서지 전반: stats 문헌 목록은 기억 기반이며 인용 전 검증 필요 (stats 8절). prior의 RMA, MeshGraphNets, DPI-Net, CALIPER(제목/ID 미확인)도 미검증 (prior 3절 5-6항, 2.2). skeptic의 [검색확인] 문헌도 본문 수치는 대조하지 않음.
- 2026 preprint 수치: ACWM-Phys Table 1, POKEWORLD R², SG-JEPA 오차 감소율, T2-Z 등은 2차 요약 (prior).
- SG-JEPA의 encoder/predictor 서술 충돌: prior가 정합성 정독 필요라고 했고 skeptic도 같은 충돌을 지적 (skeptic 1.D).
- acwm-phys 데이터셋 카드가 우리 팀 버전과 같은지, 천 크기 외 물성 라벨 유무 (prior).
- 학습 크기 분포, 조건화 입력 유무, 정규화 통계가 acwm-phys에서 어땠는지 (skeptic은 읽지 못함. stats는 일부 README만 읽음).
- 현상 자체의 수축이 1-step 시점인지 k-step 시점인지 (skeptic), 큰 천이 시야/crop에서 온전히 보이는지, 시뮬레이터 Real 프레임에서 수축이 없는지 (skeptic E).
- stats가 옮긴 README 수치(Drive의 `<env>_h1f5_quant.json` 원자료)는 재계산되지 않았다 (stats 8절).
- 한 가지 수치 불일치: 학습 규모 1800/200 (stats, README) 대 1,987 (prior, 논문 Table 8).
- 위에서 "추정"이라고 표시된 모든 원인 후보는 검증된 사실이 아니다. 이 문서는 어느 원인도 확정하지 않는다.

---

# phys_param_shift (실험 011 준비, 2026-11-10)

주제: 잠재 world model(DINO-WM, Rope 강성)이 겉보기로 드러나지 않는 숨은 물리 파라미터 shift에 얼마나 둔감한가.
입력: notes/research/prior_phys_param_shift.md (이하 prior), stats_phys_param_shift.md (stats), skeptic_phys_param_shift.md (skeptic). 세 분석가는 서로의 파일을 읽지 않고 독립 작성했다. 아래 수치와 판정은 모두 이 세 파일에서 옮긴 것이며 reporter가 새로 계산하거나 추가하지 않았다. 확인 수준이 분석가마다 다르면 그대로 병기한다. "추정", "미확인" 표시는 원문을 유지한다. 세 분석가의 자기 평가 확신도: prior 중간, stats 중간-낮음, skeptic 중간.

## P1. Thorpe et al. (arXiv:2605.30542) 확인 상태

| 항목 | prior | stats | skeptic |
|---|---|---|---|
| 확인 수준 | arXiv HTML 본문(앞 100k자)을 WebFetch로 읽음. 요약 모델 경유라 세부는 원문 재확인 필요. 마지막 약 7.8k자는 읽지 못했을 수 있음 | 초록 수준(검색 요약). 전문을 열지 못함 | 검색 결과 목록(abs/pdf/html 링크와 미러)만. 본문 미열람 |
| 존재 | 확인. 2026-05-28 제출, cs.AI, UT Austin | 확인. 2026-05-28 게시, "외 7명" | 검색 결과 수준. 저자 수가 "eight co-authors"와 "seven co-authors"로 검색 결과마다 다름. 서지는 원문 대조 필요 |
| 성격/내용 | 입장 논문(position paper). 장면 5종(ramp-to-tower, jelly-wall, ramp-to-liquid cup, Franka wall pushing, robot pouring), 엔진 Newton/Genesis, 바꾼 잠재 물리는 밀도, restitution, deformability, 접촉 높이, 바닥 마찰, 액체 점도 등 | "보이는 장면은 고정하고 내재 물리를 바꾸는" 통제 벤치마크라는 주장만 확인. 지표/instance 수/seed 수/대상 모델/효과 크기는 확인 못 함 | 같은 주장(검색 요약). DINO-WM 직접 평가 여부, 바꾼 파라미터, 수치는 확인 못 함 |
| 평가 모델 | GPT-5.5, LTX-2, V-JEPA 2-AC. DINO-WM은 대상이 아님. Rope 없음 | 미확인 | 미확인 |
| 결과 형식 | 정성적(그림 비교). 확인한 범위에서 정량 지표/표 없음 | 미확인 | 미확인 |
| 코드 저장소 | 본문에 github.com/pvwm/physically-viable-world-models, pvwm.github.io가 적혀 있다고 fetch가 보고. 저장소 자체는 열어 보지 않음: 미확인 | 해당 없음 | 해당 없음 |

- 일치하는 점: 논문이 존재하고 2026-05-28경 제출이며 "시각 고정, 물리 변경" 통제 벤치마크 아이디어를 담는다.
- 갈리는 점: 프로토콜 세부를 어디까지 아는가. prior만 본문 수준 서술(장면, 평가 모델, 정성적 결과)을 제시하고, stats와 skeptic은 프로토콜을 확인하지 못했다고 쓴다. 세 파일 어디에서도 정량 수치는 확인되지 않았다.
- 세 분석가의 사용 권고는 공통으로 제한적이다. prior: 동기/정성적 지지 수준으로만 인용(011의 정량 측정은 이 논문이 비워 둔 칸). stats: 수치를 011 기준으로 인용하지 않음. skeptic: 수치나 설계를 인용하면 안 됨(M5).
- 후속으로 보이는 "Path Planning in Physically Viable World Models" (arXiv:2607.00673)는 stats와 skeptic이 검색에서 봤으나 내용은 읽지 못했다(3D Gaussian splat 장면에 물리 시뮬레이션을 결합한다는 요약, 오프로드 내비게이션이라는 요약 수준).

## P2. 관련 선행연구와 출처별 확인 수준

확인 수준 표기: 본문 = HTML/원문을 열어 읽음(요약 모델 경유), 초록 = 초록만, 검색 요약 = 검색 결과 스니펫, 기억 = 기억 기반, 열람 안 함.

| 연구 | 분석가별 확인 수준 | 내용 (출처 분석가) |
|---|---|---|
| DINO-WM (Zhou et al., ICML 2025, arXiv:2411.04983) | prior: HTML v2 fetch(본문). skeptic: 인용만 | prior: Rope/Granular는 NVIDIA FleX, H=1, frameskip 1 (Table 11). CD(10 인스턴스) Rope DINO-WM 0.41, Granular 0.26. 에피소드 간 물리 파라미터 변화는 명시 없음. 궤적 길이가 본문 20 대 Table 11의 5로 불일치(원문 내부 모순, prior) |
| AdaptiGraph (Zhang et al., RSS 2024, arXiv:2407.07889) | prior: HTML fetch(본문). stats: 검색 요약, 수치 확인 못 함. skeptic: 검색 결과 | prior: "w/o Adaptation(평균 φ 입력)" 대비 오차 감소 rope 7.9%, cloth 4.0%, granular 9.0%, 강체 90.8% (A.2). rope에서 강성 정보 이득이 작게 보고됨(해석은 prior 추정). stats: 표본 수/seed 수/CI/효과 크기는 확인 못 함, 원문 표 확인 필요. skeptic: rope 길이/두께/강성 균등 표본, 1000 에피소드 x 5 push, 재료당 물리 속성 1개 한계를 저자가 적음. 이 저장소 scenes.py가 이 계열 코드베이스에서 왔다는 판단은 구조 유사성에 근거한 skeptic 추정 |
| PhysiCalWorld (Luo et al., 2026-10, arXiv 2610.30125로 알려짐) | skeptic만. 검색 결과 수준, arXiv 목록에서 ID 직접 확인 못 함(미러에서만 봄) | skeptic: 장면별 물리 속성이 바뀌면 DINO-WM rollout이 경험적 prior 쪽으로 회귀하며 크게 drift, PushT 질량중심과 Reacher 관절 감쇠를 바꿈. 요약에 "특권 물리 정보를 주면 PushT IoU 51.5 -> 60.9"가 있으나 원문 대조 전 인용 금지(skeptic). prior와 stats는 언급하지 않음 |
| RMA (Kumar et al., RSS 2021, arXiv:2107.04034) | prior: 검색 요약. stats: 기억(RMA 등 DR/sys-ID 계열, 미확인). skeptic: 이전 조사의 기억 기반, 재확인 안 함 | prior: 최근 state-action 이력으로 extrinsics를 추정하는 adaptation module. H=1은 구조적으로 이 경로가 막혀 있음 |
| PokeWorld / "What Can Latent World Models Know?" (Tan et al., arXiv:2607.27017) | prior만. 초록 fetch | prior: 시각 동일, 질량/drag/접촉 강성이 에피소드마다 다른 푸시 환경. 접촉 강성은 touch가 예측 타깃일 때만 latent에서 선형 복원 가능. drag는 약하게 읽히나 예측은 drag에 체계적으로 의존. 평가 모델 이름 확인 못 함. "probe로 안 읽힘"과 "예측이 의존함"은 다른 질문이라는 시사. 강성이 학습 타깃에 없으면 복원되지 않는다는 결과가 DINO-WM에 불리한 방향이라는 판단은 prior 추정 |
| Physion++ (Tung et al., NeurIPS 2023, arXiv:2306.15668) | skeptic만. 검색 결과 | skeptic: 질량, 마찰, 탄성, 변형성처럼 움직임을 봐야 추론되는 속성이 필요한 예측에서 표준 데이터 학습 모델은 숨은 속성을 자발적으로 추론하지 못하고 인간과 큰 격차. 011 전제에 가장 가까운 선례(skeptic 판단) |
| PLUME (Kumar et al., arXiv:2606.11396) | prior만. 초록 | 파라미터 belief 유지, 파라미터 조건부 dynamics, 재학습 없이 온라인 추론. shift 실험 세부는 미확인 |
| CaDM (Lee et al., ICML 2020, arXiv:2005.06800) | skeptic만. 검색 결과 | 테스트 동역학이 학습과 다르면 모델 기반 RL 실패, 이력의 문맥 잠재 추론이 격차를 줄임(저차원 상태). 픽셀 patch-token world model로의 전이는 skeptic 추정 |
| PIN-WM (arXiv:2504.16693) | skeptic만. 검색 요약 | system identification은 ill-posed, 여러 파라미터 집합이 같은 관측을 설명 가능. 관찰된 둔감이 모델 둔감인지 과제 둔감인지 구분해야 하는 이유(skeptic 해석) |
| T2-z (arXiv:2610.22364) | prior: lit_review 인용(원문 직접 미확인) | 마찰/질량 등 환경 latent 추정, Friction 성공률 32.0% -> 72.0%(이 문서 2.5절 전사). 비-DINO-WM 백본 |
| LeWM (Maes et al., arXiv:2603.19312) | prior: 초록 fetch. stats: 검색 요약. skeptic: 검색 결과 + 이전 조사 | 세 분석가 일치: probe 대상은 위치/각도 등 보이는 양이며 숨은 물리 파라미터가 아니어서 011의 직접 선례가 못 된다. prior는 계획 절차 본문 미확인. stats는 비공식 데모 페이지의 R^2, surprise 비를 논문 표와 대조하지 못해 인용 금지로 표시. skeptic: 이전 조사(lit_review.md:88)상 LeWM Fig.14에서 DINO-WM은 teleport와 색 변화 모두에 반응하므로 surprise 증가를 물리 민감성 증거로 쓰기 어렵다고 지적 |
| 영상 모델의 물리 probe: Interpreting Physics in Video Encoders (NeurIPS 2026 목록), arXiv 2510.02311, arXiv 2602.07050, arXiv 2606.09646, Roz | skeptic 및 prior. 모두 검색 요약/초록 수준, 본문 미확인 | skeptic: V-JEPA2/VideoMAE에서 마찰 readout이 기하 변화 시 유지되지 않음; 2510.02311은 합성에서 AUC > 0.9이나 실제 데이터에서 탄성/마찰 크게 하락; 2602.07050은 물리 변수가 깊이 약 1/3 지점부터 접근 가능. prior: Roz는 월드모델 latent가 질량/변형/마찰/탄성 세부를 잊는다는 검색 스니펫 주장, 2606.09646은 프로빙 방식에 따라 접근성이 다르다는 초록. 가능/불가능 사건 구분 위주이고 연속 파라미터(강성) 회귀가 아님(prior) |
| Domain randomization (Tobin, Peng), UP-OSI (Yu), Nagabandi, Hewitt & Liang 2019, Belinkov 2022, V-JEPA(Garrido) | 기억 기반, 이번에 열람 안 함: 미확인 | prior는 arXiv 번호(1703.06907, 1702.02453, 1803.11347)를 적었으나 기억이므로 인용 전 검증 필요. stats의 probe 통제 문헌(Hewitt & Liang, Belinkov)도 미확인 |

이미 알려진 것과 공백(prior 기준, 일부 추정):
- 단일 파라미터로 학습한 모델이 다른 파라미터에서 저하된다는 일반 사실은 sys-ID/DR 문헌의 전제로 새롭지 않다(prior 추정, 기억 기반 문헌). 이력 없이는 에피소드 간 숨은 파라미터를 식별할 수 없다는 점은 RMA/AdaptiGraph 설계가 전제한다(prior).
- 공백(prior, 검색 범위 한계 있음): (1) DINO-WM류 패치 잠재에서 변형체 강성/마찰 shift 민감도의 정량 측정, (2) latent probe 가능성과 예측 의존성의 분리 측정, (3) 같은 DINO-WM 구조에서 H=1 대 다중 프레임 이력의 파라미터 식별 효과 통제 비교. skeptic도 DINO-WM의 hidden 물리 파라미터 probe 연구는 확인 못 함. stats도 숨은 파라미터 probe 선례는 없음 또는 못 찾음(추정).

## P3. 저장소에서 확인된 사실 (stats와 skeptic이 파일에서 직접 확인, prior는 코드를 읽지 않음)

| 사실 | 확인 분석가 / 출처 |
|---|---|
| 학습 강성 stiffness 0.8, rope_length 2.5, z_rotation 10 | stats, skeptic / thread0/conf/env/rope.yaml |
| 강성 -> 시뮬레이터 매핑: s<0.5 에서 global_stiffness = s*2e-4(= s*1e-4/0.5), cluster_spacing = 2+8s. s>=0.5 에서 global_stiffness = (s-0.5)*4e-4+1e-4, cluster_spacing = 6+4(s-0.5). s=0.8 이면 global 2.2e-4, spacing 7.2. s=0.5 에서 연속(1e-4, 6), 기울기만 꺾임. 즉 강성은 global_stiffness와 cluster_spacing을 같이 바꾼다 | stats, skeptic / scenes.py rope_scene() (skeptic: scenes.py:27-32). prior는 지시문 기반 추정으로만 언급 |
| 원 코드의 `# stiffness = np.random.rand()` 주석: 원 코드베이스가 [0,1] 균등 표본이었던 흔적. 1.0 초과는 설계 범위 밖(추정). stats는 s<=1 이면 g 최대 3e-4(g0의 1.36배), 코드에 clipping이 없어 s>1 동작은 미확인 | skeptic scenes.py:25 / stats |
| 렌더링: draw_mesh=1, skinning_falloff=5.0, skinning_max_dist=100.0. 화면은 cluster에 skinning된 mesh. cluster_spacing이 바뀌면 외형이 바뀔 수 있음(skeptic 추정). stats도 spacing이 meshing에 쓰이는지는 확인 못 함 | skeptic scenes.py:57-58, 65 / stats |
| 장면 전역 상태 문제: set_scene은 FlexEnv.__init__ 에서만 호출, reset()은 장면을 다시 만들지 않음. pyflex.init은 프로세스당 1회(_PYFLEX_INITIALIZED). plan.py는 한 프로세스에 FlexEnv 10개를 만든다(SETTINGS.md:145). 서로 다른 θ의 env를 한 프로세스에 만들면 마지막 set_scene이 전역 장면을 정할 수 있고 get_property_params() 로그는 검증이 되지 못한다(skeptic 추정, 근거는 확인됨). 강성 주입 경로는 conf/env/{object_name}.yaml 하나뿐(FlexEnvWrapper.py:40-42) | skeptic / flex_env.py:63-66, 88 |
| 데이터에 θ 기록 없음: 로더는 states.pth, actions.pth, obses.pth만 읽고 property_params 저장/로드 경로가 없다. OSF 데이터의 강성이 0.8 고정인지 알 수 없다(README의 "불명"과 일치) | skeptic / deformable_env_dset.py. stats는 이를 다루지 않고 rope.yaml의 0.8을 학습 강성으로 취급 |
| set_states는 pyflex.set_positions만 호출(속도/cluster 상태 미설정) | skeptic / flex_env.py:700-703 |
| 마찰은 코드에 고정: Rope dynamicFriction 0.1, particleFriction 0.25. Granular dynamic_friction = 1.0 하드코딩(obj_params로 변경 불가). 확장하려면 코드 변경 필요(experimenter 몫) | stats, skeptic / scenes.py:35, 63, 158 |
| Rope MPC CD 0.933(10 instances, planning seed 99) 대 논문 0.41. 같은 모델/설정/seed 재실행 1.045. predictor lr 5e-5 재학습 1.157 | stats, skeptic / thread0/README.md. prior는 0.933 대 0.41과 Granular 0.216 대 0.26(양호)을 적음 |
| MPC 반복별 CD(10 instance 평균) 1.199, 1.320, 0.918, 0.686, 0.909, 0.933. 비단조(stats 6개 값, skeptic 5개 값 + 최종 0.933) | stats, skeptic / README |
| FleX는 실행 이력에 의존하고 프로세스 간 bit 재현 안 됨. 같은 행동 재생도 CD가 다름(iteration 5의 0.909 대 final 0.933). 다른 GPU 렌더 차이 "slightly" 기록 | stats, skeptic / README:29, 77, 100-103 |
| Rope world model은 num_hist=1, num_pred=1, frameskip=1(H=1)로 학습. upstream 기본은 num_hist 3, frameskip 5. 100 epoch | stats(SETTINGS.md §4.2), skeptic(README:48, train.yaml:45, 58) |
| 평가: n_evals=10, planning seed 99, CEM 300 samples/top 30/30 opt steps, goal_H=5, MPC 반복 5회 상한. Rope는 success 판정 없음(success = CD < 0 으로 항상 False), 지표는 CD뿐 | stats, skeptic / SETTINGS.md, FlexEnvWrapper.py:48-56 |
| 자원: Rope 전체 MPC 4.2 h(10 instance, GPU 공유), 15.6 min은 1 episode 단독. Rope 학습 1회 약 10.5 h(README:188), Rope+Granular 데이터 144 GB(README:124) | stats(MPC), skeptic(학습/데이터) / README |
| 기존 지적: cloth_scene에서 stiffness와 dynamicFriction이 같은 난수 sf의 함수라 구분 불가(lit_review.md:274) | skeptic / scenes.py:203-207 |
| 기준선 부재: random 행동/무행동 CD는 README에 기록되어 있지 않아 동적 범위를 모른다 | skeptic(확인), stats(headroom 점검 필요로 동일 지적) |

CD 잡음 요약: 같은 모델/seed에서 0.933 대 1.045(평균 차 0.112, 약 12%). per-instance SD는 현재 없음. stats는 효과가 이 잡음 바닥과 비슷하다고 보고, skeptic도 C4로 같은 지적.

## P4. 설계 위험 (관점별 병기)

### P4.1 H=1 민감도 비는 정의상 0
- 세 분석가 일치: H=1이고 θ가 입력에 없으면 같은 (z, a)에 같은 출력이므로 모델 출력의 θ 민감도는 항등적으로 0이다. 결과가 아니라 구조적 사실이므로 증거로 보고하지 않는다.
- prior: 분자(모델 예측 변화)와 분모(실제 물리 분기량)를 분리 보고. 의미 있는 질문은 (a) 분기량 대비 개방 루프 오차 증가, (b) θ' 관측의 시각 분리도, (c) 분리가 predictor 출력에 전달되는지. H=3에서야 이력으로 θ를 추정할 여지(RMA 논리).
- stats: 대안 정의 S_obs,k = D_vis,k / D_phys,k (노이즈 바닥 차감 후), 모델 쪽은 개방 루프 오차 증가분 Δ_k를 분모 없이 노이즈 바닥 대비로. 시각 분리도는 AUC. H=1 대 H=3은 H x θ 교호작용으로.
- skeptic(C2): 1단계가 실제로 재는 것은 시뮬레이터의 θ 분기량이며, "DINO-WM은 물리 파라미터에 둔감하다"로 쓰면 과장이다(고정 θ 데이터로 학습한 어떤 모델도 같은 결과). 더 나아가 θ 고정 데이터로 학습한 H=3도 θ를 쓸 학습 신호가 없어 민감도가 0 근처일 것(추정)이라, 2단계 H=1 대 H=3은 θ 다양화 데이터에서만 의미가 있다고 주장. prior와 stats는 이 마지막 점을 명시하지 않았다(한 명만 지적).

### P4.2 정규화 후회 R의 분모 불안정
- 세 분석가 일치: 분모가 0 근처면 폭발하므로 비율 단독 보고는 부적합.
- prior: 분모 하한 또는 사전 등록 최소 효과 크기, 절대 차이 + bootstrap CI 병기, 분모가 임계 미만이면 "정의 불가". 특정 문헌 인용 없음(추정).
- stats: 직접 시뮬레이션(가정 시뮬레이션, 절대값은 가정 의존). gap 평균 0.60, 0.30, 0.15 에서 mean-of-ratios 95% 구간이 [0.34, 0.66], [-1.42, 2.57], [-3.95, 5.70], ratio-of-means는 [0.39, 0.61], [0.27, 0.72], [-0.20, 1.19]. 둔감할수록 분모가 작아져 R이 정의 불가가 되므로 R은 둔감도 지표로 구조적으로 부적합. 대안 우선순위: (A) paired 차이/log 비, (B) 고정 척도 headroom H0 = E_init - E_demo, (C) ratio-of-means + cluster bootstrap과 "분모 CI가 0을 포함하면 미보고" 게이트, (D) 부호 기반 순위(10/10일 때 양측 정확 p = 0.00195, 9/10이면 0.0215).
- skeptic(I4): 비율 대신 절대 ΔCD와 paired bootstrap CI를 1차 지표로. 분모 CD_matched는 n=10에서 run 간 0.1 이상 흔들림.

### P4.3 Rope 재현 실패 / 바닥 효과
- 일치: CD 0.933 대 0.41로 기준 모델이 약해 "둔감"과 "원래 못함"이 구분되지 않을 수 있다. random/무행동 기준선이 필요하다.
- prior 대응: (a) 논문 수치가 아닌 우리 모델의 in-distribution(강성 0.8) 성능을 기준으로, (b) random-action/무행동/시뮬 oracle MPC 기준선 병기, (c) 가능하면 재현이 양호한 Granular 병행(단 마찰 하드코딩이라 코드 변경 필요).
- stats 대응: E_init(무행동), random, 학습 강성 CD를 같은 instance로 재서 headroom을 보임. 판정 후보 C5(아래 hypotheses 참조).
- skeptic 대응: θ=0.8 에서 random/no-op/기준 모델을 같은 인스턴스로 재고, 기준 모델이 random과 구분되지 않으면 폐루프 CD를 1차 지표로 쓰지 않음(P0-d). 결과는 "재현 실패 모델"에 대한 것이므로 "DINO-WM은..." 식 일반화는 과장.
- 의견 차이(oracle 기준선): prior는 시뮬 oracle MPC를 기준선 후보로 열거. skeptic은 FleX push 한 번에 수 초라 300 샘플 x 30 opt step이 사실상 불가능하다고 추정하고, 현실적 기준은 2단계 θ-일치 재학습 모델이라고 본다. stats는 oracle MPC를 언급하지 않는다.

### P4.4 "겉보기 동일" 전제와 강성 파라미터화
- 일치: 강성이 cluster_spacing도 바꿔 외형 경로가 열릴 수 있다. 시각 분리도 측정이 핵심 대조다.
- 강도 차이: prior는 코드를 읽지 않은 추정, stats는 spacing이 meshing에 쓰이는지 확인 못 한 추정, skeptic은 draw_mesh=1 skinning 근거로 이를 "치명(C1)" 위험으로 분류하고 동일 입자 위치를 θ별 장면에 set_positions 후 렌더해 DINOv2 patch feature를 비교하는 통제를 제안(비교 기준은 같은 θ의 다른 프로세스/GPU 렌더 차이).
- 격자 설계(stats): s 대신 물리량 global_stiffness 기준 로그 간격 권장. g/g0 = 1, 1/2, 1/4, 1/8 에 해당하는 s는 0.800, 0.525, 0.275, 0.1375 (cluster_spacing 7.2, 6.1, 4.2, 3.1). global_stiffness만 바꾸는 축을 따로 두기를 권고(코드 수정은 experimenter 몫). 안 되면 결과를 "s(= stiffness+spacing) 축"으로 명명. 최소 4-5 수준, 귀무 수준(θ0 대 θ0 다른 프로세스) 포함.
- 격자 범위 의견 차이: stats는 상향이 s<=1 로 제한돼 학습 범위 밖 위쪽 검증이 어렵고 아래쪽 위주를 권고. skeptic은 [0,1] 안에서 0.5 꺾임 양쪽을 포함하라고 하고 θ in {0.2, 0.5, 0.8, 1.0} 을 예시. prior는 0.8 주변 소폭과 먼 값 둘 다 포함.
- skeptic만 지적: θ가 실제로 적용됐는지 검증하지 않으면 조용한 무효 실행(C3, 위 P3의 장면 전역 상태). θ마다 별도 프로세스, 같은 시작/행동열의 θ별 입자 궤적 분기가 같은 θ 반복 분기 바닥보다 큰지 확인.

### P4.5 검정력과 표본 (n=10 부족)
- stats(noncentral t 직접 계산, paired t 양측, dz = 평균 짝 차이/짝 차이 SD): alpha 0.05, n=10 에서 dz=0.5/0.8/1.0/1.5 의 검정력 0.29/0.62/0.80/0.99. n=20: 0.56/0.92/0.99/1.0. n=30: 0.75/0.99/1.0/1.0. alpha 0.0167(Bonferroni 3), n=10: 0.15/0.40/0.60/0.94. alpha 0.0083(Bonferroni 6), n=10: 0.09/0.28/0.47/0.88. 80% 검정력 필요 n: alpha 0.05 에서 dz 0.5/0.8/1.0/1.5 -> 34/15/10/6, alpha 0.0167 에서 45/20/14/8. n=10 최소검출효과(80%)는 dz=1.0(alpha .05), 1.22(alpha .0167).
- stats 해석: n=10 은 dz>=1 의 큰 효과만 잡으며 "차이를 못 찾음"은 둔감의 증거가 아니다. 귀무 수용은 TOST로만 가능. 마진 +-ln(1.2)=0.18 이면 per-instance 로그 비 SD가 약 0.3 이하여야 n=10 에서 90% CI 반폭(1.83*SD/sqrt(10))이 마진 안(계산 0.17). 이 SD는 아직 모르는 값(추정)이며 파일럿으로 정해야 함. per-instance 짝 차이 SD 0.5 가정 시 0.112 차이는 dz=0.22(가정 시나리오).
- skeptic도 같은 방향: 잡음 바닥에서 θ 효과가 0.1~0.2 CD 이하면 n=10 으로 검출 불가, 30 이상 권장, 비용 확인 필요. prior: 원 논문 평가가 10 인스턴스뿐이라 분산이 클 것(추정), AdaptiGraph rope 이득이 작게(7.9%) 보고됐으므로 효과 크기 기준으로 검정력을 잡을 것.
- stats만: 지표별 표본 단위가 다르다. 개방 루프 오차/분기량은 (시작 상태, 행동열) 단위로 수백-수천 개를 쓸 수 있고 제한은 폐루프 CD뿐. instance당 약 25 분(4.2 h/10, GPU 공유, README로부터 계산)이면 30 instance x 4 수준 약 50 h, 그래서 폐루프는 소수 수준만 n=30 으로 하는 계층 설계 제안. 노이즈 바닥 측정법(재실행 노이즈 d0, K>=10, 행동열 M>=30, cluster bootstrap B>=2000, 시각 거리 노이즈 d0_vis), 다중 비교 가족 정의(1차는 dose-response 단조성 하나의 검정, 2차는 Holm 또는 효과 크기 + CI), pseudo-replication 경고, planning seed 99 하나로는 CEM/시뮬 분산이 반영 안 된다는 지적도 stats만.

## P5. 분석가 의견 종합 (phys_param_shift)

### 일치한 점
1. Thorpe et al.은 존재하나 DINO-WM/Rope 정량 근거는 아니며 수치 인용 금지 또는 제한 인용.
2. H=1 모델의 θ 민감도 비는 구조상 0이고, 1단계는 모델 성질이 아니라 시뮬레이터 분기량을 주로 잰다(표현 강도는 갈림, 아래).
3. R의 분모 불안정. 절대 차이 + paired bootstrap CI가 대안.
4. Rope 재현 실패(0.933 대 0.41)로 바닥 효과 위험. random/무행동 기준선 필요.
5. 강성이 cluster_spacing을 같이 바꿔 "겉보기 동일"이 깨질 수 있음.
6. n=10 은 부족, 귀무 비기각을 둔감으로 해석하면 안 됨.
7. 2단계 재학습은 비용이 크고 사람 승인 대상.
8. LeWM은 숨은 물리 파라미터 probe 선례가 아님.

### 갈린 점 (관점별 병기)
- 1단계 결과의 가치: prior는 1단계가 문헌 관행(AdaptiGraph w/o-adaptation, Thorpe "시각 고정, 물리 변경")과 맞고 저비용이라고 평가. skeptic은 1단계 단독으로는 CD 저하를 해석할 수 없고(과제 난이도 A2) 단독 결론으로 보고하지 말라고 주장하며, 전제 점검(P0) 통과 전 1단계/2단계 해석이 모두 막힌다고 봄. stats는 1단계 첫 작업을 θ0 재실행 파일럿(노이즈 SD 측정)으로 지정.
- 외형 경로의 심각도: prior/stats는 가능성(추정), skeptic은 치명으로 분류 (P4.4).
- oracle 기준선 가능성 (P4.3).
- 정규화 대안: stats는 고정 척도 headroom H0 = E_init - E_demo(처리와 독립) 제안, skeptic은 분모 하한/평가 불가 게이트와 θ-일치 모델 기준, prior는 하한/최소 효과 크기. 서로 다른 대안이며 하나로 합치지 않는다.
- 기준값 위치: prior는 우리 모델의 in-distribution(0.8) 성능, stats는 E_init/random/학습 강성 3종 headroom, skeptic은 random 대비 paired CI.
- 격자 범위 (P4.4).
- 학습 강성 가정: stats는 0.8 학습 모델에 θ 변경 평가를 기본 틀로 둠. skeptic은 OSF 데이터가 θ 다양화로 생성됐을 가능성을 배제 못 한다고 보고(I1) 검증 방법(검증 에피소드 재생 기반 θ 추정)을 제안. 이 경우 θ는 shift가 아니라 학습 분포 안이 된다.
- 2단계 설계 규모: stats는 학습 seed 3 x 강성 3, θ-조건부와 H=1/H=3까지 곱하면 모델 18 개 이상. skeptic은 극단 θ 하나(예 0.2)만 먼저 데이터 생성/재학습해 CD_matched를 얻는 최소 형태를 먼저 하고 나머지는 결과를 본 뒤 승인. prior는 2단계를 DR / oracle conditioning / RMA식 이력 추론 대응으로 설명하며 H-C 최소 효과 크기 참고치로 AdaptiGraph rope 이득 약 8%를 제시(참고치일 뿐 011에서의 검증된 값 아님).
- 확신도 자기평가: prior 중간, stats 중간-낮음(선행연구 프로토콜과 임계값은 낮음), skeptic 중간.

### 한 명만 지적한 점
- prior만: PokeWorld의 "probe 가능성 대 예측 의존성" 구분, PLUME, DINO-WM 원문 궤적 길이 20 대 5 불일치, Granular 재현 양호(0.216 대 0.26), 학습 범위 내삽/외삽 분리(AdaptiGraph ±20%).
- stats만: 검정력 표와 TOST 마진 조건, 노이즈 바닥 추정 절차, 로그 격자, 다중 비교 가족 정의, probe 통제(에피소드 단위 분할, 라벨 섞기, 무작위 초기화 인코더, 선택성), goal 상태 생성의 θ 의존 가능성(goal을 학습 강성 시뮬레이터로 생성해 고정 권장, 추정), Chamfer 대신 per-particle L2, 최종 CD 대 최선 반복 사전 지정.
- skeptic만: 장면 전역 상태로 인한 무효 θ(C3), 데이터 θ 기록 없음(I1), 시작 상태 이완 drift와 no-op 통제(I2/A3), 목표 latent 이동(A4), 플랫폼(Colab/PyFlex docker 빌드, GPU 혼합) 변경이 기준선을 바꿈(I6, Colab docker 불가는 일반 지식 추정), probe 배치 누수(I7), 준정적 push에서 θ 분기가 작을 수 있음(I8), H=1 대 H=3 비교의 컨텍스트 길이 혼동과 θ 고정 데이터 H=3 대조(I9), PhysiCalWorld, Physion++, CaDM, PIN-WM, #26 조기 종료는 Rope에서 일어나지 않음(M2), flex_env.py:516 NaN 검사로 불안정 사례 가능성(추정).

## P6. 미확인 / 한계 (phys_param_shift)
- Thorpe의 정량 수치 없음/미확인, 저장소(pvwm) 미확인, 후속 논문(2607.00673) 내용 미열람.
- AdaptiGraph의 표본 수/seed 수/CI는 stats가 확인 못 함. 7.9% 등은 prior가 요약 모델 경유로 읽은 값이라 원문 표 재확인 필요.
- PhysiCalWorld의 arXiv ID와 수치(PushT IoU 51.5 -> 60.9)는 미확인.
- T2-z 수치는 이 문서 2.5절 전사이며 원문 직접 미확인.
- 기억 기반 인용(DR, UP-OSI, Nagabandi, Hewitt & Liang, Belinkov, Garrido V-JEPA)은 미확인.
- 코드: cluster_spacing이 입자 수/메시/렌더에 미치는 실제 영향, s>1 동작, goal 상태 생성의 θ 의존, 시작 상태 이완의 크기, OSF 데이터의 학습 강성 분포는 모두 미확인(추정).
- 민감도 비 S의 정확한 정의는 stats가 계획 문서에서 가져오지 못해 일반형으로 논했다.
- stats의 노이즈 시나리오(R 시뮬레이션, dz=0.22 등)와 임계값(3, 0.75, 0.9, 1.2, 0.2, 0.1)은 가정 또는 관습적 선택이며 근거가 약하다(stats 명시).
- 이 절은 어떤 가설도 확정하지 않는다. 가설 후보는 notes/hypotheses.md 에 별도(미확정)로 적혀 있다.

## size_explicit (2026-11-16, 문헌·자료 종합)

종합 대상: notes/research/prior_size_explicit.md (이하 prior), stats_size_explicit.md (stats), skeptic_size_explicit.md (skeptic). 세 파일은 서로의 파일을 읽지 않고 독립적으로 쓰였다(각 파일 머리말). 배경 참고: notes/specs/size_explicit_guide.md (4절 후보 A1/A2/A3/B1/B2/B3, 3.5절 점검표). 이 절의 모든 수치와 주장은 세 파일에서 옮긴 것이며 출처를 `[분석가 절]` 로 표기했다. 새 수치, 새 인용은 없다. 015 는 /review-experiment 전이므로 015 와 관련된 모든 내용은 "리뷰 전 관측" 이며 결론이 아니다.

### 1. 한 문단 요약

세 분석가 모두 A1(면적 통제 후 남는 크기 설명력, CPU 재분석)을 1순위로 두었고, B1(oracle 크기 조건화)은 GPU 승인이 필요한 그다음 후보로, B3 는 B1 평가에 포함하고 B2 는 B1 결과에 의존하는 것으로 보았다. 의견이 갈리는 부분이 많다. A2 는 prior 5순위(015 리뷰가 "사용" 으로 확인할 때만), stats 3순위(조건부, 파일럿 먼저), skeptic "하지 말 것"(레벨 평균 교체 버전)이다. A3 는 prior 3순위, stats 4순위(A1 보조로 합침), skeptic 2순위(범위 축소)다. B1 의 주 지표도 stats(전이 판독 R², 디코더 비의존)와 skeptic(크기 레이블을 쓰지 않는 동역학 오차; 판독 R² 는 "레이블 메아리" 위험으로 보조)이 반대 방향이다. 015 관측의 해석도 갈린다. prior 와 stats 는 "copy-through 이면" 이라는 조건부 추정으로 쓰고, skeptic 은 완전한 복사는 moved = 0 이므로 방향이 반대일 수 있고 "일부만 전달 + 기준점 문제" 가 더 맞다고 추정한다(리뷰 전). 확신 수준은 prior "중간-낮음" [prior 확신도], stats "중간" [stats 13절], skeptic 은 항목별 높음/중간/낮음 [skeptic 확신도]. 외부 문헌은 prior 만 조사했고 대부분 검색 요약 수준이며, 우리 설정(DINO 패치 특징 + 크기=화면 면적 중복)으로의 이전은 어느 문헌도 검증하지 않았다 [prior 확신도]. 이 절은 어떤 가설도 확정하지 않는다.

### 2. 세 분석가가 일치한 점

1. **A1 이 1순위.** CPU 이고 재학습이 없으며, 결과가 0 이든 양수든 정보가 있다. prior 는 "싸고 정보가 큼" [prior 우선순위 표], stats 는 "어떤 결과가 나와도 정보가 있다(0 이면 면적 재발견, 양이면 동역학 단서)" [stats 11절 1], skeptic 은 "결과가 0 이어도 정보가 있다" [skeptic 5절 표]. 세 명 모두 random-init 귀무를 같은 방식으로 재서 차감하도록 요구한다 [prior 3절 A1, stats 3.3절, skeptic 2.1절 2번, 5절].
2. **B3(외삽)는 별도 실험이 아니라 B1 평가에 포함.** prior "B1 에 포함, 외삽 크기 2개뿐이라 통계력 낮음" [prior 3절 B3], stats "2 수준이라 크기 단위 검정 불가, 사전 지정 층으로" [stats 8절], skeptic "B1 평가 행에 포함, 보고만" [skeptic 2.7절]. 조건 입력은 외삽을 허용하는 연속 스칼라여야 한다는 점도 세 파일에 나온다(prior: 임베딩 테이블/one-hot 은 외삽 불가 [3절 B1 3번], stats: 범주 임베딩이면 외삽 검사 불가 [8절], skeptic: 연속 대 범주형 조건 arm 비교 필요 [2.5절 2번]).
3. **B2 는 B1 결과에 의존.** prior "B1 이득 확인 후" [우선순위 표], stats "M_oracle - M_none 이 B1 의 MDE 이상일 때만" [7절], skeptic "B1 반사실 검사가 레이블 메아리 지수를 넘고 A3 가 면적 궤적 이상일 때만" [5절]. 게이트의 엄격도는 갈린다(3절 참고).
4. **A3 는 "시간 순서 섞기" 대조만으로 부족하고 정지/면적 이력 baseline 이 필요.** prior 는 "첫 프레임 N회 반복" 대조 [3절 A3 (i)], stats 는 D_A3 = Δ_hist(DINO) - Δ_hist(mask) 로 mask 이력 이득을 차감 [5절], skeptic 은 마스크 면적 시계열 baseline 과 정지 baseline 평균 대조 [2.3절 1번].
5. **레벨 평균 교체형 A2 는 위험이 있고 015 결과와 귀무 측정에 묶인다.** 위험의 내용은 서로 다르다(prior: copy-through 이면 오차 최소화가 입력 변위와의 거리 비교로 퇴화 [3절 A2], stats: 015 에서 random-init 의 `moved` 가 학습 모델보다 크고 귀무가 포화하므로 persistence + 레벨평균 분류기 귀무가 필수 [1.4절, 4절], skeptic: 편집이 원천 레벨 S 를 알아야 해 순환이고 L=S 가 자명한 승리 [2.2절]). 우선순위 결론은 갈린다(3절).
6. **조건이 실제로 쓰이는지는 반사실(조건 값 교체) 개입으로 본다.** prior B1 주의 1 과 N3 [3절, 4절], stats 보조 지표 γ [6.1절], skeptic 2.5절. 단, skeptic 은 이 검사가 "크기를 안다" 를 보이지 못한다고 본다(3절 참고).
7. **015 는 리뷰 전이며 해석을 확정하지 않는다.** prior [3절 A2, 확인 못 한 것], stats [1.4절, 12절], skeptic [3절 머리말, 확인 못 한 것] 모두 같은 표시를 했다.
8. **판정 문턱과 지표는 결과 전에 사전 고정한다.** prior [A1 주의, "probe 용량을 사전에 고정" 5절 5번], stats [2절 "판정 문턱은 결과 보기 전 고정", 9절 점검표 6], skeptic [2절 각 후보 "사전 등록 항목", 4절]. 단 stats 는 자신이 제안한 수치 기준(0.03, 0.05, 0.10 등)이 "결과 이전의 임의 설정" 이라고 스스로 밝혔다 [stats 13절].

### 3. 의견이 갈린 점

각 항목은 누가 무엇을 말했는지를 그대로 적는다. 한쪽을 고르지 않는다.

**3.1 A2 의 우선순위와 실행 여부**
- prior: 5순위. "재학습 없는 A2 는 015 리뷰가 사용으로 확인할 때만". 015 가 copy-through 로 판정되면 A2 하락, 사용 판정이면 상승. 대안으로 N1(B1 조건 모델 위에서 역추정)을 4순위로 제시 [prior 우선순위 표, 3절 A2, 4절 N1].
- stats: 3순위, 조건부. 3개 학습 크기의 3-way 로 한정하면 CPU 로 해볼 만하나 D_eff 를 모르므로 에피소드별 오차 분포 파일럿을 먼저 하고 본 실험 여부를 결정. 귀무(persistence + 레벨평균, random-init)를 포함 [stats 11절 3, 4절].
- skeptic: "하지 말 것"(레벨 평균 교체 버전). 순환, L=S 자명한 승리, 015 기하 인공물 상속. B1 조건 입력 버전으로만, B1 반사실 검사가 레이블 메아리를 넘은 경우에 나중에 재검토 [skeptic 2.2절, 5절].

**3.2 A3 의 순위와 성격**
- prior: 3순위(중상). 문헌 전체가 이력을 쓴다. 대조(첫 프레임 반복, 행동 포함 vs 제외)를 넣으면 싸고 해석 가능 [prior 3절 A3, 우선순위 표].
- stats: 4순위. mask 이력만으로 이미 후기 R² 가 단일 프레임 0.503 에서 4프레임 0.716 으로 +0.213 오르므로(3개 학습 크기, 5겹 CV) DINO 가 그 위에 더하는 양을 재는 설계가 아니면 이득이 없다. A1 과 같은 캐시로 하므로 A1 의 보조로 합칠 것을 권함 [stats 5절, 11절 4, 3.1절].
- skeptic: 2순위(범위 축소). world model 의 성질이 아니라 "이 데이터에서 크기가 동역학으로 식별 가능한가" 라는 데이터 수준 양성 대조로 한정. B2 추정기의 상한 역할 [skeptic 2.3절 2번, 5절 표].

**3.3 B1 의 주 지표**
- stats: 후기 rollout step 12 의 크기 판독 전이 R²(unseen, 고정 판독기). 근거는 디코더 비의존, seed sd 0.0158, (b)-(a) 갭 0.42, 인코더 천장까지 여유 0.30(006 results 키는 stats 6.1절). 대안으로 open-loop 면적 기울기 β12 는 붕괴 run 과 큰 sd 때문에 보조 [stats 6.1절, 6.2절].
- skeptic: 크기 판독 R² 와 open-loop 면적비는 둘 다 크기 레이블을 정답으로 쓰므로 oracle 조건이 레이블 메아리로 지표를 올릴 수 있다. 이 둘을 보조로 내리고 주 지표는 크기 레이블을 쓰지 않는 동역학 오차(persistence 정규화 움직임 오차, 시각 384 차원만)로 하며 판독기는 384 차원으로 제한하고 assert 로 막는다 [skeptic 2.4절 (가) 1번, C6].
- prior: 판독 R² 와 동역학 오차 중 하나를 고르지 않았다. 조건 사용의 직접 검사는 반사실 조건화(학습 중 shuffle arm + 평가 시 크기 값 스윕)이고 N3 로 스윕 곡선의 기울기를 persistence 대비 단일 지표로 사전 지정하자고 제안 [prior 3절 B1 주의 1, 4절 N3].
- 같은 질문(oracle 이 단지 판독 지표를 올리는 것인가)에 대해 stats 는 단점으로 "oracle 입력이 예측 잠재에 크기 외의 방식으로 흔적을 남기면 고정 판독기가 오보정될 수 있다(추정)" 만 언급하고 주 지표는 유지했다 [stats 6.1절].

**3.4 "셔플 arm" 대 "상수 조건 arm"**
- prior: 학습 중 shuffle arm 과 평가 시 크기 값 스윕을 모두 필요하다고 본다 [prior 3절 B1 주의 1].
- stats: arm 은 없음 / oracle / 셔플이고 핵심 대비는 oracle vs 셔플. 성공 기준 (3)에서 셔플 arm 이 학습을 해치지 않는지 확인 [stats 6절 제목, 6.3절].
- skeptic: 셔플 arm 은 "오도하는 입력을 무시하라" 를 학습하므로 oracle 과의 차이에 "정보 있음" 과 "무시 학습 여부" 가 섞인다. 상수 조건 arm(정보 0, 오도 없음)이 더 깨끗한 "차원만 추가" 대조이고, 더 싼 시험 시점 대조(oracle 모델에 조건 셔플, 조건 고정)로 학습 효과와 사용 효과를 분리할 수 있다 [skeptic 2.4절 (다)].

**3.5 반사실 검사가 "크기를 안다" 를 보이는가**
- prior: 반사실 조건화가 조건 사용의 직접 검사이며(개입으로 봐야 함 [prior 5절 4번]) 015 가 copy-through 로 판정되면 B1 반사실 검사의 중요도가 상승. 한계로 조건이 면적과 중복되어 무시될 위험을 지적 [prior 3절 B1].
- skeptic: 학습에서 조건과 이미지가 100% 중복이므로 충돌 입력의 반응은 "중복 단서 사이의 임의 가중치" 를 잰다. cue-dropout 또는 이미지 열화를 학습에 넣거나 "단서 가중치 측정" 이라고 이름 붙일 것. 움직임 성분과 정지(겉모습) 성분을 분리해 움직임으로만 판정 [skeptic 2.5절].
- stats: γ(같은 (z,a) 에 조건 c 만 바꿨을 때의 예측 log 면적 기울기)를 보조 지표로 두고 성공 기준 (2)에 포함. 중복 단서 문제는 별도로 다루지 않았다 [stats 6.1절, 6.3절].

**3.6 중복 정보 문제에 대한 대응**
- prior: 조건이 면적과 중복되어 무시될 수 있고 이 데이터에서는 한계 이득이 구조적으로 작을 수 있다("B1 이 이득 없음으로 나올 가장 큰 이유 후보"). 대응으로 조건 dropout 이 아니라 "조건이 필요한 학습 신호" 를 언급하나, 같은 면적 비율에 다른 값이 데이터에 없다고 적었다 [prior 3절 B1 주의 2]. N2(면적 단서를 교란한 평가)를 제안했으나 시뮬레이터 접근성은 미확인 [prior 4절 N2].
- skeptic: cue-dropout, 이미지 열화, 짝 시뮬레이션(시뮬레이터 접근 가능성 미확인), 범주형 조건 arm [skeptic 2.5절].
- stats: 이 문제를 직접 다루지 않았다.

**3.7 seed 수**
- stats: arm 당 3 seed 의 MDE 는 약 3.1 sd(양측 .05, 검정력 .8), 확정 비교는 arm 당 5 seed 를 권장(MDE 2.02 sd, 정확 순열 최소 양측 p 0.0079). 3 seed 는 탐색용이고 결론은 약하게 쓴다 [stats 0절 5, 6.2절, 6.3절].
- prior, skeptic: seed 수를 권고하지 않았다. skeptic 은 B1 전에 GPU 소량 코드 점검 실행을 권고했다 [skeptic 5절 추가 실험 2].

**3.8 B1 의 "(a) + oracle" arm**
- skeptic: "하지 말 것". 조건이 상수라 조건→출력 사상이 학습되지 않고 정규화 폭발 위험(C4, C7). 넣는다면 "조건이 상수인 arm" 으로만 해석 [skeptic 5절 표, 2.4절 C7].
- prior, stats: 이 arm 에 대한 의견을 적지 않았다.

**3.9 015 관측의 해석 방향 (리뷰 전 관측)**
- prior: 015 의 레벨 평균 교체가 copy-through 였다면(지침서 3.4, 리뷰 전) A2 가 퇴화한다. 판정 의존을 한 줄로 정리: copy-through 이면 A2 하락, B1/N3 상승, 사용이면 A2 상승 [prior 3절 A2, 우선순위 표 아래].
- stats: 관측 수치만 보고. `moved` (b) trained 평균 1.4341, (a) 1.4059, (b) random-init 1.5336 (trained(b) - random = -0.0995), `diff_normmatched` (b) 1.4750, random-init 1.5152. (b)-(a) 는 `moved` +0.0282 (Welch t=1.02, p=0.36)로 seed 단위로 구별되지 않는다. 문턱 `min_moved` 0.1 은 random-init 값 1.53 보다 훨씬 낮아 검출 지표로 정보가 없다. random-init 이 학습 모델보다 크다는 점이 입력 변위 통과(copy-through)와 맞는다는 것은 추정이며 014 리뷰가 필요하다 [stats 1.4절, 4.2절].
- skeptic: 완전한 copy-through predictor 의 `moved` 는 0 이고 고정 출력 predictor 는 -copy_through_real(+2.17 ~ +2.64)이므로 "완전한 copy-through" 는 moved > 1 을 설명하지 못한다. 대안 추정은 "shift 를 일부만 전달 + 기준점 문제". 쌍별 (b) 판정값 / |copy_through_real| 이 0.589-0.690 으로 거의 일정하다는 산술, random-init(1.5115-1.5197)이 학습 모델(1.475 / 1.463)보다 크다는 점을 근거로 듦. 이 해석은 results.json 요약값의 산술이며 에피소드별로 검증하지 않았다(추정). 지침서 3.4 의 방향이 반대일 수 있다고 지적 [skeptic 0절 1, 3.1-3.2절, 확인 못 한 것].
- 세 명이 같은 점: random-init 이 학습 모델보다 큰 값을 낸다는 관측값(stats 1.5336 대 1.4341, skeptic 1.5115-1.5197 대 1.475/1.463; 키가 다른 값이라 직접 비교하지 않음)과 015 가 리뷰 전이라는 점. 어느 해석(copy-through 인지 부분 전달인지)이 맞는지는 이 자료로 결정되지 않는다. skeptic 은 014 와의 관계가 미정이라고 적었다(015 산술은 출력이 shift 를 대부분 전달하지 않는 쪽) [skeptic 확인 못 한 것].

**3.10 기존 체크포인트(002 (b)) 재사용 여부**
- stats: "없음" arm 에 002 (b) 체크포인트 3개를 재사용하면 비용이 줄지만, 학습 설정(에폭, 데이터 순서, 추가 입력 차원으로 인한 초기화 난수 소비)이 같은지 확인되지 않으면 arm 간 비교가 교란된다. "같은 설정으로 새로 학습한 없음 arm 을 추가하는 편이 안전" [stats 6.3절].
- skeptic: 재사용하지 말고 같은 코드, 같은 데이터, 같은 step 으로 다시 학습. 이유는 002 (b) 가 900 에피소드, 재개 run 혼재, `val()` no_grad 를 지운 패치 사용이고, 지침서 4절 B1 의 "기존 체크포인트 재사용" 과 "같은 2000 에피소드" 가 서로 맞지 않는다는 것 [skeptic 1.1절 (iii), 4절 18].
- prior: 의견 없음. (stats 는 재사용을 조건부 선택지로, skeptic 은 금지로 둔다는 정도 차이이며 둘 다 새 학습 arm 이 더 안전하다고 본다.)

**3.11 A1 의 정의와 "동역학 단서" 라는 용어**
- skeptic: 모델이 `num_hist 1` 이므로 predictor 은닉은 한 프레임 + 행동의 함수다. 면적 외 설명력이 있어도 "면적 이외 정지 단서" 이지 동역학 단서가 아니다. 질문을 "면적 이외 정지 단서가 predictor 층에 random-init 보다 더 있는가" 로 재정의하고 "동역학" 이라는 말은 A3 나 다중 프레임 모델에만 쓸 것 [skeptic 0절 6, 2.1절 1번].
- prior: 프레임 간 면적 변화(동역학) 대 첫 프레임 면적(정지)을 분리하는 것이 현실적이라고 서술 [prior 3절 A1 (ii)].
- stats: 평가 창을 후기 프레임(8-11)으로 한정하고 5개 mask 특징을 통제한 D_A1 을 제안. 단, rollout 문맥 프레임이 프레임 0 이라는 점(`num_hist = 1`)은 A3 절에서 언급 [stats 3.3절, 5절].

**3.12 B2 의 게이트 엄격도**
- prior: B1 이득이 있을 때, 추정기 학습 분포 문제를 고려 [우선순위 표, 3절 B2].
- stats: M_oracle - M_none 이 B1 의 MDE 이상일 때만 G 를 해석. 비열등성(마진 0.25 x 갭, 임의) 판정 [stats 7절].
- skeptic: 지침서보다 엄격하게, 반사실 검사가 레이블 메아리를 넘고 A3 가 면적 궤적 이상일 때만. oracle 의 "이득" 이 레이블 메아리일 수 있기 때문. 대조로 "마스크 면적 판독기 추정값" 을 조건으로 쓰는 arm [skeptic 2.6절, 5절].

**3.13 B1 의 순위와 선행 조건**
- prior: 2순위(높음, GPU 승인) [우선순위 표]. stats: 2순위, arm 당 5 seed 와 붕괴 제외 규칙 [11절 2]. skeptic: 3순위, "수정 후에만"(C1-C7 차단, 동역학 오차 주 지표, 상수 조건 arm, 시험 시점 셔플/고정, cue-dropout, 기준 arm 새로 학습) 및 015 리뷰와 A3 뒤 [5절 표].

**3.14 문헌이 시사하는 방향과 skeptic 의 전제 감사**
- prior: 문헌(P1, P3, P7)이 B1 방향("명시 조건 > 암묵 추론")을 가장 일관되게 지지, 단 RL/입자 상태 설정이라 DINO 패치 특징으로의 이전은 미검증(추정) [prior 3절 B1].
- skeptic: 문헌을 검색하지 않았고, 전제 1("다중이 단일보다 낫다")은 002/006 의 (b) 대 `single_ind` 에서만 성립하며 003 에서 `single_a248`(0.527/0.577/0.552)이 `mix_adjacent`(0.415/0.502)보다 높아 "다중" 과 "끝 크기/넓은 범위 포함" 이 분리되지 않았다고 지적(추정, 003 은 not_evaluable) [skeptic 0절 3, 1.1절]. 전제 2 도 "추출은 쉽고 제거 유지가 어렵다" 로 수정 [skeptic 1.2절].
- stats: 전제 감사는 하지 않았다.

### 4. 한 명만 지적한 점

**prior 만**
- 후보 N1: B1 조건 모델로 역추정(조건 값 최적화). 조건이 무시되는 모델이면 추정 불가이므로 실패 자체가 진단이 된다. B1 과 같은 체크포인트에 CPU 추론만 추가 [prior 4절 N1].
- 후보 N2: 면적 단서를 교란한 평가(면적과 동역학 단서가 어긋난 입력). 데이터 생성 비용 큼, 시뮬레이터 접근성 미확인, 선행 이름 붙은 방법 못 찾음 [prior 4절 N2].
- 후보 N3: 반사실 조건화의 양-반응 곡선(조건 값 스윕에서 단조성과 기울기, persistence 대비 단일 지표) [prior 4절 N3].
- 주입 방식 정리(FiLM/adaLN 계열은 스칼라 전역 조건의 표준, DINO-WM 은 패치별 concat, 추가 토큰은 DiT 에서 adaLN 보다 못하다고 보고됨, 단 생성 과제). 최소 변경은 proprio 슬롯(데이터 로더만 변경, proprio_encoder 구조/emb 차원은 열어 보지 않음). adaLN-Zero 사용 시 게이트 크기를 로그로 남길 것(조건이 중복 정보면 0 근처로 남을 수 있음, 추정) [prior 1.5절, 2절, 3절 B1].
- oracle 이 상한이라는 가정은 위험(P7: 추정 μ 를 쓴 정책이 실제 μ 를 준 정책보다 나았다고 초록에서 보고; B2 에서 oracle-추정 gap 이 음수일 수 있음) [prior 1.2절, 5절 2번].
- 추정기는 이력과 행동을 함께 입력(P7, P8, P9), A3 에서 행동 포함 vs 제외 비교 권고. RMA 식 on-policy 추정기 학습에 대응하는 것은 자기 rollout latent 에 대한 학습이며 이는 rollout 에서 판독 R² 하락과 직결(추정) [prior 3절 A3, B2, 5절 3, 6번].
- probe 용량 사전 고정(고용량 probe 는 selectivity 가 낮을 수 있음, P14), P11 식 순열 불변 집합 encoder 대 순서 있는 encoder 비교 가능(추정) [prior 1.4절, 3절 A3].
- "정지 단서 대 동역학 단서를 분리하는 표준 방법" 문헌은 찾지 못함, A1 은 문헌 선례라고 주장하지 않음 [prior 1.4절].

**stats 만**
- 독립 단위 구분: 인코더 토큰 변형(A1/A3)은 동결 인코더라 학습 seed 변동이 없고(`r2|encoder|unseen` sd 0.0000) 일반화 단위는 9개 크기, predictor 은닉/B 갈래는 학습 seed 3개(df=2, t=4.303, 반폭 2.48 sd) [stats 0절 1, 2절]. (skeptic 도 인코더 동결을 지적하나 결론은 "A1/A3 가 (a)/(b) 를 구분하지 못함" 으로 다른 각도 [skeptic 2.1절 2번, 4절 11].)
- A1 식별 가능성: 평가 샘플 900개에서 log 면적과 크기 라벨의 R² 는 초기 프레임 0.934(VIF 15.3), 후기 프레임 0.589(VIF 2.4). 학습 3개 크기의 프레임 0 에서는 면적만으로 R² = 1.000. 따라서 "면적 통제 후 남는 설명력" 은 후기 프레임(8-11)에서만 식별 가능 [stats 0절 2, 3.1절, 3.2절]. A1 의 여유가 작다: 002 후기 all 에서 DINO 0.851, random-init 0.765, mask 0.782(DINO - mask = 0.069). 004 predictor m=6 학습 - random-init 차이는 후기 interp +0.048, extrap -0.000, all +0.003 [stats 0절 3, 1.2절]. D_A1 자체는 z 캐시가 로컬에 없어 계산하지 못함 [stats 3.3절].
- A0 "자명성 점검": 로컬 `tasks_*.npz` 로 "크기 정보가 어느 프레임에서 면적으로 자명한가" 를 크기별·프레임별로 확정하는 CPU 작업(몇 분). 별도 후보로 둘지는 사람이 정할 것 [stats 11절 끝].
- 지표 정의 민감성: 같은 모델에서 k=12 면적비가 정의에 따라 a026 이 3.99(에피소드별 비의 평균) 대 2.36(평균의 비)로 다르므로 지표 정의를 사전 고정해야 한다 [stats 1.3절 (1)(2)].
- 디코더 붕괴: 003 의 12 run 중 2건(기울기 0.000)이 붕괴. p = 2/18 로 가정하면 6, 9, 12, 15 run 중 1건 이상 붕괴 확률이 각각 0.51, 0.65, 0.76, 0.83. 붕괴 제외 규칙을 사전에 정하고 제외 후 arm 당 n ≥ 3 이 남는지 확인. 이 붕괴율은 추정이다 [stats 1.3절 (3), 6.3절, 12절].
- MDE 표(전이 R² step12 (b) sd 0.0158 → n=3 에서 0.049, n=5 에서 0.032 등), 순열 검정 최소 p(3 대 3 양측 0.10), sd 추정(df=2)의 불확실성 [0.52x, 6.3x] [stats 2절, 6.2절]. 3 대 3 에서 순위 기반 유의성은 원리적으로 불가능하므로 seed 단위 유의성은 주장하지 않는다는 보고 방식 [stats 6.2절].
- A2: 013 gate 의 `ratio_other_over_same` 이 1.039-1.459(6쌍 중 1쌍이 문턱 1.1 미달)로 레벨 간 구분이 약함. 이 값은 predictor 에 후보를 넣은 오차가 아니다. 쌍별 정확도 가우시안 모형은 가정이며 D_eff 는 확인하지 못함 [stats 4.2절, 12절]. 3-way 정확도 N=300, 귀무 0.333 에서 참 정확도 0.40 의 단측 .05 검정력 약 0.78 [stats 4.1절].
- 015 문턱 문제: `success.min_moved` 0.1 이 random-init 값 1.53 보다 훨씬 낮아 정보가 없다(리뷰 전 관측) [stats 1.4절].
- B2: 갭 폐쇄율 G 대신 비열등성 판정, 추정 정확도에 대한 M_est 기대 곡선(선형 혼합 모형, 추정)을 먼저 그릴 것 [stats 7절].
- B3: 외삽 오차 E_ext 를 평균의 비가 아닌 group-mean log 의 차이의 절댓값으로 정의 [stats 8절].
- seed 쌍대 설계(arm 간 평가 에피소드, 판독기, 초기화 seed 공유)로 분산 감소 가능성(추정, 쌍대 상관은 측정하지 않음) [stats 6.3절].

**skeptic 만**
- B1 코드 경로 위험 C1-C7 (thread0 기준, 실제 acwm 학습 코드와 같은지는 미확인) [skeptic 2.4절 (나)]: C1 z_loss 가 proprio 차원을 포함해 상수 조건 예측 항이 생김, C2 rollout 에서 조건이 step 1 뒤에 예측값으로 되먹임되어 oracle 이 사라짐, C3 학습되는 proprio 인코더가 조건을 소거 가능(추정), C4 데이터셋별 정규화로 단일 크기 arm/레벨별 평가셋의 조건이 0 이 되거나 폭발(acwm 쪽 경로는 미확인, 추정), C5 LayerNorm 이 조건과 시각 차원을 섞음(추정), C6 판독기가 조건 차원을 읽을 위험(판독 코드 미확인), C7 (a)+oracle 의 상수 조건. 각각 check 단계 assert/단위 테스트로 막을 것.
- "레이블 메아리" 개념과 지수(이미지를 고정하고 조건만 바꿨을 때의 판독 기울기)를 사전 등록 [skeptic 2.4절 (가) 1번].
- 레벨 정체성 교란: 크기 9종이 레벨별로 따로 생성된 데이터셋이므로 생성 부산물이 크기와 완전 상관(추정). leave-one-level-out 평가, 행동 통계만으로 읽는 baseline, 일반화 단위는 9개 레벨 [skeptic 2.1절 4번, 4절 13].
- 인코더 동결(`train.yaml: train_encoder: False`)이므로 인코더 위 A1/A3 는 (a)/(b) 에서 같은 값이고 predictor 블록 판독도 random-init 과 거의 같다(004 4.3 의 extrap 0.8487 대 0.8525, seed 0 한 줄) [skeptic 0절 5, 1.2절].
- 같은 test 에피소드 반복 사용(001-015 가 레벨당 같은 test 100 에피소드)으로 설계 선택이 결과를 본 뒤 누적되었다. 주 판정용 새 held-out 에피소드를 남길 것 [skeptic 4절 17].
- 015 형식 `moved` 를 B1 반사실 지표로 재사용 금지(기준점 재유도 없이는 같은 인공물) [skeptic 5절 표, 2.5절 4번]. 기준점 없는 지표 문제(고정 출력/복사 기준점 사전 유도), "보고만" 기준선이 판정값보다 클 때의 해석 문구 사전 지정 [skeptic 4절 10, 19].
- 015 리뷰에서 확인할 항목 6개(기준점 정규화, d 투영을 맞춘 가짜, Δ̂ 기준 변경, 대조 종류별 비교, 학습-random-init 차이 기록, `git_status_dirty: true` 원인과 판정 코드의 config 문턱 읽기) [skeptic 3.3절]. 015 사전 수치의 일부(`random_init...` 1.5115-1.5197, `copy_through_real` -2.17 ~ -2.64)는 리뷰 전 관측이다.
- A2 의 음성 대조 역이용: 정지 구간에서도 정답을 맞히면 인공물 신호로 사전 반증 조건에 등록 [skeptic 2.2절 5번].
- 점검표 3.5 에 추가할 함정 10-19 [skeptic 4절].
- B3: 조건 학습 레벨 수를 늘리는 arm(5-6 레벨, 총 에피소드 고정)은 비용이 늘어 사람 결정 [skeptic 2.7절 3번]. B2 추정기 입력 프레임 인덱스가 예측 시점 이전인지 단위 테스트(누수) [skeptic 2.6절 2번].

**두 명만 일치 (나머지 한 명은 언급 없음)**
- 조건이 이미지 면적과 중복되어 무시될 수 있다: prior [3절 B1 주의 2], skeptic [2.4절 (가) 2번]. stats 는 이 위험을 직접 서술하지 않았다. 또한 skeptic 은 반대 경로로, 조건이 정확한 값이라 레벨별 평균 움직임을 고르는 조회표처럼 쓰일 수 있다고 본다 [2.4절 (가) 3번].
- 인코더 동결 시 seed 변동이 없다/(a)(b) 구분 불가: stats [0절 1], skeptic [0절 5].

### 5. 후보별 정리 표

우선순위 번호는 각 분석가가 부여한 것이며, "-" 는 해당 분석가가 그 후보에 대해 의견을 적지 않은 경우다. N1/N2/N3 는 prior 가, A0 는 stats 가 제안했다(skeptic 은 다른 두 파일을 읽지 않았다).

| 후보 | prior | stats | skeptic |
|---|---|---|---|
| A1 정지 단서 대 동역학 단서 | 1순위(높음). 선례 없음, control 사전 고정. 선형+비선형 판독기 병용, 공선성 때문에 프레임 간 면적 변화 대 첫 프레임 면적 분리, 외삽 크기 포함 [3절 A1] | 1순위. 후기 프레임(8-11)만, D_A1 = trained - random-init 의 부분 R², 에피소드 군집 CV/부트스트랩. 제안 기준 D_A1 ≥ 0.03(임의 설정, 확인 필요) [3.3절] | 1순위(재정의). "면적 이외 정지 단서" 로 바꿈. 풍부한 정지 baseline, leave-one-level-out, random-init/픽셀 귀무 [2.1절, 5절] |
| A2 분석에 의한 합성 | 5순위, 015 리뷰가 사용 판정일 때만. 재학습 없으면 조건 민감성 보장 없음 [3절 A2] | 3순위, 조건부. 3-way 한정, 파일럿(D_eff) 먼저, 귀무 4종. 제안 기준 3-way Acc ≥ 0.45 등(임의, 확인 필요) [4절, 11절] | 하지 말 것(레벨 평균 교체 버전). B1 조건 버전만 나중에 [2.2절, 5절] |
| A3 시간 이력 | 3순위(중상). 대조: 첫 프레임 N회 반복, 행동 포함/제외, 순열 불변 vs 순서 [3절 A3] | 4순위. D_A3 = Δ_hist(DINO) - Δ_hist(mask), 프레임 0 제외 창, A1 의 보조로 합칠 것 권고. 기준 D_A3 ≥ 0.03(임의) [5절, 11절 4] | 2순위(범위 축소). 데이터 수준 식별 가능성, 마스크 면적 궤적 baseline 이상일 때만 주장 [2.3절, 5절] |
| B1 oracle 조건화 | 2순위(높음, GPU 승인). 반사실 조건화와 외삽 평가 포함, 스칼라 입력, 주입 위치는 proprio 슬롯(최소) 또는 FiLM/adaLN [3절 B1] | 2순위. arm 없음/oracle/셔플, 주 지표 전이 R² step12, arm 당 5 seed 권장, 붕괴 제외 규칙 사전 고정. 기준 M_oracle - M_셔플 ≥ 0.10 등(임의) [6절, 11절 2] | 3순위, 수정 후에만. C1-C7 차단, 동역학 오차 주 지표, 상수 조건 arm, 시험 시점 셔플/고정, cue-dropout, 기준 arm 재학습. GPU 승인 대상 [2.4절, 5절] |
| B2 추정 크기 조건화 | 6순위, B1 이득 확인 후. 추정기 동결 + 추정 노이즈 주입 또는 미세조정, 자기 rollout 분포 [3절 B2] | 마지막, 조건부. M_oracle - M_none ≥ MDE 일 때만, 비열등성 판정 [7절, 11절 6] | 5순위, 조건 가장 엄격(반사실이 레이블 메아리 초과 + A3 가 면적 궤적 초과). 대조 arm: 면적 판독기 추정값 [2.6절, 5절] |
| B3 외삽 | B1 에 포함. 외삽 크기 2개뿐, 연속 스칼라 입력 [3절 B3] | B1 에 흡수. E_ext 지표, 크기 단위 검정 불가 [8절, 11절 5] | 4순위, B1 평가 행에 포함, 보고만 [2.7절, 5절] |
| N1 B1 위에서 역추정 | 4순위(prior 제안). B1 반사실 검사와 같은 체크포인트, CPU 추론 추가 [4절 N1] | - | - (B1 조건 버전 A2 를 나중에 재검토한다는 언급은 있음 [2.2절 4번]) |
| N2 면적 단서 교란 평가 | 보조, 보류. 데이터 생성 가능 여부 미확인 [4절 N2] | - | - (짝 시뮬레이션 필요성은 언급, 접근 가능성 미확인 [2.5절 2번]) |
| N3 반사실 양-반응 곡선 | 보조, B1 평가에 포함 권장 [4절 N3] | - (γ 가 유사하나 별도 후보 아님 [6.1절]) | - |
| A0 자명성 점검 | - | 선택 제안(CPU, 몇 분). 창 정의를 결과 전에 고정하는 용도, 별도 후보 여부는 사람이 결정 [11절 끝] | - |
| (보조) 015 리뷰 | 판정 의존 한 줄 [우선순위 표 아래] | 수치 관측만 [1.4절] | 1순위 병행. 리뷰 입력 6개 항목 [3.3절, 5절 표] |

### 6. 인용된 외부 문헌 (prior 1절, P1-P18)

외부 문헌을 조사한 것은 prior 뿐이다(stats 는 저장소 파일 재계산, skeptic 은 문헌 검색 안 함 [skeptic 머리말]). 아래는 prior 의 항목과 "확인 범위" 한계를 그대로 옮긴 것이다. prior 의 방법상 한계: 웹 검색 요약과 일부 WebFetch 로 확인했고 본문 전체를 정독한 것이 아니다 [prior 머리말].

| ID | 문헌 | prior 가 적은 내용 요약 | 확인 범위 (prior 원문 기준) |
|---|---|---|---|
| P1 | Dreaming of Many Worlds (cRSSM), Prasanna 외, 2024, arXiv 2403.10967 | RSSM 에 context 명시 입력. 비교군 default/hidden/concat/cRSSM. hidden > default, 명시 context > hidden, 차이는 주로 외삽에서(픽셀 CartPole 폴 길이 외삽 IQM: default 0.059, hidden 0.169, concat 0.210, cRSSM 0.374). 한계: context encoder 분리 ablation 없음, DMC Walker 픽셀은 concat 이 앞섬, RL 보상 지표 | arXiv HTML 일부(WebFetch). 수치는 요약 도구 출력이며 표 원문 대조 안 함 |
| P2 | DALI, Röder 외, 2025, arXiv 2508.20294 | ground-truth context 없이 forward dynamics 예측으로 학습한 encoder 의 context 임베딩을 world model 과 policy 에 조건으로 줌 | 초록/검색 요약만. PDF 본문 파싱 실패. 이력 윈도우 사용 여부, 정확한 주입 위치, oracle 대비 성능은 미확인 |
| P3 | AdaptiGraph, Zhang 외, RSS 2024, arXiv 2407.07889 | 입자 기반 GNN 에 연속 물리 속성 변수를 조건으로 넣고 새 재료에서 몇 번의 상호작용으로 속성 값을 최적화. 로프, 입상, 강체 박스, 천 포함. 예측 정확도와 과제 성능 향상은 저자 주장. 한계: 학습 재료 4종, 재료당 속성 1종 | 검색 요약. 세부 수치 미확인 |
| P4 | Learning to Simulate Complex Physics with Graph Networks, Sanchez-Gonzalez 외, ICML 2020, arXiv 2002.09405 | 노드 입력에 정적 재료 속성 특징이 들어감. 입력 방식의 일반적 선례로만 언급 | 슬라이드 요약으로만 확인. 논문 본문 대조 미확인 |
| P5 | Learning to Identify Physical Parameters from Video Using Differentiable Physics, arXiv 2009.08292 | 미분가능 물리 엔진을 행동조건 비디오 네트워크에 넣어 질량, 마찰 식별. 강체 시뮬레이션, 천 아님 | 검색 요약. 저자명 미확인(prior 가 "Kandukuri 외" 로 적었으나 검색 결과에 없어 미확인이라고 명시), 제목은 확인 |
| P6 | PhysWorld, 2025, arXiv 2510.21447 | 실제 영상에서 물리 속성을 정제하고 시뮬레이터로 데모를 합성해 GNN world model 학습. 천 포함 | 검색 요약만. 저자 미확인 |
| P7 | UP-OSI, Yu 외, RSS 2017, arXiv 1702.02453 | universal policy 에 파라미터 μ 를 입력, 최근 상태-행동 이력에서 μ 를 예측하는 OSI 모듈. 학습 범위 밖에서 OSI 정책이 실제 μ 를 준 정책보다 낫다고 초록에서 보고 | 초록. 이유 해석은 논문 본문 미확인 |
| P8 | RMA, Kumar 외, RSS 2021, arXiv 2107.04034 | 1단계 privileged 환경 변수 인코딩 z 를 쓰는 base policy, 2단계 적응 모듈이 최근 상태-행동 이력에서 z 를 지도 회귀(on-policy). B1(oracle) → B2(이력 추정기)의 표준 2단계 구성 | 본문 정독 아님(prior 방법상 한계에 포함). A-RMA(arXiv 2205.15299)는 검색 요약으로만 확인 |
| P9 | Learning Quadrupedal Locomotion over Challenging Terrain, Lee 외, Science Robotics 2020, arXiv 2010.11251 | privileged teacher → 고유수용 이력(시간 합성곱, 약 2초) student 증류 | 검색 요약. 세부 미확인 |
| P10 | ReBAL/GrBAL, Nagabandi 외, ICLR 2019, arXiv 1803.11347 | 동역학 모델 prior 를 메타학습해 최근 M 개 전이로 온라인 적응 | 초록 수준. 세부 미확인 |
| P11 | PEARL, Rakelly 외, ICML 2019, arXiv 1903.08254 | 전이 집합을 순열 불변 encoder 로 확률적 잠재변수로 추론. A3 의 시간 순서 섞기 대조와 연결된다는 것은 prior 의 추정 | 초록 수준 |
| P12 | Cloth in the Wind, Runia 외, CVPR 2020, arXiv 2003.05065 | 실영상에서 시뮬레이션과 비교하는 학습 임베딩으로 천 재료 속성과 풍속 추정. 천 속성은 시간 동역학에서 읽는다는 접근 | 검색 요약(prior 1.3절에 별도 확인 범위 표기 없음, 본문 정독은 아님) |
| P13 | G-DOOM, Ma, Hsu, Lee, 2021, arXiv 2104.12149 | 천/로프 latent 그래프 동역학. 명시 물리 파라미터 추정은 하지 않는 것으로 보임 | 검색 요약 |
| P14 | Designing and Interpreting Probes with Control Tasks, Hewitt, Liang, EMNLP 2019, arXiv 1909.03368 | selectivity = 실제 과제 정확도 - 무작위 control 과제 정확도. 용량 큰 probe 는 selectivity 가 낮을 수 있음 | prior 에 별도 확인 범위 표기 없음(방법상 한계의 일반 서술만 적용) |
| P15 | Amnesic Probing, Elazar 외, TACL 2021, arXiv 2006.00995 | 속성을 INLP 로 지우고 과제 성능 변화를 봄. 읽힘과 사용됨은 다르다는 주장. 013 결과(사용 미검출, 지침서 인용)와 모순되지 않는다는 것은 prior 의 해석 | prior 에 별도 확인 범위 표기 없음 |
| P16 | DINO-WM, Zhou, Pan, LeCun, Pinto, ICML 2025, arXiv 2411.04983 | 행동(과 proprio)은 인코딩 후 각 패치 토큰에 concat(3.1.2절). 코드 concat_dim=1 이 이 방식, concat_dim=0 은 proprio 와 action 을 추가 토큰 2개로 붙임 | 논문은 WebFetch 로 확인, 코드(thread0 encode(), 98-110행)는 직접 확인 |
| P17 | FiLM, Perez 외, AAAI 2018, arXiv 1709.07871 | 중간 특징에 조건 기반 feature-wise affine 변조 | prior 에 별도 확인 범위 표기 없음 |
| P18 | DiT (adaLN-Zero), Peebles, Xie, ICCV 2023, arXiv 2212.09748 | in-context 토큰, cross-attention, adaLN, adaLN-Zero 비교에서 adaLN-Zero 가 가장 좋았다고 보고. 생성 과제라 우리 predictor 에 이전된다는 보장 없음(prior 추정) | 초록/요약 수준 |

참고: prior 는 P14-P18 에 별도 "확인 범위" 줄을 적지 않았고, 전체 방법상 한계(웹 검색 요약과 일부 WebFetch, 본문 정독 아님)를 따른다. 표의 "prior 에 별도 확인 범위 표기 없음" 은 그 뜻이다. 또한 prior 는 "정지 단서 대 동역학 단서를 분리하는 표준 방법" 문헌을 찾지 못했다 [prior 1.4절].

### 7. 확인 못 한 것 (세 파일의 해당 절 합침)

**prior** [prior 확인 못 한 것]
- 논문 본문 정독 없음. P1 은 HTML 일부 WebFetch, 나머지는 검색 요약. P2 의 방법/수치, P4 의 정확한 입력 방식, P5/P6 의 저자와 세부, P9-P11 의 세부 미확인.
- "정지 단서 대 동역학 단서 분리" 의 표준 방법 문헌 못 찾음.
- 비전 기반 DINO 계열 world model 에 물리 파라미터를 조건으로 넣은 선행연구 못 찾음(없다는 뜻이 아님).
- 천 world model 에서 크기(면적)를 조건/추정한 연구는 AdaptiGraph 외에 못 찾음.
- adaLN 대 patch-concat 의 우위가 우리 predictor 에서 성립하는지 미확인(P18 은 생성 과제).
- 우리 쪽: proprio_encoder 구조, proprio_dim, 더미 0 은 지침서 인용과 encode() 부분 확인뿐. reports/ 와 results.json 은 열지 않음. 015 결과 해석은 하지 않음(리뷰 전).
- A-RMA(arXiv 2205.15299)는 검색 요약으로만 확인.

**stats** [stats 12절]
- 후보 L 별 예측 오차의 에피소드 수준 분포(D_eff, 실제 d'): 013/015 의 z 캐시가 Colab 에 있어 로컬에 없음. A2 의 가우시안 모형은 가정.
- A1 의 D_A1 자체: z 캐시가 없어 계산 못 함. 면적 쪽 식별 가능성만 확인. 면적(mask) 측정 오차 크기도 모름.
- (b) multi_60_ind_160 의 k=12 open-loop 면적비: 001 에는 없고 003 은 다른 분포. B1 의 "없음" arm 기준값이 없음(002 체크포인트에서 추출해야 하며 GPU 추론이 필요할 수 있음).
- 002 의 b 체크포인트 6 run 에 디코더 붕괴가 없다는 점은 reports/003 서술에 의존했고 직접 검증하지 않음. 붕괴율 p = 2/18 은 추정.
- seed sd 는 모두 n=3(df 2)로 추정한 값이라 MDE 가 [0.52x, 6.3x] 로 불확실.
- oracle 조건 입력 모델의 반사실 응답 γ 의 이상값과 셔플 arm 의 분산, 셔플 arm 의 학습 안정성은 실험 전에는 알 수 없음.
- 004 results.json 은 `pilot: true`. CSV 값을 직접 사용했으나 pilot 표식이 판정에 영향을 줬을 가능성은 reports/004 기록대로 남음.
- 015 는 리뷰 전. 1.4절 수치는 관측이고 copy-through 해석은 추정. 014 `results.json` 은 읽지 않음.
- 010 `tasks_*.npz` 의 평가 샘플(590 에피소드 중 (에피소드, 프레임) 샘플)과 002 의 100 test 에피소드 x 9 크기가 같은 집합인지 확인하지 못함. 따라서 R² 0.934/0.589 는 010 표본 기준.

**skeptic** [skeptic 6절]
- acwm-phys 의 `acwm_phys_dset.py`, `conf/env/acwm_cloth_move.yaml`, 고정 commit 5a640bed 의 학습 코드는 이 저장소에 없어(Glob 0건) C1-C5 는 `thread0`(upstream `main` 체크아웃) 기준이다. C4 의 proprio 정규화 경로와 `normalize_action` 설정은 실제 학습 코드에서 미확인.
- 002/006 판독기가 패치 평균을 384 차원으로 하는지 404 차원으로 하는지(C6): 판독 코드를 열지 않음(013 의 "z 부분" 서술로 384 로 추정).
- 015 의 part npz(p0, p1 저장 여부), `fit.json`, 실행 로그, `src/exp015/core.py` 전체: Grep 몇 줄만 읽음. 3.2 의 해석(부분 전달, 사영 가정)은 results.json 요약값의 산술이며 에피소드별로 검증하지 않음.
- 015 의 random-init 이 (a)/(b) 에서 거의 같은 이유(인코더 동결, 같은 seed 규칙으로 추정)를 코드로 확인하지 않음.
- reports/013 의 `erasure_check_readout_r2`(0.83-0.86)와 reports/001 의 mask 면적 extrap 0.817 은 지침서 인용으로만 봄. 004 4.3 의 mask_area_bbox extrap 0.8171 은 seed 0 한 줄.
- 014: `pilot: true`, `git_status_dirty: true`, `verdict_H_pass` 두 항목이 `criterion_not_met` 임만 확인했고 리뷰 전. "random-init predictor 가 입력을 통과시킨다" 는 정황의 강도를 판단하지 않음. 015 산술은 오히려 출력이 shift 를 대부분 전달하지 않는 쪽이라 두 결과의 관계는 미정.
- 시뮬레이터 접근 가능성(짝 반사실 데이터 생성 가능 여부)은 확인하지 않음. prior 도 N2 에 대해 같은 항목을 미확인으로 적음.
- 외부 문헌은 검색하지 않음. 문헌상 실패 사례 인용 없음.

이 절은 어떤 가설도 확정하지 않는다. 015 관련 내용은 모두 리뷰 전 관측이며, 가설 확정과 GPU 승인은 사람의 결정 사항이다(CLAUDE.md).
