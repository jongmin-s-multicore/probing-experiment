# 선행연구 관점: 물리 파라미터 shift에 대한 잠재 world model의 둔감성 (실험 011 계획용)

작성: analyst-prior, 2026-11-10. 방법: arXiv 초록/HTML을 WebFetch로 읽음(요약 모델 경유이므로 세부 수치는 원문 재확인 필요). papers/ 는 비어 있었음. 읽지 못한 것은 "미확인", 기억 기반은 "추정/기억"으로 표시. 다른 분석가 파일은 읽지 않음. notes/lit_review.md 2.2~2.5절만 참고.

## 1. Thorpe et al. (Physically Viable World Models)

- 존재 확인: arXiv:2605.30542 (https://arxiv.org/abs/2605.30542), 2026-05-28 제출, cs.AI. 저자: Adam J. Thorpe, Stepan Tretiakov, Cheng-Hsi Hsiao, Su Ann Low, Xingjian Li, Hassan Iqbal, Neel P. Bhatt, Ufuk Topcu, Krishna Kumar (UT Austin).
- 성격: 입장/설계 원칙 논문(position paper). query-conditioned 모듈형 설계(환경 표현, latent state/parameter estimation, action spec, interventional dynamics, query response, orchestrator)를 제안하고, 기존 관측예측형 world model에 대한 "feasibility test"를 제공한다고 주장.
- 프로토콜(HTML 본문, 앞 100k자 확인): "보이는 장면은 고정하고 잠재 물리를 바꾸는" 통제 벤치마크. 장면: ramp-to-tower 강체 충돌, jelly-wall 변형체 충돌, ramp-to-liquid cup, Franka wall pushing, robot pouring. 기준 rollout은 Newton, Genesis 엔진. 바꾼 잠재 물리: 밀도(나무/강철), restitution, deformability, 접촉 높이, 바닥 마찰, 액체 점도 등.
- 평가 모델: GPT-5.5(VLM, 정지 이미지 예측), LTX-2(확산 비디오), V-JEPA 2-AC(action-conditioned latent + MPC). DINO-WM은 평가 대상이 아님. Rope 없음, "줄 강성"을 바꾼 흔적 없음.
- 결과 형식: 정성적(그림 비교). 확인한 범위에서 정량 지표/표 없음. V-JEPA 2는 "coarse behavior는 잡지만 물리 rollout과 신뢰성 있게 일치하지 않고, 벽 재질(마찰/밀도)을 추론하거나 최적화하지 않는다"고 서술. 마지막 약 7.8k자는 읽지 못했을 수 있음(첫 fetch는 100000자까지, 두 번째 fetch가 그 이후 부분을 다뤘으나 수치 없음).
- 코드: 본문에 https://github.com/pvwm/physically-viable-world-models 와 https://pvwm.github.io/ 가 적혀 있다고 fetch가 보고. 저장소 자체의 존재/내용은 직접 열어 보지 않음: 미확인.
- 의미: 우리 가설(보이지 않는 파라미터에 둔감)과 방향은 같으나 정량 근거는 아님. 011의 정량 측정은 이 논문이 비워 둔 칸이다. 인용은 "동기/정성적 지지" 수준으로 제한할 것.

## 2. 물리 파라미터 shift에서 world model/MPC 성능을 다룬 연구

| 연구 | 확인 수준 | 핵심 | 011에 주는 시사 |
|---|---|---|---|
| DINO-WM (Zhou, Pan, LeCun, Pinto; ICML 2025; arXiv:2411.04983) | HTML v2 fetch | Rope/Granular는 NVIDIA FleX. Rope 1000 random-action 궤적, Granular 1000 궤적(고정 초기 구성). H=1, frameskip 1 (Table 11). CD(10 인스턴스): Rope DINO-WM 0.41, IRIS 1.11, DreamerV3 2.49, R3M 1.13, ResNet 1.08, DINO CLS 0.84; Granular 0.26(Granular-Random 0.63). 에피소드 간 물리 파라미터 변화는 명시 없음 | 원 논문은 단일 물리 설정 학습/평가. 파라미터 shift 일반화는 원래 주장 범위 밖. 궤적 길이가 본문 20 vs Table 11의 5로 불일치(원문 내부 모순) |
| AdaptiGraph (Zhang, Li, Hauser, Li; RSS 2024; arXiv:2407.07889) | HTML fetch | FleX 기반 rope(강성), granular(입자 크기), 강체(center of pressure). GNN + 물성 conditioning, 배포 시 과거 상호작용의 CD를 최소화하도록 BO/CMA-ES로 물성 추정. 정규화 φ in (0,1)=시뮬 min/max 강성, 탐색은 학습 범위 +-20% | 가장 직접적 선행. "Ours w/o Adaptation(평균 φ 입력)" 대비 오차 감소: rope 7.9%, cloth 4.0%, granular 9.0%, 강체 90.8% (A.2). 즉 rope에서 강성 정보의 이득은 작게 보고됨. 이는 011 1단계의 "강성 변화 시 저하가 작을 수 있다"는 가능성을 뒷받침(해석은 추정). 단 AdaptiGraph는 입자 기반 GNN이라 픽셀/패치 잠재와 직접 비교 불가 |
| RMA (Kumar, Fu, Pathak, Malik; RSS 2021; arXiv:2107.04034) | 검색 요약 | privileged extrinsics를 최근 state-action 이력으로 추정하는 adaptation module | "이력으로 파라미터 추론"의 표준 설계. H=1은 구조적으로 이 경로가 막혀 있음. 2단계 H=1 vs H=3 비교의 문헌적 근거 |
| PLUME (Kumar, Iba, Zarrin, Berenson; arXiv:2606.11396, 2026) | 초록만 | 파라미터 belief를 유지하고 파라미터 조건부 dynamics를 학습, 재학습 없이 온라인 추론 | θ-조건부 모델 계열. shift 실험의 세부는 미확인 |
| T2-z (arXiv:2610.22364) | lit_review 인용 | 마찰/질량 등 환경 latent 추정, Friction 성공률 32.0% -> 72.0%(lit_review 2.5절 전사) | 비-DINO-WM 백본(Wan2.2 기반). 원문 직접 미확인 |
| Domain randomization (Tobin et al., arXiv:1703.06907), Universal policy w/ online sys-ID (Yu et al., arXiv:1702.02453), meta-learned dynamics adaptation (Nagabandi et al., arXiv:1803.11347) | 기억 기반, 이번에 읽지 않음: 미확인 | 파라미터 분포에 걸친 학습, 이력 기반 적응 | ID/arXiv 번호는 기억이므로 인용 전 검증 필요 |

이미 답이 알려진 부분(추정 포함):
1. 단일 파라미터로만 학습한 모델이 다른 파라미터에서 저하된다는 일반 사실은 sys-ID/DR 문헌의 전제이며 새롭지 않다(추정, 위 기억 기반 문헌). 새로운 것은 "DINO-WM 계열 H=1 패치 잠재에서의 정량적 크기와 그 원인 분해"뿐이다.
2. 이력 없이는 에피소드 간 숨은 파라미터를 식별할 수 없다는 점은 RMA/AdaptiGraph 설계 자체가 전제한다.
3. 아직 모르는 부분: Rope 강성 shift에서 DINO-WM의 CD 저하 크기, 저하가 "시각 분리도 부족"인지 "predictor가 θ를 무시"인지의 분해.

## 3. 잠재 표현에서 물리 파라미터를 probe한 연구

- PokeWorld / "What Can Latent World Models Know?" (Tan et al.; arXiv:2607.27017, 2026; 초록 fetch): 시각이 동일하고 질량, drag, 접촉 강성이 에피소드마다 다른 푸시 환경. 접촉 강성은 touch가 예측 타깃일 때만 latent에서 선형 복원 가능(입력으로만 주면 불가). drag는 latent에서 약하게만 읽히나 예측은 drag에 체계적으로 의존. 장기 horizon 예측이 단일 스텝보다 위치/속도 추정을 개선. 평가 모델 이름은 확인 못 함. 시사: "latent probe로 안 읽힘"과 "예측이 의존함"은 다른 질문이므로, 011에서 probe와 rollout 민감도를 둘 다 재야 한다. 강성이 학습 타깃에 안 들어가면 복원되지 않는다는 결과는 DINO-WM(패치 복원 타깃 없음, 시각 예측만)에 불리한 방향이다(추정).
- Roz (NeurIPS 2026 포스터 목록, https://neurips.cc/virtual/2026/166132): 검색 스니펫상 월드모델 latent가 질량, 변형, 마찰, 탄성 같은 세부를 잊는다고 주장. 본문 미확인.
- 비디오 모델 intuitive physics: V-JEPA (Garrido et al., 기억 기반 arXiv 번호 미확인)가 IntPhys 등에서 VoE 성능을 보인다는 보고, Joseph et al.의 layerwise "Physics Emergence Zone"(검색 요약, 원문 미확인), arXiv:2606.09646 (프로빙 방식에 따라 접근성이 달라짐, 초록 수준). 이들은 가능/불가능 사건 구분이지 연속 파라미터(강성) 회귀가 아니다.
- 공백: 변형체(rope) 강성을 DINO-WM 패치 잠재에서 probe한 연구는 찾지 못함(검색 범위 한계 있음).

## 4. LeWM (Maes, Le Lidec, Scieur, LeCun, Balestriero; arXiv:2603.19312)

- 초록 fetch: 약 15M 파라미터 end-to-end JEPA, 손실 2항(다음 임베딩 예측 + Gaussian 정규화), 물리량 probing으로 latent에 물리 구조가 있다고 보고, surprise(VoE) 평가로 물리적으로 불가능한 사건을 감지.
- 계획 절차는 초록에 없음. 이번에 본문 미확인. 기존 lit_review 2.2절: probe 대상은 위치/각도 같은 관측 가능한 속성이고(질량/마찰/강성 아님), DINO-WM 행이 어느 표현을 probe했는지 불명. 따라서 LeWM은 "숨은 물리 파라미터가 latent에 있는가"에 근거를 주지 못한다.

## 5. 설계 검토 (실험 011)

적합성: 1단계(학습 없이 평가 시뮬레이터 강성만 변경)는 문헌 관행(AdaptiGraph의 w/o-adaptation 대비, Thorpe의 "시각 고정, 물리 변경")과 맞고 비용이 낮다. 2단계의 3값 재학습, θ-조건부 상한, H=1 vs H=3은 각각 DR / oracle conditioning / RMA식 이력 추론에 대응한다.

위험과 의견:
1. H=1 민감도 비의 0 문제. H=1이고 θ가 입력에 명시되지 않으면 predictor는 같은 (z, a)에 같은 출력을 내므로 "모델 출력의 θ 민감도"는 정의상 0이다(입력이 θ'에서 온 다른 프레임이면 시각 차이를 통해서만 비0). 따라서 비율 지표 하나로 보고하지 말 것. 분자(모델 예측 변화)와 분모(실제 물리 분기량)를 분리 보고하고, 모델의 "0 민감도"는 결과가 아니라 구조적 전제로 기술하라. 의미 있는 질문은 (a) 실제 분기량 대비 개방 루프 오차 증가, (b) θ'에서 나온 관측이 시각적으로 분리되는지(분리도), (c) 그 분리가 predictor 출력에 전달되는지다. H=3에서야 모델이 이력으로 θ를 추정할 여지가 생긴다(RMA 논리).
2. 정규화 후회(regret) 분모 불안정. (CD_shift - CD_ref)/(CD_oracle - CD_ref) 꼴이면 oracle과 ref가 가까울 때 폭발한다. 권고: 분모에 하한 또는 사전 등록된 최소 효과 크기 사용, 비율 대신 절대 차이와 bootstrap CI 병기, 분모가 임계 미만이면 "정의 불가"로 표기. 이는 일반 통계 관행이며 특정 문헌 인용은 없음(추정).
3. Rope 재현 실패(우리 0.933 vs 논문 0.41, 원 논문 Table 1; Granular는 0.216 vs 0.26로 양호). 기준 성능이 이미 나쁘면 shift에 의한 저하가 천장 효과로 가려지고 "둔감"이 "원래 못함"과 구분되지 않는다. 대응: (a) 비교 기준을 논문 수치가 아니라 우리 모델의 in-distribution(강성 0.8) 성능으로 잡는다, (b) random-action / 무행동 / 시뮬 oracle MPC 기준선을 함께 보고해 0.933이 그 사이 어디인지 보인다, (c) 가능하면 Granular(마찰 파라미터)로 대체/병행해 재현이 된 환경에서 같은 질문을 던진다. 단 granular_scene의 dynamic_friction=1.0은 하드코딩이므로 코드 변경(experimenter 몫)이 필요하다.
4. 강성 파라미터화: rope_scene이 stiffness를 global_stiffness와 cluster_spacing으로 동시에 변환한다면, 강성 변화가 기하(cluster_spacing)까지 바꿔 시각에도 영향을 준다(코드는 직접 읽지 않음, 지시문에 의존한 추정). 그러면 "겉보기로 드러나지 않는" 가정이 깨질 수 있다. 시각 분리도 측정이 이 점을 확인하는 핵심 대조다.
5. AdaptiGraph에서 rope의 적응 이득이 작게(7.9%) 보고됐으므로, 011에서도 효과가 작을 가능성을 사전에 인정하고 검정력(에피소드 수, 시드)을 효과 크기 기준으로 잡아야 한다. 원 논문 평가는 10 인스턴스뿐이라 분산이 클 것이다(추정).
6. 학습 범위 밖 외삽 vs 내삽을 분리: AdaptiGraph는 학습 범위 +-20% 밖 값도 다뤘다. 평가 강성은 0.8 주변 소폭과 먼 값 둘 다 포함.

## 6. 후보 가설과 성공 기준 (사람 승인 전 제안)

- H-A (구조적 둔감): H=1 모델에서 강성 변경 시 폐루프 CD 저하가 시드 간 변동을 넘는다. 성공: 강성 0.8 대비 변경 값에서 CD 증가의 bootstrap 95% CI가 0을 배제. 실패/반증: 모든 변경 값에서 CI가 0 포함(진정한 둔감 아님이 아니라 "저하 검출 안 됨").
- H-B (분해): 저하의 원인이 시각 분리 부족이 아니라 predictor의 θ 무시다. 성공: 패치 특징 공간에서 강성 간 분리도(예: 선형 분류 정확도, 대조군 포함)가 높은데 개방 루프 오차는 실제 분기량에 비례하지 않는 증가를 보임.
- H-C (이력 효과, 2단계): H=3 모델이 H=1 대비 강성 변경 CD 저하를 줄인다. 성공: 사전 등록한 최소 효과 크기 이상(AdaptiGraph rope 이득 약 8%가 현실적 참고치).
- H-D (상한): θ-조건부 oracle이 H=3보다 낫거나 같다. 같으면 이력으로 충분히 식별됨.
- 사전 조건: 강성 0.8 in-distribution CD와 random 기준선을 먼저 보고. 모든 수치는 results.json에서 가져올 것.

## 7. 연구 공백
1. DINO-WM류 패치 잠재에서 변형체 강성/마찰 shift 민감도의 정량 측정 부재(Thorpe는 정성, V-JEPA 2-AC만).
2. latent probe 가능성 vs 예측 의존성의 분리 측정(PokeWorld가 푸시 환경에서만 수행).
3. H=1 vs 다중 프레임 이력의 파라미터 식별 효과를 동일 DINO-WM 구조에서 통제 비교한 연구는 찾지 못함(검색 한계).

## 8. 확신도: 중간
이유: Thorpe, DINO-WM 수치(Table 1, H=1), AdaptiGraph 적응 이득은 원문 HTML을 직접 열어 확인했으나 요약 모델을 거쳤다. PokeWorld, PLUME은 초록만, RMA는 검색 요약, DR/UP-OSI/Nagabandi/Garrido는 기억 기반이라 미확인. Thorpe 저장소 존재, LeWM 계획 절차, rope_scene 코드는 직접 확인하지 못했다. 설계 위험 의견(5절)은 문헌이 아닌 추론이 많다.

## 5줄 요약
1. Thorpe et al.(arXiv:2605.30542)은 실재하는 정성적 입장 논문이며 V-JEPA 2-AC만 평가했고 DINO-WM, Rope, 정량 지표는 없다(코드 저장소 존재는 미확인).
2. 가장 가까운 선행은 AdaptiGraph(arXiv:2407.07889)로, FleX rope 강성 정보의 이득이 평균 물성 대비 약 7.9%로 작게 보고되어 011에서도 효과가 작을 수 있다.
3. DINO-WM 원 논문은 Rope/Granular 모두 H=1, 단일 물리 설정이라 파라미터 shift는 원래 평가 밖이고, 이력 기반 추론(RMA 계열)이 H=1에서는 구조적으로 불가능하다.
4. 설계 위험: 민감도 비는 H=1에서 구조적으로 0이니 분자/분모를 분리 보고하고, 후회 분모는 하한과 CI로 안정화하며, Rope 재현 실패(0.933 vs 0.41) 때문에 in-distribution 기준과 random/oracle 기준선, 가능하면 Granular 병행이 필요하다.
5. 확신도는 중간(핵심 수치는 원문 확인, 상당수 인용은 초록/기억 수준).
