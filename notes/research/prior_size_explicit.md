# 선행연구 조사: size_explicit (analyst-prior)

작성 2026-11-16. 입력: notes/specs/size_explicit_guide.md 전체, thread0/models/visual_world_model.py 의 encode(). reports/ 와 results.json 은 이번에 열지 않았다. 우리 실험 수치는 지침서 3절 인용만 하며 "지침서 인용" 으로 표시한다(원 파일 미재확인).
방법상 한계: 논문은 웹 검색 요약과 일부 WebFetch 로 확인했다. 본문 전체를 정독한 것이 아니다. 각 항목에 "확인 범위" 를 적었다.

---

## 1. 문헌 정리

### 1.1 물리 파라미터 조건화 world model / dynamics model

**[P1] Dreaming of Many Worlds: Learning Contextual World Models Aids Zero-Shot Generalization (cRSSM)** — Prasanna, Farid, Rajan, Biedenkapp, 2024. https://arxiv.org/abs/2403.10967
- 문제: CARL 벤치마크의 물리 context(중력, 폴 길이, 질량 등)가 바뀔 때 Dreamer 계열 world model 이 zero-shot 일반화하는가.
- 방법: Dreamer 의 RSSM 에 context c 를 명시 입력. 결정적 상태 전이 f(h, z, a, c) 와 관측/보상/종료 모델, actor-critic 모두에 c 를 준다.
- 비교군(논문 내): default-context(단일 context 학습), hidden-context(무작위 context 로 학습, c 미제공), concat(c 를 관측과 concat 해 encoder 에만 입력, 동역학은 c 를 못 봄), cRSSM.
- 결과(WebFetch 요약): hidden 은 default 보다 낫고, 명시 context(cRSSM, concat)는 hidden 보다 낫다. 특히 픽셀 관측에서. cRSSM 이 집계상 최고이고 차이는 주로 외삽에서 난다(픽셀 CartPole 폴 길이 외삽 IQM: default 0.059, hidden 0.169, concat 0.210, cRSSM 0.374). 보간에서는 방법 간 차이가 작다. 저자들은 concat 이 context 와 관측을 latent 에서 엉키게 한다고 해석(정성적).
- 한계: context encoder 만 분리한 ablation 없음. DMC Walker 픽셀은 concat 이 앞섬. 우리와 달리 RL 보상 지표이고 천/비전 DINO 특징 아님.
- 확인 범위: arXiv HTML 일부(WebFetch). 수치는 요약 도구 출력이며 표 원문 대조 안 함.
- 우리와의 관련: (B1) 의 가장 직접적 선례. "동역학 모듈에 직접 넣기" 가 "encoder 에만 넣기" 보다 낫다는 방향의 증거.

**[P2] Dynamics-Aligned Latent Imagination in Contextual World Models for Zero-Shot Generalization (DALI)** — Röder, Benad, Eppe, Banerjee, 2025. https://arxiv.org/abs/2508.20294
- 방법(검색 요약): ground-truth context 없이, forward dynamics 를 예측하도록 자기지도로 학습한 encoder 가 context 임베딩을 만들고 world model 과 policy 에 조건으로 준다.
- 확인 범위: 초록/검색 요약만. PDF 본문은 파싱 실패. 이력 윈도우 사용 여부, 정확한 주입 위치, oracle 대비 성능은 **미확인**.
- 관련: (A2)/(B2) 의 "관측 이력에서 추정한 context 를 world model 에 조건으로" 라는 구성의 선례.

**[P3] AdaptiGraph: Material-Adaptive Graph-Based Neural Dynamics for Robotic Manipulation** — Zhang, Li, Hauser, Li, RSS 2024. https://arxiv.org/abs/2407.07889
- 방법(검색 요약): 입자 기반 GNN 동역학 모델에 연속 물리 속성 변수를 조건으로 넣고, 새 재료를 만나면 몇 번의 상호작용 관측으로 속성 값을 최적화(few-shot)하여 추정한다. 로프, 입상 물질, 강체 박스, 천 포함.
- 결과: 재료 비조건화 모델 및 비적응 모델보다 예측 정확도와 과제 성능이 높다고 보고(저자 주장, 세부 수치 미확인). 한계: 학습 재료 4종, 재료당 속성 1종.
- 관련: (A2) analysis-by-synthesis 와 거의 같은 구조(조건 모델 + 관측에 맞춰 조건 값 최적화). 천이 포함되어 있다. 단 상태가 입자 위치이고 우리처럼 DINO 패치 특징이 아님.

**[P4] Learning to Simulate Complex Physics with Graph Networks** — Sanchez-Gonzalez et al., ICML 2020. https://arxiv.org/abs/2002.09405
- 확인 범위: 노드 입력에 정적 재료 속성 특징이 들어간다는 점은 슬라이드 요약으로만 확인. 논문 본문 대조 **미확인**. 입력 방식의 일반적 선례로만 언급.

**[P5] Learning to Identify Physical Parameters from Video Using Differentiable Physics** — Kandukuri et al., 2020 (저자명은 검색 결과에 없어 미확인; 제목 확인). https://arxiv.org/abs/2009.08292
- 방법(검색 요약): 미분가능 물리 엔진을 행동조건 비디오 네트워크에 넣어 영상과 행동열에서 질량, 마찰을 식별. 강체 시뮬레이션. 천은 아님.

**[P6] PhysWorld** (2025, arXiv 2510.21447; 저자 미확인). 실제 영상에서 물리 속성(마찰, 밀도, 영률)을 정제하고 시뮬레이터로 데모를 합성해 GNN world model 을 학습. 천 포함. 확인 범위: 검색 요약만.

### 1.2 관측 이력으로부터 시스템 식별 / 적응

**[P7] Preparing for the Unknown: Learning a Universal Policy with Online System Identification (UP-OSI)** — Yu, Tan, Liu, Turk, RSS 2017. https://arxiv.org/abs/1702.02453
- 방법: 다양한 동역학 파라미터로 universal policy(파라미터 μ 를 입력받음)를 학습하고, 최근 상태-행동 이력에서 μ 를 예측하는 OSI 모듈을 별도로 둔다.
- 결과(초록): 학습 범위 밖 모델에서 OSI 를 붙인 정책이, 실제 μ 를 준 universal policy 보다도 낫다고 보고. (이유 해석은 논문 본문 미확인.)
- 시사점: "oracle 을 주는 것" 이 항상 상한은 아니다. B2 에서 oracle-추정 gap 이 음수일 수 있다.

**[P8] RMA: Rapid Motor Adaptation for Legged Robots** — Kumar, Fu, Pathak, Malik, RSS 2021. https://arxiv.org/abs/2107.04034
- 방법: 1단계에서 privileged 환경 변수(마찰, 하중, 지형)를 인코딩한 extrinsics 벡터 z 를 쓰는 base policy 를 학습. 2단계에서 적응 모듈이 최근 상태-행동 이력에서 z 를 지도학습으로 회귀(on-policy 데이터로). 배포 시 적응 모듈이 base policy 보다 낮은 주파수로 동작.
- 시사점: B1(oracle 조건) → B2(이력 추정기) 의 표준 2단계 구성. 추정기는 동결, 사전학습 후 조건 모델에 연결. 이력은 상태-행동 모두.

**[P9] Learning Quadrupedal Locomotion over Challenging Terrain** — Lee, Hwangbo, Wellhausen, Koltun, Hutter, Science Robotics 2020. https://arxiv.org/abs/2010.11251
- privileged teacher → 고유수용 이력(시간 합성곱, 약 2초)만 보는 student 증류. 확인 범위: 검색 요약.

**[P10] Learning to Adapt in Dynamic, Real-World Environments through Meta-RL (ReBAL/GrBAL)** — Nagabandi et al., ICLR 2019. https://arxiv.org/abs/1803.11347
- 방법: 동역학 모델 prior 를 메타학습해, 최근 M 개 전이로 온라인 적응(순환 또는 gradient 한 스텝). 명시 파라미터 없이 이력으로 국소 동역학에 맞춘다. 확인 범위: 초록 수준.

**[P11] PEARL** — Rakelly, Zhou, Quillen, Finn, Levine, ICML 2019. https://arxiv.org/abs/1903.08254
- 전이 집합(context)을 순열 불변 encoder 로 확률적 잠재변수로 추론. 확인 범위: 초록 수준. 이력의 순서를 쓰지 않고 전이 집합으로 추론하는 설계가 A3 의 "시간 순서 섞기" 대조와 연결된다(추정).

### 1.3 천/변형체 파라미터 추정

**[P12] Cloth in the Wind: A Case Study of Physical Measurement through Simulation** — Runia, Gavrilyuk, Snoek, Smeulders, CVPR 2020. https://arxiv.org/abs/2003.05065
- 실영상에서 시뮬레이션과 비교하는 학습 임베딩(시간 스펙트럼 층)으로 천 재료 속성과 풍속을 추정. 핵심: 천 속성은 **시간 동역학(진동 주파수 등)** 에서 읽는다. 정지 외형이 아님.
**[P13] Learning Latent Graph Dynamics for Deformable Object Manipulation (G-DOOM)** — Ma, Hsu, Lee, 2021. https://arxiv.org/abs/2104.12149. 천/로프 latent 그래프 동역학. 명시 물리 파라미터 추정은 하지 않는 것으로 보임(검색 요약).

### 1.4 probe 와 개입 평가 방법론

**[P14] Designing and Interpreting Probes with Control Tasks** — Hewitt, Liang, EMNLP 2019. https://arxiv.org/abs/1909.03368. selectivity = 실제 과제 정확도 − 무작위 control 과제 정확도. 용량 큰 probe(MLP)는 selectivity 가 낮을 수 있다. 우리의 random-ViT/random-init 귀무와 같은 취지.
**[P15] Amnesic Probing: Behavioral Explanation with Amnesic Counterfactuals** — Elazar, Ravfogel, Jacovi, Goldberg, TACL 2021. https://arxiv.org/abs/2006.00995. 속성을 INLP 로 지우고 과제 성능 변화를 본다. "읽힘" 과 "사용됨" 은 다르다는 주장. 013 의 입력 소거 설계와 같은 계열이며, 013 에서 사용이 검출되지 않았다는 결과(지침서 인용)는 이 문헌의 "probe 성능과 사용 중요도는 상관 없을 수 있다" 와 모순되지 않는다.

정지 단서 대 동역학 단서를 분리하는 표준 방법을 제시한 논문은 이번 검색에서 **찾지 못했다**(미확인). 아래 A1 은 일반적 통계(공변량 통제, 부분 R², 잔차 판독) + Hewitt-Liang 식 control 로 구성하는 것이며 문헌 선례라고 주장하지 않는다.

### 1.5 조건 입력 주입 방식

**[P16] DINO-WM** — Zhou, Pan, LeCun, Pinto, ICML 2025. https://arxiv.org/abs/2411.04983. WebFetch 로 확인: 행동(과 proprio)은 인코딩 후 **각 패치 토큰에 concat** 된다(3.1.2절). 코드(thread0)는 concat_dim=1 이 이 방식이고 concat_dim=0 은 proprio 와 action 을 추가 토큰 2개로 붙인다(코드 직접 확인: encode(), 98-110행).
**[P17] FiLM** — Perez et al., AAAI 2018. https://arxiv.org/abs/1709.07871. 중간 특징에 조건 기반 feature-wise affine(γ, β) 변조.
**[P18] DiT (adaLN-Zero)** — Peebles, Xie, ICCV 2023. https://arxiv.org/abs/2212.09748. in-context 토큰, cross-attention, adaLN, adaLN-Zero 를 비교하고 adaLN-Zero 가 가장 좋았다고 보고(초록/요약). 블록 출력 스케일을 0 으로 초기화.
- 주입 방식 정리(문헌 근거 수준):
  - 스칼라/저차원 전역 조건(클래스, 시간 스텝, 파라미터): FiLM/adaLN 계열이 표준(P17, P18). cRSSM(P1)은 RSSM 의 순환 상태 전이 안에 직접 입력.
  - 행동처럼 토큰별 조건: 우리 DINO-WM 이 쓰는 패치별 concat (P16).
  - 추가 토큰(in-context): DiT 에서 adaLN 보다 못하다고 보고됨(P18, 요약 수준). 단 DiT 는 생성 과제이고 우리 과제와 다르다. 우리 predictor 에 그대로 이전된다는 보장 없음(추정).

---

## 2. 우리 코드/데이터와의 접점 (사실 확인한 것만)

- proprio 슬롯: cloth 에서 proprio 는 더미 0, proprio_dim = 1 (지침서 인용; 코드 파일은 acwm_phys_dset.py 로 미재확인). encode() 는 proprio_emb 를 concat_dim=1 이면 num_proprio_repeat 만큼 반복해 패치마다 붙인다. 따라서 "proprio 입력에 크기 스칼라를 넣는" 안은 데이터 로더만 바꾸면 되는 최소 변경이다(추정: proprio_encoder 구조와 emb 차원은 열어 보지 않음).
- 위험: concat 조건은 패치마다 같은 벡터를 반복해 predictor 입력 차원의 일부로만 들어간다. 이 값이 attention/MLP 에서 실제로 쓰이는지는 학습에 달려 있다. P1 의 concat 기준선은 "동역학이 context 를 못 보는" 구성이라 우리 patch-concat 과 같지 않다. 우리 구성은 오히려 predictor 입력에 직접 들어가므로 cRSSM 쪽에 가깝다(추정).

---

## 3. 후보별 문헌 근거와 설계상 주의

### A1. 정지 단서 대 동역학 단서 분리 판독
- 문헌: 직접 선례 미확인(1.4). 방법론 근거는 P14(control/selectivity), P15(읽힘 ≠ 사용), P12(천 속성은 동역학에서 읽는다는 접근).
- 주의: (i) 공변량(mask 면적)을 회귀로 제거해도 면적의 비선형 함수는 남을 수 있으므로 잔차 판독기는 비선형(고용량)과 선형 둘 다. 단 고용량 probe 는 selectivity 가 낮아질 수 있다(P14). (ii) 크기와 면적이 거의 동일 변수라 공선성이 높다. 같은 면적, 다른 크기 조건이 없으면 분리가 구성상 불가능하다. 데이터에 천이 움직이는 동안 면적이 변하므로, 프레임 간 면적 변화(동역학) 대 첫 프레임 면적(정지)을 분리하는 것이 현실적(추정). (iii) 외삽 크기 평가 포함(점검표 8).
- 예상 방향(추정): 지침서의 random-ViT/mask 면적 baseline 결과(001, 004)가 높게 읽히므로 잔차 설명력은 작을 가능성이 높다. 0 에 가까워도 "추출은 면적 재발견" 이라는 서술에 유용하다. 작은 부분 R² 가 나와도 random-init 귀무 대비로만 해석.
- 우선순위: 높음(싸고 정보가 큼).

### A2. 분석에 의한 합성 크기 추정
- 문헌: P3(AdaptiGraph: 속성 조건 모델 + 관측으로 속성 최적화), P12(시뮬레이션과의 비교로 천 속성 추정), P5. 시스템 식별의 고전적 형태.
- 주의: 이 방법은 "조건 모델이 조건에 민감" 해야 성립한다. 015 의 레벨 평균 교체가 copy-through 였다면(지침서 3.4, 리뷰 전) 오차 최소화는 입력 변위와의 거리 비교로 퇴화한다. P3 은 처음부터 조건 변수를 갖도록 학습했다는 점이 다르다: 사후 교체로는 같은 보장이 없다(추정). 따라서 A2 는 B1 의 조건 모델이 있을 때 더 의미가 크다. 즉 문헌 구조상 B1 → A2'(조건 모델로 역추정) 가 자연스럽다(제안 N1 참조). 재학습 없는 A2 는 015 리뷰 의존.
- 행동이 천을 거의 움직이지 않는 구간에서는 불식별이어야 한다(음성 대조)는 지침서 설계는 문헌과 일치(시스템 식별의 persistent excitation 개념; 이번에 인용 논문으로 확인 안 함, 일반 지식).
- 예상(추정): 재학습 없는 경우 정지 프레임 판독과 비슷하거나 약간 나은 수준. 확신 낮음.

### A3. 시간 이력 기반 판독
- 문헌: P7, P8, P9, P10, P11 이 모두 "이력 → 숨은 동역학 파라미터" 를 쓴다. P12 는 천 속성이 시간 스펙트럼에 있다고 한다. 관련 문헌 전체가 이력 사용을 표준으로 한다.
- 주의: (i) 이력 판독기가 정지 단서를 시간 평균해 쓰면 개선처럼 보이나 사실은 노이즈 평균일 뿐이다. 대조로 "프레임 순서만 섞기" 외에 **"첫 프레임 반복 N회"**(정지 정보만, 같은 입력 크기) 가 필요. (ii) 행동 정보가 이력에 포함되어야 식별 가능 (P7, P8 모두 상태-행동 이력). 프레임만 쓰면 행동이 천에 준 힘을 모르므로 불리. 행동 포함 vs 제외 비교를 권한다. (iii) P11 처럼 순열 불변 집합 encoder 와 순서 있는 encoder 비교가 가능.
- 예상(추정): 이력이 정지 단서 대비 이득을 줄 가능성이 있다. 특히 외삽 크기. 단 003 에서 외삽 크기 일부가 not_evaluable 이라 통계력은 낮다(지침서 인용).
- 우선순위: 중상.

### B1. oracle 크기 조건화
- 문헌: P1 (명시 context 가 hidden 보다 낫고 외삽에서 차이가 큼), P3, P7. 일관되게 "명시 조건이 암묵 추론보다 낫다" 방향. 단 보상 기반 RL 과 입자 상태 모델이라 DINO 패치 특징 예측에 이전되는지는 미검증(추정).
- 주입 위치: 최소 변경 = proprio 슬롯(패치 concat, P16 과 동일 방식). 더 강한 안 = adaLN/FiLM(P17, P18, 스칼라 전역 조건에 표준). P1 은 concat 이 context-관측 엉킴을 일으킨다고 해석하나, 이것은 encoder 입력 concat 의 경우이다. 우리 predictor 입력 concat 에 해당 여부는 미확인.
- 설계상 주의:
  1. 조건이 "쓰이는가" 의 직접 검사는 반사실 조건화(같은 (z, a) 에 틀린 크기 입력). 학습 중 shuffle arm(P1 의 hidden/concat 대조와 유사)과, 평가 시 크기 값 스윕 모두 필요.
  2. 크기 정보는 화면 면적으로 이미 입력에 들어 있어 조건 입력이 **중복 정보**다. 모델이 조건을 무시해도 손실이 거의 줄지 않을 수 있다(shortcut 이 쉬움). 이 위험은 P1 에서 직접 논의된 것이 아니며 우리 데이터의 구조(001, 004 지침서 인용)에서 나온 추정이다. 대응: 조건 입력 dropout 이 아니라 반대로, 조건이 필요한 학습 신호가 필요(예: 같은 면적 비율, 다른 강성인 것은 데이터에 없음). 즉 이 데이터에서는 크기 조건의 한계 이득이 구조적으로 작을 수 있다. 이 점이 B1 이 "이득 없음" 으로 나올 가장 큰 이유 후보.
  3. 조건 값의 스케일/표현: 면적비 스칼라를 log 로 넣을지, 학습 범위 밖 외삽을 위해 선형 스칼라(임베딩 테이블이 아닌)로 넣을지. 임베딩 테이블/one-hot 은 외삽 불가(일반 사실). cRSSM 은 연속 스칼라 context.
  4. adaLN-Zero 식 zero-init(P18) 은 처음에 조건이 무시되는 항등 시작이라 안정적이지만, 우리처럼 조건이 중복 정보일 때는 학습 후에도 0 근처로 남을 수 있다(추정). 따라서 zero-init 사용 시 게이트 크기를 로그로 남길 것.
- 예상(추정): 반사실 조건화 반응은 작고 불확실. 학습 크기 안쪽 보간에서 이득이 작고, 외삽(B3)에서 차이가 나는 것이 P1 과 일치하는 방향.
- 015 리뷰 의존: copy-through 로 판정되면 "입력 변위 교체 방식은 반사실이 못 된다" 이므로 B1 의 반사실 검사가 더 중요해진다(우선순위 상승). criterion 이 실제 사용으로 확인되면 B1 의 필요성은 줄지 않으나 A2 우선순위가 오른다.

### B2. 추정 크기 조건화
- 문헌: P8 RMA(추정기 = 지도학습 회귀, 이력 입력, on-policy 데이터), P7(추정 μ 가 oracle 보다 나을 수 있음), P2 DALI(자기지도 context). 가장 풍부한 문헌.
- 주의: RMA 는 추정기를 학습할 때 base policy 가 닫힌 루프에서 만드는 분포 이동을 on-policy 로 다룬다. 우리는 world model 이라 이에 대응하는 것은 **자기 rollout 으로 생긴 latent** 에 대한 추정기 학습(teacher forcing 분포와 다름) — 이는 지침서 3.2 의 rollout 에서 크기 판독 R² 하락과 직결(추정). 추정기를 동결할지 공동학습할지: RMA 는 동결(2단계 순차), P7 은 별도 학습, A-RMA(biped 후속; 원 논문 미확인, 검색 요약에서만 확인)는 추정 오차에 맞춰 base 를 미세조정. 이를 근거로 "동결 + 추정 노이즈를 학습 시 주입" 또는 "추정기 출력으로 미세조정" 을 제안 가능.
- 예상(추정): oracle 이득이 있으면 gap 이 주 지표. P7 의 음의 gap 가능성은 낮게 본다.

### B3. 외삽 검사
- 문헌: P1 에서 이득이 외삽에서 집중됨(요약 수준). 별도 실험보다 B1 평가에 포함이 효율적. 단 외삽 크기는 a026, a248 두 개뿐이라 통계력이 낮다. 학습 크기를 더 좁게 잡은 새 arm(예: 중간 3종만) 으로 외삽 범위를 늘리면 검정력이 올라가지만 재학습이 더 필요(추정).

---

## 4. 4절에 없는 후보 제안

**N1. B1 조건 모델로 역추정 (조건 값 최적화, "A2 를 B1 위에서")**
- 이유: P3 가 그렇게 한다(조건 모델 학습 후 관측에 맞춰 속성 최적화). 사후 교체(015 방식)보다 조건 민감성이 학습으로 보장된다. 조건이 무시되는 모델이면 추정 불가이므로 실패 자체가 "조건이 안 쓰인다" 의 진단이 된다. B1 의 반사실 검사와 같은 체크포인트 사용 가능, CPU 추론만 추가.

**N2. 중복 정보 제거 조건 평가 ("면적 단서를 교란한 평가")**
- 이유: B1 의 가장 큰 위험(조건이 면적과 중복, 위 B1 주의 2)을 평가 쪽에서 다루는 방법. 면적 단서와 동역학 단서가 어긋난 입력(예: 큰 천의 첫 프레임에 작은 천의 후속)을 만들 수 있으면 어느 단서를 모델이 따르는지 볼 수 있다. 015 의 교체는 이것의 한 형태. 데이터 생성이 필요하면 비용 큼. 시뮬레이터 접근성은 **미확인**. 선행 문헌에서 이름 붙은 방법은 찾지 못했다(미확인).

**N3. 반사실 조건화 양-반응 곡선 (B1 평가 정교화)**
- 이유: 틀린 크기 한 점이 아니라 조건 값 스윕에서 예측 움직임/면적의 단조성과 기울기를 본다. P1 이 정성적으로 반사실 context 를 점검한 선례(요약 수준). 단일 지표(기울기 대 persistence 대비)로 사전 지정 가능.

---

## 5. 문헌이 시사하는 공통 주의점 (점검표 보강)

1. 명시 조건이 암묵 추론을 이긴다는 증거는 대부분 RL 과 보간보다 **외삽** 에서 나타난다(P1). 보간만 평가하면 null 이 나올 수 있다.
2. oracle 이 상한이라는 가정은 위험(P7).
3. 추정기는 이력과 **행동** 을 함께 입력(P7, P8, P9). 프레임만으로는 식별 한계.
4. 조건 사용 여부는 probe 로 보지 말고 개입으로(P15). 우리 반사실 조건화 계획과 일치.
5. 용량 큰 probe 는 selectivity 가 낮음(P14). A1 에서 probe 용량을 사전에 고정.
6. 추정기 학습 데이터는 이후 사용될 분포(자기 rollout)와 맞춰야 한다(P8, 추정 적용).

---

## 가설 후보에 대한 의견 (우선순위)

| 후보 | 우선순위 | 이유 |
|---|---|---|
| A1 | 1 (높음) | CPU, 재학습 없음. 이후 모든 후보의 해석 기준(면적 재발견 여부)을 준다. 문헌 선례는 없으므로 control 설계를 사전 고정. |
| B1 (반사실 조건화 포함, 외삽 평가 포함) | 2 (높음, GPU 승인 필요) | 문헌(P1, P3, P7)이 가장 일관되게 지지. 가장 큰 위험은 조건이 면적과 중복되어 무시되는 것. 이 경우에도 "무시됨" 이라는 결과가 정보를 준다. 015 리뷰가 copy-through 로 나오면 반사실 검사 때문에 더 중요. |
| A3 | 3 (중상) | 문헌 전체가 이력을 쓴다. 대조(첫 프레임 반복, 행동 유무)를 넣으면 싸고 해석 가능. |
| N1 | 4 | B1 이후 추가 비용이 작다. 조건 사용을 다른 각도로 진단. |
| A2 (재학습 없음) | 5 (015 리뷰 의존) | 사후 교체로는 조건 민감성 보장이 없음. 015 리뷰가 사용으로 확인할 때만. |
| B2 | 6 (B1 이득 확인 후) | 문헌 풍부(P8, P7, P2)하지만 B1 oracle 이득 없으면 불필요. 이득이 있을 때 추정기 학습 분포 문제를 고려. |
| B3 | B1 에 포함 | 별도 실험보다 B1 평가. 외삽 크기 2개뿐이라 통계력 낮음(점검표 3, 8). |
| N2, N3 | 보조 | N3 은 B1 평가에 포함 권장. N2 는 데이터 생성 가능 여부 미확인이라 보류. |

015 리뷰 의존 한 줄: copy-through 판정이면 A2 하락, B1/N3 상승. 사용 판정이면 A2 상승.

---

## 확인 못 한 것

- 논문 본문 정독은 없다. P1 은 HTML 일부 WebFetch, 나머지는 검색 결과 요약이다. P2 의 방법/수치, P4 의 정확한 입력 방식, P5, P6 의 저자/세부, P9~P11 의 세부는 미확인.
- "정지 단서 대 동역학 단서 분리" 의 표준 방법 문헌: 못 찾음.
- 비전 기반 DINO 계열 world model 에 물리 파라미터를 조건으로 넣은 선행연구: 이번 검색에서 못 찾음(없다는 뜻이 아님).
- 천 world model 에서 크기(면적)를 조건/추정한 연구: AdaptiGraph 외에는 못 찾음.
- adaLN 대 patch-concat 의 우위가 우리 predictor 에서 성립하는지: 미확인(P18 은 생성 과제).
- 우리 쪽: proprio_encoder 구조, proprio_dim, 더미 0 은 지침서 인용과 encode() 부분 확인뿐. reports/ 와 results.json 은 열지 않았다. 015 결과 해석은 하지 않았다(리뷰 전).
- A-RMA(P8 후속, arXiv 2205.15299)는 검색 요약으로만 확인.

## 확신도: 중간-낮음

- 높음에 가까운 부분: 주입 방식 정리(DINO-WM 이 패치 concat 이라는 것은 논문과 코드 둘 다 확인), RMA/UP-OSI 의 구조, "명시 조건 > 암묵 추론" 의 일반 방향.
- 낮은 부분: 우리 데이터(DINO 패치 특징 + 크기=면적 중복)로의 이전. 각 후보의 예상 결과는 모두 추정이며 문헌은 대부분 RL/입자 상태 설정이다. 논문 본문 대조가 부족하다.
