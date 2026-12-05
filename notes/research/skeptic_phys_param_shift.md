# 회의론자 자료조사: 겉보기로 드러나지 않는 물리 파라미터 shift 에 대한 잠재 world model 의 둔감성 (phys_param_shift)

작성: analyst-skeptic, 2026-11-10. 실험 011 계획 수립용.
범위: 문헌(웹 검색 결과 목록과 초록 수준)과 저장소 코드 읽기. 코드는 실행하지 않았다.
표기: [확인] = 파일/검색 결과에서 직접 봄, [추정] = 읽어서 의심되는 것, [확인 못 함] = 찾지 못함.
다른 분석가의 notes/research, notes/reviews 파일은 읽지 않았다. notes/lit_review.md(reporter 종합본)는 이전 조사 맥락 확인을 위해 일부 읽었다.

---

## 0. 저장소 사실 확인 결과

| 항목 | 결과 | 근거 |
|---|---|---|
| Rope 기본 강성 | `stiffness: 0.8`, `rope_length: 2.5`, `z_rotation: 10.0` 고정 [확인] | `thread0/conf/env/rope.yaml:3-6` |
| 강성 식 | `stiffness < 0.5`: `global_stiffness = stiffness*1e-4/0.5`, `cluster_spacing = 2 + 8*stiffness`. `>= 0.5`: `global_stiffness = (stiffness-0.5)*4e-4 + 1e-4`, `cluster_spacing = 6 + 4*(stiffness-0.5)` [확인] | `scenes.py:27-32` |
| 식의 연속성 | 0.5 에서 두 식 모두 global 1e-4, spacing 6 으로 연속이다. 기울기만 꺾인다(global 2e-4 대 4e-4, spacing 8 대 4) [확인, 직접 계산] | 같은 위치 |
| 원래 설계 범위 | `# stiffness = np.random.rand()` 주석. 원 코드베이스는 [0,1] 균등 표본이었던 흔적 [확인]. 1.0 초과 값은 설계 범위 밖 [추정] | `scenes.py:25` |
| 렌더링 | `draw_mesh = 1`, `skinning_falloff = 5.0`, `skinning_max_dist = 100.0`. 화면은 입자가 아니라 cluster 에 skinning 된 mesh 로 그려진다 [확인: 값], cluster_spacing 이 바뀌면 skinning 결과(외형)가 바뀔 수 있다 [추정] | `scenes.py:57-58, 65` |
| 입자 수 | 데이터는 `N T P D` 고정 shape 텐서다. 모든 에피소드의 입자 수가 같다 [확인]. 그러므로 길이/두께는 에피소드마다 같다. 강성은 입자 수를 바꾸지 않는다고 보이므로(FleX 에서 입자 간격은 radius 와 volume_sampling 이 정한다 [추정]) 이 사실로 강성 고정 여부는 판별할 수 없다 | `datasets/deformable_env_dset.py:28-31` |
| 데이터의 강성 기록 | 데이터 로더가 읽는 것은 `states.pth`, `actions.pth`, `obses.pth` 뿐이다. property_params 를 저장/로드하는 경로가 없다 [확인]. OSF 데이터의 강성이 0.8 고정인지 알 수 없다 (README 의 "불명"과 일치) | `deformable_env_dset.py`, grep 결과 |
| Granular 마찰 | `dynamic_friction = 1.0` 하드코딩, obj_params 로 바꿀 수 없다 [확인] | `scenes.py:158` |
| Rope 마찰 | `dynamicFriction = 0.1`, `particleFriction = 0.25` 하드코딩 [확인] | `scenes.py:35, 63` |
| 장면 생성 시점 | `set_scene` 은 `FlexEnv.__init__` 에서만 호출된다. `reset()` 은 장면을 다시 만들지 않는다 [확인]. `pyflex.init` 은 프로세스당 1회(`_PYFLEX_INITIALIZED`) [확인] | `flex_env.py:63-66, 88, 314-353` |
| 강성 주입 경로 | `FlexEnvWrapper(object_name)` 은 `conf/env/{object_name}.yaml` 만 읽는다. 강성을 인자로 받는 경로가 없다 [확인] | `FlexEnvWrapper.py:40-42` |
| set_states | `pyflex.set_positions` 만 호출한다. 속도/cluster 상태는 설정하지 않는다 [확인] | `flex_env.py:700-703` |
| 성공 판정 | Rope 는 `success = CD < 0` 으로 항상 False [확인]. 따라서 #26(플래너가 성공 판정을 읽음)으로 인한 조기 종료는 Rope 에서 일어나지 않는다 [확인: SETTINGS.md:146 "deformable 은 success 가 항상 False 라서 조기 종료가 일어나지 않는다"] | `FlexEnvWrapper.py:48-56` |
| 비결정성 | FleX 결과는 프로세스 간 bit 재현이 안 되고 실행 이력에 의존한다. 같은 행동을 재생한 final evaluation CD 0.933 이 iteration 5 의 0.909 와 다르다. 같은 설정 재실행 CD 1.045. 다른 GPU 에서 렌더한 시작/목표 이미지가 "slightly" 다르다 [확인] | `thread0/README.md:29, 77, 100-103` |
| Rope 재현 | MPC CD 0.933 (재실행 1.045, lr 5e-5 재학습 1.157), 논문 0.41. iteration 별 CD 1.199, 1.320, 0.918, 0.686, 0.909 로 단조가 아니다. 인스턴스 10개 [확인] | `README.md:23, 100-103` |
| Rope 학습 설정 | num_hist 1, frameskip 1, 100 epoch [확인]. upstream 기본 `num_hist: 3`, `frameskip: 5` [확인] | `README.md:48`, `conf/train.yaml:45, 58` |
| 기존 문서의 관련 지적 | cloth_scene 에서 stiffness 와 dynamicFriction 이 같은 난수 sf 의 함수라 구분 불가라는 지적이 이미 있다 [확인: lit_review.md:274] | `scenes.py:203-207` |

---

## 1. 문헌 조사

### 1.1 Thorpe et al., "Physically Viable World Models: A Case for Query-Conditioned Embodied AI" (arXiv 2605.30542)
- 존재: 검색 결과 목록에서 arxiv.org/abs, /pdf, /html 링크와 여러 미러(papers.cool, chatpaper, awesomepapers)가 나왔다 [확인: 검색 결과 수준]. 본문은 읽지 못했다.
- 검색 요약에 따른 내용 [검색 요약, 본문 미대조]: 관측 예측형 world model 은 그럴듯하지만 물리적으로 틀린 rollout 을 낼 수 있고, 실행 불가 행동 추천이나 안전하지 않은 행동 인증으로 이어질 수 있다. 저자들은 "보이는 장면을 고정하고 밑의 물리를 바꾸는" 통제 벤치마크를 만들었다고 한다. 원칙은 "질의가 의존하는 구분을 보존하는 가장 단순한 모델".
- 저자 수가 검색 결과마다 다르다("eight co-authors" 대 "seven co-authors"). 제출일은 한 요약에서 2026-05-28. 세부 서지는 원문으로 대조해야 한다.
- 이 논문이 DINO-WM 을 직접 평가했는지, 어떤 물리 파라미터를 바꿨는지, 수치는 [확인 못 함]. 011 의 설계 근거로 쓰려면 원문 확인이 먼저다. 동반 논문 "Path Planning in Physically Viable World Models"(arXiv 2607.00673)도 검색에 나왔다(오프로드 내비게이션, Gaussian splat) [검색 결과 수준].

### 1.2 물리 파라미터 shift 에서 world model/MPC 성능 저하 선행연구
- AdaptiGraph (Zhang, Li, Hauser, Li, RSS 2024, arXiv 2407.07889) [확인: 검색 결과]: FleX 를 포함한 시뮬레이터에서 rope 의 길이/두께/강성을 균등 표본, 1000 에피소드 × 5 push, xArm6 와 원통 pusher. 물리 속성 변수를 입자 그래프에 넣고 테스트 때 온라인 역최적화로 추정한다. 재료당 물리 속성 1개라는 한계를 저자들이 적었다. 이 저장소의 `scenes.py`(rope_scene, granular_scene, xArm6, 주석 처리된 무작위 표본)는 이 계열 코드베이스에서 온 것으로 보인다 [추정: 구조 유사성에 근거, 원 저장소 대조 안 함]. 시사점: 원 코드베이스는 강성을 다양화하는 것이 기본이었고 DINO-WM 설정이 0.8 로 고정했다. OSF 데이터가 어느 쪽으로 생성되었는지는 여전히 불명.
- PhysiCalWorld (Luo et al., 2026-10, arXiv 2610.30125 로 알려짐) [검색 결과 수준, arXiv 목록에서 ID 를 직접 확인하지 못함]: 검색 요약에 따르면 장면별 물리 속성이 바뀌면 DINO-WM 의 rollout 이 경험적 prior 쪽으로 회귀하며 크게 drift 하고, PushT 질량중심과 Reacher 관절 감쇠를 바꿨다. "특권 물리 정보를 주면 PushT IoU 51.5 → 60.9" 라는 수치가 요약에 있으나 원문 대조 전에는 인용하지 말 것.
- CaDM (Lee et al., ICML 2020, arXiv 2005.06800) [확인: 검색 결과]: 모델 기반 RL 은 테스트 동역학이 학습과 다르면 실패하고, 이력에서 문맥 잠재를 추론하는 모듈이 격차를 줄인다(질량, 막대 길이 등, 저차원 상태). 픽셀 기반 patch-token world model 로의 전이는 [추정].
- PIN-WM (arXiv 2504.16693) [검색 요약]: system identification 은 ill-posed 이며 여러 파라미터 집합이 같은 관측을 설명할 수 있다. 011 에서 "강성을 바꿨는데 결과가 같다"는 관찰이 모델 둔감성인지 과제 둔감성인지 구분해야 하는 이유와 같은 축이다.
- RMA, UP-OSI, domain randomization (Tobin 2017, Peng 2018) 은 이전 조사에서 기억 기반으로만 언급되었다(lit_review.md:264). 이번에 재확인하지 않았다 [추정].

### 1.3 잠재 표현에서 물리 파라미터 probe
- Physion++ (Tung et al., NeurIPS 2023, arXiv 2306.15668) [확인: 검색 결과]: 질량, 마찰, 탄성, 변형성처럼 "움직임을 봐야만 추론되는" 속성이 필요한 예측에서 표준 데이터로 학습한 모델은 숨은 속성을 자발적으로 추론하지 못하고 인간과 큰 격차가 있다. 011 의 전제("겉보기로 안 보이는 파라미터")와 가장 가까운 선례.
- "Interpreting Physics in Video Encoders using Multi-Object Interaction Videos" (NeurIPS 2026 목록) [검색 요약]: V-JEPA2 와 VideoMAE 동결 encoder 에서 마찰 계수 readout 이 기하가 바뀌면 유지되지 않는다고 한다. 즉 probe 로 읽힌 "마찰"이 장면 특이적 단서였을 수 있다.
- arXiv 2510.02311 (영상 foundation model 의 탄성/점성/마찰) [검색 요약]: 합성 데이터에서 AUC > 0.9 이나 실제 데이터에서 탄성과 마찰이 크게 떨어진다.
- "Interpreting Physics in Video World Models" (arXiv 2602.07050) [검색 요약]: V-JEPA 2 계열에서 물리 변수는 깊이의 약 1/3 지점부터 접근 가능.
- DINO-WM 의 hidden 물리 파라미터를 probe 한 연구는 [확인 못 함].

### 1.4 LeWM (Maes et al., arXiv 2603.19312)
- [확인: 검색 결과] JEPA 를 픽셀에서 end-to-end 학습, 15M 파라미터. linear/MLP probe 로 위치, 속도, 자세 등 "관측 가능한" 양을 읽는다. VoE 에서 teleport 에는 surprise 가 튀고 색 변화에는 튀지 않는다고 LeWM 에 대해 주장한다.
- 이전 조사(lit_review.md:88)에 따르면 LeWM Fig.14 에서 DINO-WM 은 teleport 와 색 변화 모두에 반응한다. 즉 DINO-WM 의 surprise 는 물리 특이적이지 않다. 011 에서 "예측 오차/surprise 증가"를 물리 민감성의 증거로 쓰면, 강성 변경이 외형을 조금이라도 바꿀 경우 그 반응은 외형 반응과 구분되지 않는다.
- LeWM 은 숨은 물리 파라미터(강성, 마찰) shift 를 다루지 않는다 [추정: 검색 요약과 이전 조사 범위에서 보지 못함].

---

## 2. 설계 위험 (심각도 순)

### 치명

C1. "겉보기 동일" 전제가 코드 수준에서 깨질 가능성이 높다 [추정, 근거는 확인됨].
- `stiffness` 는 단일 물리량이 아니라 `global_stiffness` 와 `cluster_spacing` 두 개를 동시에 바꾸는 합성 손잡이다(`scenes.py:27-32`). cluster_spacing 은 shape-matching cluster 구조를 바꾸고, 화면은 `draw_mesh=1` 로 cluster 에 skinning 된 mesh 다(`scenes.py:57-58, 65`). 따라서 같은 입자 위치라도 렌더된 rope 의 외형이 θ 에 따라 다를 수 있다.
- 결과로 1단계의 "시각 분리도"와 "개방 루프 오차"가 0 이 아니게 나와도 그것이 동역학 정보인지 렌더링 차이인지 구분되지 않는다. 반대로 H=1 모델이 θ 에 반응한다면 그 경로는 외형뿐이다.
- 필요한 통제: 동일한 입자 위치 배열을 θ 별 장면에 `set_positions` 하고 스텝 없이 렌더한 이미지와 DINOv2 patch feature 를 비교한다. 비교 기준은 같은 θ 를 다른 프로세스/GPU 에서 렌더한 차이(README:77 에서 렌더가 "slightly" 다르다고 확인됨)다. 이 차이를 넘으면 "겉보기 동일"이 아니며 질문을 "외형 단서가 있는 shift" 로 다시 써야 한다.

C2. 1단계는 "모델의 둔감성"을 정의상 측정하지 못한다 (H=1 동어반복).
- 학습된 모델은 결정론적이고 num_hist=1 이다(README:48). 같은 (z_t, a_t) 에 대해 예측은 θ 와 무관하게 같다. 모델 예측의 θ 민감도 비는 입력 이미지가 동일한 한 정의상 0 이다. 이것은 가설 검정이 아니라 항등식이다.
- 1단계에서 실제로 측정되는 것은 "시뮬레이터가 θ 에 따라 얼마나 갈라지는가"이다. 개방 루프 오차 증가와 CD 저하는 거의 전부 시뮬레이터의 분기량 함수다. 이 결과를 "DINO-WM 은 물리 파라미터에 둔감하다" 로 쓰면 과장이다. 같은 결과는 "고정 θ 데이터로 학습한 어떤 모델이든" 보인다(underspecification. 이전 크기 OoD 조사의 결론 B 와 같은 구조, lit_review.md:269, 281).
- 더 나아가 H=3 이라도 θ 고정 데이터로 학습하면 θ 를 쓸 학습 신호가 없으므로 민감도는 0 근처로 예상된다 [추정]. 2단계의 H=1 대 H=3 비교는 θ 다양화 데이터에서만 의미가 있다.

C3. θ 를 바꿨다는 사실 자체를 검증하지 않으면 조용한 무효 실행이 된다 [추정, 근거 확인됨].
- 장면은 `__init__` 에서만 만들어지고 pyflex 는 프로세스당 1회 초기화되는 전역 상태다(`flex_env.py:63-66, 88`). SETTINGS.md:145 에 따르면 plan.py 는 한 프로세스에 FlexEnv 10개를 만든다. 서로 다른 θ 의 env 를 한 프로세스에서 만들면 마지막 `set_scene` 이 전역 장면을 정하고, 각 env 의 Python 쪽 `property_params` 는 자기 θ 를 보고하면서 실제로는 다른 θ 로 돌 수 있다. 따라서 `get_property_params()` 로그는 검증이 아니다.
- 강성 주입 경로는 yaml 파일 하나뿐이다(`FlexEnvWrapper.py:41`). 공유 파일 `conf/env/rope.yaml` 을 고치는 방식이면 다른 실행을 오염시킨다.
- 필요한 통제: θ 마다 별도 프로세스를 쓴다. 같은 시작 상태와 같은 행동열에 대해 θ 별 입자 궤적 분기가 같은 θ 의 반복 실행 분기 바닥보다 커지는지를 각 실행 안에서 확인한다(행동 검증).

C4. 같은 설정에서도 잡음이 효과 크기와 비슷하다.
- 같은 모델, 같은 시드로 CD 0.933 대 1.045, 같은 행동 재생으로도 0.909 대 0.933(README:29, 100-103). 인스턴스 10개. iteration 별 CD 가 비단조(최저 0.686)다. 이 잡음 바닥에서 θ 효과가 0.1~0.2 CD 이하면 n=10 으로 검출할 수 없다.
- 필요한 통제: 같은 θ=0.8 을 여러 프로세스에서 반복해 잡음 바닥을 먼저 잰다. 인스턴스를 θ 간 짝지어(같은 시드, 같은 시작/목표) paired 차이로 본다. 인스턴스 수를 늘린다(30 이상 권장, 비용 확인 필요).

### 중요

I1. 학습 데이터 강성 분포가 불명이다.
- 로더에 강성 기록이 없다(0절). OSF 데이터가 θ 다양화로 생성되었다면 "0.8 학습 모델에 θ 를 바꿔 평가" 라는 1단계의 기본 틀이 무너진다(θ 는 shift 가 아니라 학습 분포 안이다). 원 코드베이스가 `np.random.rand()` 였다는 흔적(`scenes.py:25`)이 이 가능성을 배제하지 못하게 한다.
- 검증 방법 후보: 검증 분할 에피소드 몇 개를 θ 후보 격자로 재생하고(시작 입자 위치 + 데이터 행동), 데이터의 다음 입자 상태와 가장 가까운 θ 를 에피소드별로 구한다. 모든 에피소드에서 0.8 근처면 고정으로 본다. 단 `set_states` 가 속도와 cluster 상태를 설정하지 않으므로(`flex_env.py:700-703`) 재생 자체의 불일치 바닥을 θ=0.8 에서 먼저 재야 한다. `check_env.sh --pyflex` 가 이미 Rope 재생 비교를 하는지 확인할 것(README:154 는 PointMaze/PushT/Wall 재생만 명시).

I2. 시작 상태와 목표가 θ=0.8(로 추정되는) 분포에서 온다.
- 시작 상태는 검증 궤적의 입자 상태(SETTINGS.md:113)다. 이를 다른 θ 장면에 넣으면 rest shape 로 되돌아가려는 이완(행동과 무관한 움직임)이 첫 push 동안 섞일 수 있다 [추정]. 개방 루프 오차의 일부가 행동과 무관한 drift 가 된다.
- 필요한 통제: θ 별로 행동 없이(또는 rope 에 닿지 않는 행동으로) 같은 구간을 돌린 no-op drift 를 잰다.
- 목표는 `reset()` 결과를 평행이동/회전한 것(`FlexEnvWrapper.py:61-110`)이고 θ 장면에서 렌더된다. C1 이 사실이면 목표 latent 자체가 θ 에 따라 이동한다. CD 저하가 동역학 불일치인지 목표 인코딩 불일치인지 구분하려면 목표 이미지를 θ=0.8 장면에서 렌더한 조건을 하나 더 둔다.

I3. CD 저하는 과제 난이도 변화로도 설명된다.
- 부드러운 rope 를 직선 목표 모양으로 미는 것은 θ 와 상관없이 원래 더 어려울 수 있다(또는 쉬울 수 있다). "모델 불일치로 인한 후회"를 분리하려면 θ 별 기준이 필요하다. 시뮬레이터 자체를 쓰는 oracle MPC 는 FleX push 한 번에 수 초라(SETTINGS.md:146) 300 샘플 × 30 opt step 이 사실상 불가능하다 [추정]. 현실적 기준은 2단계의 θ-일치 재학습 모델이다. 그러면 1단계만으로는 CD 저하를 해석할 수 없다. 1단계 결과를 단독 결론으로 보고하지 말 것.

I4. 정규화 후회의 분모가 불안정하다.
- 예: regret(θ) = (CD_mismatch(θ) − CD_matched(θ)) / CD_matched(θ) 또는 (…) / (CD_random − CD_matched). 분모의 CD_matched 는 n=10 에서 run 간 0.1 이상 흔들리고(C4), Rope 는 재현 실패 상태라 matched 성능 자체가 random 근처일 수 있다. 분모가 0 에 가까우면 비율이 폭발하고 부호가 뒤집힌다.
- 권고: 비율 대신 절대 차이 ΔCD 와 paired bootstrap CI 를 1차 지표로 쓴다. 비율을 쓰려면 분모의 하한을 사전에 정하고(예: 분모 CI 가 0 을 포함하면 "평가 불가") 분모를 시드/프로세스 반복으로 추정한다.

I5. Rope 재현 실패가 해석 범위를 줄인다.
- 기준 모델의 CD 0.933 은 논문 0.41 의 2배 이상이다. 기준 플래너가 이미 목표에 거의 못 가는 상태라면 θ 에 의한 추가 저하는 천장 효과로 가려진다. random 행동이나 no-op 의 CD 가 기록되어 있지 않아 동적 범위를 모른다 [확인: README 에 해당 기준선 없음].
- 결과는 "우리가 재학습한 재현 실패 모델" 에 대한 것이지 논문의 DINO-WM 에 대한 것이 아니다. 일반화된 주장("DINO-WM 은…")은 과장이다.
- 필요한 통제: θ=0.8 에서 random-action, no-op, 기준 모델의 CD 를 같은 인스턴스로 잰다. 기준 모델이 random 과 구분되지 않으면 폐루프 CD 지표는 011 에서 1차 지표로 쓰지 않는다.

I6. 플랫폼 이동(Colab)이 기준선을 바꾼다.
- PyFleX 는 docker CUDA 9.2 빌드이고 Colab 은 docker 를 쓸 수 없다 [Colab docker 불가는 일반 지식, 추정]. Colab 에서 다른 빌드로 돌린 결과를 로컬 0.933 과 비교하면 안 된다. 모든 θ 와 기준 θ=0.8 을 같은 플랫폼, 같은 GPU 종류에서 다시 재야 한다. A100 과 L4 를 섞으면 GPU 간 렌더 차이(README:77)가 θ 와 섞인다.

I7. probe 의 배치 누수(2단계 또는 시각 분리도 측정).
- θ 별 데이터를 다른 시간, 프로세스, GPU 에서 생성하면 렌더링 미세 차이로 θ 가 "읽힐" 수 있다. 에피소드 안에서 θ 가 상수이므로 프레임 단위 분할도 누수다.
- 필요한 통제: θ 를 프로세스/GPU 에 걸쳐 섞어 생성한다(interleave), 에피소드 단위 분할, θ 라벨 셔플과 "같은 θ 를 두 배치로 나눠 배치 라벨을 probe" 하는 대조군.

I8. θ 의 물리 분기가 과제에서 작을 수 있다.
- 관측은 push 후 팔이 돌아온 뒤의 정지 프레임 하나다(README:77-78). 준정적인 push 에서는 θ 차이가 최종 모양에 작게 나타날 수 있다. AdaptiGraph 가 rope 강성 low/high 의 거동 차이를 보였으므로 차이는 있을 것으로 본다 [추정]. 차이가 비결정성 바닥보다 작으면 1단계는 아무것도 말하지 못한다. 이 경우 결론은 "모델이 둔감하다"가 아니라 "이 과제에서 θ 가 중요하지 않다"이다. 이 분기를 사전 규칙으로 정해 둘 것.

I9. 2단계의 H=1 대 H=3 비교의 혼동.
- H=3 은 컨텍스트 길이, 계산량, 학습 동역학이 다르다. θ 와 무관한 in-distribution 정확도도 달라질 수 있다. 비교는 "θ 일치 대비 상대 저하"로 하고, θ 고정 데이터에서 H=3 도 함께 학습해 "이력 길이 자체의 효과"를 뺀다. 학습 시드가 1개면 차이를 시드 변동과 구분할 수 없다.
- θ-조건부 상한 모델은 참 θ 를 입력으로 받는 특권 정보 모델이다. 이것이 좋다는 것은 "θ 가 있으면 도움이 된다"이지 "physics-aware 모델이 해결한다"가 아니다.

I10. 비용과 실행 가능성.
- Rope 학습 1회 약 10.5 h(README:188), 데이터 생성은 원 설정 40 worker × 1000 에피소드, Rope+Granular 데이터 144 GB(README:124). θ 3값 재학습은 데이터 재생성 3회 + 학습 3회 이상이고 Colab 디스크와 세션 제한에 걸릴 가능성이 높다 [추정]. CLAUDE.md 상 사람 승인 지점이다.

### 사소

M1. θ 범위: 1.0 초과는 원 설계 범위 밖이다(`np.random.rand()`). `flex_env.py:516` 에 NaN 검사가 있는 것으로 보아 불안정 사례가 있었을 수 있다 [추정]. θ 격자는 [0,1] 안에서 고르고, 0.5 의 기울기 꺾임 양쪽을 모두 포함할 것.
M2. #26 은 Rope 에서 조기 종료를 일으키지 않는다(0절). 011 의 위험 목록에서는 내리고, 대신 "CD 로그가 플래너 내부 eval 에서도 계산된다"는 사실만 기록한다.
M3. Granular 마찰은 하드코딩이라 θ 실험으로 확장하려면 코드 수정이 필요하다(`scenes.py:158`). 수정은 experimenter 의 일이며, 수정 전후 θ=1.0 에서 CD 가 같은지 확인해야 한다.
M4. "강성"이라는 말: 실제로 바꾸는 것은 global_stiffness 와 cluster_spacing 의 조합이다. 논문/노트에 "강성"이라고 쓸 때 이 정의를 함께 적어야 한다.
M5. Thorpe et al. 과 PhysiCalWorld 는 본문 미대조다. 수치나 설계를 인용하면 안 된다.

---

## 3. 대안 설명 (1단계에서 CD 저하나 오차 증가가 관측될 때)

| 대안 | 내용 | 가르는 통제 |
|---|---|---|
| A1 렌더 외형 | cluster_spacing 이 skinning mesh 외형을 바꿈 | C1 의 동일 입자 렌더 비교 |
| A2 과제 난이도 | θ 에 따라 목표 도달이 원래 어려움 | θ-일치 모델(2단계) 또는 random 기준 정규화 |
| A3 시작 상태 이완 | θ=0.8 모양을 다른 θ 에 넣어 생기는 행동 무관 drift | no-op drift |
| A4 목표 latent 이동 | 목표 이미지가 θ 장면에서 렌더됨 | 목표를 θ=0.8 장면에서 렌더한 조건 |
| A5 비결정성/플랫폼 | 프로세스, GPU, 빌드 차이 | θ=0.8 반복 바닥, θ 교차 배치 |
| A6 무효 θ | 전역 장면이 의도한 θ 가 아님 | C3 행동 검증 |
| A7 학습 분포 | OSF 데이터가 이미 θ 다양 | I1 재생 기반 θ 추정 |

반대로 "저하 없음" 이 관측될 때: (a) θ 분기 자체가 작음(I8), (b) 천장 효과(I5), (c) 잡음(C4) 중 무엇인지 먼저 배제해야 "둔감" 을 말할 수 있다.

---

## 4. 반증 가능한 가설과 성공 기준 후보 (임계값은 예시, 사람이 확정)

P0 (전제 점검, 가설 아님, 실패하면 이후 단계 해석 중지)
- P0-a 시각 동일성: 동일 입자 위치를 θ ∈ {0.2, 0.5, 0.8, 1.0} 장면에서 렌더할 때 DINOv2 patch feature 거리의 θ 간 값이 같은 θ 반복 렌더 거리의 95 백분위 이하. 넘으면 "겉보기 동일" 기각, 과제 재정의.
- P0-b θ 적용 확인: 같은 시작/행동열에서 θ 간 입자 CD 분기가 같은 θ 반복 분기 바닥의 3배 이상(극단 θ 에서). 아니면 θ 미적용 또는 분기 미미(I8).
- P0-c 학습 분포: 검증 에피소드 재생 기반 θ 추정이 θ=0.8 에서 최소. 아니면 1단계 틀 재설계.
- P0-d 동적 범위: θ=0.8 에서 기준 모델 CD 가 random-action CD 보다 paired CI 로 유의하게 낮음. 아니면 폐루프 지표를 1차 지표에서 뺀다.

H-A (1단계, 개방 루프)
- 문장: θ=0.8 로 학습한 H=1 모델의 개방 루프 latent 예측 오차(실제 θ 시뮬레이터의 관측 latent 대비)는 |θ−0.8| 에 따라 증가하며, 그 증가는 no-op drift 증가와 같은 θ 반복 바닥을 넘는다.
- 성공: 극단 θ 에서 paired 차이의 95% CI 가 0 을 제외하고, 순위 상관(|θ−0.8| 대 오차) > 0.
- 반증: CI 가 0 포함, 또는 증가분이 no-op drift 로 설명됨(차이의 CI 가 0 포함).
- 해석 제한: 이 가설은 시뮬레이터 분기의 크기를 잰다. 모델 고유 성질에 관한 주장은 할 수 없다(C2).

H-B (1단계, 폐루프)
- 문장: θ≠0.8 에서 paired ΔCD = CD(θ) − CD(0.8) > 0.
- 성공: 극단 θ 에서 ΔCD 의 paired bootstrap CI 하한 > θ=0.8 반복 간 차이의 95 백분위.
- 반증: CI 가 0 포함. 이때 I5, I8, C4 중 무엇인지 보고.
- 해석 제한: 2단계의 θ-일치 모델 없이는 A2(과제 난이도)를 배제 못함.

H-C (2단계, 핵심 가설)
- 문장: 불일치 모델의 저하는 과제 난이도를 넘는다. 즉 CD_mismatch(θ) − CD_matched(θ) > 0.
- 성공: 극단 θ 에서 paired CI 가 0 제외, 학습 시드 3 이상에서 부호 일관.
- 반증: 차이가 θ=0.8 의 시드 간 차이 범위 안.

H-D (2단계, 이력)
- 문장: θ 다양화 데이터로 학습했을 때 H=3 은 H=1 보다 θ 불일치 후회가 작고, θ 고정 데이터에서는 H=3 과 H=1 의 차이가 없다(이중 차이).
- 성공: 이중 차이의 CI 가 0 제외. θ 고정 데이터에서 H=3 이 H=1 보다 좋은 만큼은 빼고 본다.
- 반증: 이중 차이 CI 가 0 포함, 또는 θ 고정 데이터에서도 같은 크기의 개선(= 이력의 일반적 효과).

H=1 민감도 비: 입력이 동일하면 정의상 0 이므로 가설로 쓰지 않는다. 다만 "θ 장면에서 렌더된 동일 상태 입력에 대한 H=1 예측 차이" 가 0 이 아니면 그것은 A1(외형 경로)의 직접 증거이므로 P0-a 의 보조 지표로 쓴다.

---

## 5. 이 연구 방향을 믿으려면 먼저 필요한 실험 (최대 3개)

1. 전제 점검 묶음(P0-a, P0-b, P0-c, P0-d). 학습이 필요 없고 시뮬레이션과 인코딩만 필요하다. 이것이 통과하지 않으면 1단계와 2단계의 해석이 모두 막힌다.
2. 잡음 바닥과 짝지은 평가: θ=0.8 을 프로세스/GPU 를 바꿔 3회 이상 반복하고, 모든 θ 를 같은 인스턴스(30 이상 권장)와 같은 플랫폼에서 평가한다. 1단계 본실험은 이 위에서만 해석한다.
3. 소규모 θ-일치 대조: 극단 θ 하나(예: 0.2)에 대해서만 데이터 생성과 재학습을 해 CD_matched 를 얻는다(H-C 의 최소 형태). 3값 재학습과 θ-조건부 모델은 이 결과를 본 뒤 사람이 승인한다.

---

## 6. 확신도

중간.
- 높게 보는 부분: 저장소 사실(강성 식이 cluster_spacing 을 함께 바꿈, draw_mesh=1, 장면은 `__init__` 에서만 생성, set_states 는 위치만 설정, 데이터에 θ 기록 없음, Rope 성공 판정 항상 False, FleX 비결정성 수치)은 파일에서 직접 확인했다. C2(H=1 동어반복)는 논리적 귀결이다.
- 낮게 보는 부분: cluster_spacing 이 렌더 외형을 실제로 얼마나 바꾸는지, 강성이 입자 수를 바꾸지 않는지, 시작 상태 이완의 크기는 FleX 내부 구현을 보지 않은 추정이다. 문헌은 검색 결과 목록과 초록 요약 수준이고 Thorpe et al. 과 PhysiCalWorld 는 본문을 읽지 않았다(PhysiCalWorld 의 arXiv ID 는 미러에서만 봄). AdaptiGraph 와 이 저장소 코드의 계보는 구조 유사성에 근거한 추정이다.

## 출처
- Thorpe et al., arXiv 2605.30542: https://arxiv.org/abs/2605.30542 , https://arxiv.org/html/2605.30542v1 , https://papers.cool/arxiv/2605.30542 (검색 결과 수준)
- Path Planning in Physically Viable World Models, arXiv 2607.00673: https://arxiv.org/html/2607.00673v1 (검색 결과 수준)
- AdaptiGraph, arXiv 2407.07889: https://arxiv.org/abs/2407.07889 , https://robopil.github.io/adaptigraph
- PhysiCalWorld: https://deeplearn.org/arxiv/854212/physicalworld:-in-context-physics-calibration-for-world-models , https://arxiv.org/html/2610.30125v1 (ID 미확인)
- PIN-WM, arXiv 2504.16693: https://arxiv.org/pdf/2504.16693
- CaDM, arXiv 2005.06800: https://arxiv.org/pdf/2005.06800 , https://proceedings.mlr.press/v119/lee20g.html
- Physion++, arXiv 2306.15668: https://arxiv.org/abs/2306.15668v1 , https://www.mit.edu/~k2smith/publication/physion_pp
- Interpreting Physics in Video Encoders using Multi-Object Interaction Videos: https://neurips.cc/virtual/2026/159520
- arXiv 2510.02311: https://api.emergentmind.com/papers/2510.02311
- Interpreting Physics in Video World Models, arXiv 2602.07050: https://arxiv.org/abs/2602.07050
- LeWM, arXiv 2603.19312: https://arxiv.org/html/2603.19312 , https://arxiv.org/abs/2603.19312v1
- DINO-WM, arXiv 2411.04983: https://arxiv.org/pdf/2411.04983
- 저장소: thread0/conf/env/rope.yaml, thread0/env/deformable_env/src/sim/sim_env/scenes.py, flex_env.py, thread0/env/deformable_env/FlexEnvWrapper.py, thread0/datasets/deformable_env_dset.py, thread0/README.md, thread0/repro/SETTINGS.md, thread0/conf/train.yaml, notes/lit_review.md
