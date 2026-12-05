# 설계 문서: anchor + 스프링 길이 보존으로 rollout 중 천 크기 지키기 (anchor_spring, 실험 017 예정)

- 작성: 2026-11-18, 메인 세션 (Claude). 원문 명세: [exp7_anchor_spring_spec.md](exp7_anchor_spring_spec.md) (이하 "명세").
- 지위: **설계 초안. 가설 미확정, GPU 실행 미승인.** 이 문서를 만들면서 코드 작성, 실험 폴더 생성, 데이터 다운로드, 학습/추론, commit 은 하지 않았다.
- 표기: **[확인]** = 이 세션이 저장소 파일을 직접 열어 확인. **[추정]** = 확인하지 못함. 수치는 모두 기존 reports/ 또는 log.md 에서 옮긴 것이며 새로 계산하지 않았다.

---

## 1. 명세 용어 ↔ 이 저장소

| 명세 | 이 저장소 | 근거 |
|---|---|---|
| 실험 1~3 (probe, predictor, 사용) | 002 의 Q1/Q2/Q3 | hypotheses.md 후보 I 290행 [확인] |
| predictor (b) | 002 조건 `multi_60_ind_160`, 학습 seed 0/1/2 | 같음 [확인] |
| 실험 4 `results/exp4/summary.json` | `experiments/004_depth_truncation/results/summary.json` | [확인] |
| 실험 5-C (면적 휴리스틱 분해) | 005 의 5-C | [확인] |
| 실험 3 ("사용") | 013, 015 (개입 실험) | [확인] |
| 실험 6 (PVWM, PyFleX 재생성, CEM 계획) | **대응 실험 없음.** 011(Rope 강성)은 PyFleX 를 쓰려 했지만 코드 없음, Colab PyFleX 동작 미확인 | 011 README [확인] |
| `exp7/`, `results/exp7/` | `experiments/017_anchor_spring/{src/exp017/, results/}` | CLAUDE.md 관례 |
| `REPORT.md` | 실험 폴더에는 results.json 만. 해석은 /review-experiment → `reports/017_anchor_spring.md` | CLAUDE.md "흐름" |
| 판정 문구 supported/refuted | results.json 에는 사전 규칙의 기계적 결과만(`criterion_met` 등), `interpretation: null` | 013/015/016 관례 |

## 2. Stage 0 에 대해 이미 아는 것 (코드 실행 없이 확인)

1. **metadata.pt 에는 프레임별 입자 위치도 카메라 파라미터도 없다** [확인: 001 README 68행의 키 목록 = video_path, actions (64,8), length 65, seed, cloth_dimx, cloth_dimy, x0, n_attempts]. `x0` 의 의미는 미확인(초기 위치 스칼라/벡터일 것으로 [추정]). → 명세 §3 의 P3 는 **재생성 없이는 불가**.
2. thread0 에 FleX 천 장면 코드가 있다: `thread0/env/deformable_env/src/sim/sim_env/scenes.py:193 cloth_scene()`, `flex_env.py` 는 카메라 내부/외부 파라미터(`cam_intrinsic_params`, `cam_extrinsic_matrix`)와 입자 위치(`get_positions`)를 저장한다 [확인]. 그러나
   - `hanbin5/cloth-sim` 이 이 생성기로 만들어졌는지는 **미확인**. 데이터는 action 8차원, 크기 9레벨(입자 수 54x51 ~ 146x139)이고 thread0 의 `cloth_scene` 은 cloth_size 70x70 고정이다 → 별도 생성기일 가능성이 높다 [추정].
   - thread0 README: "FleX simulation and rendering are not bit-reproducible across processes" [확인]. 같은 seed 로 재생성해도 기존 mp4 프레임과 입자 궤적이 어긋날 수 있다.
   - Colab 에서 PyFleX 가 동작하는지는 이 저장소에서 확인된 적이 없다 (011 코드 없음).
3. 따라서 현실적인 경로는 셋이다.

| 경로 | 내용 | 장점 | 문제 |
|---|---|---|---|
| **P3-match** | 데이터 생성기를 구해 기존 episode 를 재실행, 재렌더 프레임과 기존 mp4 의 픽셀 차를 재서 일치하면 입자+카메라를 그대로 사용 | 002 체크포인트, probe, 분할을 그대로 씀 | 생성기 확보, 재현성 둘 다 불확실 |
| **P3-new** | 입자+카메라를 저장하며 데이터셋을 새로 생성 | 3D 정답, 3D 스프링 손실 | 명세 규칙 4(같은 데이터)를 지키려면 **M0 도 새 데이터로 재학습**, 002/004/009 결과와 직접 비교 불가, 생성 비용 |
| **P0** | 기존 mp4 에 사전학습 point tracker(CoTracker 등) 를 돌려 2D 의사 정답 | 데이터 그대로, PyFleX 불필요 | 2D hinge 만 가능(줄어듦을 못 막음 — 그런데 001 에서 큰 크기는 rollout 에서 **줄어든다**), tracker 오차를 따로 측정해야 함 |

**권고:** Stage 0 을 CPU 로 먼저 돌려 (a) 생성기 확보 여부, (b) 가능하면 1 episode 재실행 픽셀 일치도를 확인하고, P3-match 가 안 되면 **P0 으로 파일럿**을 한다. P3-new 는 비용이 커서 P0 파일럿에서 효과가 보일 때만 고려한다. 단 P0 의 2D 상한 hinge 는 "부풀어 오름"만 막는데, 001 관측상 큰 레벨(a160~a248)은 open-loop 에서 **줄어들고** 작은 레벨(a026~a080)은 **부푼다**(아래 3절). 그래서 P0 에서는 hinge 대신 **양방향 2D 손실을 첫 프레임이 평평한 구간(초기 프레임)에만** 쓰는 변형을 추가로 제안한다(명세에 없음, 확인 필요).

## 3. 명세 §8 분기: 004 결과를 그대로 적용하면 안 되는 이유

- 004 `summary.json`: `k_star` null, `m_star` null, `loss_ood_only` false → 명세 표의 "소실 없음" 행 [확인: reports/004 4.1]. 이 행을 따르면 M0·M1·M3 만 짧게, drift/계획 중심으로 축소한다.
- 그러나 004 는 **깊이 축**(한 스텝 안에서 인코더/predictor 층)의 소실만 본다. 이 실험이 막으려는 것은 **rollout 시간 축**의 소실이다. 이 축에서는 이미 관측이 있다.
  - 002, 조건 (b): rollout 마지막 시점의 읽힌 크기 R² 하락 0.291/0.295/0.321 (seed 0/1/2, 임계 0.2 초과) [확인: reports/002 1절]. 단, 정보 소실인지 판독기 전이 실패인지 구분 불가(세 분석가 일치).
  - 001 (단일 크기 baseline): open-loop 출력/실제 면적비 a248 0.434, a026 3.987, 크기 곡선 기울기 ol 0.150~0.310 대 tf1 0.978~0.998 [확인: log.md 27행]. 즉 rollout 이 크기를 학습 크기 쪽으로 끌어당긴다. (b) 에서 같은 양은 이 저장소에서 아직 확인하지 않았다.
  - 004 의 "소실 없음" 자체도 세 분석가가 약한 반증으로 봤고(random-init 도 평평), 009 양성 대조는 완전 선형 소거 한 점만 검증했다 [확인: reports/004, 009 1절].
- **권고:** 명세의 "`m_star` 있음 = 기본 시나리오" 행을 쓴다(M3 주 제안, H-7a·H-7d 중심). 근거는 004 가 아니라 002 의 rollout 시간 축 하락이다. 이 선택은 사람 결정 사항이다.

## 4. 명세에서 바꾸거나 더할 것 (제안, 모두 확인 필요)

| # | 명세 | 문제 | 제안 |
|---|---|---|---|
| A | 주지표 = 예측 z 에 실험 1 probe 를 그대로 적용한 R² | 002 에서 이 값의 하락이 정보 소실인지 전이 실패인지 구분 안 됨. M2/M3 는 predictor 출력 분포가 M0 와 달라 전이 실패가 변형별로 다르게 섞인다 | 주지표 둘을 미리 정하고 **둘 다** 같은 방향일 때만 `criterion_met`: (i) exp1_probe 전이 R², (ii) 같은 rollout 출력에서 새로 학습한 probe R² (train 레벨만으로 학습, interp/extrap 평가) |
| B | 크기 drift = 예측 anchor 볼록 껍질 면적 비 | M0, M1 에는 anchor 가 없어 정의되지 않음. M3 는 이 양을 손실로 직접 줄이므로 M3 대 M2 비교가 자명해진다 | 모든 변형에 공통인 drift 를 주로: **디코더로 복원한 예측 프레임의 mask 면적 / 실제 프레임 mask 면적**(001 의 ol 면적비와 같은 정의) 와 레벨별 **크기 곡선 기울기**. anchor 껍질 drift 는 M2 계열의 보조 지표로만 |
| C | H-7a~e 의 "seed 편차 안" | seed 3개(비용상 현실적)로는 정의가 모호. 015 에서 random-init 이 판정 규칙을 통과한 전례 | 같은 seed 끼리 짝지은 차이 Δ = M3 − M0. 성공 = 3/3 seed 에서 Δ 부호 일치 + 평균 Δ ≥ 문턱(R² 하락 차 0.05, 기울기 차 0.1 제안) + **random-init predictor 에 같은 anchor 모듈을 붙인 대조가 문턱을 넘지 않을 것**. 문턱은 Stage 2 파일럿의 seed 간 sd 를 본 뒤 결과보다 먼저 고정 |
| D | M2-rand: 좌표 감독 끔 | M2 대 M2-rand 가 "천 위 물질점" 과 "좌표 감독 유무" 두 가지를 동시에 바꾼다 | H-7b 해석 범위를 "anchor 위치 + 감독 묶음" 으로 제한하고, 추가 대조 **M2-nosup**(천 위 anchor, 좌표 감독 끔) 을 둔다. M2-nosup 대 M2-rand 가 순수 위치 효과 |
| E | M3-remask: 매 프레임 새 anchor + 스프링 | 프레임 간 대응이 없으면 l_ij 와 이웃 그래프가 정의되지 않음 | 정의 확정 필요. 제안: 매 프레임 mask 에서 FPS 로 K개, 그 프레임 안에서 kNN, l_ij 는 **첫 프레임 평균 이웃 거리(스칼라)** 로. 즉 "면적 스케일만 보존" |
| F | anchor 를 첫 context 프레임 천 mask 에서 FPS | anchor 좌표의 퍼짐 자체가 보이는 면적(= 크기 라벨의 대리값)을 입력으로 준다. mask 면적 baseline 이 extrap R² 0.817 (004) | 이것은 의도된 경로이기도 하므로 막지 않는다. 대신 **mask 면적 + anchor 껍질 면적만으로 만든 baseline**(학습 없음)을 통제에 추가하고, "M3 가 이 baseline 을 넘는가" 를 따로 보고 |
| G | M3-θ (크기 라벨 concat) | size_explicit 후보 S4(oracle 크기 조건화)와 같음 | 017 에서 빼고 S4 로 넘긴다 |
| H | 계획 평가(실험 6 CEM) | 이 저장소에 cloth CEM 파이프라인도, 확인된 PyFleX 도 없음 | 이번 범위에서 제외 |
| I | seed 5회 기본 | 변형 6~7개 × 학습 비용 | 본 실행 3 seed (002 와 같은 0/1/2), Stage 1 실측 후 결정 |
| J | M0 = 기존 002 체크포인트? | 규칙 4 "같은 학습 step" — 002 체크포인트와 새 코드 경로의 학습 step/데이터 순서가 다를 수 있음 | **M0 도 같은 017 코드로 다시 학습**(anchor 모듈만 끈 경로). 002 체크포인트는 재현 점검(같은 지표가 비슷한지)에만 사용 |

## 5. 제안 가설 (hypotheses.md 후보 N 에 같은 내용, 미확정)

공통: 주 평가 시점 t+8, 비교는 같은 seed 짝, 판정은 extrap split. 주지표 A(i)+(ii) 와 B(디코딩 면적 기울기).

- **H017-a (보존)**: M3 의 t+1→t+8 크기 R² 하락이 M0 보다 작다(extrap). 차 ≥ 0.05, 3/3 seed 같은 부호, random-init+anchor 대조는 문턱 미달. 보조: extrap 의 차가 train split 의 차보다 크다(기술용).
- **H017-b (위치)**: M2 > M2-rand (R² at t+8, extrap). 해석은 4-D 의 범위 제한을 따른다.
- **H017-c (추적 대 면적)**: 후반 프레임에서 M3 > M3-remask (R²) 이고 디코딩 면적 기울기가 1 에 더 가깝다.
- **H017-d (거리 보존 기여)**: M3 가 M2 보다 디코딩 면적 기울기가 1 에 0.1 이상 가깝고 R² 하락이 작다.
- **H017-e (비용)**: M3 의 t+1 다음 z MSE 가 M0 대비 상대 +5% 이내 (3 seed 평균).
- 탐색(판정 없음): M1 과 M3 의 거리.
- 반증 문구: H017-a 가 `criterion_not_met` 이면 "이 anchor/스프링 구조는 이 설정에서 rollout 크기 하락을 줄이지 않았다" 까지만 쓴다.

## 6. 실행 단계와 승인 지점

| 단계 | 내용 | 자원 | 승인 |
|---|---|---|---|
| 0 | 생성기 확보 여부, 1 episode 재실행 픽셀 일치, (P3) 입자 신축 노이즈 바닥 / (P0) tracker 를 test 일부에 돌려 육안+정량 점검. `results/STAGE0.md` | CPU (P0 tracker 는 소량 GPU 가능) | 가설 확정 후 |
| 1 | 1 episode 로 M3 forward/backward, VRAM, step 시간 실측 → 총 비용 추정 보고 | Colab 소량 | 가설 확정 후 |
| 2 | 파일럿: λ_c, λ_s ∈ {0.1, 1, 10} (M3 9조합, seed 0, 짧은 학습), seed 간 sd 측정용 M0/M3 seed 0/1 → 문턱 고정 | GPU | **GPU 승인** |
| 3 | 본 실행: M0, M1, M2, M3, M2-rand, M2-nosup, M3-remask × seed 0/1/2 = 21 학습 + random-init 대조 | GPU (가장 큼) | **GPU 승인** |
| 4 | (선택) ablation K, n_s, 위치 인코딩 | GPU | 별도 승인 |
| 5 | aggregate → results.json, log.md, /review-experiment | CPU | - |

재시도: 단계별 최대 3회 (attempts.json). 실패 3회면 멈추고 보고.

## 7. 사람이 정할 것

1. §8 분기: 002 rollout 하락을 근거로 "기본 시나리오(M3 주 제안)" 로 갈지, 명세대로 "소실 없음 → 축소" 로 갈지.
2. Stage 0 경로 선호: P3-match 시도 후 P0 (권고) / 처음부터 P3-new (데이터 재생성 + M0 재학습) / P0 만.
3. 4절 A~J 수정 제안 채택 여부 (특히 A 주지표 이중화, B drift 정의 교체, C 판정 규칙, D M2-nosup 추가).
4. 문턱 제안값(R² 하락 차 0.05, 기울기 차 0.1, MSE +5%)을 잠정값으로 두고 Stage 2 후 고정하는 방식.
5. seed 수 (3 권고) 와 계획 평가 제외.

## 8. 문헌 메모

- Spring-Gaus (arXiv 2403.09434): 명세 기재 내용. 이 세션은 원문을 확인하지 않았다 [추정].
- SparseImagination (ICLR 2026) Sec. 4.4 "blind spot": 명세 기재 내용. 이 저장소 notes/ 에는 App. A.5(probe 설정) 인용만 있고 Sec. 4.4 는 확인된 적 없음 [추정]. 필요하면 /research 로 확인.
