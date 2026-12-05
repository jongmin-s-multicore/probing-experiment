<!-- 사용자가 2026-11-18 채팅에 붙여 준 원문을 그대로 옮긴 것. 저장소 대응과 수정 제안은 notes/specs/anchor_spring_design.md 에 있다. 이 파일은 수정하지 않는다. -->

# 실험 7 구현 명세: 천 위 anchor와 스프링 길이 보존으로 크기 정보 지키기

> **상태: 초안.** 실험 4 결과(`results/exp4/summary.json`)가 나오면 주 변형과 범위가 바뀐다(§8 분기). `EXP4_5_SPEC.md`와 같은 저장소 관례, 분할, probe, 보고 형식을 따른다.
> 아이디어 출처: Zhong et al., "Reconstruction and Simulation of Elastic Objects with Spring-Mass 3D Gaussians" (Spring-Gaus, ECCV 2024, arXiv 2403.09434). 이 논문의 **anchor + kNN 스프링 + 원래 길이 고정** 구조를 잠재 월드모델의 보조 구조로 옮긴다. 논문의 방법(장면별 최적화, 다시점 렌더링 손실)은 쓰지 않는다.

## 0. 작업 규칙 (먼저 읽을 것)

`EXP4_5_SPEC.md` §0의 규칙 1~7을 그대로 따른다. 추가 규칙은 아래와 같다.

1. 새 코드는 `exp7/`, 결과는 `results/exp7/`에 둔다. 실험 1~6의 코드와 결과 파일은 수정하지 않고 import해서 쓴다.
2. **Stage 0(§3)이 끝나기 전에는 학습을 시작하지 않는다.** anchor 정답 궤적을 얻을 수 있는지가 설계 전체를 바꾼다.
3. **정답 입자 궤적은 학습 감독에만 쓴다.** 테스트에서 anchor는 첫 context 프레임의 이미지에서만 정하고 이후는 모델이 전파한다. 테스트 시 정답 궤적이 입력에 들어가면 그 결과는 무효다.
4. 모든 변형은 **같은 데이터, 같은 분할, 같은 학습 step**으로 비교한다. anchor 모듈이 추가한 파라미터 수와 FLOPs를 보고한다.
5. 과목 범위: T12(frozen 인코더 + 작은 dynamics 모델)에 맞춘다. DINOv2는 frozen으로 둔다.

## 1. 동기와 연구 질문

- 실험 1~4는 천 크기 정보가 인코더나 predictor rollout의 어느 지점에서 약해지는지를 본다. 이 실험은 그 소실을 **막는 구조**를 시험한다.
- 천은 거의 늘어나지 않으므로 천 위 두 물질점 사이의 3D 거리는 접혀도 원래 길이를 넘지 않고, 평평한 이웃 사이에서는 거의 같다. 천 크기가 episode 내내 상수라는 사실을 **스프링 원래 길이 보존**으로 모델에 넣을 수 있다. Spring-Gaus가 탄성체 형상을 유지하는 방식(고정된 l_ij에 대한 복원력)과 같은 원리다.
- **주의할 선행 결과.** SparseImagination(ICLR 2026)은 attention 기반·학습 기반으로 "중요 토큰"을 고르는 방법들이 무작위 샘플링보다 낫지 않았고, 정적 중요도 지표가 계획 중 중요해지는 영역을 놓치는 "blind spot" 때문이라고 분석했다. 그래서 이 실험의 주장은 "중요 영역을 고른다"가 아니라 **"같은 물질점을 추적하고 그 사이 거리를 보존한다"**이다. 무작위 위치 anchor 통제(§4 M2-rand)로 이 구분을 확인한다.

> **연구 질문.** 천 위에 심은 anchor를 추적하고 anchor 사이 스프링 길이를 보존하도록 학습하면, DINO-WM의 rollout에서 천 크기 정보가 덜 사라지고, 특히 학습 범위 밖 크기(외삽 레벨)에서 그 효과가 커지는가?

## 2. 공통 설정

`EXP4_5_SPEC.md` §1~2와 같다. 요점만 다시 적는다.

| 항목 | 설정 |
| --- | --- |
| 데이터 | `hanbin5/cloth-sim`, 크기 9레벨, 학습 레벨 a060·ind·a160, 보간 a080·a125, 외삽 a026·a040·a200·a248 |
| 기본 모델 | 실험 2의 predictor (b) 설정(다중 InD 크기 학습). 인코더 DINOv2 ViT-S/14 frozen, 입력 224, 패치 16×16 |
| 크기 타깃 | log(명목 면적비), episode 단위 상수 |
| probe | 실험 1의 linear·attentive probe, 같은 학습 설정 |
| 분할 | episode 단위 |
| seed | 5회 기본, 비용이 크면 최소 3회 |

## 3. Stage 0: anchor 정답을 얻을 수 있는가 (코드 쓰기 전에)

1. `metadata.pt`와 데이터 README에서 **프레임별 입자 위치**(3D)가 저장되어 있는지 확인한다.
2. **카메라 내부·외부 파라미터**가 있는지 확인한다(3D 입자를 2D 픽셀로 투영해 DINO 격자와 맞추기 위해).
3. 둘 다 없으면 PyFleX로 재생성이 되는지 확인한다(실험 6 Stage 0과 같은 확인). 실험 6에서 이미 확인했으면 그 결과를 쓴다.
4. 결과에 따라 아래 경로 중 하나를 고르고 `results/exp7/STAGE0.md`에 적는다.

| 경로 | 조건 | anchor 정답 | 스프링 손실 |
| --- | --- | --- | --- |
| **P3 (권장)** | 입자 3D 위치 + 카메라 파라미터 있음(또는 재생성 가능) | 입자 인덱스를 anchor로 쓰고 3D 궤적을 정답으로 | 3D 거리 보존(§4.3 L_spring-3D) |
| **P2** | 입자 위치는 있으나 카메라가 없음, 또는 2D 투영만 가능 | 2D 투영 궤적 | 2D 상한 hinge만(§4.3 L_spring-2D). 원근 축소 때문에 약한 제약임을 기록 |
| **P0** | 입자 위치를 얻을 수 없음 | 사전학습 point tracker(예: CoTracker)의 2D 궤적을 의사 정답으로 | P2와 같음. tracker 오차를 따로 측정해 기록 |

P0도 불가능하면 M1(가중 손실)만 돌리고 사용자에게 보고한다.

## 4. 모델 변형

### 4.1 변형 목록

| 이름 | 내용 | 역할 |
| --- | --- | --- |
| **M0** | 기본 DINO-WM predictor (b) | 기준 |
| **M1** | M0 + 천 영역 가중 MSE(천 mask 패치 가중 w_c, 경계 패치 w_b) | 가장 단순한 "중요 영역" 처방. 하한 비교 |
| **M2** | M0 + anchor 토큰, anchor 좌표 예측(좌표 감독) | anchor 추적의 효과 |
| **M3 (주 제안)** | M2 + 스프링 길이 보존 손실 | 거리 보존의 효과 |
| M2-rand | M2와 같되 anchor를 천과 무관하게 이미지 전체에서 무작위로 심음(배경 포함). 좌표 감독은 그 위치의 입자가 없으므로 끔 | "천 위 물질점"이 중요한지 통제 |
| M3-remask | M3와 같되 매 프레임 천 mask에서 anchor를 새로 뽑음(추적 없음) | 보이는 면적 휴리스틱으로 빠지는지 통제(실험 5-C와 같은 의도) |
| M3-θ (선택) | M3에 크기 라벨 s를 action에 concat | 정보를 직접 줄 때의 상한 |

### 4.2 anchor 토큰 구조 (M2, M3)

- **anchor 심기:** 첫 context 프레임의 천 mask(실험 1 baseline의 mask 함수 재사용)에서 farthest point sampling으로 K개를 뽑는다. K 기본 32, ablation {16, 32, 64}. 학습 때는 각 anchor를 가장 가까운 입자(투영 거리 기준)에 묶어 정답 궤적을 얻는다.
- **토큰:** anchor i의 토큰 = [해당 좌표에서 DINO 패치 격자를 bilinear 보간한 feature(384) ; 좌표의 Fourier 위치 인코딩] → 작은 linear로 predictor 차원에 맞춤. action은 패치 토큰과 같은 방식으로 concat한다.
- **predictor:** 패치 토큰 256개 + anchor 토큰 K개를 한 시퀀스로 넣는다. 프레임 단위 causal attention은 그대로 둔다. anchor 토큰끼리, anchor와 패치 사이 attention은 모두 허용한다.
- **출력:** 패치 토큰은 기존대로 다음 z를 낸다. anchor 토큰은 MLP head로 **좌표 변화량** Δx̂_i를 낸다(P3이면 3D, P2·P0이면 2D).
- **rollout:** 다음 스텝의 anchor feature는 **예측한 다음 z를 예측 좌표에서 bilinear 보간**해서 만든다(별도 feature 예측 head를 두지 않아 패치와 anchor가 어긋나지 않게 한다). 3D 좌표는 카메라로 투영해서 보간 위치를 얻는다.
- **가려진 anchor:** 정답에서 가려진(깊이 테스트로 판정, P3) anchor는 좌표 손실은 유지하고 feature 보간 대상에서만 뺀다. P2·P0에서는 tracker의 visibility를 쓴다.

### 4.3 손실

```
L = L_z + λ_c · L_coord + λ_s · L_spring
L_z      : 기존 다음 z MSE (M1은 패치 가중 버전)
L_coord  : 예측 anchor 좌표와 정답 좌표의 평균 L2 (t+1, 학습 rollout 길이까지)
```

- **스프링 그래프:** 첫 프레임에서 각 anchor의 n_s개 최근접 이웃(기본 6)을 잇는다. 원래 길이 l_ij는 학습 때 정답 첫 프레임 좌표로, 테스트 때는 모델의 첫 프레임 좌표로 정한다. Spring-Gaus처럼 kNN으로 잇되, 연결 수를 부드럽게 조절하는 soft vector η는 쓰지 않는다(필요하면 ablation으로 추가).
- **L_spring-3D (P3):** `mean_(i,j) ( ‖x̂_i − x̂_j‖ − l_ij )²`. 접힘이 있어도 이웃 간 3D 거리는 거의 보존되므로 등식 제약으로 쓴다. 정답 궤적에서 이 값의 분포(천이 실제로 얼마나 늘어나는지)를 먼저 재서 노이즈 바닥으로 기록한다.
- **L_spring-2D (P2, P0):** 투영 거리는 접히거나 기울면 줄어들 수 있으므로 등식이 아니라 상한 hinge로 쓴다. `mean_(i,j) max(0, ‖x̂_i − x̂_j‖ − l_ij)²`. 이 제약은 "부풀어 오름"만 막고 "줄어듦"은 막지 못한다는 한계를 `CHANGES.md`에 적는다.
- λ_c, λ_s는 파일럿에서 {0.1, 1, 10} 중 검증 손실로 고른다. 고른 값은 모든 seed에 고정한다.

## 5. 평가

모든 값은 학습/보간/외삽 레벨로 나누고, 초기(평평) 프레임과 후반(변형) 프레임, rollout t+1·t+4·t+8에서 각각 잰다.

| 지표 | 정의 | 의미 |
| --- | --- | --- |
| **크기 R² (주지표)** | 예측 z에 실험 1 probe를 그대로 적용한 R², MAE | rollout 출력에 크기가 남아 있는가 |
| 크기 R² (hidden) | predictor 마지막 block 출력 패치 토큰에서 새로 학습한 probe | 내부 표현에 남아 있는가 |
| 크기 drift | 예측 anchor 집합의 볼록 껍질 면적(3D면 이웃 거리 합)을 첫 프레임 값으로 나눈 비율의 1과의 차이 | rollout 중 천이 줄거나 부푸는가 |
| anchor 좌표 오차 | 정답 대비 평균 L2(천 크기로 정규화) | 추적 정확도 |
| 다음 z MSE | 기존 지표 | 보조 구조가 예측 품질을 해치지 않는가 |
| 계획 (선택) | 실험 6의 CEM 설정으로 목표 도달. 시뮬레이터 재실행 결과만 성공률로 부름 | 하류 효과 |

**통제:** 라벨 셔플 probe, random-init predictor, mask 면적/bbox baseline(실험 1과 같음).

## 6. 가설과 반증 조건

기준값은 제안값이며 파일럿에서 확정한다. 바꾸면 이유를 결과보다 먼저 적는다.

| 가설 | 내용 | 반증 조건 |
| --- | --- | --- |
| **H-7a 보존 효과** | t+8에서 M3의 크기 R² 하락(t+1 대비)이 M0보다 작고, 그 차이가 외삽 레벨에서 더 크다 | 외삽 레벨에서 M3와 M0의 차이가 seed 편차 안이다 |
| **H-7b 물질점 효과** | M2·M3가 M2-rand보다 크기 R²가 높다 | M2-rand와 seed 편차 안에서 같다 → 효과는 토큰 수 증가나 좌표 입력 자체 때문 |
| **H-7c 추적 대 면적** | 후반(접힘) 프레임에서 M3가 M3-remask보다 크기 R²가 높고 drift가 작다 | 차이가 없다 → anchor가 보이는 면적 이상을 담지 못함 |
| **H-7d 거리 보존의 기여** | M3가 M2보다 drift와 R² 하락이 작다 | M2와 같다 → 효과는 좌표 감독에서 옴 |
| **H-7e 비용** | M3의 다음 z MSE가 M0보다 나빠지지 않는다(제안: 상대 5% 이내) | 5% 넘게 나빠진다 → 크기 보존과 예측 품질의 trade-off로 보고 |
| 탐색 | M1(가중 손실)이 M3와 얼마나 가까운가 | - |

## 7. ablation

- K ∈ {16, 32, 64}
- 좌표 위치 인코딩 유무(feature만 쓰는 anchor)
- n_s ∈ {4, 6, 12}
- λ_s = 0(=M2) 대비
- P3에서 3D 손실 대신 2D hinge만 쓴 경우(정보 차원의 효과)

## 8. 실험 4 결과에 따른 분기

`results/exp4/summary.json`을 읽고 정한다.

| 실험 4 결과 | 해석 | 이 실험의 주 변형 | 비고 |
| --- | --- | --- | --- |
| `k_star` 있음 (인코더 중간에서 소실) | 인코더 최종 층 feature가 크기에 약하다 | M2·M3에서 anchor feature를 `l_best` 층에서 보간하는 변형 추가 | 좌표 입력의 효과가 크게 나올 것으로 예상 |
| `k_star` 없음, `m_star` 있음 (predictor에서 소실) | rollout 중 소실 | M3가 주 제안, H-7a·H-7d 중심 | 이 실험의 기본 시나리오 |
| `loss_ood_only == true` | InD는 유지, OoD에서만 소실 | 외삽 레벨 평가를 주지표로, M3-θ 추가 | 거리 보존이 외삽을 돕는지가 핵심 |
| 소실 없음 | 정보는 남아 있음 | M0·M1·M3만 짧게 돌리고 drift와 계획 지표 중심으로 축소 | 병목은 "사용"(실험 3) 쪽일 가능성. 보고 후 계속 여부를 묻는다 |
| 실험 4 결과 없음 | - | Stage 0과 M0·M3 파일럿만 실행, `pilot: true` | - |

## 9. 실행 순서와 비용

1. **Stage 0** (§3). 경로를 고른다.
2. **Stage 1:** 한 episode로 M3 forward/backward가 되는지 확인하고 GPU 모델, 최대 VRAM, 시간을 기록한다. 전체 비용(변형 7개 × seed × step)을 추정해 보고한다. 길면 M3-θ와 ablation부터 줄이고 `CHANGES.md`에 적는다.
3. **Stage 2:** 파일럿(작은 부분집합)으로 λ와 기준값을 정한다.
4. **Stage 3:** M0, M1, M2, M3, M2-rand, M3-remask 본 실행.
5. **Stage 4 (선택):** ablation, M3-θ, 계획 평가.
6. **Stage 5:** `REPORT.md` 작성.

## 10. 출력

- `results/exp7/STAGE0.md`: 경로(P3/P2/P0) 선택과 근거, 입자-anchor 매칭 방법, 정답 궤적의 실제 신축량(노이즈 바닥).
- `results/exp7/size_r2.csv`: `model`, `fit`(exp1_probe/new_hidden), `probe`, `level`, `split`, `timepoint`, `t_ahead`, `seed`, `r2`, `mae`, `pearson`.
- `results/exp7/drift.csv`: `model`, `level`, `split`, `t_ahead`, `seed`, `drift`, `anchor_err`, `z_mse`.
- `results/exp7/ablation.csv`: `factor`, `value`, `seed`, 주요 지표.
- 그림: `fig_r2_rollout.png`(t_ahead × 모델, split별 패널), `fig_drift.png`, `fig_anchor_vis.png`(외삽 레벨 예시의 예측 anchor와 정답 겹침).
- `results/exp7/predictions/`: 예측 anchor 좌표와 rollout z(지표 재계산용).
- `results/exp7/REPORT.md`: 결론 한 문장, 가설별 판정(`supported`/`refuted`/`not_evaluable`), 근거 수치, 실행 비용, 한계, Spring-Gaus와의 차이(장면별 최적화가 아니라 데이터셋 학습, 렌더링 손실이 아니라 잠재 손실, 물리 시뮬레이터가 아니라 학습된 predictor + 보존 제약).

## 11. 코드에서 확인할 가정

| 가정 | 확인 방법 | 틀리면 |
| --- | --- | --- |
| `metadata.pt`에 프레임별 입자 위치가 있다 | 파일 로드 | §3 경로 P2/P0로 내려간다 |
| 카메라 파라미터가 있다 | 데이터 README, PyFleX 설정 | P2로 내려가고 2D hinge만 쓴다 |
| 천 mask 함수가 있다(실험 1) | 기존 baseline 코드 | HSV 또는 배경 차분으로 구현하고 기록 |
| predictor가 가변 길이 토큰 시퀀스를 받는다 | predictor 코드(위치 임베딩 크기) | anchor용 위치 임베딩을 따로 두고 기록 |
| 천의 실제 신축이 작다(이웃 거리 변화가 수 % 이내) | Stage 0에서 정답 궤적으로 측정 | 크면 L_spring-3D를 hinge로 바꾸거나 가중을 줄이고 기록 |

## 12. 막히면 물을 것

- Stage 0에서 P0(tracker 의사 정답)까지 내려갔을 때 계속할지.
- 계획 평가(시뮬레이터 재실행)를 이번 범위에 넣을지, GPU 예산.
- 실험 6과 같은 PyFleX 재생성 파이프라인을 공유할지.

## 참고

- Zhong, Yu, Wu, Li, "Reconstruction and Simulation of Elastic Objects with Spring-Mass 3D Gaussians", ECCV 2024. arXiv 2403.09434. Sec. 3.2(anchor, kNN 스프링, 원래 길이 고정, IDW 보간), Sec. 3.3(anchor별 강성), App. D(한계: 탄성체만, 단일 물체).
- SparseImagination (ICLR 2026), Sec. 4.4: 토큰 선택 방법 비교와 "blind spot" 분석.
- `EXP4_5_SPEC.md`: 데이터, 분할, probe, 보고 형식. `EXP6_PVWM_PROMPT.md`: PyFleX 재생성, 계획 평가.
