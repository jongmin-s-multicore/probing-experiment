# 011_rope_stiffness_shift

상태: 폴더 생성, config 빈칸 질문 중. 코드 없음, 미실행.

## 검증할 가설
- notes/hypotheses.md "### 확정 기록 13: 011 범위 (2026-11-10)" — K, L', M' (원 후보 K, L, M 의 축소판).
- 원 후보 정의와 분석가별 기준값: notes/hypotheses.md "## 후보 (phys_param_shift, 실험 011, ...)" 의 후보 K, L, M.
- 문헌 근거: notes/lit_review.md "# phys_param_shift (실험 011 준비, 2026-11-10)".

질문: θ=0.8 (conf/env/rope.yaml `stiffness`) 로 학습한 H=1 DINO-WM Rope 모델은, 평가 시뮬레이터의 강성만 바꿨을 때 얼마나 틀리는가. 여기서 "강성" 은 rope_scene() 의 `stiffness` 이며 global_stiffness 와 cluster_spacing 을 함께 바꾼다(교락, 결과에 이 정의를 적는다).

주의: H=1 결정론적 모델은 같은 (z0, a) 에서 θ 에 대한 예측 변화가 정의상 0 이다. 이것을 "둔감의 증거" 로 쓰지 않는다.

## 방법
- 노트북 1: 환경 게이트(Colab 에서 PyFleX import, 장면 생성, 렌더, θ 적용 확인) → K(P0 점검) → L'(a)(계획 없는 개방 루프 예측 오차).
- 노트북 2: L'(b) open-loop CEM 1회(= MPC 반복 1), θ=0.8 과 극단 θ, 각 30 instance.
- 노트북 3: M' predictor 미세조정(극단 θ 데이터, 학습 seed 1 부터), θ 일치 대 불일치 개방 루프 오차.

## 성공 기준
- 잠정: 후보 K/L 의 분석가 제안값(stats C0-C4, skeptic P0-a~d, H-B). K 파일럿에서 잡음 바닥을 잰 뒤 확정하고, 바꾸면 값과 이유를 결과보다 먼저 notes/hypotheses.md 에 기록한다.
- 쓰지 않는 표현: "계획 성공률", "MPC 성능 저하", (M') "처음부터 학습한 모델과 같다".

## 실행 방법
- 미정. 사용자가 Colab(A100/L4)에서 노트북을 실행한다. 각 노트북 GPU 실행 전 실측 기반 시간 추정을 보고하고 승인받는다.
