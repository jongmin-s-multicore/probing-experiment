# 019_feature_cf

상태: 폴더 생성, config 빈칸 질문 중. **코드 없음, 미실행, 가설 미확정.** run.py 는 템플릿 그대로다.

- 검증할 가설: notes/hypotheses.md "후보 O" (H019-0 관문, H019-a, H019-b, H019-c). 명세: notes/specs/exp019_feature_cf_spec.md, 설계: notes/specs/feature_cf_design.md.
- 이 실험으로 내가 주장하려는 것: 동결 DINO 특징에서 관측 전이의 잔차를 대안 행동 예측에 그대로 더하는 규칙이 무보정 예측보다 나은 조건과 그렇지 않은 조건을, 시뮬레이터 반사실 정답에 대해 숫자로 기록한다. 공개 체크포인트 1개만 쓰므로 학습 seed 변동은 주장하지 않는다.
- 방법: 설계 문서 3절 (0단계 oracle 상한 → Phase 1 → Phase 2), 4절 A~L.
- 성공 기준: 설계 문서 5절 (문턱은 모두 제안값, 사람 확정 대기).
- 실행 방법: 미정.
