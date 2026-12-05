# 구현 현황과 재개 메모

2026-12-05. 후보 X는 미승인이다. 이 문서는 코드와 설정을 변경하지 않는다.
셸이 제공되지 않아 Git 상태·staged 변경 확인, 커밋 및 CPU 실행 검증을 하지
못했다. 본 실행, 실제 데이터, GPU, Drive 작업도 하지 않았다.

## 현재 상태

- 이 폴더의 `run.py`는 없다. search, select, evaluate_selected,
  `selected_planner.json`, 결과 기록 및 의존성 재개는 구현되지 않았다.
- 032/035/036/037의 진입점은 합성 CPU 검사 전용이며 실제 Push-T arm을
  실행하지 않는다. 028 및 029/030/033/034/038–041에도 현재 `run.py`가 없다.
- `lehami.experiment`는 이 프로그램의 전체 runner가 아니다. 특히
  `rollout_long`, arm별 planning, `efficiency`를 실행하지 않는다.
- `lehami.benchmarks`의 `synthetic_arms` 분기는
  `lehami.pusht_protocol`을 import하지만 해당 파일은 없다.
- 아래 사항은 파일 정적 열람 결과이며 실행으로 검증하지 않았다.

## 031과 Push-T 연결 시 필수 점검

1. `thread0/plan.py`의 `PlanWorkspace.__init__`은 생성한 MPC의
   sub-planner horizon과 `n_taken_actions`를 모두 `goal_H`로 다시 설정한다.
   config override만 전달하면 H/k 격자가 실제로 반영되지 않는다. `thread0`을
   바꾸지 않는 별도 연결에서 생성 직후 설정을 적용하고 실제 값을 기록해야 한다.
2. `thread0/planning/mpc.py`는 매 replanning마다 성공을 누적한다. k=2는
   5번째 행동이 chunk 중간에 오므로 chunk 끝의 4/6 행동 판정으로 대체하면
   안 된다. 5, 10, …, 50 행동 직후 상태를 판정하고, 성공 후 행동 마스킹과
   재계획용 마지막 상태도 일관되게 처리해야 한다. 총 예산은 50 행동이다.
3. warm-start 꺼짐은 `memo_actions`를 넘기지 않아야 하며 켜짐은 직전
   계획의 미실행 부분만 넘겨야 한다. `thread0`의 기존 MPC는 항상 나머지를
   전달한다. H=k면 나머지는 비어 있다.
4. `thread0/planning/cem.py`는 내부 evaluator 성공 시 opt loop를 조기
   종료할 수 있다. 계획 시간 및 설정 비교에서 이 동작과 기존 default의
   재현 여부를 명시적으로 검증해야 한다. CEM 내부 성공을 에피소드 성공으로
   기록하면 안 된다.
5. 탐색은 seed 100의 20쌍, 선택은 모든 학습 seed의 검색 성공률 평균만
   사용한다. 동률은 계획 ms/행동, 그다음 격자 번호로 푼다. 평가 seed 99의
   50쌍은 선택에 사용하지 않는다. 쌍 파일과 체크포인트의 해시, 실제 planner
   설정과 seed를 결과에 기록하고, 탐색/평가 쌍의 중복 여부도 확인해야 한다.
6. 설정 선택 산출물에는 모든 모델에 동일하게 전달할 H, k, S, topk,
   opt_steps, warm-start와 예산·성공 판정 규칙을 보존한다. 각 arm의 결과에는
   쌍별 성공, 쌍 파일 해시, 실제 적용된 설정과 model seed를 남긴다.
   기준 결과나 비교 조건이 없거나 다르면 판정은 `not_evaluable`이다.
7. `PlanningAdapter.decoder`는 `None`이고 thread0 evaluator의 영상 생성은
   decoder가 있을 때만 수행된다. 따라서 thread0의 `save_video=True`만으로
   LeHami 영상이 생성되지는 않는다. 실제 simulator 프레임을 별도로 수집해
   `lehami.qualitative_video.record_episode`에 실험 `output_dir`을 넘겨야 한다.
   기존 재생 도구는 024/025용이며 031–041 연결이 아니다.
8. 기존 `lehami.experiment._fresh_dir`은 디렉터리를 삭제한다. 사용자의
   기존 파일을 삭제하지 않는 재개 경로로 그대로 사용해서는 안 된다.
   단계 완료는 원자적 저장과 입력·설정 해시 검증 뒤에만 표시하고, 실패나
   중단된 출력과 로그를 보존해야 한다.
9. 기존 `lehami.experiment.upload`은 `rclone copy` 후 `check --one-way`를
   사용하지만, 호출부는 검사 후에 `upload.json`을 작성한다. 새 runner는
   영상·설정·로그·결과뿐 아니라 업로드 상태 파일의 원격 보존 및 실패 시
   비성공 종료까지 별도로 설계·검증해야 한다. Drive 접속은 아직 금지다.

## 추가로 필요한 작업

- 031의 실제 planner, 공정 판정, 탐색/평가, 시간 측정과 032/035/036/037의
  default/tuned/wallclock arm, 장기 rollout 및 성공 판정을 구현하고 검증한다.
- 028 DINO-WM vision-only 학습 및 비교, 040/041 수집과 데이터 검증,
  029/030/033/034/038/039 DMControl 학습·MPC는 미구현이다.
- 의미 있는 CPU 검증과 작은 스모크를 마친 뒤 시간·자원을 보고하고 사람
  승인을 받기 전에는 본 실행하지 않는다. 현재 소요 시간은 측정되지 않았다.
