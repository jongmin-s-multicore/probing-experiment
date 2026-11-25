# 022_step_block_heatmap CHANGES

작성 2026-11-25. 실험자 (에이전트). 결과 해석 없음. 설계 값 (hypotheses 후보 R, config 의 설계 항목) 은 바꾸지 않았다.

## config
- 기존 키는 하나도 바꾸지 않았다. `impl:` 절 (구현 기본값) 만 추가: batch_episodes 8 (006 과 같음), 002 config sha256 (006 과 같음), 스모크 행 (평가 레벨당 rank < 2 = 18 행, 학습 a060/ind/a160 각 rank < 20 = 60 행), 패치 지도 파라미터 (프레임 112 px, probe seed 5, assert 허용오차 1e-5 / 1e-4), 경로 환경변수 이름.

## 확인 필요 (내가 한 구현 선택)
1. **점검 허용오차 적용 방식**: 점검 1 의 "rel" = max|a-b| / max|b| (텐서 전체 최대값 기준). 점검 1 은 step 1 의 out 노드 vs `model.predict` 와 12 step OL 롤아웃 (시각 부분) vs `model_io.rollout` 두 가지. 점검 3 의 abs 1e-6 은 pooled float32 (E,3,12,8,384) 중 step 1 의 모든 노드/차원의 최대 차이. GPU 비결정성으로 step 1 이 비트 단위로 같지 않으면 점검 3 이 실패할 수 있다 (스모크로 확인).
2. 점검 1, 2 는 extract 의 **첫 배치** (8 에피소드) 에서만 실행한다. 점검 3 은 첫 배치와 모든 행. 점검 4 는 analyze.
3. **점검 4 의 범위**: out 노드, unseen R2, 모드 OL/TF, transfer/retrained, 6 run x 12 step. reset 모드는 006 에 없어 비교 대상이 아니다.
4. **spatial encoder_real**: 002 캐시 `tokens_dino` 가 아니라 extract 의 `z_all` (같은 DINOv2, fp16 캐스트) 의 패치 토큰을 쓴다. 인코더 fingerprint 는 캐시와 같음을 extract 가 확인한다 (GPU 재계산 값은 캐시와 비트 단위로는 다를 수 있다).
5. **spatial 지도 값**: 5 probe seed 의 패치별 예측 평균, 소수 5자리 반올림 (results.json). probe 는 `transfer` 와 같은 적합 (프레임 0..11, 학습 900 행).
6. **fixed_ruler 정의**: 노드별로 TF hidden 의 (학습 행 x 12 step) 을 샘플로 하고 라벨은 해당 프레임 라벨 (에피소드 상수), GroupKFold 그룹 = 행. TF 칸 자신에도 적용한다 (적합 자리와 평가 자리가 다른 행이므로 학습-평가 구분은 유지).
7. **공통 분산 R2**: Var = 전체 test 에피소드 라벨의 모집단 분산 (ddof 0). 레이블이 에피소드 상수이고 레벨당 100 개이므로 008 정의와 같다고 본다 (008 은 레벨 라벨과 n_episodes 로 계산). 레벨별 n 이 같을 때만 같다.
8. **seed 요약**: 학습 seed 3개의 평균과 SD (ddof 1) 만. t 구간은 만들지 않았다 (config 에 요구 없음). probe seed 5개는 칸마다 평균 (R2 는 probe seed 평균, seed 별 값은 따로 저장).
9. **레벨별 예측 평균**: probe seed 평균 예측의 레벨별 평균 (006 a_stats 와 같은 순서).
10. 학습 행의 일부만 쓰는 스모크에서는 R2 등이 의미 없는 규모 (60 학습 행) 이다. 비용과 오류 확인용.
11. 결과 json 은 들여쓰기 없는 compact 형식이고 NaN 은 null. 본 실행에서는 수 MB 에서 십수 MB 로 추정 (스모크로 확인).
12. extract 가 쓰는 pooled.npy 는 float32 (E,3,12,8,384): 본 실행 모델당 약 0.8 GB, 6 모델 약 4.8 GB (압축 안 함). fp16 저장은 점검 3 (abs 1e-6) 과 006 재현을 해칠 수 있어 쓰지 않았다.
13. proprio 재설정은 실제 프레임 k 의 인코딩 proprio 로 교체한다 (프레임 k 는 예측 대상 프레임). 이 파이프라인에서는 proprio 입력이 0 이라 값은 상수다.
14. Colab 스모크는 `uv pip install matplotlib` 를 추가한다 (selftest 가 그림을 만들기 때문). 002 requirements 에는 없다.
15. 컴퓨트 상한 3 CU 는 코드로 강제하지 못한다 (CU 를 읽을 수 없음). 드라이버가 누적 초만 출력한다.
16. **스모크 입력 경로 (Drive 마운트 실패)**: `colab drivemount` 가 `mount failed` (사용자 로그인 필요, 020 기록과 같음). 대신 로컬 rclone (읽기 전용, `gdrive:exp002_work/...` 의 episodes.json, 세 npy 의 선택 행, single_ind s0 의 hydra.yaml, train_manifest.json, model_latest.pth 만) 으로 미니 캐시를 만들어 40 MB 조각 17개로 업로드했다 (Jupyter 업로드가 670 MB 단일 파일을 400 으로 거부). 다른 Drive 폴더는 읽지 않았다. 본 실행의 8.9 GB 는 Drive 마운트 (사용자 로그인) 가 필요하다.
17. 스모크 첫 세션은 입력 준비 (rclone 17분) 동안 유휴로 서버에서 종료됨 (0.77 CU 소모), 두 번째 세션에서 실행. `colab exec` 첫 시도는 연결 끊김 (실행 시작 전) 으로 1회 재시도.
18. figures 단계는 matplotlib 의 weakref 정리 경고 (`KeyError: 'changed'`) 를 로그에 남기나 그림은 정상 저장된다.
19. 로컬 분석은 BLAS 스레드 과다 구독으로 느렸다 (스모크 326 s vs Colab 102 s). `OMP_NUM_THREADS=2` 에서 본 규모 한 run 의 retrained 288 칸이 약 134 s 로 추정 (합성 데이터로 잰 시간이며 결과 아님).
20. 2026-11-25 (본 실행 승인 뒤): config 가 pilot false / gpu_main true 로 바뀌어 selftest 의 "main run refused" 항목이 live cfg 를 검사해 실패했다. 항목이 pilot true / gpu_main false 의 deepcopy 를 검사하도록 고쳤다. 다른 변경 없음.
