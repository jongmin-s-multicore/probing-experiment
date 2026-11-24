# 021_c3_decompose: C3 실패의 성분 분해

- 설계 (고정, 판정 규칙을 바꾸지 않는다): [notes/specs/c3_decompose_design.md](../../notes/specs/c3_decompose_design.md). 가설: notes/hypotheses.md "후보 Q" (H021).
- 상태: 코드와 selftest 만 있다. 스모크와 본 실행은 실행되지 않았다. 이 폴더의 어떤 수치도 결과가 아니다.
- 020 코드는 읽기와 import 만 한다 (`experiments/020_spatial_drift` 아래를 수정하지 않는다).

## 검증할 가설
020 의 C3 (실제 토큰 + ind rollout 오차 주입) 에서 a026 면적이 증가했다. 이 증가는 (B) ind 천과 먼 배경 패치의 오차에서 나오는가, (C) ind 천 근처 패치의 오차에서 나오는가.
조건 (a) single_ind, 레벨 a026, k in {8, 12}, 판독기 RD 와 RK, seed 0/1/2 의 12 칸에서 기계적으로 판정한다.

## 방법
- 오차 분할 (판독기를 쓰지 않는다): 오차 기증 에피소드 (020 C3 가 쓴 ind 에피소드) 의 실제 마스크 덮임률로, C = 프레임 0..k 의 어느 시점에든 덮임률 > 0 인 패치 + 체스판 거리 2 이내, B = 나머지.
  한계 (설계 문서, 실행 전 기록): 예측 천이 C 밖으로 나가면 B 에도 천 내용이 들어간다. B 의 비영은 "천 내용이 없다" 의 증명이 아니다.
- 팔 (항목마다 real 토큰 + 오차 e (196 x 384) 변형):
  `full` (e, 020 C3 와 같은 토큰), `B_only` (B 패치만), `C_only` (C 패치만), `perm` (e 벡터를 패치 사이에서 무작위 순열), `gauss` (패치별 norm 이 e 와 같은 등방 가우시안),
  `own` (같은 레벨의 다른 에피소드 자신의 rollout 오차, 보고만), 탐색 `B_x0.5 B_x2 C_x0.5 C_x2` (1 배는 B_only, C_only). 기준 `base` = 섭동 없는 real 토큰.
- 항목은 020 과 같다: a248 (erase) 와 a026 (fill) 각 24 에피소드 x k in {1, 4, 8, 12} = 192 항목, 같은 기증 에피소드/공여 후보/난수 경로 (아래 "020 재현 점검").
- 판독기 RD, RP(all9), RP(ind), RK (020 판독기 코드를 그대로 import). 섭동 토큰마다 항목별 면적과 패치 점수 (RP/RK, float16, 항목 x 196) 를 저장한다.
- 통계: 칸 = (조건, seed, 판독기, 레벨, k, 팔). rel_change = sum(A_arm) / sum(A_base) - 1 (020 의 C3 정의). 에피소드 군집 부트스트랩 CI (2000 회, seed 20, 모든 칸이 같은 인덱스 뽑기를 공유), 칸별 표, B/C 패치 수와 오차 norm 비율 (L2, 제곱).

## 성공 기준 (판정 규칙, 설계 문서 그대로; 새 문턱 없음)
"흔들림" = |rel_change| > c3_tol (0.1, 020 에서 승인, config 와 020 config 가 같은지 단정).
- `readout_side`: B_only 가 12 칸 모두에서 흔들림.
- `test_side`: B_only 가 12 칸 모두에서 흔들리지 않고, C_only 가 12 칸 모두에서 흔들림.
- `unresolved`: 그 밖 (칸별 표, 흔들린 칸 수 B/C 만 기술).
- `not_evaluable`: 020 재현 점검 실패, 모델 6개 미완성, 모델 간 항목/기증 불일치, 칸 누락.
- RP, 조건 (b), a248, k = 1, 4, perm, gauss, own, 배율은 보고만. 해석 필드는 항상 null. `pilot: true` 이면 판정은 `pilot_verdict` 에만 저장되고 `verdict_main` 은 null.

## 이 실험으로 내가 주장하려는 것
(주장은 결과 전에 고정한 판정 규칙의 출력뿐이다.) 020 C3 의 a026 면적 변화가 B-only 오차로 재현되는지, C-only 오차로 재현되는지, 어느 쪽도 12 칸 전부에서 일관되지 않은지를, 사전 규칙의 라벨로 보고한다.
이 실험은 020 판정 (B5, not_evaluable) 을 바꾸지 않고 021 결과를 020 에 소급하지 않는다. 라벨이 판독기 결함이나 검사 전제 결함의 증명이라는 주장은 하지 않는다 (분할 한계 위).

## 020 재현 점검 (결과를 쓰기 전 조건)
- `full` 팔 = 020 C3 토큰 집합. 재구성 방법: 020 `rollout_errors` 로 ind 오차 은행 (ind test 에피소드 rank < 24, 배치 8), 020 `build_cal_set` 을 020 과 같은 인자 (항목 순서, 공여 후보 함수, seed 0, 공여 상한 64) 로 호출.
  항목 순서와 두 RandomState (공여 부분집합용, build_cal_set 내부용; 둘 다 seed 0) 의 소비 순서가 같고, 항목마다 `err_ep` (오차 에피소드) 가 build_cal_set 이 정하며, 이를 그대로 쓴다 (`z_c3 == tok + err[err_ep, k-1]` 을 항목마다 단정).
  `calibration()` 의 항목/후보 코드는 함수 안 클로저라 import 할 수 없어 `extract.plan_items`, `make_cands` 에 같은 규칙으로 다시 썼다. 020 `calibration()` 자체와 항목, err_ep, 면적이 같은지는 selftest (toy 모델) 가 검사한다 (CHANGES 6번).
- `data/ref020_c3.json`: `python run.py mkref` 가 020 results.json (읽기만, sha256 기록) 에서 만든다. analyze 는 192 칸 (2 조건 x 3 seed x 4 판독기 x 8 (레벨, k)) 모두에서 |rel_change(full) - 020 값| <= 1e-3 이고 n_items 가 같은지 검사한다.
  하나라도 어긋나거나 없으면 `reproduction_check.status = fail` 이고 라벨은 `not_evaluable` 이다. GPU 비결정성으로 1e-3 을 넘을 수 있는지는 미확인이다 (CHANGES 확인 필요).
- 스모크 (항목 2개) 는 020 항목과 달라 점검하지 않는다 (`not_checked_smoke`).

## 자원, 상한
- 학습 0, GPU 추론만. 모델당 (추정, 미측정): 모델 로드 약 5 s, ind 오차 rollout 24 에피소드 + own 오차 rollout 48 에피소드, 항목 192 x 11 토큰 집합 x 4 판독기. 020 의 보정 단계 (576 판독, 8 s) 에서 외삽하면 모델당 수십 초 ~ 1-2 분 (추정).
  6 모델 합 약 10 분 이하 (추정), prep 약 49 s (020 실측), 데이터 복사 8.5 GB 약 3 분 (020 실측), venv 설치와 스모크 포함 세션 합계는 수십 분 (추정). 설계 문서 추정 약 1 CU (미측정).
- 상한: 실제 사용 3 CU 를 넘으면 멈춘다. 코드는 CU 를 읽지 못한다. 드라이버는 로그된 단계 시간의 누적 초를 매 단계 출력하고, 사람이 Colab CU 잔량으로 확인한다.
- 디스크: Colab 로컬 데이터 약 8.5 GB + 체크포인트 6 x 0.37 GB (약 2.2 GB), 산출물은 모델당 수 MB (패치 점수 float16: 3 판독기 x 12 토큰 집합 x 192 항목 x 196 x 2 B = 2.7 MB 비압축 + 면적 등), 6 모델 합 수십 MB 이하 (추정). 로컬 numpy 메모리는 selftest 기준 아래 보고.
- 재시도: 한 단계 최대 3회 (`results/attempts.json`, CLAUDE.md). 3회 실패하면 멈추고 원인을 보고.

## 실행 (정확한 순서)
`CHANGES.md` 맨 아래 "명령 순서" 참조. 요약: 로컬 mkref -> selftest 2환경 -> 번들 -> (사람) 번들과 config 점검 -> Colab 스모크 -> (사람) pilot/approved 설정과 번들 재생성 -> Colab 본 실행 6모델 -> analyze -> pack -> 로컬 분석 확인.
