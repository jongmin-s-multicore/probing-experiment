# 037_s2_pusht_proprio 구현 현황과 재개 메모

2026-12-05. 후보 X 는 미승인이다. GPU, pod, 본 실행, 커밋은 하지 않았다. `results.json` 은 없다 (`approved: false`).

## 파일

- `run.py` (진입점: `--selftest --check --smoke --gpu --stages --force --no_upload --fetch-deps`), `selftest.py`.
- 공통 코드 (031-037 이 같이 쓴다): `lehami/pusht_runner.py` (이 실험의 러너), `lehami/pusht_eval.py` (`Thread0Arms`: arm 별 planning, efficiency; `rollout_long_core`; `select_wallclock`), `lehami/pusht_protocol.py` (설정 -> planner, arm 해석, 쌍 파일 정보, 판정, bootstrap, 합성 픽스처), `lehami/pusht_mpc.py`, `lehami/pusht_selftest.py`.
- `config.yaml` 변경: 쌍을 028 의 파일로 (`depends_on.pairs`, `datasets.pusht.plan.pairs_file`, 스모크도 028 의 `outputs_smoke`), `plan.arms.wallclock.timing_pairs.pairs_file` (028 의 `search_pairs.pkl`) 추가, 스모크의 `tuned` arm 이 031 의 `outputs_smoke/selected_planner.json` 을 가리키게, `depends_on.dinowm` 의 스모크 값, `fetch` 추가. seed, 모델, 학습, 판정 기준, 프로토콜 값은 그대로.

## 모델과 단계

- 모델: U2 + proprio (`model.proprio: true`, `loss_kwargs.proprio_weight: 1.0`), planning 비용 alpha 0 (Z_V 에 proprio 토큰이 들어 있음); proprio 행은 별도 트랙.
- 단계 (한 `run.py` 가 순서대로, seed 3개는 그 GPU 에서 차례로): `train`, `evaluate` (`lehami.experiment` 의 024 경로, 체크포인트 `outputs/pusht/s<seed>/train/best.pt`, EMA 가 켜져 있으면 EMA 가중치로 평가 / planning, 결과에 `weights_used`), `rollout_long` (10 / 20 / 40 step 의 open-loop, 시작 `one_frame` 과 `history`, 주 지표: 진짜 프레임의 [Z_V, Z_K] 에서 학습 분할로 맞춘 ridge probe 가 읽는 시뮬레이터 상태 오차 (agent xy, block xy, 각도 sin / cos 기반 `ridge_probe.push_t_errors`), 보조: `MSE(예측, 실제) / MSE(시작, 실제)` 를 z_v, z_k, 합친 값으로; horizon 마다 쓴 에피소드 수 기록), `plan` (arm `default` / `tuned` / `wallclock`, 에피소드당 50 행동, 판정 5 행동마다, 에피소드별 성공 / 쌍 파일 sha256 / 실제 planner 설정 / `planner_effective` / 모델 seed / 체크포인트 sha256 기록), `wallclock_select` (S ∈ [300, 600, 1200, 2400, 4800] 중 028 의 DINO-WM `default` arm 의 ms / 행동을 넘지 않는 가장 큰 값; 탐색 쌍 2개로 시간만 잰다, 성공은 보지 않는다; 시간 기준이 다른 GPU 에서 쟀는지 `same_gpu_name` 으로 기록; 기준보다 모두 느리면 가장 작은 S 와 `exceeds_reference: true`), `efficiency` (arm `default`, `tuned`: seed 마다 평가 쌍 첫 쌍, CEM 한 번, 5번 중 첫 번째 버림, 중앙값, `total` 과 `wm_rollout` 의 ms / 행동, `max_memory_allocated`, GPU 이름과 드라이버, 토큰 수 N_V + N_K 와 proprio 토큰 따로).
- 판정: `H037` (`mean_gain`, arms `default` + `tuned` 모두, 기준 028 `proprio_released`); `report_only`: 035 `plan`. proprio 판독 오차는 `evaluate.json` 의 `proprio`. 기준 결과가 없거나 쌍 파일 sha256 / 쌍 수 / planner 설정이 다르거나 스모크면 `not_evaluable` (사유 기록). seed 별 값, 평균, 표준편차 (ddof 1), 같은 쌍 위의 짝 차이 bootstrap (10,000 회, seed 0) 이 `results.json` 의 `summary`, `verdict`, `report_only` 에 있다. 학습량 (optimizer step 수, 표본당 프레임 수, 학습 wall-clock) 도 `summary.training` 에 기록한다.
- 기다리는 실험: 031, 028 (판정과 `wallclock` 시간 기준: `proprio_released`), 035 (보고). 기다리는 파일이 없으면 해당 단계만 `waiting`, 종료 코드 2.

## 편차와 충돌 (해결하지 않고 적는다)

1. 명세 7.9 는 판정 규칙 (`mean_gain`, `seed_range_ratio`, `gate`) 을 `lehami/verdict.py` 에 두라고 한다. 이 파일은 내 소유가 아니라 `lehami/pusht_protocol.py::judge_criterion` 에 구현했다. `gate` 는 Push-T 기준에 쓰이지 않아 구현하지 않았다.
2. warm-start (A 와의 인터페이스): A 의 `lehami/dinowm_mpc.py::PeriodicCheckMPCPlanner` 는 항상 직전 계획의 미실행 부분을 다음 CEM 에 넘기고, `dinowm_eval.arm_planner` 는 `read_tuned_planner` 가 돌려준 `warm_start` 를 버린다. 031 의 격자에는 `warm_start: false` 이고 H > k 인 설정 (c02) 이 있다. 이 실험들은 `lehami/pusht_mpc.py::WarmStartMPCPlanner` (A 의 클래스의 서브클래스, `warm_start` 를 따른다) 를 쓴다. 028 의 `tuned` arm 이 같은 설정을 쓰려면 A 쪽에서 이 클래스를 쓰거나 `warm_start` 키를 지켜야 한다. 안 그러면 H > k 이고 `warm_start: false` 로 선택됐을 때 DINO-WM 쪽이 실제로 다른 설정으로 돌고, 판정은 `planner 설정이 다름` 으로 `not_evaluable` 이 된다 (판정 코드가 `warm_start` 유효값을 비교한다).
3. 성공 판정 시점: 모든 arm 에서 실행 행동 5, 10, ..., 50 개 뒤에만 판정한다 (A 의 클래스, k < 5 면 chunk 중간은 접두 행동을 시뮬레이터에서 다시 돌려 평가). H = k = 5 인 arm (`default`, 031 의 c00 / c01) 은 thread0 의 `MPCPlanner` 그대로다 (024 와 같은 동작). 그 외 arm 은 `PlanWorkspace` 가 덮어쓴 H / k 를 `plan()` 안에서 다시 적용하고 실제 값을 `planner_effective` 에 기록한다. thread0 의 `CEMPlanner` 내부 evaluator 조기 종료 (`eval_every 1`, 모든 에피소드 성공 시 opt loop 중단) 는 thread0 기본 그대로 두었고 에피소드 성공으로 세지 않는다. 이 때문에 `plan` 결과의 시간 (`planning_timing`) 은 시뮬레이터 호출을 포함하고, `efficiency` 는 `evaluator=None` 의 CEM 한 번이라 조기 종료와 시뮬레이터를 포함하지 않는다 (명세 4.4 와 같음).
4. 쌍 파일: 모두 028 의 파일을 읽기만 한다 (없으면 `waiting`, 종료 코드 2, 다시 만들지 않는다). 결과에 sha256 을 기록하고 판정이 기준 결과의 sha256 과 비교한다. 쌍 파일의 `obs_0` / `obs_g` 를 `efficiency` 가 쓰므로 028 이 이 키를 가진 thread0 `plan_targets.pkl` 형식을 만들어야 한다 (028 README 의 형식과 같음).
5. 실제 Push-T 경로 (thread0 `PlanWorkspace`, 시뮬레이터, DINOv2, `Thread0Arms`, `Thread0Provider`) 는 로컬에서 실행하지 못했다. 로컬 conda 환경 (`lab07`) 에 omegaconf, hydra, gym, einops, decord, torchvision 이 없다. 이 경로는 문법 컴파일과, 가짜 thread0 모듈 위에서 thread0 의 실제 `planning/mpc.py` 를 돌린 시험 (아래) 만 거쳤다. 첫 GPU 스모크가 이 경로의 첫 실행이다 (알려진 위험: `PlanningAdapter` 와 thread0 CEM / evaluator 의 인터페이스는 024 가 쓰던 것과 같지만, 새 `efficiency` 의 `CEMPlanner` 직접 호출과 `Preprocessor` 구성은 A 의 `dinowm_eval.run_efficiency` 를 따라 쓴 것이라 DINO-WM 용으로만 시험된 코드이다 (추정)).
6. 모델 옵션 (AdaLN-Zero, EMA, `v_self_attention_layers`, N_V != N_K, 감쇠, proprio) 은 이미 HEAD (454d342) 의 `lehami/models/lehami_world_model.py`, `lehami/train.py` 에 있었다. 이번에 코드를 바꾸지 않고 시험만 했다 (아래 비트 단위 확인).
7. 정성 영상 (`lehami.qualitative_video`) 은 연결하지 않았다.
8. 업로드: `lehami.experiment.upload` 를 재사용한다. `upload.json` 은 업로드 뒤에 쓰이므로 원격에 올라가지 않는다 (이전 CHANGES 의 9번 지적, 해결하지 않음). 실패 시 종료 코드 1.
9. 중단된 시도의 출력 디렉터리 (`plan_<arm>/`, `search/<c>_s<seed>/`) 는 삭제하지 않고 `.interrupted_<시각>` 으로 이름을 바꾼다. `--force` 는 단계 파일을 `.replaced_<시각>` 으로 바꾼다.

## 시험 (로컬 CPU, conda `lab07`, GPU 없음)

- 비트 단위: 새 옵션을 주지 않은 `python -m lehami.train --synthetic --epochs 3 --batch_size 8 --train_trajectories 32 --val_trajectories 8 --dim 32 --seed 3 --device cpu` 를 9d6f23b 의 `lehami/` (git archive) 와 현재 작업 트리에서 돌려 `metrics.jsonl` (time_s 제외) 과 `best.pt` 의 `model_state` 72개 텐서를 비교: 둘 다 동일. `--action_injection tokens --v_self_attention_layers 0 --ema_decay 0` 을 명시해도 동일, 체크포인트 키 추가 없음.
- 기존 selftest (변경 전 -> 후): 025 `run.py --selftest` 36 passed 0 failed -> 36 / 0; 026 74 / 0 -> 74 / 0; 027 191 / 0 -> 191 / 0; `python -m lehami.evaluate --smoke_test` SMOKE TEST PASSED -> PASSED; `python -m lehami.frame_cache_selftest` 20 passed 0 failed 1 skipped -> 20 / 0 / 1; `python -m lehami.experiment --config lehami/configs/synthetic.yaml --smoke --no_upload` -> exit 0 (변경 후만 실행, 출력 폴더는 지움). "변경 전" 은 이 세션 시작 시점의 작업 트리 (A 의 benchmarks / experiment 수정 포함), "후" 는 `lehami/experiment.py` 의 waiting 처리 추가 뒤.
- 이 폴더의 `run.py --selftest`: 81 passed, 0 failed (CPU 합성 픽스처, 약 3-8분; 내용: 가짜 thread0 모듈 위에서 thread0 의 실제 `planning/mpc.py` 로 성공 판정 시점 / 예산 / warm-start / H·k 재적용, 모델 옵션, arm 해석과 `selected_planner.json` 형식, 러너 흐름 (waiting -> 이어 달리기 -> 재실행 시 건너뜀 -> 지운 단계만 다시 -> 쌍 파일 사라지면 다시 만들지 않고 waiting -> approved false 거부), 판정, wallclock 선택, rollout_long)

## GPU 실행에 아직 필요한 것

- 028 의 `pairs` 단계 결과 (`plan_pairs.pkl`, `search_pairs.pkl`) 와 031 의 `selected_planner.json`, 028 의 `efficiency_*_default.json` (`wallclock_select`), 기준 실험의 결과 파일 (위 판정 목록). 데이터 `$DATASET_DIR`, 프레임 캐시 `$DINO_WORK/frame_cache/pusht_noise`.
- 비용 미측정 (학습 3 seed x 10 epoch x 2000 batch + planning arm 3개 x 3 seed + rollout_long + efficiency). 스모크로 재서 보고하고 승인을 받는다.
- 스모크 명령: `source thread0/repro/env.sh && python experiments/037_s2_pusht_proprio/run.py --smoke --gpu 0` (028 의 `outputs_smoke` 쌍 파일과 031 의 `outputs_smoke/selected_planner.json` 이 먼저 있어야 planning 단계가 돈다; 없으면 그 단계는 `waiting`).
