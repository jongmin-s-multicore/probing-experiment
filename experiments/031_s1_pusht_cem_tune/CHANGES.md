# 031 구현 현황와 재개 메모

2026-12-05. 후보 X 는 미승인이다. GPU, pod, 본 실행, 커밋은 하지 않았다. `results.json` 은 없다 (`approved: false`).

## 파일

- `run.py` (진입점: `--selftest --check --smoke --gpu --stages --force --no_upload --fetch-deps`), `selftest.py`.
- `lehami/pusht_tune.py` (러너: 단계 `search`, `efficiency`, `select`, `evaluate_selected`), `lehami/pusht_protocol.py` (설정 -> planner, `selected_planner.json` 읽기, 쌍 파일 정보, 판정), `lehami/pusht_eval.py` (`Thread0Arms`: 한 설정의 planning / efficiency), `lehami/pusht_mpc.py` (`WarmStartMPCPlanner`), `lehami/pusht_selftest.py`.
- `config.yaml` 변경: 쌍을 028 의 파일로 (`pairs.search.file`, `pairs.eval.pairs_file`, `depends_on.pairs`, `depends_on.pairs_search`, 스모크도 028 의 `outputs_smoke`), `datasets.pusht` 블록 추가 (024 의 Push-T 블록: 데이터 / 프레임 캐시 / 시뮬레이터 / plan 기본값), `fetch` 추가, 스모크에 `datasets`. seed, 격자, 판정 기준, 예산은 그대로.

## 단계와 산출물

- `search/<c>_s<seed>.json`: 설정 c 를 탐색 쌍 (028 의 `search_pairs.pkl`, planning seed 100, 20쌍) 에서 seed 마다 실행. 설정마다 예산 50 행동 (`max_iter = 50 / k`), 성공 판정은 행동 5, 10, ..., 50 개 뒤 (k < 5 도 같음).
- `efficiency/<c>.json`: 설정마다 CEM 한 번의 계획 시간 (ms / 실행 행동, 첫 계획 버림, 5번의 중앙값), seeds[0] 의 모델, 탐색 쌍의 첫 쌍. 동률 처리에 쓰인다.
- `selected_planner.json`: 탐색 쌍의 3 seed 평균 성공률이 가장 높은 설정. 동률은 1e-9 안, 그다음 ms / 행동이 낮은 쪽, 그다음 격자 번호. 평가 쌍은 선택에 쓰지 않는다 (기록: `selection.evaluation_pairs_used_for_selection: false`, 탐색 / 평가 쌍 겹침 검사 `provenance.search_vs_eval_overlap`).
- `evaluate_selected/s<seed>.json`: 고른 설정을 평가 쌍 (50쌍, seed 99) 에서 seed 마다 한 번.
- `results.json` (`results_smoke.json`): 격자별 표, 고른 설정, 평가 결과 (seed 별, 평균, 표준편차 ddof 1), 판정 H031 (024 의 `plan.json` 과 같은 쌍 파일 sha256 에서만 평가, planner 설정은 다른 것이 정의상 당연하므로 같음을 요구하지 않고 둘 다 기록; 쌍 bootstrap 은 `report.paired_bootstrap` 설정).
- 24 체크포인트는 `checkpoints.dir/<dataset>/s<seed>/train/best.pt`, 원 가중치 (EMA 가중치가 선택돼 있으면 오류). 없으면 `waiting` (종료 코드 2). 쌍 파일이 없을 때도 같다.
- `selected_planner.json` 형식 (`format: 031_selected_planner_v1`): `setting_id`, `n_taken_actions`, `warm_start`, `sub_planner {horizon, num_samples, topk, opt_steps, var_scale}`, `budget`, `success_check`, `objective`, `selection`, `provenance`. A 의 `dinowm_eval.read_tuned_planner` 가 최상위의 `n_taken_actions` 와 `sub_planner` 를 찾으므로 그대로 읽힌다 (selftest 에서 확인). 불일치는 `warm_start` 의 처리 하나뿐이다 (아래 편차 2).

## 편차와 충돌 (해결하지 않고 적는다)

0. 스모크 격자: `smoke.grid` 는 c00, c03, c06 만 적고 있다. 설정 병합은 전체 격자를 남기므로, 스모크는 `smoke.grid` 에 이름이 있는 설정만 돌리는 것으로 해석했다.
0b. `config.yaml` 의 `depends_on.checkpoints`, `depends_on.plan_024` 와 `criteria.H031` 의 `pairs`, `model` 키는 코드가 읽지 않는다. 체크포인트는 `checkpoints` 절, 기준은 같은 `checkpoints.dir` 의 `plan.json` 에서 읽는다 (값은 그대로). `stages` 에 `efficiency` 가 없지만 `efficiency` 절이 있어 `select` 가 그것을 기다리므로 함께 돈다.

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
- 이 폴더의 `run.py --selftest`: 50 passed, 0 failed (CPU 합성 픽스처: 위 mpc 시험, 선택 규칙 (동률 처리), 024 체크포인트 없음 -> waiting, 이어 달리기, 지운 탐색 파일, 쌍 파일 부재, 독립 재계산한 선택 = 러너의 선택, A 의 `read_tuned_planner` 가 읽음, 032-037 의 `resolve_arm` 이 읽음, H031 판정). 첫 실행은 49 / 1 (재실행 검사가 `results.json` 의 수정 시각을 비교한 시험 오류, 시험을 고쳐 다시 돌림).

## GPU 실행에 아직 필요한 것

- 024 3차 시도의 체크포인트 3 seed (`best.pt`) 와 `plan.json` (쌍 파일 sha256 기록 포함), 028 의 `pairs` 단계 결과 (`plan_pairs.pkl`, `search_pairs.pkl`).
- 비용 미측정: 격자 10 x seed 3 x 20쌍 + 평가 + efficiency. k = 1 설정은 계획 횟수가 5배. 스모크 (`run.py --smoke --gpu 0`) 로 재서 보고하고 승인을 받는다.
- 스모크 명령: `source thread0/repro/env.sh && python experiments/031_s1_pusht_cem_tune/run.py --smoke --gpu 0` (024 와 028 의 스모크 출력 `outputs_smoke` 가 먼저 있어야 한다).
