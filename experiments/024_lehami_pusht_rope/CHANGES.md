# 024 변경 기록

## 3차 시도 (2026-12-05)

왜 3차인가 (사용자 확인, 기존 $30 상한 안에서 마지막 시도):
- 1차: DataLoader worker 64개가 pod 의 메모리 제한 (cgroup `memory.max` 125 GB) 에 걸려 SIGKILL.
- 2차: `num_workers: 12` 와 프레임 캐시로 속도 문제는 풀었으나 체크포인트, `plan_pairs.pkl`, `baseline.json` 이 pod 와 함께 사라졌다 (출력이 Drive 에 올라가기 전).

3차에서 바꾼 것 (속도 설정은 2차 그대로: `train.num_workers 12`, `evaluate.num_workers 12`, 프레임 캐시 `required: true`):
- `config.yaml`: `datasets.pusht.plan.pairs_file: experiments/028_b1_dinowm_pusht/outputs/pusht/plan_pairs.pkl`. 평가 쌍 (planning seed 99, 50쌍, goal_H 5) 은 028 의 `pairs` 단계가 한 번 만든 파일이다. smoke 섹션은 `pairs_file: null` (스모크는 예전처럼 자기 쌍 2개를 뽑는다). 다른 값 (seed, 판정 기준, 모델, 학습) 은 그대로.
- `lehami/benchmarks.py` (`fixed_pairs_file`, `Thread0Benchmark.plan` / `baseline`): `plan.pairs_file` 이 있으면 그 파일만 읽는다 (쓰지 않는다, 다시 만들지 않는다). 파일이 없으면 FileNotFoundError, 쌍 수가 `n_evals` 와 다르면 ValueError. plan / untrained / baseline 결과에 `pairs_file` 과 `pairs_sha256` 을 기록한다. 옵션이 없으면 동작이 이전과 같다 (첫 planning 단계가 `<output_dir>/pusht/plan_pairs.pkl` 을 뽑는다).
- `lehami/experiment.py`: 쌍 파일이 없으면 `--check` 는 `WAITING: ...` 로 종료 코드 2. 본 실행에서는 train / evaluate 가 그대로 돌고 (쌍 파일이 필요 없다) plan / untrained / baseline 만 `waiting` 으로 기록한 뒤 종료 코드 2 로 끝난다 (`results.json` 의 `waiting_stages`, 실패로 세지 않는다). 파일이 생긴 뒤 같은 명령을 다시 실행하면 끝난 단계는 건너뛰고 이어 간다. `baseline` 단계는 외부 쌍 파일이 있으면 `<output_dir>/plan_pairs.pkl` 을 기다리지 않는다. `results.json` 의 `provenance.pairs_files` 에 파일 경로와 sha256 을 남긴다 (옵션이 없으면 이 키가 없다).
  - 편차: 위 "train / evaluate 는 기다리지 않고 돈다" 는 이번에 정한 해석이다. 이전 코드는 쌍 파일이 없을 때 아무 단계도 시작하지 않았다.
- `run.py`: `--selftest` 추가 (아래 selftest 만 돌린다). 그 외 동작은 그대로.
- `selftest.py` (새): `type: synthetic_proprio` 픽스처로 위 동작을 CPU 에서 시험한다. 024 의 단계 자체 (thread0, 실제 데이터) 는 시험하지 않는다.

## 시험 (로컬 CPU, conda `lab07`)

- 이 폴더의 `run.py --selftest`: 16 passed, 0 failed (`synthetic_proprio` 픽스처: 쌍 파일 없음 -> `--check` 2, train / evaluate 는 돌고 plan / untrained 는 waiting 종료 코드 2, 쌍 파일을 만들지 않음, 파일이 생긴 뒤 같은 명령 -> 종료 코드 0, plan / untrained 가 같은 sha256 기록, 쌍 수가 다르면 plan 실패 (종료 코드 1, 이 시험의 로그에 나오는 FAILED 는 그 의도된 실패), 옵션을 끄면 이전 동작).
- 025 `run.py --selftest` 36 passed 0 failed -> 36 / 0; 026 74 / 0 -> 74 / 0; 027 191 / 0 -> 191 / 0; `python -m lehami.evaluate --smoke_test` SMOKE TEST PASSED -> PASSED; `python -m lehami.frame_cache_selftest` 20 passed 0 failed 1 skipped -> 20 / 0 / 1; `python -m lehami.experiment --config lehami/configs/synthetic.yaml --smoke --no_upload` -> exit 0 (변경 후만 실행, 출력 폴더는 지움).

## GPU 실행에 아직 필요한 것

- 028 의 `pairs` 단계가 `plan_pairs.pkl` 을 만들 것 (같은 pod 의 같은 경로, 또는 `--fetch-deps` 대신 파일을 복사). 없으면 학습만 돌고 planning 은 기다린다.
- 프레임 캐시 (`$DINO_WORK/frame_cache/pusht_noise`), `$DATASET_DIR`, `$DINO_CKPT` (baseline 단계). 3차 실행은 출력을 중간에 Drive 로 올리지 않는다 (단계가 끝난 뒤 한 번). pod 가 사라지기 전에 `outputs/` 를 복사해야 한다는 점은 2차 때와 같다 (추정: 이번에도 중간 백업이 없으면 같은 위험이 있다).
