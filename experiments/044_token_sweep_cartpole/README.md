# 044 token_sweep_cartpole: (N_V, N_K) sweep on DMC cartpole (hypothesis H044, notes/hypotheses.md 후보 Z)

## 검증할 가설
U1 설정 (experiment 033) 에서 토큰 수 (N_V, N_K) 만 바꾸면 cartpole planning return (m0, lambda_K = 0) 이 달라지는가.
각 설정 c in {(16, 8), (8, 16), (16, 16)}: seed 평균 return_c - seed 평균 return_(8,8) >= 20 이면 "improved". 하나 이상 improved 이면 H044 criterion_met,
모두 not improved 이면 criterion_not_met. 문턱 20 과 가설은 사용자 확정 (2026-12-06 ~18:40 KST). smoke 는 not_evaluable.

## 방법
- 033 의 설정 그대로 (`config.yaml` 이 033 의 data / train / evaluate / plan / metrics / model 을 복사, selftest 가 033 의 config.yaml 과 값이 같은지 검사). 바꾸는 것은 `model.num_v_tokens`, `model.num_k_tokens` 뿐.
  U1 (adaln_zero, v_self_attention_layers 0), dim 128, 10 epoch x 2000 batch = 20k optimizer step, EMA 가중치, seed 0/1/2 (config.yaml), planning seed 99,
  평가 에피소드 init seed 1000-1019 (n 20), CEM horizon 10 / samples 300 / topk 30 / opt_steps 10, TF32 (`planning_precision: tf32`, plan 단위에만).
- 코드 경로: `lehami/dmc_runner.py` 의 단위 함수 (`run_unit`) 를 설정마다 만든 config (토큰 수와 output_dir 만 교체) 로 호출. 공유 lehami 파일은 수정하지 않았다.
- 단위 (설정, seed 마다): `train`, `evaluate` (teacher-forced open-loop 오차, 저렴), `plan ratio` (분산비 r; 러너의 plan 단위가 lambda_K = 0 에서도 읽으므로 유지, m0 비용에는 들어가지 않음), `plan eval/m0`.
  뺀 것: `rollout_long`, lambda 탐색 (m0.3 / m1 / m3), eval/m1, selected, wallclock, efficiency, random control. 총 3 설정 x 3 seed x 4 단위 = 36.
- (8, 8) 기준은 재학습하지 않는다. 033 의 `outputs/s{seed}/plan_eval_m0.json` (pod 의 `/workspace/mylab/experiments/033_s1_cartpole_upgrade1/outputs/`) 을 의존 파일로 읽고, results.json 의
  `reference.per_seed` 에 파일 경로, sha256, finished_at, unit, gpu, return 을 기록한다. 판정 전에 확인: dataset_sha256 일치, `lehami.dmc_verdict.same_protocol` (init_seeds, cem, obs_history, record_steps, plan_seed). 다르면 그 설정은 not_evaluable.
  smoke 파일을 full 실행의 기준으로 쓰지 않는다 (not_evaluable).
- 판정: `lehami.dmc_verdict.mean_gain` (margin 20, metric return) 을 설정마다 적용. 같이 보고 (판정에는 안 씀): seed 별 값, 평가 init state 20 개에 대한 paired bootstrap (10000, seed 0, 95%; 쌍 = init state, 값은 학습 seed 평균).
- 비용 스케일: `LeHamiAdapter.cost` (dmc_mpc.py:135-137) 는 Z_V 와 Z_K 를 스트림별 mean (토큰, 채널) 으로 계산하므로 N_V, N_K 에 의존하지 않는다. 비용 함수는 바꾸지 않았다. selftest 가 오차 0.5 일정, lambda 1 에서 네 쌍 모두 비용 0.5 임을 확인한다.
- N_V != N_K 지원: DMC 경로 (모델, `fit`, `load_model`, `LeHamiAdapter`) 는 코드 변경 없이 지원한다 (selftest: 4 쌍 forward / backward / rollout / adapter goal, context, cost / model.config 로 재구성).

## 성공 기준
위 판정. 코드 쪽: `--selftest` 전부 통과, `--smoke` 전 단위 종료 코드 0.

## 실행 방법 (pod, 저장소 루트에서; 환경은 033 과 같다: `source thread0/repro/env.sh`)
```text
python experiments/044_token_sweep_cartpole/run.py --selftest
python experiments/044_token_sweep_cartpole/run.py --check
python experiments/044_token_sweep_cartpole/run.py --smoke --gpu 0 --no_upload     # 3 설정 x 2 seed x 4 단위, results_smoke.json (040 / 033 의 outputs_smoke 를 읽는다)
python experiments/044_token_sweep_cartpole/run.py --unit train v16k8 0 --gpu 1     # 학습 한 단위, 별도 프로세스 (설정: v16k8 | v8k16 | v16k16, seed: 0 | 1 | 2)
python experiments/044_token_sweep_cartpole/run.py --unit plan v16k8 0 eval/m0 --gpu 1   # 다른 단위 (evaluate: --unit evaluate S SEED; plan ratio: --unit plan S SEED ratio)
python experiments/044_token_sweep_cartpole/run.py --gpu 0                          # 끝난 단위는 건너뛰고 나머지를 순서대로 실행, results.json 작성
```
`--gpu N` 은 CUDA_VISIBLE_DEVICES 를 설정한다 (프로세스 단위; 한 GPU 에 학습 여러 개 가능). `plan` 단위는 같은 (설정, seed) 의 train 과 ratio 가 끝나야 실행되고, 아니면 종료 코드 2 (waiting).
학습은 `resume: true` (`fit`) 이라 중단 뒤 같은 명령으로 이어서 한다. 최종 실행은 종료 코드 0 (완료), 1 (실패 단위), 2 (033 기준 파일 없음 / 승인 없음).
CPU smoke (이 저장소에서 검증한 방식): `DMC_STUB_ENCODER=1 CUDA_VISIBLE_DEVICES= MUJOCO_GL=egl python experiments/044_token_sweep_cartpole/run.py --smoke --no_upload` (stub encoder 는 smoke 전용).

## 출력
`outputs/<setting>/s<seed>/{train/ (best.pt 등), train.json, evaluate.json, plan_ratio.json, plan_eval_m0.json}`, `outputs/logs/`, `outputs/results.json` (복사본 `experiments/044_token_sweep_cartpole/results.json`).
smoke 는 `outputs_smoke/`, `results_smoke.json`.

## 이 실험으로 내가 주장하려는 것
cartpole 하나, seed 3 개, 20k step, m0 planning 에서, (8, 8) 대비 토큰 수 (16, 8), (8, 16), (16, 16) 의 seed 평균 return 차이가 20 이상인 설정이 있는지 없는지 (위 판정 규칙의 결과). 토큰 수 효과와 용량 (파라미터 수, 계산량) 효과는 구분하지 못한다.
절대 return 이 낮아 (033 m0: 약 74 / 45 / 39, 확정 전 값) 바닥 효과로 차이가 안 보일 수 있다. lambda_K > 0 에서의 효과는 이 실험이 다루지 않는다.

## 결과
아직 없음 (pod 실행 전). smoke (CPU, stub encoder) 는 코드 경로 검증용이며 결과가 아니다.
