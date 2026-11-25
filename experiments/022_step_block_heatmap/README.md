# 실험 설명: 022_step_block_heatmap
- 상태: 코드 작성 완료, CPU selftest 77/77, Colab GPU 스모크 (모델 1개) 통과. **본 실행 (6 모델) 은 하지 않았다** (config `approved.gpu_main: false`, `pilot: true`). 스모크 실측 비용은 notes/log.md 와 아래 "스모크 기록". 결과 수치 (R2 등) 는 스모크에서도 해석하지 않는다.
- 검증할 가설: 없음 (기술용). notes/hypotheses.md "후보 R". 성공/실패 문턱, 판정을 두지 않는다. results.json 의 `interpretation` 과 `verdict` 는 null.
- 질문: 롤아웃 step k (1..12) 와 predictor 깊이 (입력 h0, 블록 1..6 출력 h1..h6, 최종 norm 출력 out) 에서 천 크기를 선형으로 읽을 수 있는 정도가 어떻게 생겼는가.

## 방법
- 모델 6개: 002 의 single_ind, multi_60_ind_160 x 학습 seed 0/1/2 (`model_latest`). 학습 없음. 행은 006 F 와 같다: probe 학습 900 행 (a060/ind/a160 각 300), 평가 test 9 레벨 x 100.
- step k = 1..12, num_hist 1, 시작 프레임 0. 모드 3개 (모두 같은 체크포인트, 같은 행):
  - `open_loop`: 002 `model_io.rollout` 과 같은 되먹임 (예측 latent 를 컨텍스트로, action 부분만 `replace_actions_from_z` 로 실제 행동 임베딩).
  - `teacher_forced`: step k 의 컨텍스트 = 실제 프레임 k-1 의 인코더 latent.
  - `open_loop_proprio_reset`: open_loop 와 같되 매 step 예측 latent 의 proprio 부분 (z = [시각 384 | proprio (proprio_dim = emb x repeat) | action]; 위치는 `model.proprio_dim`, `model.action_dim` 에서 실행 시 읽고 meta.json 에 기록) 을 실제 프레임의 인코딩 값으로 교체. 이 데이터 파이프라인의 proprio 입력은 0 자리표시자이므로 실제 인코딩 값은 모든 행과 프레임에서 같은 벡터다 (006 metadata_fields 기록).
- 노드 8개 (004 `deep.ee_forward`, `exit_out`): h0 (위치 임베딩 뒤), h1..h6 (블록 출력), out (transformer.norm 뒤, 006 이 읽은 자리). z 부분 앞 384 차원, fp16 캐스트 뒤 float32 패치 평균 (002 `probes.pool`, 006 과 같음). 저장은 pooled 만 (E,3,12,8,384) float32. 패치 단위 latent 는 spatial_maps 에뿐 (out 노드, TF 와 OL).
- probe (칸 = 조건, seed, 모드, k, 노드), 모두 002 `linear_pooled` ridge, probe seed 5개:
  - `retrained`: 칸마다 재학습 (학습 행의 같은 칸 특징으로 적합, test 로 평가; 006 `retrain_fit_apply`).
  - `fixed_ruler`: 노드마다 teacher_forced hidden 의 12 step 전부 (학습 행 900 x 12) 로 적합해서 모든 모드/step 칸에 그대로 적용.
  - `transfer`: 006 transfer probe (실제 인코더 토큰 프레임 0..11 로 한 번 적합) 를 out 노드에만 적용.
- 칸별 저장: R2 (unseen/trained/all), MAE, 공통 라벨 분산 R2 (`r2c = 1 - MSE(role) / Var(전체 test 라벨)`, 008 정의), 레벨별 예측 평균, probe seed 별 R2, (retrained/fixed_ruler 는 선택된 alpha). 학습 seed 3개의 평균과 표본 SD (ddof 1). 모드 차이 (OL-TF, reset-TF, OL-reset), 노드간 차이 (h0->h1, ..., h6->out), 모두 run 별과 seed 평균.
- spatial_maps: out 노드, 레벨 a026/ind/a248, 레벨당 rank 0, 1 에피소드, 학습 seed 0 (두 조건). 006 transfer probe 를 패치 토큰마다 적용 (5 probe seed 평균). source = encoder_real (실제 프레임 k 의 인코더 토큰), teacher_forced, open_loop. 패치 평균 예측 = pooled 예측 (assert), 저장 pooled 와 패치 latent 의 풀링도 일치 assert. 실제 프레임은 112 x 112 uint8 로 spatial.npz 에 저장.
- 측정 전 점검 4개 (config `checks`, 하나라도 실패하면 results.json 을 쓰지 않고 멈춘다; 종료 코드 3, `check_failed*.json` 은 진단일 뿐 결과가 아니다):
  1. out 노드가 `model.predict` (step 1) 와 `model_io.rollout` (12 step) 에 일치 (rel 1e-3). extract 의 첫 배치.
  2. step 경계 항등: 모든 모드에서 step k 입력의 시각 부분 = step k-1 출력 (OL, reset) 또는 실제 프레임 k-1 (TF), action 부분 = 실제 행동 임베딩, proprio 부분 = 모드별 기대값 (rel 1e-3). extract 의 첫 배치.
  3. step 1 에서 세 모드의 pooled 가 같음 (abs 1e-6). extract 의 첫 배치와 모든 행, analyze 에서 다시.
  4. out 노드, unseen, transfer/retrained 의 R2 가 006 results.json F 와 |차이| <= 0.005 (모드 OL/TF, 6 run, 12 step). analyze (본 실행). 스모크는 행이 달라 `not_checked_smoke`.
- 재사용 (수정 없이 import): 006 (`lib`, `stages_an.retrain_fit_apply`, `extract.teacher_forced` 는 selftest 비교용), 004 `deep` (ee_forward, exit_out), 002 (`model_io`, `probes`, `directions`, `evalgrid`, `stats`, `common`). selftest 가 이 폴더들에 미커밋 변경이 없음을 확인한다.

## 구성
`src/exp022/`: `base.py` (경로, config, 본 실행 거부 규칙), `gpu.py` (모드 롤아웃, 노드, 점검 1-3, 모델별 추출), `prep.py` (스모크 미니 캐시, 인코더 토큰 풀링), `analysis.py` (probe 칸, 차이, seed 요약, 점검 3/4, 패치 지도), `figures.py`, `stages.py`, `selftest.py`. `run.py` 진입점. `colab/` (스모크/본 드라이버, 번들 스크립트). 설정 `config.yaml` (설계 값은 그대로, `impl:` 는 구현 기본값). 구현 선택은 CHANGES.md.

## 실행 순서
로컬 CPU (env `~/miniconda3/envs/lab07/bin/python`):
1. `python run.py check`; `python run.py selftest`
Colab 스모크 (GPU T4 또는 L4; Drive 는 읽기 전용 마운트):
2. `bash colab/make_code_bundle.sh` -> `~/mylab_cache/exp022/code_bundle/code022.tgz`, sha256.txt
3. `colab new -s exp022 --gpu L4` (실패하면 T4); Drive 마운트 `colab drivemount -s exp022`; `colab upload -s exp022 <code022.tgz> /content/code022.tgz`
4. `colab exec -s exp022 --timeout 3000 --env STEP=setup --env GIT_COMMIT=<hash> -f colab/colab_cli_smoke.py`, 이어서 `--env STEP=smoke`, `--env STEP=pack`; `colab download`; `colab stop -s exp022`
Colab 본 실행 (사용자 승인 뒤: `pilot: false`, `approved.gpu_main: true`, 커밋, 번들 재생성):
5. `colab_cli_main.py` 의 STEP = code, data, pool, extract (RUN=cond:seed 6회), (analyze 는 Colab 또는 로컬), pack.
로컬 분석/그림 (본 실행 뒤): 팩을 `$EXP022_OUT/main` 에 풀고 `python run.py analyze`, `python run.py figures` (스모크는 `--smoke`).

## 이 실험으로 내가 주장하려는 것
- step x 블록 칸별 선형 크기 판독 수치와 그림 (3 모드 x 8 노드 x 12 step, 두 조건, 학습 seed 3개). 선형 판독 가능성만 본다. 원인, "사용", 정보 소실은 주장하지 않는다. R2 가 낮아도 정보가 없다는 뜻이 아니다. 학습 행은 predictor 학습 데이터와 겹칠 수 있다 (006 skeptic). 020 판정을 바꾸지 않는다.
- 구조상 아는 것: num_hist 1 이므로 칸 (k, 노드) 의 특징은 (z_{k-1}, a) 의 결정론적 함수다.

## 스모크 기록
2026-11-25, Colab L4, 모델 single_ind s0, 미니 캐시 78 행 (학습 60 + 평가 18), 코드 커밋 872687e, 번들 sha256 53ce0355..., 입력은 Drive 마운트가 사용자 로그인을 요구해 (마운트 실패) 로컬 rclone 읽기 전용 범위 읽기로 만든 미니 캐시와 체크포인트를 업로드했다 (CHANGES 16).
- 점검 1, 2, 3 통과 (meta.json: 점검 1 rel 0.0 / 0.0, 점검 2 최대 rel 3.3e-7 (action 부분), 점검 3 abs 0.0 (첫 배치와 전 행)). 점검 4 = not_checked_smoke. 패치 지도 assert 통과 (잠재 0.0, 예측 1.2e-7).
- 시간: extract 21.8 s (모델 로드 3.8 s, 배치 8 에피소드당 인코딩 0.21 s + 3 모드 롤아웃 1.08 s 중앙값), peak VRAM 0.88 GiB, analyze (Colab CPU, 학습 60 행) 102 s, pool 2.3 s, setup 115 s (venv 65 s, selftest 35 s). 컴퓨트 유닛 세션 2회 (첫 세션은 입력 준비 중 유휴로 유실) 합 14.50 -> 13.42 (1.08 CU).
- 산출: results_smoke.json (1.5 MB), results/smoke 65 MB (pooled.npy 34.5 MB, spatial.npz 31 MB), 그림 13장 + plotted_values_022.json 은 로컬에서 results_smoke.json 으로 생성 (analysis/smoke/). 스모크 R2 수치는 규모가 작아 (평가 18 행) 사용하지 않는다.
