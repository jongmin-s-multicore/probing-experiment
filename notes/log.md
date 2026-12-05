# 실험 로그

(날짜 / 실험 ID / 변경점 / 결과 / 해석 / 다음 단계)

## 2026-11-01 / 001_size_collapse_diagnosis / repro_check 수정 (미실행)
- 변경점: src/exp001/extract.py:43 `torch.load(ck, map_location=device)` -> `weights_only=False` 추가 + "자체 학습 체크포인트만 읽음(신뢰)" 주석. 원인은 torch 2.7.1 기본 weights_only=True 의 UnpicklingError (서버 로그, 3 seed x 3회 실패). 다른 체크포인트용 torch.load 는 없음 (나머지는 metadata.pt / drive.py 의 weights_only=True 로 그대로 둠).
- 결과: 코드 수정만 함. repro_check 는 아직 실행하지 않음 (로컬에 GPU/데이터 없음, 서버 접근 불가). 학습 재실행 없음.
- 재시도 카운트: 이번 수정 후 새 시도로 기록 (최대 3회).

## 2026-11-01 / 001_size_collapse_diagnosis / run 이름에 데이터셋 반영 (미실행)
- 배경: 서버에 acwm_phys(레거시) 데이터로 학습된 `$DINO_TRAIN/outputs/exp001_baseline_single_s{0,1,2}/` (DONE 포함)가 있는데, 사용자가 데이터셋을 cloth_sim 으로 정함. 기존 이름 규칙 `exp001_{dist}_s{seed}` 를 그대로 쓰면 overnight.sh/run_all.sh 가 DONE 을 보고 학습을 건너뛰고 results/<run>/ 도 충돌함.
- 변경점: config.yaml 의 데이터셋 블록별 `run_name_template` 추가 (cloth_sim = `exp001_cs_{dist}_s{seed}`, acwm_phys = `exp001_{dist}_s{seed}` 기존과 동일). common.resolve_dataset 이 이를 train.run_name_template 으로 복사. run.py 에 `run_name --model dist:seed` 명령 추가(이름만 출력). overnight.sh 의 name_of 와 DONE 검사(전에는 하드코딩 `exp001_${DIST}_s`), run_all.sh 의 name 을 모두 run.py run_name 으로 얻도록 변경. tests/fake_run.py 도 같은 규칙을 따름. overnight_status.py 는 이름을 만들지 않아 변경 없음. sync.py 는 resolve 된 템플릿을 그대로 쓰므로 변경 없음.
- 결과: 코드 변경만. 학습/추출/진단 실행 없음. 서버의 기존 3개 체크포인트는 건드리지 않음. 로컬 확인은 bash -n, py_compile, run_name 출력(아래 커밋 메시지/보고 참조)만 함.
- 시드: config.yaml 에 seed: 0, train.seed: 0, train.seeds: [0,1,2], probe/bootstrap 시드 등이 명시돼 있음 (확인만).

## 2026-11-02 / 001_size_collapse_diagnosis / baseline_single seed 0-2 전체 파이프라인 완료 (cloth_sim)
- 변경점
  - 코드 변경 없음 (experiment_code_git = results.json 기록값). 이번 실행: train -> repro_check -> extract -> diagnose -> probe -> intervene -> aggregate, 3 seed (0,1,2), run 이름 exp001_cs_baseline_single_s{0,1,2}. 모두 1회 시도(retries 0), 에러 로그 없음. 서버: RTX 5090.
  - config.yaml sync.drive: rclone_remote="gdrive", remote_path="exp001_results" 채움 (commit c69d1d4). Drive 업로드 77.8 MB, 67 파일. 폴더명은 `20261102-021800_exp001_baseline_single_s0+...` 로 `cs` 가 빠져 있으나 내용은 cloth_sim run 이다.
  - 로컬로 results.json(12,237,220 B)과 results/ 를 받음. 체크포인트는 업로드하지 않았다(서버에만 있음).
- 알려진 문제 (결과 수치와 무관)
  - overnight_status.py `set` 인자 파싱 버그: `set --file F SEED STAGE STATE` 가 argparse 에서 "unrecognized arguments" 로 실패하고 overnight.sh 의 st() 가 에러를 숨겨 logs/overnight_status.json 이 init 시점(05:20)에서 갱신되지 않음. 파이프라인 진행에는 영향 없음. 수정은 별도(미실시).
  - 사전 등록의 shrink_ratio_tol 은 null 이므로 0번 게이트는 판정하지 않고 수치만 기록됨(results.json 에 "TODO ... needs human decision"). 결과를 본 뒤 이 값을 정하면 사후 기준 조정이므로 정하지 않았다.
- 결과 (모두 results.json 에서 옮김; seed 평균 [seed 최솟값, 최댓값], 에피소드 단위 값은 results.json 참조)
  - 후보 D: decode(encode(real))/real 면적비, k=12: a026 0.936 [0.915,0.974], a040 0.974, a060 0.973, a080 0.979, ind 0.985, a125 0.983, a160 0.977, a200 0.974, a248 0.974 (9개 크기 모두 seed 최솟값 ≥ 0.915, 최댓값 0.990). 사전 등록 하한 0.9, 상한 1.1.
  - 모델 출력/real 면적비 k=12 (tf1 = teacher-forced 1-step, ol = open-loop): a248 tf1 0.797 [0.778,0.828], ol 0.434 [0.333,0.549]; a200 tf1 0.854, ol 0.535; a160 tf1 0.872, ol 0.636; a125 tf1 0.959, ol 0.819; ind tf1 0.970, ol 1.054; a080 ol 1.373; a060 ol 2.920; a040 ol 2.965; a026 tf1 0.965, ol 3.987 [3.799,4.178].
  - 모델 대 real 크기 곡선 기울기(군집 평균, 95% CI), k=12, seed 0/1/2: recon 1.011 [0.994,1.028] / 1.045 [1.020,1.079] / 1.025 [1.008,1.048]; tf1 0.978 [0.938,1.028] / 0.985 [0.945,1.032] / 0.998 [0.957,1.046]; ol 0.237 [0.187,0.288] / 0.310 [0.264,0.361] / 0.150 [0.085,0.211]. seed 0 의 k=3 에서는 tf1 0.748 [0.732,0.763], ol 0.595 [0.578,0.613], k=6 tf1 0.813, ol 0.417.
  - 후보 E probe (pool=mean, 크기 로그 면적 대상, 군집 평균 기울기, seed 평균): MLP strat_cv gt 0.995 / tf1 0.984 / ol 0.809 / random-ViT 0.998 / pixel 0.588; ridge strat_cv gt 0.987 / tf1 0.983 / ol 0.801 / rvit 0.996 / pix 0.951. 인접(±1) 클래스 정확도 MLP strat_cv: gt 0.961, tf1 0.931, ol 0.722, rvit 0.888, pix 0.908. heldout_size(학습 크기 GT로만 probe 학습) MLP: gt 0.829 / tf1 0.729 / ol 0.401; ridge: gt 0.876 / tf1 0.725 / ol 0.388. [정정: 이 값들은 군집 평균 기울기이고 "gt 0.83 -> tf1 0.73 -> ol 0.40" 식의 한 줄 요약은 MLP 와 ridge, 군집 평균과 전체 표본 정의를 섞어 쓸 위험이 있음] gt_transfer MLP: tf1 0.803 / ol 0.422.
  - 후보 E 개입(remove): tf_response_gain, u 방향 vs 무작위 방향(seed 평균): a026 0.179 vs 0.143, ind 0.167 vs 0.136, a160 0.161 vs 0.118, a248 0.159 vs 0.105; a125 는 무작위가 0.239 로 u(0.162)보다 큼(이상치, 원인 미확인).
  - 선택성(실제 − label_permute) 값은 이 정리에서 읽지 못했다(키 경로 확인 못 함). 판정하지 않음. [정정: 키는 probe/pools/<mean|...>/{ridge,mlp}/selectivity_real_minus_permute/... 로 존재하며 내가 경로를 틀리게 조회했다. stats/skeptic 리뷰 참조]
- 해석 (**추정, /review-experiment 전의 잠정 해석이며 확정 아님**)
  - [정정 2026-11-02: 리뷰 후 "충족"은 과장. 점추정만 충족하고 seed 1,2 의 a026 은 CI 하한이 0.9 아래이며, "모델 출력이 더 작다" 조건은 작은 천에서 성립하지 않음. reports/001_size_collapse_diagnosis.md 4,6절] D: 사전 등록 기준(9개 크기 모두 0.9 이상)을 수치상 충족한다. 디코더(재구성)는 수축의 주원인으로 보이지 않는다(추정).
  - [정정: 3.99 는 에피소드별 비의 평균이며 평균끼리의 비는 2.36 (skeptic 계산). "학습 크기로 수렴"은 큰 천에만 맞고 ind 가 크기 범위 가운데라 "가운데로 압축"과 구별되지 않음. 보고서 6절] open-loop k=12 에서 큰 천은 ind 쪽으로 줄고(a248 0.43) 작은 천은 오히려 커진다(a026 3.99). 수축이라기보다 학습 크기(ind) 쪽으로의 수렴으로 보인다(추정). ol 기울기 CI 는 세 seed 모두 1 을 제외한다.
  - 1-step: k=12 에서는 tf1 기울기 CI 가 1 을 포함하지만(세 seed) k=3 에서는 0.748 [seed 0] 이고 큰 천 비율이 0.797 까지 내려간다. 사전 등록 규칙(k=1 정상이고 k 증가로 감소하면 오차 누적)과 맞는지는 k 별 값을 더 봐야 한다. k=3 기울기가 k=12 보다 작은 이유는 설명하지 못했다(미확인).
  - E: GT 인코딩에서 크기 정보는 probe 로 복원된다(MLP strat_cv 기울기 0.995). 그러나 random-ViT 와 pixel 기준선도 높아서(0.998, 0.588~0.951) 선택성을 평가해야 하며 지금은 미판정이다. 학습 크기 GT 만으로 학습한 probe 를 적용하면 gt 0.83 -> tf1 0.73 -> ol 0.40 으로 내려간다. 예측 latent 로 갈수록 크기 정보가 줄어든다는 방향과 일치하나(추정), probe 분포 이동의 영향과 분리되지 않았다.
  - 개입: u 방향 gain 이 무작위 방향보다 대체로 크지만(a125 제외) 사전 등록 판정 기준이 없고 gain 의 의미 해석은 보류한다. "predictor 가 정보를 버린다/쓴다"는 결론은 내리지 않는다.
  - 한계: 모델 학습 seed 3개, 단일 학습 분포(ind), 천 마스크 재생성본(ACWM 대비 IoU 0.68, results.json repro_check.note).
- 다음 단계: /review-experiment 001_size_collapse_diagnosis (분석가 3명 독립 리뷰 -> reporter). 리뷰 전에는 위 해석을 논문 주장으로 쓰지 않는다. 별도로 shrink_ratio_tol 처리 방침(사람 결정), selectivity 키 확인, overnight_status.py 버그 수정, 체크포인트 업로드 여부(--ckpt).

## 2026-11-02 / 001_size_collapse_diagnosis / 리뷰 반영 (reporter)
- 보고서 reports/001_size_collapse_diagnosis.md 작성. 위 2026-11-02 항목은 수정하지 않았고, 리뷰(prior/stats/skeptic)가 지적한 정정 사항은 보고서 6절에 따로 정리함.
- 요약: 먼 크기의 open-loop 이동 방향은 3시드 일치. 그러나 D "사전 등록 기준 충족", "학습 크기로 수렴", "tf1 기울기 ~1", "3.99배"(평균끼리의 비 2.36), probe 수치의 정의 혼합, "선택성 키 못 읽음"은 리뷰에서 과장/부정확으로 지적됨. 게이트 shrink_ratio_tol=null 이고 승인 임계값이 코드에 연결되지 않아 사전 등록 판정은 단위 선택(사후 결정)에 달림. 분석가 의견은 합치지 않고 병기. 사람 결정 사항과 GPU 실험(대조군 시드당 약 5.5시간) 승인 필요 여부는 보고서 8절.

## 2026-11-02 / 002_single_size_sweep / 코드 작성 (미실행)
- 변경점: experiments/002_single_size_sweep/ 에 run.py(단계 CLI: check download manifest smoke cache train q1 q2 q3 aggregate selftest), src/exp002/*, config.yaml 구현 파라미터 추가(기존 사전 등록 값은 변경 없음; `prereg.thresholds_wired_in_code` 를 true 로, `prereg.holm_alpha`/`family_defs`/`q3.criterion_percentile` 를 문구에서 숫자/구조로 옮김), environment.yml, overnight.sh, overnight_status.py, README.md 작성. 001 의 drive/masks/data/extract 유틸은 파일 맨 위에 출처를 적어 복사/개작. 사전 등록 값은 PreregReader 로 aggregate.py 가 읽어 판정에 쓴다(README 3절 표). null 임계값은 not_evaluable. 재시도 상한 3회는 results/attempts.json 가드와 overnight.sh 에 반영.
- 이 머신에서 한 것: py_compile / 파이썬 3.9 문법 검사, 모든 단계 `--dry-run`, `python run.py selftest`(합성 데이터, CPU torch 2.15) 60 통과 0 실패 0 건너뜀, torch 없는 경우 시뮬레이션에서 41 통과 0 실패 2 건너뜀(attentive probe, hook/Q3/H-c 는 'skipped(no torch)'). 셀프테스트 수치는 결과가 아니다. 개발 중 셀프테스트가 잡은 오류: 잔차 경로를 거치지 않는 개입 hook(수정함).
- 못 돌린 검증: GPU 실행, 실제 데이터/체크포인트, 브랜치 train.py 호출, cache/q2 추출/q3 run()/smoke 의 실제 경로, rclone 다운로드, conda env create, 서버(python 3.9, 실제 torch)에서의 selftest. 12GB 메모리/시간은 미측정.
- 결과: 없음(코드만). 해석 없음.
- 재시도 카운트: 0 (실행 시도 없음). config 의 batch_size/num_hist/epochs/budget/torch_version 은 null 유지.
- 다음 단계: 사용자가 서버에서 README 5절 순서(selftest -> check -> smoke -> ...)로 실행하고 로그를 붙여 준다. GPU 학습은 별도 사람 승인 필요.

## 2026-11-02 / 002_single_size_sweep / 002 확정 기록 6 반영 (코드만, 미실행; 확정 기록 7 포함)
- 변경점 (사양: notes/hypotheses.md 확정 기록 6, 7). config.yaml: 조건 3개(single_ind 900 / multi_60_ind_160 3x300 / multi_60_ind_160_small 3x100, optional, run_order 마지막), `budget_mode: steps_equalized`, `train.budget` null 유지, `q1.primary_window: late` + `report_window: early`, `q2_diag`, `diag_4c`(2.0/5.0/2.0, 시드 4242, 반복 200은 impl default), 사전 등록 후 변경 항목 옆에 원래 값 주석(300, 1.0). 코드: budget.py(신규), diag.py(신규), trainrun.py(조건별 epoch 환산, train_budget.json, expandable_segments 제거), data.py(조건별 에피소드 수, 슬라이스 수 계산), evalgrid.py(fit_apply_cells), q2.py(출력 공간 probe, 진단 4c, 재학습 rollout probe 삭제), q3.py(에피소드 평균 곡선, tier 표시), aggregate.py(H_a early 보고, H_b rollout 은 출력 공간, cond_a_vs_b 층별은 layer 0 대비 + 4c 게이트, diag_4c 행, q2_layerwise, train_budgets, 탐색 방법 값), run.py(--include-optional, torch 버전 출력), selftest.py(60 -> 98 항목), environment.yml(torch 2.0.1+cu117), README 9절.
- 검증 (이 머신, 임시 venv: python 3.14, numpy 2.5.4, CPU torch 2.15.0): `python run.py selftest` 98 통과 0 실패 0 건너뜀(합성 데이터, 결과 아님); 모든 단계 --dry-run rc=0; py_compile 통과; python 3.9 문법(ast feature_version) 통과. 경계값(2.0/5.0 비율, 오차 2배) 테스트 포함.
- 미검증: 서버 환경(python 3.9, torch 2.0.1+cu117), 실제 브랜치 로더로 slice 수/steps_per_epoch 계산(num_pred=1, drop_last 가정), q2 추출의 next-frame 오차 계산과 활성 모멘트(실제 모델 shape), 브랜치/DINOv2 hub 코드의 torch 2.0.1 호환, GPU 실행 전부, 데이터 다운로드(ind 900).
- 결과: 없음. 해석 없음. 재시도 카운트 0.
- 2026-11-02 / 002 / smoke.py VramPoller 버그 수정: `self._stop=False`(Thread._stop 덮어씀) -> `self._halt=False`, run() 의 미초기화 _halt 해결; Thread 내부 속성 덮어쓰기는 src/exp002 에서 더 없음(grep); selftest 에 VramPoller 항목 추가. 서버 smoke 재실행 필요(미검증).
- 2026-11-03 / 002 / data.count_train_slices 누락 수정(내 이전 문자열 치환이 조용히 실패했음) + 정적 AST 점검(static_check.py)과 selftest 항목 추가: 모듈 별칭/from-import 이름 전수 점검 302건 누락 없음; selftest 104->105 통과 0 실패. 서버 재확인 필요(미검증: 브랜치 로더로 실제 slice 수).

## 2026-11-04 / 004_depth_truncation / 코드 작성 (미실행)
- 변경점: experiments/004_depth_truncation/ 신규 (config.yaml, run.py, README.md, CHANGES.md, src/exp004/{base,deep,stages,depthlib,figs,selftest}.py). 명세 notes/specs/exp4_5_spec.md 3절(실험 4)의 4-A(인코더 절단 k 격자 {0,2,...,12}, random-init, 라벨 셔플, raw pixel / mask baseline)와 4-B(predictor 조기 종료: (i) z 부분 은닉 probe 주지표, (ii) 실험 1 probe 적용, (iii) 다음 z MSE, rollout t+1/4/8)를 구현. 소실 지점(R² 가 직전 최고값보다 0.2 이상 첫 하락), k*, m*, split 별, `loss_ood_only`, `pilot` 필드를 가진 summary.json 을 만든다(실험 5 입력). 002 의 probes/evalgrid/stats/masks/model_io/cache/data/common 을 수정 없이 import(001/002/003 파일 수정 없음). 4-C(깊이 재학습)는 사용자 결정으로 생략.
- 확인한 것(고정 commit 5a640be 를 `git show` 로 읽음; 명세 §6): 패치 수는 256 이 아니라 196(인코더 입력 196px), predictor 에 출력 projection 없음(조기 종료 = block 1..m + 최종 norm), predictor depth 6(기본값), 인코더 `dinov2_vits14`(12 block / 384 는 hub 모델이 없어 런타임 확인으로 남김), 실험 1 probe 는 디스크에 저장되지 않아 인코더 토큰으로 다시 학습, Attention 이 CUDA 를 하드코딩. 상세는 CHANGES.md.
- 검증 (이 머신, 임시 venv: python 3.14.9, numpy 2.5.4, CPU torch 2.15.0): `python run.py selftest` 72 통과 0 실패 0 건너뜀(합성 데이터; 토이 ViT 와 `get_intermediate_layers` 일치, 토이 predictor 조기 종료가 `model.predict`(m=L)와 002 StreamHooks 캡처(모든 m)와 일치, 계획된 소실 깊이 k*=6 / m*=4 복구, 경계값 0.2, 판정 분기). torch 없는 환경 시뮬레이션: 41 통과 0 실패 2 건너뜀. 모든 단계 `--dry-run` rc=0, py_compile, 파이썬 3.9 문법(ast feature_version) 통과, pyflakes 에서 정의되지 않은 이름 없음. 셀프테스트 수치는 결과가 아니다.
- 미검증: 서버 환경(python 3.9, torch 2.0.1), 실제 DINOv2 hub 모델 경로, 실제 predictor/체크포인트 경로, GPU 실행 전부, 비용(전부 추정).
- 결과: 없음(코드만). 해석 없음. 재시도 카운트 0. 서버 파일럿 GPU 실행은 승인 대기(hypotheses.md 후보 I 체크리스트).

## 2026-11-04 / 005_inductive_bias_probe / 코드 작성 (미실행)
- 변경점: experiments/005_inductive_bias_probe/ 신규 (config.yaml, run.py, README.md, CHANGES.md, src/exp005/{base,branch,tasks,ibmetrics,heads,feats,verdicts,stages,selftest}.py). 명세 4절(실험 5): 실험 4 summary.json 으로 4.6 분기표에 따라 층/하위 실험 선택(`plan`), 평가 입력 2000개와 5-A(이진 라벨 과제 100개 x D_k 100개), 5-B(주파수 제한 무작위 사인파 합 100개; 사용자 결정), 5-D(1% 라벨, 최소 30개) 과제 생성, 002 와 같은 구조의 attentive head 를 과제마다 새로 학습, oracle(linear / 2층 MLP hidden 5)·면적 휴리스틱 head·random-init·무정보 모델 기준, R-IB/D-IB(쌍 그룹 all/ind/ood_any/ood_both), 5-C 분해, 20구간 calibration 과 45도선 평균 이탈, slice 별 선형 적합(PySR 은 설치 시), H-e/H-f/H-g 판정(supported/refuted/not_evaluable, 임계값은 config), 과제별 예측 저장. LoRA 는 사용자 결정으로 생략. 001/002/003 파일 수정 없음, 004 의 deep.py 를 import.
- 확인한 사실/발견: (1) 명세 정규화식에 무정보 모델 = i.i.d. 무작위 예측을 쓰면 이진 과제에서 D-IB 의 분모가 0 에 가깝다(참 state 모델과 무정보 모델의 D-IB raw 가 모두 약 0.5; 셀프테스트의 합성 데이터에서 관찰). 코드는 분모가 min_gap 미만이면 NaN 으로 두고 H-e 를 not_evaluable 로 하며, 상수 출력 모델 기준 점수를 score_alt 에 같이 저장한다. 원문 App. B 식은 확인하지 못했다. (2) 002 캐시의 train 부분에는 학습 레벨 3개뿐이라 5-A 의 D_k 는 "전 레벨 train split" 이 아니라 그 3개 레벨에서만 뽑는다. 상세는 CHANGES.md.
- 검증 (이 머신, 위와 같은 임시 venv): `python run.py selftest` 91 통과 0 실패 0 건너뜀(합성 데이터; 분기표 각 행과 조합, 004 의 summary 로 분기, 지표 brute force 대조, 참 state/면적-only/무작위 토큰을 실제 head·지표 코드에 통과, 판정 규칙, 파일 출력). torch 없는 환경 시뮬레이션: 68 통과 0 실패 1 건너뜀. 모든 단계 `--dry-run` rc=0(합성 summary 예시로 분기 확인), py_compile, 파이썬 3.9 문법 통과. 개발 중 셀프테스트가 잡은 것: 내 기대값 3건이 틀렸고 코드는 맞았음(무정보 토큰의 R-IB 는 높게 나올 수 있음, 크기와 상관된 면적 분위로 인해 참 state 토큰의 D-IB_area= 도 낮음, MLP oracle 은 학습 범위 밖에서 포화) -> 기대값과 설명을 고침. 셀프테스트 수치는 결과가 아니다.
- 미검증: 서버 환경, 실제 토큰 규모의 head 학습 시간(첫 head 실측 필요), 실제 모델에서 predictor 층 추출, 004 캐시 연결, PySR 경로.
- 결과: 없음(코드만). 해석 없음. 재시도 카운트 0.
- 사람 결정이 필요한 것: CHANGES.md 의 목록과 최종 보고서 참조(정규화 기준, 5-A 의 train 레벨 범위, loss_ood_only/k_star 정의, `branch.exp1_negative`, 파일럿 GPU 승인).

## 2026-11-04 / 002_single_size_sweep / 실행 환경 변경 서버 -> Colab (코드만, 미실행; 확정 기록 10)
- 변경점: colab/{exp002_colab.ipynb, colab_tools.py, train_resume.patch, requirements_colab.txt} 신규. src/exp002/drive.py 에 `copy_from_mount`/`find_mount_src`(rclone 없이 마운트된 Drive 에서 /content 로 복사, 완료 마커 + 파일 수 + 총 바이트 검증), run.py `download` 가 `EXP002_DATA_MODE=mount`/`EXP002_DRIVE_MOUNT_SRC` 에서 이를 사용. config.yaml: `train_impl.save_every_x_epoch` 5 -> 1(사용자 승인 운영 값, 사전 등록 아님), `colab.keep_ckpt_epochs` 추가. 사전 등록 값(시드, batch_size 24, num_hist 1, epochs 15, 임계값) 변경 없음. README 10절, hypotheses.md 확정 기록 10(002 환경 변경) 추가.
- 사용자 결정 이력(같은 날, 시각순): (1) 먼저 "resume 패치를 쓰지 말자"는 지시가 있어 패치를 삭제하고 미완 run 을 처음부터 재시작하는 구조(`quarantine`)로 바꿨다. (2) 이후 사용자가 (1)이 실수였다고 정정하고 "체크포인트에서 재개"를 명시적 결정(train.py 패치 승인 포함)으로 내렸다. 이 정정을 최종으로 반영: `colab/train_resume.patch` 복원(상위 11ba488 + `training.epochs` 총 목표 epoch 해석), 노트북 5번 셀에서 `git apply --reverse --check` 후 적용 + 패치 sha256 을 WORK_ROOT 에 기록, `colab_tools.py repair` 복구 로직을 `prepare` 로 통합(읽히는 체크포인트 재개 / 깨진 latest 는 최신의 읽히는 epoch 파일로 복구 / 쓸 수 있는 것이 없을 때만 DINO_TRAIN/quarantine/<run>__<시각>/ 로 이동 후 처음부터), overnight.sh 가 매 train 시도 전 `prepare` 호출(실패 시 rc 97), `trainrun.train` 은 패치 마커가 없는 train.py 에서는 체크포인트가 있는 run 의 학습을 거부. save_every_x_epoch=1 은 재개에 쓰이므로 의미가 있다(앞서 적은 "가치가 낮다" 문구는 철회). (3) 번호 확정 기록 9 -> 10 정정(후보 I 의 9 와 중복). (4) 노트북 repo URL 은 origin 과 같고 ACWM URL 은 config code.repo_url 과 같음; 인증 없는 `git ls-remote` 로 둘 다 조회돼 공개로 보임(저장소 설정은 미확인). (5) 데이터 폴더: 사용자 전달 정보(Drive 메타데이터 확인)로 바로가기 `dino-wm-videos`(id 17M0MZGSDPzu7CCT3ez3ABMyZGjavTfx3) 아래 `[data]/[cloth-sim] cloth_move` 가 config root_folder_id 폴더. 노트북 DATA_SRC 기본값을 `/content/drive/MyDrive/dino-wm-videos/[data]/[cloth-sim] cloth_move` 로 하고, 없으면 MyDrive/dino-wm-videos 아래 깊이 3 까지 split 디렉터리(ind_train 등)를 가진 폴더를 탐색(마운트 형태 미검증; 대괄호/공백 경로는 pathlib 만 사용, selftest 로 확인).
- 확인한 사실: 고정 commit 5a640bed 의 train.py 는 resume 이 불완전하고(action/proprio encoder 재초기화, optimizer 상태 미복원) `training.epochs` 를 추가 epoch 로 해석한다. 재개는 데이터 순서/난수 상태가 복원되지 않아 중단 없는 run 과 bit 단위로 같지 않을 수 있고, cloth/torch 2.0.1/Colab/GPU 에서 검증하지 못했다(추정).
- 검증(이 PC, CPU, python 3.14, numpy 2.5.4, torch 2.15 CPU): `python run.py selftest` passed=136 failed=0 skipped=0(합성 데이터; 결과 아님; static_check 포함; 패치 적용과 patched `run()` 루프식의 epoch 범위 새 학습 1..15 / epoch 5 후 재개 6..15 포함), py_compile, `bash -n overnight.sh`.
- 미검증: Colab/Drive 마운트 실제 동작, 공유 폴더 접근 경로, pip 환경 설치(Python 3.9 + torch 2.0.1+cu117), overnight.sh 의 `prepare` 호출을 실제 학습 루프에서 돌려 본 것, 패치된 train.py 의 실제 재개, Drive FUSE 속도와 `flock`, 체크포인트 크기, Colab 세션 시간.
- 결과: 없음. 해석 없음. 재시도 카운트 0. 서버 부분 출력은 재사용하지 않음(처음부터).

## 2026-11-04 / 002_single_size_sweep / Colab 데이터 복사 속도 개선: 아카이브 모드 (코드만, 미실행)
- 배경: 사용자 보고 — 마운트된 Drive 에서 작은 mp4 를 하나씩 읽는 복사(`run.py download`, `EXP002_DATA_MODE=mount`)가 너무 느리다(원인은 FUSE 지연으로 추정). 압축 파일 하나를 받아 푸는 방식을 요청.
- 변경점: src/exp002/drive.py — `prepare_data`(완료 split 은 건너뜀 -> `WORK_ROOT/cloth_sim_data.tar|.zip` 있으면 `extract_archive` -> 없으면 16 스레드 병렬 `copy_from_mount` 후 검증 통과 시 `make_archive` 로 Drive 에 한 번만 생성), 공통 검증 `_finish_split`(split 별 mp4 수 == metadata 길이 == 기대값, 총 바이트 마커 기록), 진행률 로그, `*.part` 임시 파일. 아카이브 추출은 최상위 레이아웃 변형(`cloth_sim/<split>/`, `<split>/`, `<임의>/<split>/`)을 처리하고 절대 경로/`..`/링크를 거부, 잘리거나 에피소드/split 이 빠진 아카이브는 완료 처리하지 않음(rc 3). 아카이브는 임시 이름으로 쓰고 rename. run.py `download` 가 `prepare_data` 를 호출. 노트북 6번 셀에 `EXP002_WORK_ROOT`, 7번 셀 설명 갱신. README Colab 절에 사용법과 직접 tar/zip 을 올리는 절차 추가. 사전 등록 값 변경 없음.
- 검증(이 PC, CPU, 임시 디렉터리의 가짜 데이터): `python run.py selftest` passed=158 failed=0 skipped=0(static_check 포함, 359 참조). 아카이브 항목: 생성(.tmp 없음), 추출과 검증 및 바이트 기록, 재실행 건너뜀, 아카이브 우선 사용, 아카이브 없을 때 병렬 복사 후 생성 및 다음 세션은 아카이브만 사용, `EXP002_MAKE_ARCHIVE=0`, 레이아웃 3종(tar/zip), split 없음/접두사 혼합/경로 탈출(`..`, 절대)/심볼릭 링크/잘린 아카이브/에피소드 누락/split 누락/비아카이브 파일 거부, 중단 후 재실행(`.part` 와 짧은 파일). 합성 데이터이며 결과가 아니다.
- 미검증: 실제 Drive FUSE 에서의 속도(향상 정도는 측정하지 못함, 추정), 실제 데이터 크기와 /content 디스크 여유, 실제 아카이브 생성 시간, 마운트 형태.
- 결과: 없음. 해석 없음. 재시도 카운트 0.

## 2026-11-04 / 002_single_size_sweep / Colab 환경 수정: pkg_resources 누락 (코드만, 미실행)
- 배경: exp002_multi_60_ind_160_s0 train 이 3회 모두 5~6초 만에 `ModuleNotFoundError: No module named 'pkg_resources'` 로 실패(07:50:17, 07:51:23, 07:52:28), STOP. 이후 같은 셀을 다시 실행한 07:57:56 시도는 다른 메시지(`FAILED. Paste the log file ...`)로 실패했고 그 로그는 아직 읽지 못했다. 로컬에는 try 로그가 없어 traceback 의 import 위치는 확인하지 못했다.
- 변경점: colab/requirements_colab.txt 에 `setuptools<81` 추가(원인은 추정: uv venv 에는 setuptools 가 기본 설치되지 않고, 새 setuptools 는 pkg_resources 를 제거했을 수 있음 - 후자는 미확인). 노트북 4번 셀: venv 마커를 requirements 해시로 바꿔 requirements 가 바뀌면 기존 venv 에 재설치(venv 가 없을 때만 `uv venv`), import 점검에 `pkg_resources` 추가. 사전 등록 값 변경 없음.
- 검증: 노트북 JSON 파싱 및 4번 셀 구문 컴파일만 확인. Colab 설치/학습은 미검증.
- 결과: 없음. 해석 없음. 재시도 카운트: 위 3회는 소진, 환경 수정 후 새 시도는 사람 승인 뒤 시작.

## 2026-11-04 / 002_single_size_sweep / Colab 재실행 실패 원인 확정, attempts.json 실행 거부 제거 (코드만, 미실행)
- 원인 1(확정, Drive 의 logs/train_multi_60_ind_160_20261104-075013.log traceback): `train.py` line 6 `import wandb` -> wandb 0.13.1 `sdk/internal/internal_api.py` line 30 `from pkg_resources import parse_version` -> ModuleNotFoundError. 앞 항목의 "어느 모듈인지 미확인"을 정정한다. setuptools 상한 `<81` 의 근거(새 setuptools 의 pkg_resources 제거)는 여전히 추정.
- 원인 2(확정, 같은 폴더의 07:59, 08:00, 08:04 로그): 07:57 이후의 `FAILED. Paste the log file ...` 실패는 새 오류가 아니라 `attempts_check` 의 거부다. Drive 의 results/attempts.json 에 `train:exp002_multi_60_ind_160_s0: 3` 이 남아 있어 train.py 를 시작하기 전에 RuntimeError 로 끝났다. 따라서 setuptools 수정은 아직 한 번도 검증되지 않았다.
- 원인 3(근거: 노트북 diff; 덮어쓴 경위는 추정): 저장소는 9a6733e 로 pull 됐지만 실행된 노트북의 4번 셀은 수정 전 코드였고 설치 출력도 없었다. 작업 트리의 노트북도 옛 셀로 되돌아가 있었다(열려 있던 편집기 버퍼 저장으로 추정). 이 세션의 venv 에 setuptools 가 없을 가능성이 높다.
- 변경점: (1) `attempts_check` 와 호출부, config.yaml `run.max_attempts` 삭제. results/attempts.json 은 연속 실패 기록으로만 남고(results.json 에 그대로 포함) 실행을 막지 않는다. 사용자 허용("불필요하면 제거")에 따른 판단: 이 영속 카운터는 원인을 고친 뒤에도 항목을 손으로 지워야 풀려 이번 혼란을 만들었다. (2) overnight.sh 의 단계당 3회 상한(ATTEMPTS)은 유지: 결정적 실패가 무인으로 무한 반복되는 것을 막는다. 상한은 실행 단위이며, 사람이 원인을 본 뒤 다시 시작하면 새로 3회다. CLAUDE.md 문구는 고치지 않았다. (3) overnight.sh: Colab venv(VIRTUAL_ENV 설정 시)에서 시작할 때 pull 된 requirements 를 `uv pip install` 로 동기화하고 `import pkg_resources, wandb` 를 확인, 실패하면 학습 시도 없이 STOP. (4) overnight.sh `lastline` 이 run.py 의 일반 FAILED 줄을 건너뛰어 실제 예외 줄을 보고. (5) 노트북 4번 셀 수정을 다시 적용. README, run.py docstring, colab_tools.py 주석, requirements 주석 갱신. 사전 등록 값 변경 없음. config.yaml sha256 은 바뀐다.
- 검증(이 PC, CPU, python 3.9.13): `python run.py selftest` passed=131 failed=0 skipped=3(건너뜀: resume 패치 epoch 범위, attentive probe, hooks/Q3; 합성 데이터이며 결과 아님), `bash -n overnight.sh`, `lastline` 을 실패 로그 형태로 확인, 동기화 블록을 stub uv/python 으로 4경우(정상, uv 실패, import 실패, venv 없음) 확인, 노트북 JSON 파싱과 4번 셀 구문 컴파일.
- 미검증: wandb 0.13.1 + setuptools<81 의 실제 설치와 import(로컬 설치 테스트는 권한 정책으로 거부되어 하지 않음), `import wandb` 다음 단계의 train.py, 실제 uv 동기화, GPU 학습.
- 결과: 없음. 해석 없음.

## 2026-11-04 / 002_single_size_sweep / 재시도 횟수 제한 제거(사용자 지시), 셀 9 로그 표시 수정 (코드만, 미실행)
- 사용자 결정: "이 retry limit 을 없애줘". overnight.sh 의 단계당 3회 상한(ATTEMPTS, STOP, `fail`)을 제거하고 실패한 단계를 `RETRY_SLEEP` 간격으로 무제한 재시도한다. 앞 항목의 "3회 상한 유지"를 대체한다. 결정적 실패는 저절로 멈추지 않으므로 사람이 `pkill -f "bash overnight.sh"` 로 멈춰야 한다. CLAUDE.md 의 "재시도 최대 3회, 3회 실패하면 멈추고 보고"는 고치지 않았고, 이 실험 002 의 overnight.sh 만 사용자 결정에 따른 예외다. 환경 점검 실패의 즉시 STOP(uv 동기화, import 확인)은 재시도 상한이 아니라서 유지.
- 사용자가 "같은 오류"로 보고한 출력의 판독: 셀 9 출력의 `attempt 3 failed`, `STOP` 줄의 시각은 08:05:08 로, pid 10066 실행(08:12:27 시작)보다 앞선 이전 실행의 기록이다. overnight.log 가 누적 기록(append)이고 셀이 시작 직후 `tail` 을 찍어서 생긴 표시다. 수정: 노트북 9번 셀이 시작 시점의 로그 크기를 기억하고 그 뒤의 줄만 출력(`log_tail`).
- 08:12 실행에서 Drive 로 확인한 것: `import pkg_resources, wandb` 점검 통과(STOP 없음), `train: attempt 1` 시작, try1 로그에 traceback 없음, run 폴더에 `.hydra/` 와 `train/train_e00001_b0.png`(08:12:52) 생성. 노트북 4번 셀 출력에 `- setuptools==82.0.1`, `+ setuptools==80.10.2`, 그리고 pin to Setuptools<81 을 권하는 경고. 조회 시점까지 실패 기록은 없음. 학습이 지금도 진행 중인지, epoch 1 을 완료했는지는 확인하지 못했다(체크포인트 없음, Drive 는 스냅샷). `uv` 동기화 때마다 `~ decord==0.6.0` 재설치가 찍히며 원인은 미확인.
- 진행 중인 실행은 이미 시작된 옛 overnight.sh(3회 상한)로 돈다. 새 규칙은 다음 시작부터 적용.
- 검증(이 PC, CPU, python 3.9.13): `python run.py selftest` passed=131 failed=0 skipped=3(건너뜀: resume 패치 epoch 범위, attentive probe, hooks/Q3; 합성 데이터이며 결과 아님), `bash -n overnight.sh`, `retry_step` 추출 실행(4회 실패 후 5번째 성공, 마커 있으면 건너뜀), 노트북 `log_tail` 실행(이전 실행 줄 제외), 노트북 4, 9번 셀 구문 컴파일.
- 결과: 없음. 해석 없음.

## 2026-11-04 / 002_single_size_sweep / Drive 끊김으로 학습 중단, 재개 판정 버그 수정 (코드 수정, 재시작된 run 은 이전 코드로 진행 중)
- 경과(UTC): 08:12 run s0 시작, 08:21 epoch 1 저장. 노트북 셀 10 `drive.flush_and_unmount()` 가 실행되어(경로는 "모두 실행" 중 셀 9 중단으로 추정) Drive 가 끊겼고, 08:29:06 train.py rc=1, 시도 2, 3 은 logs/ 를 찾지 못해 실패, 08:31:06 STOP. 로컬 폴더로 변한 /content/drive 를 옮기고 다시 마운트.
- 08:39:40 `prepare` 가 `quarantined` 를 반환해 epoch 1 체크포인트와 epoch_logs.jsonl 이 Drive train_runs/quarantine/exp002_multi_60_ind_160_s0__20261104-083940/ 로 이동(삭제 없음). 08:39:42 s0 가 epoch 0 부터 새로 시작(재개 아님). 따라서 현재 s0 는 재개가 섞이지 않은 run 이다.
- 원인(확정, Colab 에서 실제 체크포인트로 확인): `_default_loadable` 이 ACWM 경로 없이 torch.load -> `ModuleNotFoundError: No module named 'models'`, 경로를 넣으면 같은 파일이 정상 로드. 예외를 삼켜 "읽을 수 없음"으로 처리했다. selftest 는 가짜 loadable 만 써서 잡지 못했다. 앞선 "재개 구현" 항목의 재개 경로는 이 버그 때문에 실제로 동작할 수 없었다.
- 변경점: colab_tools.py `_default_loadable` 이 ACWM_PHYS_SRC 를 sys.path 에 추가. `_is_loadable` 추가: ImportError 는 환경 문제이므로 그대로 올려 격리하지 않고(overnight.sh 에서 rc 97), 그 외 로드 실패는 이유를 stderr 에 출력. selftest 항목 2개 추가. 사전 등록 값 변경 없음.
- 알려진 문제: 셀 10 주석과 안전장치는 아직 고치지 않았고, 편집기 저장으로 작업 트리 노트북의 셀 9 수정(`log_tail`)이 되돌아가 있어 이번 커밋에서 노트북은 제외한다. 재개 자체(패치된 train.py 가 체크포인트에서 이어 학습)는 아직 실제로 실행된 적이 없다.
- 결과: 없음. 해석 없음.

## 2026-11-04 / 002_single_size_sweep / run s0 세션 끊김 후 첫 실제 재개 (운영 기록, 결과 아님)
- 경과(UTC): 08:39 시작한 s0 가 epoch 5 저장(09:23:38) 뒤 멈춤. Drive 의 마지막 기록은 09:26:06 이고 overnight.log 에 실패 줄이 없어 세션/런타임 종료로 추정(원인 미확인). 10:55 셀을 다시 실행, `colab_tools.py prepare` -> `"action": "resume"`, trainrun `resuming from checkpoints/model_latest.pth`, 10:56:08 `train_e00006_b0.png` 다시 기록. d8206d6 수정 후 처음 동작한 재개다.
- 주의: s0 는 epoch 5 와 6 사이에 재개가 한 번 들어간 run 이다. 데이터 순서와 난수 상태는 복원되지 않아 중단 없는 run 과 bit 단위로 같지 않을 수 있다(추정). 리뷰와 결과 해석 때 이 사실을 고려해야 한다.
- 미확인: 재개 후 첫 epoch 완료와 그 손실이 이어지는지(조회 시점 11:02 UTC 에 아직 없음). 값은 운영 점검용이며 결과가 아니다.
- 추가 확인(11:09 UTC, epoch_logs.jsonl): 재개 후 epoch 6 완료(11:04:38), train_loss 0.7685, val_loss 0.6784. epoch 1~5 의 train 2.19, 1.78, 1.46, 1.19, 0.96 / val 1.94, 1.60, 1.31, 1.06, 0.85 에서 끊기지 않고 이어져 위의 "재개 후 첫 epoch" 미확인 항목을 해소한다. 옵티마이저 3종 상태 로드도 train.log 에 기록됨. 운영 점검용 값이며 결과가 아니다.

## 2026-11-05 / 002_single_size_sweep / Q3 제거 검정 not_removed 처리 결정 (운영 기록, 결과 아님)
- 관찰: multi_60_ind_160 s0, s1 의 Q3 로그와 q3.json 에서 INLP, LEACE 가 middle, last 층 모두 `removed=False`. s2 와 single_ind 는 이 기록 시점에 미완료. 수치는 Drive `exp002_work/results/<run>/q3.json` 참고(results.json 미생성이라 여기에 옮기지 않음).
- 영향: 주 방법 INLP 가 s0, s1 에서 실패했으므로 aggregate.py 규칙상 H_c:subspace_removal 은 s2 결과와 무관하게 not_evaluable. steering 검정은 이 플래그와 별개.
- 원인 해석(추정, 미검증): INLP 10회로는 선형 정보도 다 지우지 못했고, LEACE 는 선형 정보만 지워 MLP 로 읽히는 비선형 정보가 남은 것으로 보인다. 코드 오류 근거는 찾지 못했다.
- 사용자 결정: `not_evaluable` 그대로 보고하고 후속 분석 여부는 /review-experiment 에서 논의. `q3_impl.removal_check.mlp_r2_after_max`, `inlp_iterations` 는 변경하지 않으며 진행 중인 실행도 건드리지 않는다. 제거 효과값은 H-c 근거로 쓰지 않는다.
- 리뷰 때 함께 볼 것: multi s0 는 epoch 5, s1 은 epoch 9 에서 체크포인트 재개(train.log 확인). optimizer 상태는 복원됐으나 중단 없는 run 과 동일하다는 보장은 없다.

## 2026-11-05 / 002_single_size_sweep / Colab 실행 완료, results.json 확보 (결과 기록, 해석 전)
- 변경점: 학습 6개(multi_60_ind_160, single_ind x 시드 0,1,2), cache, Q1, Q2, Q3, aggregate 완료(overnight 05:49 UTC). 보조 조건 multi_60_ind_160_small 은 실행 안 함. 런타임 해제로 로컬 파일이 사라져 06:04 UTC 에 Drive 입력으로 aggregate 재실행, 판정 행 수는 첫 실행과 같다(14행: pass 6, fail 3, not_evaluable 2, decided 2, exploratory 1). Drive `exp002_work/results/results.json` 을 experiments/002_single_size_sweep/results.json 으로 복사(sha256 079ff4c1...).
- 결과(results.json decision_table): H-a 보간 linear pass, 보간 attentive pass, 외삽 linear fail, 외삽 attentive fail. H-b last_block pass, last_rollout_step fail. H-c steering pass, subspace_removal not_evaluable(not_removed, 6셀 모두). 조건 (a) 대 (b) 패밀리 2개 pass(차이 검출, 방향 주장 아님). 4c: single_ind medium, multi_60_ind_160 large. 수치는 results.json 참고.
- 해석: 하지 않음. /review-experiment 대기.
- 리뷰 때 볼 것: (1) multi s0, s1 재개 run. (2) 002 학습 6개 모두 패치로 `val()` 의 `@torch.no_grad()` 줄이 빠진 train.py 사용(가중치 영향 없음은 추정, 미검증). (3) results.json 의 environment, git dirty 는 학습 런타임이 아니라 aggregate 재실행 런타임 값. (4) 4c large 규칙 문구는 (a) 층별 결과에 관한 것인데 large 는 (b) 행에서 나왔다.

## 2026-11-05 / 002_single_size_sweep / 리뷰 3건 완료, 보고서 작성 (reporter)
- 변경점: notes/reviews/002_prior.md, 002_stats.md, 002_skeptic.md 완료. reports/002_single_size_sweep.md 작성(코드와 실험 파일 수정 없음).
- 결과(results.json 값): 세 분석가 모두 판정 14행의 status 와 Holm 계산이 규칙대로임을 확인. H_b:last_rollout_step 시드별 drop 0.2913/0.2953/0.3205(평균 0.3024, 임계 0.2 초과), (a) 대 (b) rollout drop 차이 0.4221, 조건 (a) drop 0.7385/0.7059/0.7289. H_c:steering 6칸 모두 무작위 100방향 95 백분위 밖(p_rank 0.0099 = 하한). cond_a_vs_b:last_block 차이 -0.00817. 4c: single_ind medium(a060 최대 이동비 4.912/4.662/4.657), multi large(a060 5.037/5.054/5.301).
- 해석(보고서 5, 6절, 추정 포함): 분석가가 갈린 곳은 H-a 보간 pass 의 의미(stats 강한 지지, skeptic 근거 아님, prior 부분), steering/last_block 을 무효로 볼지 약한 증거로 볼지. rollout 하락이 정보 소실인지 판독기 전이 실패인지는 세 명 모두 구분 불가. H_c:subspace_removal 은 사용자 결정대로 not_evaluable, 제거 효과값은 근거로 쓰지 않음. Drive 전용 파일(q3.json, cells.npz 등)로 재계산하지 못한 항목이 있음(보고서 7절). 사람 결정 5건은 보고서 10절.

## 2026-11-07 / 003_train_dist_dependence / single_a248 s2 런타임 끊김과 재개 (운영 기록, 결과 아님)
- 경과(UTC): 07:45 s2 시작, 08:04 epoch 1 저장. 08:12 쯤 이후 Drive 기록이 끊겨 런타임 종료로 추정(원인 미확인). 사용자가 셀을 다시 실행해 08:52:12 train.log 에 `Resuming from epoch 1`, 옵티마이저 3종 상태 로드 기록. 13:15 epoch 15 저장, DONE 생성. 뒤이어 mix_adjacent s0, s1, s2 진행.
- 영향: 저장 안 된 epoch 2 진행분만 다시 학습했고 저장된 epoch 은 잃지 않았다. 약 40분 지연.
- 재개 전후 손실(운영 점검용 값, train.log): epoch 1 train 1.9258 / val 1.5090, epoch 2 train 1.2400 / val 0.9679.
- 리뷰 때 볼 것: s2 는 epoch 1 과 2 사이에 재개가 들어간 run 이다. 데이터 순서와 난수 상태는 복원되지 않아 중단 없는 run 과 bit 단위로 같지 않을 수 있다(추정).
- 결과: 없음. 해석 없음.

## 2026-11-07 / 003_train_dist_dependence / Colab 실행 완료, results.json 확보 (결과 기록, 해석 전)
- 변경점: 12개 run 의 학습, 추출, metrics 와 baseline, aggregate 완료(03:21 UTC). Drive `exp003_work/results/results.json` 을 experiments/003_train_dist_dependence/results.json 으로 복사(sha256 4b86c6de..., 500290 바이트). missing_runs 없음.
- 결과(results.json verdict): H-H1 not_evaluable(single_a026, single_a248 모두 not_evaluable). H-H2 not_evaluable(mix_wide pass, mix_adjacent not_evaluable, pattern mixed_or_opposite).
- 데이터 문제(확인됨): exp003_mix_adjacent_s0, exp003_single_a026_s1 은 900 에피소드 전부 area_ol 0 이고 slope_ol 0.0. 표본 18 에피소드의 frames_sample `ol` 은 에피소드와 시점에 관계없이 같은 이미지였다(픽셀 표준편차 mix_adjacent_s0 0, single_a026_s1 최대 0.5). 천, 공, 바닥이 없다. 두 run 의 epoch_logs 에서 val_img_mse_reconstructed 가 epoch 2 에서 3 사이에 뛰어올라 epoch 15 까지 유지된다(mix_adjacent_s0 0.0030 -> 0.0787, single_a026_s1 0.0015 -> 0.0333, 운영 점검용 값). 따라서 추출 전, 학습 중 decoder 에서 발생한 것으로 보인다(추정). 원인 미확인. 최종 val_loss 는 같은 분포 시드보다 높다(mix_adjacent 0.2658 대 0.1894, 0.1890; single_a026 0.1608 대 0.1274, 0.1275).
- 추가 확인: 003 나머지 10개, 002 6개 run 은 같은 지표가 끝까지 0.0012~0.0028 이고, 001 3개 run 은 마지막 epoch train 지표만 있으며 0.0007 수준이다. epoch 별 값은 experiments/003_train_dist_dependence/analysis/decoder_recon_by_epoch.json.
- 리뷰 때 볼 것: (1) 위 두 run 의 slope 0.0 과 c null 은 측정 실패일 수 있다. (2) 재개 run: single_a026_s0(A100, L4 혼합), single_a248_s2. mix_wide 3개는 train_env 기록 없음.
- 해석: 하지 않음. /review-experiment 대기, 재학습 여부는 사람 결정.

## 2026-11-07 / 003_train_dist_dependence / 리뷰 3건 완료, 보고서 작성 (reporter)
- 변경점: notes/reviews/003_prior.md, 003_stats.md, 003_skeptic.md 완료. reports/003_train_dist_dependence.md 작성(코드와 실험 파일 수정 없음). 사용자 결정(리드 전달): 붕괴 2개 run 은 재학습하지 않고 문제를 명시한 채 리뷰한다.
- 결과(results.json 값): H-H1 not_evaluable, H-H2 not_evaluable(mix_wide pass: 9쌍 차이 0.3406~0.6542, mix_adjacent not_evaluable). 붕괴 run(mix_adjacent_s0, single_a026_s1)은 기울기 0.0, CI [0,0] 측정 실패. 정상 run 기울기: single_a248 0.5269/0.5774/0.5518, mix_wide 0.8042/0.6508/0.8005, mix_adjacent(s1, s2) 0.5023/0.4153, single_a026(s0, s2) 0.0022/0.1447, baseline(001) 0.2366/0.3102/0.1500.
- 해석(보고서 5, 6절, 추정 포함): 세 분석가 일치: 판정 계산은 규칙대로, 붕괴 run 수치는 쓰면 안 됨, 두 run 을 어떤 값으로 바꿔도 전체 판정 불변(stats 민감도, skeptic 규칙 계산), baseline 이 001 값이라 교란. 갈린 곳: mix_wide pass 의 의미(prior 문헌 방향 일치지만 약함 / stats 규칙 통과이지 유의 검정 아님 / skeptic 혼합 없는 single_a248 도 기준 통과, 지표 효과), 낮은 a026 기울기가 실제 신호인가(stats 신호 / skeptic 해석 미정), 붕괴 원인 후보(모두 미확인). 표시만 한 불일치: hypotheses.md:250 대 verdict.py:125(외삽 포함 9점 기울기), stats 의 2 대 3 순열 p 문장, prior 의 val_z_pred 범위 서술 대 csv, single_a026_s0 이력 기록.
- 추가 사실(리드가 Drive 검색으로 확인): 삭제된 model_2.pth, model_3.pth 가 Drive 휴지통에 있음(mix_adjacent_s0 폴더로 보이는 파일 포함). 일반 보존 30일은 추정, 붕괴 부검이 필요하면 기한 전 복원. 사람 결정 3건은 보고서 8절.

## 2026-11-07 / 007_decoder_collapse_autopsy / 체크포인트 검사 실행 완료 (결과 기록, 해석 전)
- 변경점: notes/hypotheses.md 에 "007 진단 질문"(검사와 판단 기준을 결과 보기 전에 기록) 추가. experiments/007_decoder_collapse_autopsy/{config.yaml, run.py, README.md, results.json, smoke_results.json, figures/} 작성. CPU 만 사용(conda `lab07`, torch 2.0.1+cpu), 재학습 없음. Drive 는 `rclone copy/lsf --drive-trashed-only` 로 읽기만 했다(복원, 삭제, 쓰기 없음). 체크포인트 11개(붕괴 5: mix_adjacent_s0 model_2/3, single_a026_s1 model_2/3/4. 대조 6: mix_adjacent_s1/s2, single_a026_s2 의 model_2/3)를 저장소 밖 scratchpad 로 내려받았고, /tmp 가 tmpfs 3.8 GB 라 원본은 predictor, decoder, action/proprio encoder 모듈과 optimizer 요약만 담은 slim 으로 바꾸고 로컬 원본은 지웠다(sha256 은 results.json). 소요: 분석 1691 초. git commit 안 함.
- 코드 사실(5a640bed): 디코더 VQVAE(Conv + ResBlock x4 + ConvT 2단 x2, ReLU, BatchNorm 없음, quantize False). AMP, grad clip, lr scheduler 코드 없음. decoder Adam lr 3e-4. 디코더 입력 z.detach() 라 재구성 손실은 predictor 로 역전파되지 않음. val 의 이미지 지표는 첫 valid 배치 1개. 상세와 줄 번호는 results.json `A_code_facts`.
- 결과(results.json `criteria_table`, 입력 54 프레임 = 9 크기 x 에피소드 2 x 시점 3. 5개 run 의 frames_sample.npz 의 real 이 모두 같아 `own` 과 `common` 집합 값이 동일):
  - (1) NaN/Inf: 비해당. 붕괴 5개, 대조 6개 모두 가중치, optimizer 상태, 활성화, 출력에서 0개.
  - (2) 입력 의존성 소실 층: 해당. 세 체크포인트(mix_adjacent_s0 model_3, single_a026_s1 model_3, model_4)에서 가장 처음 기준 미만이 되는 층은 `upsample_b.blocks.7`(upsample_b 의 첫 ConvTranspose 다음 ReLU). 입력 간 std: mix_adjacent_s0 model_3 0.0, single_a026_s1 model_3 4.4e-6, model_4 4.2e-6, 대조 3개 평균(epoch 3) 4.9e-2. 이 층 이후 27개 층이 기준 미만. 바로 앞 ConvTranspose(`upsample_b.blocks.6`) 출력 std 는 mix_adjacent_s0 7.59, single_a026_s1 11.68 이고 대조 평균 0.266. epoch 2 두 run 은 기준 미만인 층 없음. single_a026_s1 model_4 는 대조 epoch 3 값과 비교(대조에 model_4 없음).
  - (3) 전부 비활성 ReLU: 부분 해당. mix_adjacent_s0 model_3 의 `upsample_b.blocks.7` 입력이 모든 입력, 위치에서 <= 0 (비율 1.0, 채널 전부 비활성). 대조 0.825, 0.847, 0.832. single_a026_s1 model_3, model_4 는 정의(전부 <= 0) 엄격 적용 시 비해당: 비율 0.99998647, 채널 단위 비활성 0.9896 (같은 층, 대조 같은 값).
  - (4) epoch 3 가중치 변화 10배 이상: 비해당. 디코더 최대 비율 6.10 (mix_adjacent_s0), 6.09 (single_a026_s1), 둘 다 `upsample_b.blocks.0.bias`(상대 변화 0.753, 0.752 대 대조 0.100, 0.123, 0.100). predictor 최대 1.17, 1.10, action_encoder 0.85, 0.90, proprio_encoder 1.00. 같은 분포 대조만 써도 해당 층 없음.
  - (5) 어느 것도 해당 없음: 비해당((2), (3)이 해당).
  - 체크포인트로 구분 불가: epoch 3 도중 정확한 시점, 단일 큰 gradient 여부.
- 추가 관측(판단 기준 외): 출력 이미지 입력 간 std (common 54프레임; 실제 프레임 0.1003): mix_adjacent_s0 epoch 2 0.0998 -> epoch 3 0.0000, single_a026_s1 0.0862 -> 0.0002 (epoch 4 0.0003). 실제 프레임 대비 MSE([-1,1] 스케일): mix_adjacent_s0 0.0031 -> 0.0855, single_a026_s1 0.0129 -> 0.0892 (epoch 4 0.0892), 대조 mix_adjacent_s1/s2 epoch 3 0.0029/0.0028, single_a026_s2 epoch 3 0.0112. predictor 출력 입력 간 std(proprio, action 은 0 벡터 고정): epoch 3 mix_adjacent_s0 0.4793 대 대조 0.4793/0.4814, single_a026_s1 0.4140 대 single_a026_s2 0.4118. decoder_optimizer step 은 모든 체크포인트에서 epoch x 4125 (붕괴와 대조 같음), lr 3e-4. mix_adjacent_s0 model_3 의 decoder_optimizer exp_avg 가 21개 파라미터에서 정확히 0 (대조 및 single_a026_s1 은 0개). exp_avg_sq 평균의 대조 대비 배율(epoch 3) 최대: mix_adjacent_s0 `upsample_b.blocks.6.weight` 1861배, single_a026_s1 같은 파라미터 50271배. 두 run 모두 `upsample_b.blocks.6.weight` norm: epoch 2 -> 3 이 15.8 -> 18.2, 15.4 -> 17.1 (대조 s1 15.97 -> 18.07).
- 이상한 점/한계: (a) 두 붕괴 run 의 train_env 는 n_resumes 0, A100, patched train.py. 대조 3개도 같음. (b) 첫 fetch 실행이 lsf 형식 문자열 오타(`pstit`)로 실패해 수정 후 재실행(코드 버그, 3회 재시도 소진 아님). 처음 smoke 용으로 만든 mix_adjacent_s1 model_2 slim 은 메타가 없어 지우고 다시 만들었다. (c) predictor 검사는 행동, proprio 를 0 으로 고정해 실제 행동 입력 결과가 아니다. (d) smoke_results.json 은 smoke(체크포인트 1개, 프레임 6장) 기록으로 남김. (e) hub 캐시를 처음 한 번 잘못된 경로에 받아 DINOv2 가중치를 두 번 내려받음(영향 없음).
- 해석: 하지 않음. /review-experiment 대기.

## 2026-11-07 / 007_decoder_collapse_autopsy / 리뷰 3건 완료, 보고서 작성 (reporter)
- 변경점: notes/reviews/007_prior.md, 007_stats.md, 007_skeptic.md 완료. reports/007_decoder_collapse_autopsy.md 작성(코드와 실험 파일 수정 없음). 진단 질문이며 가설 확정 아님.
- 결과(results.json criteria_table): (1) 비해당, (2) 해당(첫 층 upsample_b.blocks.7), (3) 부분 해당(mix_adjacent_s0 엄격 해당, single_a026_s1 비해당), (4) 비해당(최대 비 6.10, 6.09), (5) 비해당. 체크포인트로 구분 불가: epoch 3 도중 시점, 단일 큰 gradient 여부.
- 해석(보고서 5, 6절, 추정 포함): 리드의 잠정 해석 4문장은 검토 대상이었고 분석가 판정은 갈린다. 일치: 표 재현, ReLU 사멸 관측, (4) 비해당은 큰 gradient 반증 아님, 디코더 손실은 predictor 로 역전파 안 됨, 원인 미확인. 갈림: 큰 gradient 지지 강도(prior 부분 / stats 구분 불가 / skeptic 일시적 사건 강함), blocks.7 원인 대 증상, 디코더만 재학습 타당성(prior 구조상 타당 / skeptic 근거 없음 / stats 판정 없음), 예방책과 비교 가능성. 사람 결정 3건은 보고서 8절.
- 정정(위 007 결과 기록의 176행 "exp_avg 가 21개 파라미터에서 정확히 0" 은 지우지 않고 아래로 정정): results.json 6991-7458행에서 해당 21개 항목의 exp_avg 는 norm 필드만 0.0 이고 absmax 5.605193857299268e-45(float32 최소 비정규수의 4배), zero_frac 0.0 이다. 실제 값은 0 이 아닌 비정규수다(stats, skeptic 지적, 리포터가 results.json 에서 확인). criteria_table 판정은 불변.
- 표시만 한 불일치(수정 안 함): results.json drive_meta 의 modtime_utc/modtime_kst 표기(modtime_kst 17:35:22 가 분석 실행 meta.date_kst 14:47:17 보다 미래이므로 필드 이름이 맞지 않음; 시각을 쓰는 서술에만 영향), action/proprio encoder optimizer 요약의 이름 충돌(n_state 4 대 per_param 2개; C 섹션 action/proprio 수치 사용 불가, criteria_table 영향 없음).

## 2026-11-09 / 004_depth_truncation, 005_inductive_bias_probe / Colab 노트북 작성 (미실행)
- 변경점: experiments/004_depth_truncation/colab/{exp004_005_colab.ipynb, build_notebook.py, exp045_tools.py, requirements_colab_extra.txt}, 005/colab/README.md 추가. 004/005 README 상태 문구와 Colab 절, CHANGES.md 7절 추가. 노트북은 004 -> 005 순서(설정+check, 004 파일럿, 005 파일럿, 004 본 실행, 005 본 실행, 결과 복사). 본 실행은 `APPROVED_MAIN_004/005 = False` 기본이며 False 이면 아무것도 하지 않는다. 파일럿/본 실행은 폴더, 캐시 루트, suffix 분리. 002 파일은 수정하지 않았고 Drive `exp002_work` 에는 쓰지 않는다(파일럿의 002 `_smoke` 캐시는 로컬 기본, 002 attempts 는 `--results-dir` 로 분리).
- 코드 수정(필수): 004/005 `run.py` 가 import 하던 `exp002.common.attempts_check` 가 002 커밋 545168e 에서 삭제되어 004/005 가 ImportError 로 시작하지 못했다. 002 는 건드리지 않고 `src/exp004/base.py`, `src/exp005/base.py` 에 같은 동작의 함수를 복사했다(재시도 상한 3회 동작 동일).
- config 변경(사용자 결정, 확정 기록 12, 결과 보기 전): 005 `branch.exp1_negative` null -> false, `normalization.noninf` {R: iid, D: iid} -> {R: iid, D: const}. 임계값 변경 없음. 005 CHANGES.md 8a. 노트북 005 경고 셀은 "결정됨(확정 기록 12)"과 현재 값을 출력하고, 값이 다르면 경고한다.
- 검증(이 머신, CPU, conda lab07, torch 2.0.1+cpu): 노트북 nbformat 유효, 코드 셀 23개 문법 오류 0. exp045_tools selftest 18 통과 0 실패. 004 selftest 72 통과 0 실패. 005 selftest(확정 기록 12 반영 config) 91 통과 0 실패. 004 `--dry-run` 5/5, 005 `--dry-run` 7/7 단계 통과. 노트북 내장 스냅샷을 풀어 단독 실행한 004 dry-run 5/5, 005 dry-run 7/7, 004 selftest 72/0, tools selftest 18/0.
- 미검증: Colab 에서 노트북 실행 전부, 002 `download`/`cache` 호출 경로, nvidia-smi VRAM 샘플링, tar 보관 셀 대용량, 002 cache_episodes.json 행의 데이터 경로가 `/content/dinowm/data` 와 일치하는지, 시간/디스크 수치(전부 추정).
- 해석: 하지 않음.
- 2026-11-09 추가(Colab 파일럿 후): 004 aggregate 가 MPLBACKEND(커널 값 상속) ValueError 로 실패(attempts aggregate 1). exp045_tools 실행기가 하위 프로세스에 MPLBACKEND=Agg 를 강제하고 004 figs.py, 005 그림 코드도 무조건 Agg 설정. 노트북 재생성, CPU 검증 재실행. 해석 없음.
  - 정정(2026-11-10, 사용자 지시; 위 "attempts aggregate 1" 은 지우지 않고 정정): 004 파일럿 aggregate 는 실제로 **ValueError 실패 5회 + 재시도 상한 거부 1회** 뒤 성공했다. 로그(experiments/004_depth_truncation/logs/colab_20261109/): 09:15:15, 09:18:26, 09:19:20 ValueError(MPLBACKEND) -> 09:20:35 RuntimeError "stage:aggregate failed 3 times in a row (limit 3, CLAUDE.md)" 거부 -> 09:22:04, 09:22:26 ValueError -> 09:22:40 성공(16510 rows). 거부 뒤 재실행은 results_pilot/attempts.json 의 항목이 지워져(누가 지웠는지 기록 없음) 가능했다. CLAUDE.md 재시도 상한(3회)을 넘긴 실행이며 원인은 코드가 아닌 환경 변수 상속(위 수정으로 해결). 파일럿 summary 는 그림 단계 전에 쓰여 수치 영향 없음으로 추정(skeptic I3). 본 실행 aggregate(11:20:37)는 1회 rc=0. 출처: reports/004_depth_truncation.md 5.4절, notes/reviews/004_skeptic.md I3, 리드가 로그 8개 확인.
- 2026-11-09 / 006_size_readout_reanalysis: 004 Colab 파일럿의 MPLBACKEND 상속 오류와 같은 위험을 막기 위해 그림 코드(figs.py, run.py)와 노트북 하위 프로세스 env 에 MPLBACKEND=Agg 를 무조건 설정. 삭제된 002 함수 import(545168e)는 006 에 없음. 노트북 재생성, CPU 검증(잘못된 MPLBACKEND export 상태) 결과는 보고. 해석 없음.

## 2026-11-09 / 004_depth_truncation, 005_inductive_bias_probe / Colab 본 실행 완료, 결과 복사 (결과 기록, 해석 전)
- 변경점: 사용자가 Colab(NVIDIA L4, 23.66 GB)에서 노트북 exp004_005_colab.ipynb 로 004, 005 본 실행(rc=0, 09:06~12:45 UTC). Drive(`exp004_work`, `exp005_work`)에서 rclone 읽기 방향 copy 로 저장소에 복사(Drive 쓰기/삭제 없음): 004 results.json -> experiments/004_depth_truncation/results.json, results/(summary.json, depth_r2.csv, next_z_mse.csv, 그림 2, parts/ 11개, attempts.json), results/colab/{timing_main.json, timing_pilot.json, pilot/, logs_002_pilot/, pilot_002_results/}, logs/colab_20261109/. 005 results.json, results/(REPORT.md, ib_scores.csv, calibration*.csv, law_fits.csv, cost.json, plan.json, tasks.*, 그림 2, predictions/ npz 25개, attempts.json), results/colab/pilot/, logs/colab_20261109/. rclone check: 004 results 17개, 005 results 37개 차이 0. 기존 로컬 파일 덮어쓰기 없음. 004 README, 005 README 상태 문구 갱신.
- sha256 / 바이트: 004 results.json 996b5f40c23ff61f5c9951f5e702dbc30a098ffc48070764be270ebdce6bfe3b 9982; 004 results/summary.json 6038a69e5f305ae170bbfc02dd9ce68ac857232d0891434daefa0aee2636a4a3 8149; 005 results.json 30338df6574b5a4960eac4b1059a0278fbad1754f55db93f6799e0272d922656 6449; 005 results/REPORT.md b20dd6ea2544a1396f1edbd262a725e27c32e46e82d93feb530584ac0a08f929 4586.
- 재계산 확인: parts/ 로 004 `aggregate` 를 CPU(lab07, 임시 --results-dir)에서 다시 돌려 summary.json 이 Drive summary 와 동일(dict 비교 True), 37830 행. (재계산이 저장소의 004/results.json 을 덮어써서 Drive 에서 다시 복사해 sha 996b5f40... 로 복구함; 두 파일의 차이는 environment 필드뿐.) depth_r2.csv: train_seed 고유값 0,1,2(+ 인코더/기준선 NA) = 학습 시드 3개, probe seed 고유값 0~4 = 5개.
- 환경(results.json environment): NVIDIA L4, torch 2.0.1+cu117 (CUDA 11.7), Python 3.9.25. 단계별 시간(timing_main.json, 초) / 샘플링 최대 GPU 메모리(nvidia-smi 전체 GPU, MiB, 하한): 004 enc_cache 176.6 / 1824, enc_probe 1286.8 / 2112, pred 5345.3 / 5118, aggregate 10.1; 005 feat 136.9 / 2508, heads 4949.2 / 2356, plan 2.0, tasks 3.0, metrics 7.4, report 2.5. check 단계는 각 2.3.
- 결과(results.json 의 판정만). 004: summary pilot true, verdict_H_d status refuted, reason no_drop_ge_threshold_at_any_depth, k_star null, m_star null, loss_ood_only false, l_best {module predictor, depth 6}, encoder_layers 12, predictor_layers 6, drop_threshold 0.2. 005: plan 행 no_vanishing, 층 pred_out6(predictor 출력, 하위 실험 5-A~5-D), hold false. H-e not_evaluable(reason area_baseline_saturated, 면적 모델 D-IB 점수 1.0691). H-f supported(D-IB_area= 0.9278, D-IB_area≠ 1.0150, |차| 0.0872, sd 0.0452 / 0.0306). H-g refuted(slope 평균: interp 0.9356, extrap 0.5432, early 0.6066, late 0.5362, labels_a060+a160 0.5409, labels_a060+ind 0.3041, labels_ind+a160 0.2523; 범위 [0.8, 1.2], 범위 안은 interp 뿐).
- 주의 (a): 두 결과의 pilot 은 true 이다. 사용자 확인: 본 실행은 config `pilot: true` 를 그대로 두고 노트북 `ALLOW_MAIN_WITH_PILOT_TRUE` 를 켜서 돌렸다. 결과 파일의 pilot: true 는 config 플래그 때문이며, 실행 범위는 본 실행이다(전체 캐시, 학습 시드 3개, probe seed 5개, head seed 5개). config 의 pilot 값은 바꾸지 않았다. (b): 명세상 임계값(drop 0.2, dev_max 0.1, slope 0.8~1.2, sd_mult 2.0, baseline_saturated 0.95 등)은 "파일럿 후 확정" 제안값인데 확정 기록이 없고, 위 판정은 그 제안값을 그대로 적용한 것이다. 결과를 본 뒤 바꾸지 않는다.
- 해석: 하지 않음. /review-experiment 대기.
- 006 검증(잘못된 MPLBACKEND export 상태): selftest 첫 실행은 selftest.py 자체의 import matplotlib 에서 1건 실패(89/1/1) -> 같은 위치에 Agg 설정 후 재실행 PASS 90 FAIL 0 SKIP 1(scipy 없음). --dry-run 14/14 단계(selftest 제외) 통과, 노트북 JSON 유효, 코드 셀 문법 오류 0.

## 2026-11-10 / 005_inductive_bias_probe / 리뷰 3건 완료, 보고서 작성 (reporter)
- 변경점: notes/reviews/005_prior.md, 005_stats.md, 005_skeptic.md 완료. reports/005_inductive_bias_probe.md 작성(코드와 실험 파일 수정 없음).
- 결과(results.json 값): H-e not_evaluable(area_baseline_saturated, 면적 D-IB 점수 1.0691), H-f supported(|차| 0.0872, 허용폭 0.0905), H-g refuted(slice 7개 중 interp 0.9356 만 범위 안). 층 pred_out6 하나, 체크포인트 1개, head seed 5개, pilot true(사용자 확인: config pilot true 로 본 실행).
- 해석(보고서 5, 6절, 추정 포함): 세 분석가 일치: D-IB 점수 1 초과는 약한 MLP oracle(raw 0.3188 대 무정보 0.5) 때문, 5-B 기준 0.1 은 참 함수도 통과 못함(0.328), ours 와 random-init 이 거의 모든 지표에서 비슷, H-f supported 는 경계값 통과, H-g 기울기 < 1 은 random 과 MLP oracle 에도 있음. 갈린 곳: H-e not_evaluable 의 성격(prior 지표의 한계 / stats 규칙대로이나 사유 이름 부정확 / skeptic 구조적으로 통과 불가), H-f 보고 표현과 격차 방향, 확정 기록 12 처리(skeptic: 전제 "oracle D-IB raw 약 0.5" 가 ind 그룹에서만 성립), ours≈random 원인, H-g 결론 범위.
- 표시만 한 불일치(수정 안 함): 평가 입력 config/명세 2000 대 실행 900(tasks_meta n_eval, config_sha256 2fd84b30... 대 저장소 config 4a6bba0b..., CHANGES.md/log.md 에 기록 없음, 변경 주체 사용자 확인 대기), stats 0절 대 5절의 ours-random 서술, H-f 격차 수치의 계산 방식별 차이, README 낡은 문구. 사람 결정 3건은 보고서 8절.

## 2026-11-10 / 004_depth_truncation / 리뷰 3건 완료 (prior, stats, skeptic)
- 변경점: notes/reviews/004_prior.md, 004_stats.md, 004_skeptic.md 완료. stats 재계산 산출물 experiments/004_depth_truncation/analysis/{recompute_stats.py, stats_out.txt, plot_curves.py, fig_primary_vs_controls.png}. 코드와 실험 파일은 수정하지 않음.
- 결과: 세 분석가 모두 H-d refuted(no_drop_ge_threshold_at_any_depth)가 규칙대로임에 일치(주 곡선 최대 하락 0.033, 임계값 0.05~0.3 에서 불변). stats 재계산에서 ind_ood_gap 28행 불일치 0.

## 2026-11-10 / 004_depth_truncation / 보고서 작성 (reporter)
- 변경점: reports/004_depth_truncation.md 작성(새 측정 없음).
- 요약(해석은 보고서 1, 5절): 판정 refuted 는 규칙상 유효. 일치: random-init predictor 도 평평한 곡선(학습된 predictor 와 interp +0.04 차), split 간 R² 분모 차이로 ind_ood_gap 과 겹침 검정은 해석 불가, 저수준 면적 단서(k=0 extrap 0.788, mask baseline 0.817). 갈림: refuted 의 강도(prior 정보 비소실 이상 아님 / stats 강한 증거 아님 / skeptic 검정력 없을 수 있음), 면적 단서 설명 정도, (ii) 해석, pilot 플래그의 지위(skeptic 만 중요로 지적).
- 표시만 한 불일치(수정 안 함): 파일럿 aggregate 재시도 횟수(skeptic I3 은 실패 5 + 거부 1, 위 2026-11-09 항목은 "attempts 1"; 로그 파일 이름 목록은 skeptic 개수와 모순 없음, 내용은 미확인), `pilot: true` 와 `notes` "subset/partial run" 문구가 본 실행과 안 맞음, 임계값/impl default 확정 기록 없음, 004 summary 를 005 가 사람 검토 없이 소비.
- 사람 결정 3건은 보고서 8절. 가설 확정이나 논문 주장 확정은 하지 않았다.

## 2026-11-10 / 005_inductive_bias_probe / 평가 입력 2000 -> 900 변경 경위 기록
- 변경점(사용자 확인 2026-11-10): Colab 본 실행에서 평가 입력 수(eval.n_inputs)를 사용자가 2000 에서 900 으로 줄였다. 이유: 비용(실행 시간). 저장소 config.yaml 은 2000 그대로이고, 실행 config 의 sha256 은 2fd84b30... 로 저장소 config(4a6bba0b...)와 다르다(reporter 기록). 변경 방법(노트북에서 어떻게 덮어썼는지)은 기록되지 않았다.
- 영향: 005 의 모든 판정은 n_eval 900 기준이다. 사전 등록(명세 4.1, config)에서 벗어난 실행으로 표시한다. 판정은 바꾸지 않는다.

## 2026-11-10 / 008_posthoc_reaggregate_004_005 / 004 depth_r2.csv 사후 재집계 실행 (experimenter)
- 변경점: experiments/008_posthoc_reaggregate_004_005/ 신규 (config.yaml, run.py, README.md, results.json). CPU, numpy, 새 학습 없음. 입력은 004 results/depth_r2.csv, summary.json, 002/004 config (읽기 전용). 임계값 0.2, overlap 2.0, 깊이 비율 0.8 은 004 config 와 같고 run.py 가 일치를 assert 한다. 사전 확인: encoder, predictor 모두 random_init 대응 행이 있고 키(depth, split, probe seed, train seed) 전부 일치(encoder 140/140, predictor 420/420).
- 결과(results.json 에서):
  - A 통제 대비 곡선 Δ(d)=real-random_init (linear/new/late): encoder 관측 안 됨, predictor 관측 안 됨 (어느 split 에서도 Δ 곡선의 0.2 이상 하락 깊이 없음). Δ 곡선 수치(깊이 0,2,4,6,8,10,12): encoder train 0.275, 0.150, 0.172, 0.178, 0.176, 0.191, 0.177 / interp 0.365, 0.266, 0.296, 0.298, 0.333, 0.358, 0.302 / extrap 0.132, 0.068, 0.056, 0.073, 0.066, 0.075, 0.083. predictor(깊이 0..6) train 0.0, 0.008, 0.010, 0.012, 0.016, 0.022, 0.025 / interp 0.0, 0.009, 0.031, 0.034, 0.041, 0.035, 0.048 / extrap -0.0, -0.007, -0.010, -0.010, -0.009, -0.006, -0.0. 보조(평균-2sd>0 인 깊이 수): encoder 7/7(train), 7/7(interp), 7/7(extrap), sd 단위 probe seed 5개. predictor 6/7, 2/7, 0/7, sd 단위 학습 seed 3개.
  - B 척도 통일: 공통분산 R² 와 MSE 는 계산 가능했다. 레벨 레이블을 002 config area_ratio 의 log 로 두고 n_episodes 로 공통 분산 0.49999 를 계산, 복원한 split R² 와 CSV ALL 행 R² 의 최대 차이 8.2e-15. 판정 관측 안 됨(공통분산 R² 곡선에서 0.2 이상 하락 없음, 모든 split, 모듈, real 과 random_init). real 의 깊이별 평균 범위(log 면적비 단위): encoder MAE train 0.1219~0.1612, interp 0.1152~0.1484, extrap 0.2900~0.3701; MSE train 0.0248~0.0430, interp 0.0226~0.0386, extrap 0.1433~0.2048. predictor MAE train 0.1141~0.1281, interp 0.1112~0.1186, extrap 0.2827~0.3013; MSE train 0.0226~0.0267, interp 0.0221~0.0242, extrap 0.1431~0.1526.
  - C 겹침 재계산(학습 seed 3개의 seed 평균 간 sd 단위): encoder 계산 불가(동결 인코더라 학습 seed 단위가 없음). predictor 관측 안 됨: 허용폭 안 깊이 비율 interp 0.0, extrap 0.7143 (기준 0.8). 참고 004 summary 값(probe/학습 seed 합친 sd): predictor interp 0.0, extrap 0.5714; encoder interp 0.0, extrap 0.1429.
- 004 판정(H-d refuted)과 005 판정은 바꾸지 않았다. 해석: 하지 않음. /review-experiment 대기.

## 2026-11-10 / 004_depth_truncation / 문서 정리 (README 7절 추가) (experimenter)
- 변경점: 004 README.md 7절에 기록. results.json 의 `pilot: true` 는 config 플래그 때문이고 실행 범위는 본 실행(학습 시드 3 x probe 시드 5; depth_r2.csv 로 확인), `notes` 의 "subset/partial run" 문구는 이 실행에 맞지 않음. results.json, summary.json 은 수정하지 않았다. log.md 의 재시도 횟수 정정은 하지 않았다(사용자 결정 대기).

## 2026-11-10 / 005_inductive_bias_probe / selftest 보강 (experimenter)
- 변경점: src/exp005/selftest.py 에 단계 H 추가(3레벨 MLP oracle 의 OoD D-IB 점검, `_vals` 중복, `continue` 구조). 판정/지표 코드는 그대로. CHANGES.md 9절에 기록.
- 결과(CPU, 로그 logs/selftest_20261110_skeptic.log): passed=98 failed=3 skipped=0. 실패 3개: C1(c)-2 (합성 무작위 모델의 ood_any D-IB 점수 1.587, 기준 < 1), S1-3, S1-4 (5-A 예측만 없는 seed 에서 5-B/5-D 행도 0개). 코드는 고치지 않았다. 사용자 결정 대기. 해석 없음.

## 2026-11-10 / 009_positive_control_depth, 010_source_separation_ib / 코드 작성 (미실행, 승인 대기) (experimenter)
- 변경점: experiments/009_positive_control_depth/ (config.yaml, run.py, src/exp009, README.md), experiments/010_source_separation_ib/ (동일 구성). 004/005 코드는 import 로만 재사용, 수정 없음. GPU 실행 없음, 실제 체크포인트/캐시에서 실행한 적 없음.
- 009: predictor 블록 m_int(리스트, 기본 [1,3,5], 초안 승인 대기, CLI/환경변수로 덮어쓰기 가능하며 results.json 에 m_int_config/m_int_used/m_int_overridden 기록) 출력 hidden 의 z 부분에서 크기 방향 소거(leace_scalar 기본, probe_direction 대안), 강도 0/0.25/0.5/1.0, 단위 = (블록, 강도, 학습 seed) 독립 실행과 재개, 강도 0 기준선은 학습 seed 당 1회 공유, 블록마다 판정(강도 1.0, seed 3개 중 2개 이상 m* <= m_int+1). 방향 적합은 학습 episode 절반, 평가는 test episode.
- 010: 005 head/과제/지표 재사용, 네 표현(enc_k12 ours/random, pred_out6 ours/random), 과제 시드 [2000, 2001, 2002](초안), eval.n_inputs 900, H-f TOST Δ 0.05(초안).
- 검증(CPU, 합성 데이터/toy 모델): 009 selftest passed=46 failed=0, 010 selftest passed=19 failed=0, 두 실험 --dry-run 통과. selftest 가 확인한 사실: toy 에서 부분 강도(0.5)는 크기 성분을 축소만 하여 다시 학습한 linear probe 의 R² 가 기준선과 같았다(0.996 대 0.996, 강도 1.0 은 -0.022).
- 예상 GPU 시간은 각 README 에 추정으로 표시(009 블록 1개 약 0.5~1시간, 010 약 3~3.5시간, 둘 다 추정). 해석 없음.

## 2026-11-10 / 008_posthoc_reaggregate_004_005 / 리뷰 3건 완료, 보고서 작성 (reporter)
- 변경점: notes/reviews/008_prior.md, 008_stats.md, 008_skeptic.md 완료. reports/008_posthoc_reaggregate_004_005.md 작성(새 측정 없음, 코드와 실험 파일 수정 없음).
- 요약: 사후 탐색이며 004 판정을 바꾸지도 강화하지도 않음. 상태 A/B 관측 안 됨, C predictor 관측 안 됨(extrap 5/7=0.714, 004 원 0.571), C encoder 계산 불가. 일치: 계산 정확(stats 독립 재현), predictor Δ 최대 0.048 이라 0.2 규칙 도달 불가(천장), 공통 R² 도 train/interp 천장, split R² 분모 의존(interp 낮음과 extrap 후함은 인공물), C 는 한 깊이 차이로 불안정. 갈림: random-init 이 통과 통제인가(skeptic), extrap Δ<0 의 의미(prior 가설 / stats 우연 가능 / skeptic 일관된 방향이나 해석 이름), 인코더 보조 판정이 사전 기준 위반인가(skeptic 만), B 판정 규칙이 사전 기준에 없음(skeptic 만). 검정력 문제 해소는 009 필요.
- 사람 결정 3건은 보고서 8절(009/010 GPU 승인과 순서, 009 에 008 의 A/B 규칙 결합 여부와 CPU 재검정 선행 여부, 008 결과 인용 범위).

## 2026-11-10 / 008, 009 / 사용자 결정 (008 리뷰 후)
- 008: 사후 탐색으로만 남긴다. 004 H-d refuted 의 보강 근거로 인용하지 않는다. results.json 재현성 기록 보강은 하지 않음(결정 사항에 포함되지 않음).
- 009: 개입 블록을 가능한 모든 블록 [1, 2, 3, 4, 5, 6] 으로 확정. 008 의 A(random-init 대비 Δ), B(공통 분산 R², MAE/MSE) 규칙을 보조 판정으로 함께 적용. 소거 방식, 강도 구성, 주 성공 기준 확정과 GPU 실행 승인은 아직 대기.

## 2026-11-10 / 009_positive_control_depth / 사용자 결정 반영 (코드, 미실행) (experimenter)
- 변경점(사용자 결정 2026-11-10): (1) config.yaml `intervention.m_int` 기본값 [1, 2, 3, 4, 5, 6], 주석 "사용자 확정 2026-11-10". 블록 6 은 회복 관측을 계산하지 않고 "해당 없음" 으로 기록, 검출 판정만. (2) 008 의 A, B 를 보조 판정으로 추가(`src/exp009/auxrules.py`, 정의는 008 run.py 에서 복사하고 출처 주석, 008 파일 수정 없음; `stages.aggregate` 가 블록 x 강도 x 학습 seed 별로 results.json 에 관측됨/관측 안 됨/계산 불가 저장). 주 성공 기준(강도 1.0, 3개 중 2개 이상 m* <= m_int + 1)은 바꾸지 않았고 보조 판정은 주 판정에 들어가지 않는다. A 의 random-init 기준은 009 에서 새로 측정하지 않고 004 results/depth_r2.csv 의 predictor random_init 대응 행을 쓴다(학습 seed 0,1,2 각 140행, 키 (깊이, split, probe seed) 일치 확인; 집계 시 매번 검사, 불일치나 파일 없음이면 계산 불가). (3) selftest 에 블록 6, A/B 점검 추가. (4) README 예상 시간 갱신. (5) 008 README 에 "지위: 사후 탐색으로만 남긴다" 문구 추가.
- 검증(CPU, 합성/toy): 009 selftest passed=64 failed=0, --dry-run (check/intervene/aggregate) 정상. 실행 단위 57 (기준선 3 + 개입 54). GPU 미사용, 실제 체크포인트 실행 없음.
- 예상 GPU 시간(추정, 실측 없음): 블록 6개 약 3.2~6.3시간(개입 54 단위 3~6시간 + 기준선 10~20분).
- 해석: 하지 않음. 소거 방식, 강도 구성, 주 성공 기준 확정, GPU 실행 승인은 대기.

## 2026-11-10 / 009_positive_control_depth / 설정 확정 (사용자 승인)
- 소거 방식 leace_scalar, 강도 [0, 1.0], 주 성공 기준 초안대로 확정(hypotheses.md 009 확정 기록). Colab 노트북 작성 요청. 실행은 사용자가 Colab 에서 한다.

## 2026-11-10 / 009_positive_control_depth / 확정 설정 반영, Colab 노트북 (코드, 미실행) (experimenter)
- 변경점(사용자 확정 2026-11-10): (1) config.yaml: `intervention.strengths` [0, 1.0] (0.25, 0.5 제거), method leace_scalar, m_int [1..6], success 그대로; "초안/승인 대기" 주석을 "사용자 확정 2026-11-10" 으로 교체. 시드(seed 0, 학습 [0,1,2], probe [0..4], fit_seed 9000) 변화 없음. `pilot: true` 는 그대로(본 실행 전 사람이 변경). (2) selftest: 단위 수 점검 57 -> 21, 단일 블록 점검 3+3, 확정 설정(method, strengths) 점검 추가. 부분 강도 toy 점검들은 코드 기능 점검이라 유지. (3) README: 상태, 실행 단위 21, 예상 GPU 시간(추정) 갱신. (4) Colab: colab/build_notebook.py 와 colab/exp009_colab.ipynb 신규 (004 의 colab/exp045_tools.py 재사용; 코드 스냅샷 임베드; config 값 덮어쓰기 없음, 파일럿 셀만 기존 CLI 플래그 --m-int 6 --train-seeds 0 사용).
- 검증(CPU): 009 selftest passed=65 failed=0, check/intervene/aggregate --dry-run 정상 (intervene 계획: units total 21 = 기준선 3 + 개입 18). 노트북 JSON 유효, 코드 셀 17개 구문 검사 통과, 임베드 스냅샷을 풀어 selftest 재실행 passed=65 failed=0, 스냅샷 config.yaml 이 원본과 동일. 로컬 check 의 002 run DONE=False 는 이 머신에 체크포인트가 없어서이며 Colab 에서 확인 대상.
- 예상 GPU 시간(추정, 실측 없음): 블록당 약 16~30분 x 6 + 기준선 약 10~20분 = 약 1.8~3.3시간 (이전 초안 3.2~6.3시간에서 강도 수 감소 반영; 블록당 시간 분해는 가정).
- GPU 미사용, 실제 체크포인트 실행 없음, git commit 하지 않음. 해석 없음.

## 2026-11-10 / 009_positive_control_depth / 노트북 git clone 전환, Colab 파일럿 실패 1건 수정 (코드, 미실행) (experimenter)
- 변경점: (1) 노트북의 코드 임베드(약 208KB) 제거, A3 가 공개 저장소 https://github.com/jongmin-s-multicore/probing-experiment.git 을 clone 하고 REPO_REF(A2, 기본 master, 브랜치/commit 해시/태그) 로 checkout, HEAD 해시 출력, `exp009_work/code_version.json` 및 results.json `code_version`(aggregate 에 추가) 에 기록. 토큰 선택 사항. (2) 실패 1건 기록: 사용자 Colab 파일럿 2026-11-10 08:21, `intervene` 이 FileNotFoundError `/content/dinowm/data/cloth_sim/a060_train/metadata.pt`; 원인 metadata.pt 로컬 누락(노트북 README 의 "데이터 다운로드 없음" 문구가 틀림); results_pilot attempts stage:intervene = 2. (3) 수정: 노트북 셀 A6b(metadata.pt 만 배치), `run.py check`/`intervene` 의 metadata.pt 사전 점검(attempts 미소비, 종료 코드 4), README 정정, 009/CHANGES.md 신규, selftest 6개 추가.
- 검증(CPU): 009 selftest passed=71 failed=0. 노트북 JSON 유효, 코드 셀 ast 통과. GPU 미사용, git commit 하지 않음. 해석 없음.

## 2026-11-10 / 009_positive_control_depth / 파일럿 attempts 초기화 (사용자 결정)
- results_pilot/attempts.json 의 stage:intervene 2 -> 0 초기화를 사용자가 승인했다. 근거: 앞선 2회 실패는 모두 metadata.pt 누락(데이터 준비 문제, 코드 4728e83 에서 사전 점검 추가)이었다. 초기화는 사용자가 Colab 에서 Drive 파일을 직접 수정한다. 본 실행 attempts 와는 별개다.

## 2026-11-10 / 006_size_readout_reanalysis / 분석 F 추가, 노트북 git clone 전환 (코드, 미실행) (experimenter)
- 근거: notes/hypotheses.md "후보 J 추가 (2026-11-10, 사용자 지시): 분석 F 와 실행 승인". 사용자가 Colab 에서 009 와 병행 실행하기로 했고 이를 006 GPU 실행 승인으로 기록한 상태다.
- 변경점: (1) 분석 F(teacher forcing 대 open-loop): `extract` 가 같은 체크포인트 6개, 같은 행(학습 900 + test 900)에서 실제 인코더 latent context 의 1-step 예측을 step 1-12 마다 추가로 계산해 `teacher_forced_pooled.npy` 로 저장(같은 풀링: fp16 캐스트 후 float32 패치 평균). `analyze_f`(신규 `stages_f.py`): 전이 probe 와 재학습 probe 를 두 latent 에 적용해 step 별 R², MAE, 레벨별 예측 평균/편향, 기울기/절편, tf-ol 차이, 조건별 시드 단위 평균/SD/t CI, (a)-(b) 차이를 results.json `F` 에 저장. 임계값/판정 없음, interpretation null, 새 시드 없음. aggregate, figF, `--dry-run` 15단계. (2) results.json `code_version`(git HEAD 등), `metadata.pt` 사전 점검(check 와 extract 시작 전, 없으면 종료코드 4), DONE 마커가 있어도 TF 파일이 없으면 extract 재계산. (3) Colab 노트북 재작성: 코드 임베드 제거, 공개 저장소 clone + REPO_REF checkout + HEAD 해시를 `exp006_work/code_version.json` 과 results.json 에 기록, 출력/로컬 폴더가 009 와 겹치지 않음(`exp006_work`, `/content/{mylab006,venv006,dinowm006}`), 009 모듈 import 없음, metadata.pt 배치 셀, 전 단계 dry-run + check + selftest, smoke 먼저. 노트북 크기 472,239 -> 23,600 바이트. 002/004/009 파일은 수정하지 않았다.
- teacher forcing 가능한 step: 코드(`tf_feasible_steps`)와 selftest 로 확인. num_hist=1, t=0, 캐시 프레임 13장에서 step 1..12 전부 가능(context 프레임 0..11, 목표 프레임 1..12), 불가능한 step 없음. proprio 부분은 teacher-forced 에서 실제 인코딩 값, open-loop 에서 예측 되먹임 값이라 다르고 action 부분은 같다(README 3F, limitations).
- 검증(CPU, 합성/toy): selftest PASS 117, FAIL 0, SKIP 0 (F 추가 전 같은 환경 PASS 92). 모든 단계 `--dry-run` 15/15 종료코드 0. 노트북 JSON 유효, 코드 셀 13개 ast 통과(전체 14셀, markdown 1).
- 예상 GPU 시간(추정, 실측 없음): 6 run 합계 약 0.35-1.8 GPU 시간(A-E 만의 이전 추정 0.3-1.5 시간 + F 약 18%). Drive 읽기가 지배할 수 있다. CPU 분석 F 는 C 의 약 2배 시간(추정).
- 주의: 노트북은 clone 한 저장소의 코드를 돌리므로 사용자가 이 변경을 commit/push 해야 Colab 에 반영된다. GPU 미사용, git commit/push 하지 않음. 결과 수치 없음, 해석 없음.

## 2026-11-10 / phys_param_shift (실험 011 준비) / 문헌 종합과 가설 후보 3개 추가 (reporter)
- notes/research/{prior,stats,skeptic}_phys_param_shift.md 를 notes/lit_review.md 새 절 "phys_param_shift (실험 011 준비, 2026-11-10)" 로 종합했다(기존 천 크기 절은 변경 없음). Thorpe 2605.30542 확인 수준이 분석가마다 다름(prior 본문 / stats 초록 / skeptic 검색 결과), 정량 근거 없음. 의견 갈림은 합치지 않고 병기.
- notes/hypotheses.md 에 후보 K(전제 점검 P0), L(1단계 폐루프 ΔCD, 학습 없음), M(2단계 θ-일치/H=3 이중 차이, 재학습)을 미확정으로 추가. 실험 실행 없음, 새 수치 없음, 가설 확정 아님(사람 선택 대기).

## 2026-11-10 / 009_positive_control_depth / Colab 본 실행 완료, 결과 복사 (결과 기록, 해석 전)
- 실행: 사용자 Colab NVIDIA L4, 코드 4728e83 (results.json `code_version.git_status_dirty` true, 무엇이 dirty 였는지 미확인), `pilot: true` 그대로. attempts intervene 0, aggregate 0. 결과를 Drive exp009_work 에서 experiments/009_positive_control_depth/{results.json, results/, results/colab/} 로 사용자가 복사(Windows Zone.Identifier 부속 파일은 삭제).
- 결과(results.json): 블록 1-6 모두 `verdict.status` criterion_met, 학습 seed 3/3 검출, `m_star_by_train_seed` 는 모든 블록에서 m_int 와 같음. 보조 A, B 모두 3/3 관측됨(m_int+1 이내). `baseline_vs_004.max_abs_r2_diff` 전부 0.0. missing_units 없음. diagnostics: 소거 후 판독 방향 std 비 약 2e-7~4e-7.
- 보조 관측(`aux_recovery_r2_minus_r2_at_m_int`, 블록 1): 소거 블록 다음 블록에서 R² 가 train +0.719, interp +0.219, extrap +0.785 회복(seed 평균값 기준인지 키 정의는 리뷰에서 확인). seed 0 곡선: 소거 블록 R² 약 0, 바로 다음 블록 train 0.76~0.82.
- 해석: 하지 않음. /review-experiment 로 넘김.

## 2026-11-10 / 009_positive_control_depth / 리뷰 3건 완료, 보고서 작성 (reporter)
- 변경점: notes/reviews/009_prior.md, 009_stats.md, 009_skeptic.md 종합. reports/009_positive_control_depth.md 작성(새 측정 없음, 코드와 실험 파일 수정 없음). README 는 낡은 상태 문구가 있어 결과 근거로 인용하지 않음.
- 요약: 블록 1-6 모두 criterion_met, 학습 seed 3/3, m* = m_int (stats 독립 재현 18/18). 소거 하락 최소 0.489(interp), 임계 0.2 의 2.4배 이상. 일치: 계산 정확, 효과가 완전 선형 소거 한 점이라 부분/비선형 소실 민감도와 004 의 특이성(random-init 평평)은 미검증, "사용"이 아닌 선형 판독 가능성, 004 refuted 를 강화/일반화해 쓰면 안 됨, 회복 경로 구분 불가, pilot/dirty 정리 필요. 갈림: 통과의 정보량(prior 구조적 맹검 아님 / stats 민감도 상한 없이 통과 / skeptic 구성상 거의 보장된 배관 점검), std 비 진단 해석, 회복 해석(prior 잔차/문헌 후보 / stats 분모 효과, 해석 안 함 / skeptic 선형 투영만 지워졌을 가능성), "검출력 있음" 라벨.
- 정정: 위 "Colab 본 실행 완료" 항목의 aux_recovery 는 stats 가 정의를 확인했다 = 학습 seed 별 (R²(d) - R²(m_int)) 의 3개 seed 평균, 기준선 미차감, 재계산 최대 차 0 (원문은 수정하지 않음). README 낡은 문구, hypotheses.md 009 제목 미갱신, 실행 시간 추정(1.8-3.3h)과 실제(intervene 약 50분)도 보고서 6절에 표시.
- 사람 결정 3건은 보고서 8절(결과 인용 범위와 004 refuted 표기, pilot/dirty 처리와 정정 반영, skeptic 추가 실험 3종과 006 F, 010 GPU 승인).

## 2026-11-10 / 010_source_separation_ib / Colab 노트북 작성 (코드, 미실행) (experimenter)
- 근거: 사용자 요청 "010 코랩 노트북 만들어줘". 010 가설은 초안(notes/hypotheses.md "010" 절, 수정하지 않음). Delta(0.05), 과제 시드([2000, 2001, 2002]), GPU 실행 승인은 사용자 결정 대기이며 노트북은 config.yaml 을 덮어쓰지 않는다.
- 변경점: (1) experiments/010_source_separation_ib/colab/build_notebook.py -> exp010_colab.ipynb (git clone + REPO_REF checkout, HEAD 를 exp010_work/code_version.json 에 기록, 승인 게이트 APPROVED_REGEN_010 / APPROVED_PILOT_010 / APPROVED_MAIN_010 기본 False, 폴더 분리 exp010_work, /content/mylab010, /content/venv010). (2) 캐시 4개(004 tokens_k12, rand_k12; 005 feat_pred_out6, feat_pred_out6_rand)가 Drive 에 없어 수정 없는 004 `enc_cache` 와 005 `feat` 를 부르는 재생성 셀(R) 추가: 결과는 Drive exp010_work/cache004, cache005 에 보관, 원래 로그와 설정 대조. (3) 010 코드: results.json 에 code_version, `heads` 사전 점검(종료코드 4). 변경은 CHANGES.md. 004/005 파일 수정 없음.
- 검증(CPU, lab07): `python run.py selftest` PASS 37 FAIL 0 SKIP 0 (이전 19). 노트북 JSON 유효, 코드 셀 23개 ast 통과. 임시 복사본에서 노트북 셀 A6, B2 와 run010 (check/heads/report --dry-run, selftest), run_regen 004/005 --dry-run, R1 사전 점검(체크포인트 없음으로 의도한 중단) 실행 확인. 캐시 없이 `heads` 실행 시 종료코드 4 확인. 실제 predictor/GPU 경로는 확인하지 못함.
- 알려진 사실: 원래 실행 시간 enc_cache 177 s, feat 137 s (004/results/colab/timing_main.json, Colab L4). 본 heads 약 3-3.5 시간은 README 의 추정(실측 없음). 005 config.yaml 의 현재 sha256 은 005/results.json 의 값과 다르다(원인 미확인).
- 결과 수치 없음, 해석 없음. GPU/Colab/git commit/push 하지 않음. 노트북 반영에는 사용자의 commit/push 가 필요.

## 2026-11-10 / 006_size_readout_reanalysis / Colab 본 실행 완료, 결과 복사 (결과 기록, 해석 전)
- 실행: 사용자 Colab NVIDIA L4, 코드 01489ad (results.json `code_version.git_status_dirty` true, 무엇이 dirty 였는지 미확인). 첫 extract 시도(10:27 UTC)는 config `extract.smoke.run` 의 `exp002_` 접두사 누락으로 3/3 실패 후 멈춤 -> 01489ad 로 수정(이름 사전 점검 추가) 후 재실행. 이후 extract(6 run, 10:35-11:03), pool, labels, transfer, repro, analyze_a-f, aggregate(11:19), figures 모두 1회 시도로 완료. analyze_a 는 transfer 전후 두 번 실행(각 1회 시도), 두 번째가 part 를 덮어씀. aggregate: parts 7개 모두 있음, missing 없음.
- 결과 복사: 사용자가 Drive exp006_work/results 를 zip 으로 받아 옮김 -> results/ 로 평탄화, results.json 을 실험 폴더 최상위에도 둠(sha256 a92d11a8...). Zone.Identifier, zip 삭제(zip 내용과 동일 확인). Drive exp006_work/figures(그림 7장)는 아직 저장소에 없음.
- 재현(results.json `reproduction`): 002 대비 rollout R² 최대 |차| 0.000146(144값), 인코더 probe 최대 |차| 5.8e-15.
- 결과(results.json `*.seed_summary`, role unseen, 학습 seed 3개 평균, step 1/6/12):
  - 인코더 천장 R²(E): 0.894 / 0.895 / 0.820 (두 조건 같음). persistence(B): 0.894 / 0.894 / 0.894.
  - (a) single_ind: 전이 probe open-loop R² 0.686 / 0.163 / 0.096; 재학습 probe open-loop(C) 0.918 / 0.516 / 0.217; teacher-forced 전이(F) 0.686 / 0.606 / 0.582; teacher-forced 재학습(F) 0.918 / 0.924 / 0.795. 레벨 평균 기울기(F 전이) open-loop 0.454 / 0.094 / 0.065, teacher-forced 0.454 / 0.383 / 0.374.
  - (b) multi_60_ind_160: 전이 open-loop 0.857 / 0.730 / 0.518; 재학습 open-loop 0.913 / 0.846 / 0.613; teacher-forced 전이 0.857 / 0.858 / 0.788; teacher-forced 재학습 0.913 / 0.913 / 0.805. 기울기(F 전이) open-loop 0.705 / 0.594 / 0.451, teacher-forced 0.705 / 0.744 / 0.661.
  - 학습 안 한 predictor(B, 두 변형): R² 약 -23 (step 1), 약 -55 ~ -57 (step 6, 12).
  - D(크기 무관 속성)는 속성별 값이 많아 여기 옮기지 않음(results.json `D`).
- 해석: 하지 않음. /review-experiment 로 넘김.

## 2026-11-10 / 012_erasure_residual_info / 코드와 Colab 노트북 작성 (코드, 미실행) (experimenter)
- 근거: notes/hypotheses.md "012 소거 후 잔여 정보 진단" 절과 확정 기록(2026-11-10), 실험 README/config.yaml(사용자 결정, 값 변경 없음). GPU 실행은 사용자가 아직 승인하지 않았다.
- 변경점: experiments/012_erasure_residual_info/ 에 `run.py`(check | measure | aggregate | selftest, `--dry-run`), `src/exp012/{base,measure,verdict,stages,selftest}.py`, `colab/build_notebook.py` -> `colab/exp012_colab.ipynb`, `CHANGES.md`, README 실행 방법/Colab 절 추가. 009 의 `exp009.erase`(fit_eraser, forward_hidden, pooled_hidden)와 004/002 모듈은 import 만 했고 009/004/002 파일은 수정하지 않았다. 시작 시 config 의 intervention 값이 009 config 와 같은지, attentive 값이 002 config 와 같은지 검사한다.
- 구현 사항: 단위 21개(기준선 3 + 소거 18), 깊이 m_int(판정)와 m_int+1(보조, 블록 6 은 "해당 없음"), 측정 5종(a 로지스틱, b MLP, b attentive, c 행동 좌표 ridge, d linear), probe 는 방향 적합에 쓰지 않은 train episode 에서만 학습하고 test 에서 평가(assert + selftest). 판정은 config success 값 그대로(0.5333333333, 0.2, 0.2, 2/3 seed), 값이 없으면 not_evaluable, `interpretation` null. part 파일 재개, 시도 최대 3회(attempts.json), 사전 점검 실패는 시도 소비 없이 종료코드 4(체크포인트 폴더 `exp002_` 접두사 구조, Q1 캐시, metadata.pt, config 일치). results.json 에 code_version, config_sha256, environment, `pilot`/`pilot_reasons`(config 플래그, 결과 폴더, CLI 덮어쓰기에서 계산; 파일럿은 `--results-dir` 분리).
- config 에 없어서 실험자가 정한 것(README 에 기록, 사람 확인 필요): (b), (c) 의 판정 split 을 test 전체 합산 `all` 로 두고 split 별 판정도 저장, 로지스틱 C 격자/선택 기준/솔버, window `late`(009 primary).
- 검증(CPU, lab07, 합성/toy): `python run.py selftest` PASS 82 FAIL 0 SKIP 0. `python run.py check` 는 이 머신에 체크포인트/캐시/metadata.pt 가 없어 종료코드 1 과 7개 문제 목록을 출력(의도한 동작, config 일치 검사 29개는 모두 ok). `measure --dry-run`, `aggregate --dry-run` 종료코드 0(measure 는 사전 점검 실패를 기록하고 계속). 비 dry-run `measure` 는 체크포인트 없음으로 종료코드 4, attempts.json 미생성(selftest 가 subprocess 로 확인). 노트북: JSON 유효, 25셀(code 18, markdown 7), 코드 셀 ast 통과. 실제 predictor, GPU, Colab, 실제 체크포인트 경로는 확인하지 못했다.
- 비용 추정(실측 없음): 약 2 시간(범위 1.5-3 시간, L4). 근거: 009 intervene 3005.9 s(009 timing_main.json) + 004 enc_probe 셀당 약 57-68 s 로 환산한 attentive 상한 약 52 분 + MLP/로지스틱 미측정. 임시 디스크 최대 약 13 GB(추정).
- 결과 수치 없음, 해석 없음. GPU/Colab/git commit/push 하지 않음. 노트북 반영에는 사용자의 commit/push 가 필요.

## 2026-11-10 / 006_size_readout_reanalysis / 리뷰 3건 완료, 보고서 작성 (reporter)
- 변경점: notes/reviews/006_prior.md, 006_stats.md, 006_skeptic.md 종합. reports/006_size_readout_reanalysis.md 작성(새 측정 없음, 코드와 실험 파일 수정 없음). README 는 실행 후 갱신되지 않아 결과 근거로 인용하지 않음. 사후 탐색이라 판정 없음.
- 요약: 일치 = 수치 재현(rollout R² 최대 차 1.46e-4), TF > open-loop 방향은 시드 운이 아님, untrained 전이 R²(-23 ~ -55)는 하한 불가, TF 는 복사만으로도 높을 수 있음, seed 3개라 정밀 수치 불안정, dirty/그림/로그 부재 정리 전 확정 금지. 갈림 = TF 대 OL 차이의 해석(prior 되먹임 누적과 합치(추정) / stats 누적 효과 패턴이나 원인 주장은 약하게 / skeptic 설계가 분리 못 함, persistence 0.894 가 TF 보다 높음, proprio 되먹임 교란), (a) 손실 원인과 in-sample probe 학습 행, 정보 소실 대 판독기 전이 실패, D 의 의미, dirty 의 의미(prior 원인 미확인 / skeptic 구조적으로 항상 true).
- 사람 결정 3건은 보고서 8절(인용 범위, dirty/재현/기록·그림 반입 처리, 후속 실험 사전 등록과 GPU 승인).

## 2026-11-11 / 010_source_separation_ib / Colab 본 실행 완료, 결과 복사 (결과 기록, 해석 전)
- 실행(2026-11-10, 사용자 Colab NVIDIA L4, 코드 d6b0366, results.json `code_version.git_status_dirty` true, 무엇이 dirty 였는지 미확인): R2 004 `enc_cache` 재생성 188.7 s, R3 005 `feat` 재생성 134.5 s, R4 `cache_record.json` `plan_lines_equal_to_original_logs` true(4개 파일 [1800, 8, 196, 384] float16, sha256 기록). 파일럿 heads(과제 시드 2000, head 시드 0, 3 과제) 30.1 s. 본 heads 11568.2 s(105 단위, 과제 시드 [2000, 2001, 2002] x head 시드 [0..4]), report 16.5 s(4200 ib 행). attempts heads 0, report 0. 본 결과의 `pilot` 은 true 로 남음(로그 `pilot=True`; 사용자 확인 2026-11-11: config `pilot: true` 상태 그대로 본 실행을 진행함).
- 결과 복사: Claude 가 Drive `exp010_work` 에서 받음(json/로그는 Drive 다운로드 API, 크기 일치 확인; predictions 105개는 동기화된 G: 드라이브에서 복사). `results/` 전체가 Drive `exp010_work/results` 와 sha256 동일. results.json 은 실험 폴더 최상위에도 둠. Colab 기록은 `results/colab/`, 로그는 `logs/colab_20261110/`(재생성 로그는 `regen/`). 캐시 4개(각 2.17 GB), results_pilot, regen/results_00{4,5} 는 받지 않음.
- 결과(results.json `analysis.H_f_tost`, d = D-IB_area= - D-IB_area≠, Δ 0.05, 단위 과제 시드 3, df 2): enc_k12 ours -0.088 [-0.108, -0.068] refuted, enc_k12 random -0.302 [-0.320, -0.285] refuted, pred_out6 ours -0.100 [-0.138, -0.062] refuted, pred_out6 random -0.090 [-0.118, -0.063] refuted. 표현별 점수(pair group all, 과제 시드 평균) R-IB / D-IB: enc ours 0.716 / 1.034, enc random 0.701 / 0.881, pred ours 0.750 / 1.019, pred random 0.717 / 1.035. 표현 간 D-IB 차이(all): enc ours-enc random +0.154 refuted, enc ours-pred ours +0.015 supported, enc ours-pred random -0.001 supported, enc random-pred ours -0.138 refuted, enc random-pred random -0.155 refuted, pred ours-pred random -0.016 supported. R-IB 차이는 enc random-pred ours(-0.048) 만 inconclusive, 나머지 supported. ood_any 도 같은 판정. 전체는 `analysis.pairwise_differences`.
- 참고(대조만, 해석 아님): 같은 과제 시드 2000 의 pred_out6 ours |d| 는 005 0.0872, 010 0.0887.
- 해석: 하지 않음. /review-experiment 로 넘김.

## 2026-11-11 / 010_source_separation_ib / 리뷰 3건 완료, 보고서 작성 (reporter)
- 변경점: notes/reviews/010_prior.md, 010_stats.md, 010_skeptic.md 종합. reports/010_source_separation_ib.md 작성(새 측정 없음, 코드와 실험 파일 수정 없음). README, config.yaml 2행, hypotheses.md 010 제목/395행은 실행 후 갱신되지 않은 문구라 결과 근거로 인용하지 않음. 사용자 확인(2026-11-11): 본 실행은 config `pilot: true` 그대로 진행.
- 요약: H-f TOST 4개 모두 refuted(Δ 0.05, df 2), pred_out6/random 은 enc_k12/ours 와 R-IB -0.0014, D-IB -0.0008 차로 사실상 같고 인코더 random-init 은 D-IB -0.154. 일치 = 계산 정확(stats 독립 재현 최대 차 0), "원인은 인코더"/"predictor 가 크기를 못 배웠다" 주장 불가, random predictor 가 고정 인코더 입력을 통과시킬 가능성(추정, 직접 측정 없음), H-f refuted 는 면적 휴리스틱 증거 아님(귀무값 0 아님: 선형 oracle -0.158, 면적 head -0.166, 무정보 +0.884), 005 supported 와 010 refuted 는 허용폭 규칙 차이, pairwise supported 는 "차이 없음" 아닌 "Δ 안"(pred ours-random R-IB +0.032, CI 0 제외), D-IB 포화, 단위 3 + 학습/random-init 시드/평가 입력 고정, 28건 미보정, pilot/dirty 정리 필요.
- 갈림: 원인 위치 서술 강도(prior 는 predictor 대조 설계 쪽으로 읽힌다고 추정 / stats 는 인코더 단계 D-IB 차이가 predictor 출력에서 사라진 형태로도 읽되 무게 낮음 / skeptic 은 분리 불가·사후 해석), H-f refuted 의 의미(prior 입력 연속성 교란 / stats Δ 의존과 낮은 검정력 / skeptic 귀무값 0 아님), 작은 predictor 효과의 의미(stats Bonferroni 에서 소실, skeptic ind 그룹 사후 관측), Δ 정당성(skeptic 은 005 를 본 뒤 정했다고 지적), dirty 원인(skeptic 은 untracked 로그 추정), 고정 인코더 확인(skeptic 코드 인용 / prior 미확인).
- 사람 결정 3건은 보고서 8절(pilot/dirty 와 결과 지위·인용 범위, 갈린 해석 처리와 낡은 문구·GPU 승인 기록 보완, CPU 입력-출력 유사도 확인 우선 여부와 인스턴스 변동 포함 2x2 및 시드 증가 승인).

## 2026-11-11 / 013_size_use_erasure / 코드와 Colab 노트북 작성 (코드, 미실행) (experimenter)
- 근거: notes/hypotheses.md "013 크기 정보의 사용" 절과 확정 기록 2개(2026-11-11), 실험 config.yaml(사용자 확정, 값 변경 없음, `pilot: true` 유지). GPU 실행은 사용자가 아직 승인하지 않았다. git commit/push 안 함.
- 변경점: experiments/013_size_use_erasure/ 에 `run.py`(check | gate | fit | measure | readout | aggregate | selftest, 모두 `--dry-run`), `src/exp013/{base,lib,core,stages,selftest}.py`, `colab/build_notebook.py` -> `colab/exp013_colab.ipynb`, `CHANGES.md`, README 갱신. 009(`exp009.erase/stages/curves`), 004(`exp004.deep.random_init_predictor`/`stages`), 002 모듈은 import 만 했고 해당 파일은 수정하지 않았다.
- 구현 사항: 0단계 관문(레벨별 ridge, 6 방향 쌍 비 ≥ 1.1 이 4개 이상, 결과 `results/stage0.json`; 미통과/없음/낡음이면 `measure`/`readout` 이 종료코드 5 로 거부하고 시도 소비 없음, `--override-gate` 는 기록되고 pilot: true). 1단계: 단위 6개(2 조건 x 학습 seed 3) x 900 test episode x 12 전이 x (소거 설정 43 x 학습된/random-init predictor 2). 소거는 predictor 입력 z 부분(384, 모든 패치, 위치 임베딩 전)에 변위를 더함. 소거기 2종(스칼라 LEACE = 009 fit_eraser, 레벨 평균 맞추기)과 토큰별 변위 norm 을 맞춘 무작위 방향 20개. 지표 total / motion / persist(persistence 정규화가 주 지표), Δ_use, 레벨별 층화 episode bootstrap 2000(seed 14000, 90% CI), 판정 규칙은 확정 기록 그대로, 2단계 상관·기울기, 소거 확인 R²(블록 0..6). results.json 에 config_sha256, code_version, environment, pilot/pilot_reasons, `interpretation: null`. 시도 최대 3회(attempts.json).
- config/hypotheses 에 없어서 실험자가 정한 것(사람 확인 필요, 전부 CHANGES.md): 움직임 오차 = ((예측 − 소거된 입력) − 실제 Δz)², level_mean_match 의 전체 평균 = 9개 레벨 평균의 동일 가중 평균과 적합 분할 방식, LEACE 적합 = 인코더 latent 패치 평균(12 입력 프레임), level_mean_match 무작위 대조의 부호, 판정 (2)(3) 을 학습 seed 평균으로 구현, bootstrap 층화, 소거 확인 세부, 캐시 환경변수 `EXP013_CACHE`.
- 검증(CPU, lab07, 합성/toy): `python run.py selftest` PASS 99 FAIL 0 SKIP 0 (`experiments/013_size_use_erasure/logs/selftest_20261111-175031.log`). 판정 경계(2/3 seed, CI 하한 0, 10% 경계, b>a, gap ≤ 0, 누락/NaN), 변위 norm 일치(LEACE·레벨 평균, 20 방향), 적합/평가 분리(poison), 관문 통과/미통과 합성 데이터와 run.py 거부(종료코드 5, attempts.json 없음), 지표 정의를 독립 numpy 계산과 대조, 심어 둔 크기 사용 세계에서 판정 criterion_met / 사용 없음에서 criterion_not_met, toy 세계 모델에서 소거 입력 추출이 009 extract_hidden 과 일치, 소거 후 판독 R² 하락. `check`/`--dry-run` 은 이 머신에 체크포인트/캐시가 없어 사전 점검 실패 목록을 출력(config 일치 17개는 모두 ok). 실제 predictor, GPU, Colab, 실제 체크포인트 경로는 확인하지 못했다. 노트북은 JSON 생성(28셀)과 코드 셀 ast.parse 만 확인.
- 비용 추정(실측 없음): measure 약 1~1.5 시간(predictor 깊이 6, dim 404, mlp 2048 에서 샘플당 약 9 GFLOP 로 계산, L4 유효 8~12 TFLOPs 가정), readout 약 1.5~2 시간(009 호출당 25~35 s 로 환산), 합계 약 2.5~3.5 GPU 시간(추정). 임시 디스크 최대 약 16 GB(추정).
- 결과 수치 없음, 해석 없음. 노트북 반영에는 사용자의 commit/push 가 필요.

## 2026-11-11 / 012_erasure_residual_info / Colab 본 실행 완료, 결과 복사 (결과 기록, 해석 전)
- 실행(2026-11-11, 사용자 Colab NVIDIA L4, 코드 9097de1, results.json `code_version.git_status_dirty` true, 무엇이 dirty 였는지 미확인): check 2.1 s, selftest 23.1 s, measure 4137.3 s, aggregate 3.5 s (`results/colab/timing_main.json`). `missing_units` 없음, m_int 1..6, 학습 seed 0,1,2, probe seed 0..4 (덮어쓰기 없음). 결과의 `pilot` 은 true 로 남음(`pilot_reasons`: "config.yaml pilot flag is true"; 내용은 본 실행 전체).
- 결과 복사: Claude 가 Drive `exp012_work` 에서 Drive 다운로드 API 로 받음. results.json 은 실험 폴더 최상위와 `results/colab/` 에 둠(sha256 1f950fe9...). `code_version.json`, `timing_main.json` 은 `results/colab/`. part 파일, Drive 로그, results_pilot 은 받지 않음.
- 결과(판정 깊이 m_int, window late, 강도 1.0, 기준 2/3 seed): 모든 블록에서 (a) criterion_not_met(학습 seed 별 정확도 블록 1 0.455/0.457/0.448 … 블록 6 seed 평균 0.507), (b) criterion_met 3/3(블록 1 seed 0 MLP 0.741, attentive 0.715, split all), (c) 블록 1, 2 criterion_not_met, 블록 3-6 criterion_met(블록 4 는 2/3, 나머지 3/3). overall 은 블록 1, 2 = b, 블록 3-6 = b, c.
  - seed 평균(강도 0 -> 1, split all): MLP 약 0.84 -> 0.74-0.77, attentive 약 0.72-0.73 -> 0.71-0.72, (d) linear 약 0.83-0.84 -> 0.03-0.04. (c) 는 강도 0 과 1 이 같고 블록 1..6 에서 0.139, 0.218, 0.257, 0.267, 0.325, 0.554. split 별 판정은 `verdict_by_split_b_c`((c) 는 split train 에서 블록 6 만 met, interp 는 모두 not_met).
  - 보조(m_int+1, 판정 아님, split train, 블록 1-5 의 학습 seed 평균): linear R² 0.704-0.814(seed 별 0.667-0.829), (a) 정확도 0.776-0.849(seed 별 0.734-0.865).
  - 진단: 방향 적합 episode 450, 소거 후 판독 std 비 2.15e-7-4.68e-7(18 단위 x probe-train/test 전체; 2026-11-11 정정, 처음 적은 2.4e-7-3.1e-7 은 일부만 본 값), (d) 강도 0 의 009 대비 차이 -0.051 ~ +0.001 (`d_reproduction_vs_009_at_m_int`).
- 해석: 하지 않음. /review-experiment 로 넘김.

## 2026-11-11 / 012_erasure_residual_info / 리뷰 3건 완료, 보고서 작성 (reporter)
- 변경점: notes/reviews/012_prior.md, 012_stats.md, 012_skeptic.md 종합. reports/012_erasure_residual_info.md 작성(새 측정 없음, 코드와 실험 파일 수정 없음). README 3행, config.yaml 2행은 실행 후 갱신되지 않은 문구라 결과 근거로 인용하지 않음. results.json 은 `pilot: true`, `git_status_dirty: true` 상태 그대로 인용(표기 정리는 사람 결정).
- 요약: 판정 (a) 전 블록 criterion_not_met(0/3), (b) 전 블록 criterion_met(3/3; MLP 0.735-0.775, attentive 0.694-0.732, 소거 후 linear 0.02-0.06), (c) 블록 1, 2 not_met, 블록 3-6 met. 일치 = 판정표 계산 정확(stats 18개 판정 원값 재현, skeptic 버그/누수 없음), (c) 는 강도 0 과 1 의 값이 같아 소거 후 잔여 정보의 증거 아님, (b) 가 가장 견고, (a) 는 임계 미달이지만 우연(0.333) 이상이고 early window 에서는 0.72-0.81, (c) 의 all 판정은 extrap 에 의존(train 에서는 블록 6 만 met, interp 는 전부 음수), "읽을 수 있음" 은 "다음 블록이 사용함" 이 아님, 학습 seed 3개, pilot/dirty 정리 필요.
- 갈림: 009 회복 해석(prior 는 기존 비선형 정보의 선형화 가능성이 높아졌다고 추정 / stats 는 회복 경로를 말할 수 없음 / skeptic 은 소거되지 않은 행동 좌표 20차원에 다시 써 넣는 대안, 단 블록 1 과는 맞지 않음), attentive 무변화의 원인(별도 채널·판독기 한계·공간 인코딩, 모두 추정), (c) 의 깊이 추세 의미, (c) 를 판정 항목으로 둘지 기준선 속성으로 둘지, dirty 원인(skeptic 은 untracked 추정), 013 에의 함의(prior 만 제안). 보고서 정정 표시: 소거 후 판독 std 비 범위(stats/log 2.4e-7-3.1e-7 대 results.json 직접 확인 2.15e-7-4.68e-7), m_int+1 보조 범위 문서 간 차이.
- 사람 결정 3건은 보고서 8절(pilot/dirty 와 결과 지위, (c) 와 (a) 판정 라벨 서술 방식, 낡은 문구·GPU 승인 기록 보완 / 009 회복 해석과 attentive 무변화 설명의 처리 / window·split 강건성 재집계를 먼저 할지, 후속 대조 실험(404차원 소거, 음성 대조, random-init predictor, 다차원 소거)과 GPU 승인, 013 설계·해석에의 반영).

## 2026-11-11 / 014_predictor_passthrough / CPU main run complete (results recorded, not interpreted)
- Change: new experiment 014 (hypotheses.md "014 Predictor pass-through check", thresholds CKA ≥ 0.9 and CV R² ≥ 0.9 and the 0.10/q95 invalid rule confirmed by the user before results). Code by experimenter (commit 01d9b89). Caches downloaded by Claude from the user's Drive via rclone (rclone check: 0 differences). Run locally, conda lab05, 2001 s, first attempt; git_status_dirty true (uncommitted run files).
- Result (results.json; H-pass pair enc_k12 ours → pred_out6 random): input_frame (n=900) CKA 0.9990 [0.9990, 0.9991], R² 0.8295 [0.8256, 0.8333] → criterion_not_met (R² below 0.9), not invalid. predicted_frame (n=683; t=3, 11 have no cached t+1) CKA 0.9012 [0.8970, 0.9113], R² 0.4902 [0.4771, 0.5036] → criterion_not_met. Shuffled-null CKA means 0.012–0.026.
- Other: pred_out6 ours vs enc_k12 ours: input_frame CKA 0.9223, R² 0.7187; predicted_frame CKA 0.9778, R² 0.8297.
- Caveat recorded by experimenter: ridge alpha chose the grid maximum (1000) in nearly all folds, so R² may be underestimated; the grid was not changed. One training seed, one random-init seed.
- Interpretation: not done. Goes to /review-experiment.

## 2026-11-11 / 013_size_use_erasure / Colab 본 실행 완료, 결과 복사 (결과 기록, 해석 전)
- 실행(2026-11-11, 사용자 Colab NVIDIA L4, 코드 5d6b165, results.json `code_version.git_status_dirty` true, 무엇이 dirty 였는지 미확인): check 2.1 s, selftest 34.9 s, gate 58.7 s, fit 12.7 s, measure 12626.6 s, readout 2802.0 s, aggregate 9.4 s (`results/colab/timing_main.json`). attempts 모두 0, `missing_units` 없음, gate overridden false. 결과의 `pilot` 은 true 로 남음(`pilot_reasons`: "config.yaml pilot flag is true"; 내용은 2 조건 x 학습 seed 3 전체). 파일럿은 별도 폴더 `results_pilot` 에 있고 받지 않음.
- 결과 복사: Claude 가 Drive `exp013_work` 에서 Drive 다운로드 API 로 받음. results.json 은 실험 폴더 최상위와 `results/colab/` 에 둠(sha256 73126508...). `code_version.json`, `timing_main.json`, `attempts.json` 은 `results/colab/`. part 파일(unit/readout json, npz), Drive 로그, fit.json, stage0.json(내용은 results.json `gate`/`fit` 에 있음)은 따로 받지 않음.
- 결과:
  - 0단계 관문: 통과, 6쌍 중 5쌍 비 ≥ 1.1 (a060->ind 1.188, a060->a160 1.459, ind->a060 1.039 미통과, ind->a160 1.140, a160->a060 1.272, a160->ind 1.133).
  - 판정(학습된 predictor, 학습 레벨 test episode, motion/persistence, (b) multi_60_ind_160): leace_scalar criterion_not_met (Δ_use seed 0/1/2 = -0.179/-0.140/-0.126, 90% CI 모두 0 미만, 평균 -0.148, 10% 기준 0.0566, (a) 평균 -0.144). level_mean_match criterion_not_met (조건 1 충족 3/3: Δ_use 0.023 [0.021, 0.024], 0.017 [0.015, 0.018], 0.019 [0.018, 0.020]; 조건 2 미충족: 평균 0.0196 < 0.0566; 조건 3 충족: b 0.0196 > a -0.0254).
  - motion/persistence 학습 seed 평균(split train, 학습된 predictor): (b) 소거 없음 0.434, leace 크기 1.548 / 무작위 평균 1.697, level_mean 크기 0.541 / 무작위 평균 0.521; (a) 소거 없음 0.527, leace 1.612 / 1.756, level_mean 0.584 / 0.609. 토큰별 변위 norm 일치(예: (b) seed 0 leace 크기 14.659, 무작위 14.659).
  - random-init predictor 참고값(`random_init_delta_use_reference`): leace 약 -0.68, level_mean 약 -0.18, 두 조건 거의 같음. random-init 의 소거 없음 motion/persistence 약 5.74.
  - 소거 확인 linear R²(split train, 학습 seed 평균, 블록 0..6): 소거 없음 약 0.83-0.86; leace 블록 0 -0.07, 블록 1 0.68((a)) / 0.72((b)), 블록 6 0.81 / 0.83; level_mean 블록 0 -0.08, 블록 1 0.72 / 0.68, 블록 6 0.83 / 0.87. 전체는 `erasure_check_readout_r2`.
- 해석: 하지 않음. /review-experiment 로 넘김.

## 2026-11-11 / 013_size_use_erasure / 리뷰 3건 완료, 보고서 작성 (reporter)
- 변경점: notes/reviews/013_prior.md, 013_stats.md, 013_skeptic.md 종합. reports/013_size_use_erasure.md 작성(새 측정 없음, 코드와 실험 파일 수정 없음). README 3행, config.yaml 2행은 실행 후 갱신되지 않은 문구라 결과 근거로 인용하지 않음. results.json 은 `pilot: true`, `git_status_dirty: true` 상태 그대로 인용(표기 정리는 사람 결정). cloth 데이터 proprio 가 더미 0(`acwm_phys_dset.py` get_frames, proprio_dim = 1)임은 리포터가 코드를 열어 확인해 인용.
- 요약: 판정 두 소거 모두 criterion_not_met(leace (b) Δ_use -0.179/-0.140/-0.126; level_mean_match +0.0228/+0.0169/+0.0190, 평균 0.0196 < 문턱 0.0566, 조건 1·3 충족). 일치 = 판정 계산 정확(stats 재계산, skeptic 버그/누수 없음), 소거가 블록 1 에서 선형 판독 R² 회복(블록 0 약 -0.07 에서 0.64-0.77), random-init 귀무가 0 이 아님(LEACE 약 -0.68, level_mean 약 -0.18; 사전 예상은 약 0), 지표를 total 로 바꾸면 부호/결론이 달라짐, 0단계 관문(5/6, 비 1.04-1.46)은 약함, 학습 seed 3개, pilot/dirty 정리 필요. 지표 A(total) 판정(두 방식 3항 충족)은 stats 의 사후 재계산이며 확정 주장 아님.
- 갈림: motion 음수와 total 양수의 의미 및 어느 지표를 믿을지(prior 탐색·단정 금지 / stats 통계로 못 정함 / skeptic 두 지표 모두 통과율 산물이며 B 수식의 사전 확인 기록을 찾지 못함), level_mean_match 의 작은 양수(prior 방향만 가설과 같음 / stats 일관되나 gap 3.5% / skeptic 데이터 다양체 위 대 밖 차이로도 설명), (b) > (a) 의 의미((a) 에 OoD 가 섞인 교란), random-init 활용(해석 지침 대 사후 귀무 변경 금지), 다음 실험 우선순위.
- 사람 결정 3건은 보고서 8절(결과 지위 pilot/dirty 와 B 수식 사전 확인 여부 / 주 지표 선택 motion 대 total, 사후임을 명시 / 후속: part npz CPU 재분석, 블록별 유지 소거, 크기 무관 데이터 방향 대조, oracle 크기 조건화와 GPU 승인).

## 2026-11-12 / 015_size_interchange / 코드 작성 완료, 실행 안 함 (experimenter)
- 변경점: experiments/015_size_interchange/ 에 run.py, src/exp015/{base,lib,core,stages,selftest}.py, colab/{build_notebook.py,exp015_colab.ipynb}, README.md, CHANGES.md 작성. config.yaml 은 사용자 확정값(2026-11-12) 그대로, `pilot: true` 유지. 013/009/004/002 코드는 import 만 하고 수정하지 않음. 커밋/푸시 안 함.
- 단계: check, fit(CPU: 레벨 평균, d, 관문, 가짜 교체 shift), measure(GPU, 미실행), aggregate(CPU), selftest(CPU). 모든 단계 `--dry-run` 지원. 승인 플래그 `APPROVED_PILOT_015`/`APPROVED_MAIN_015` 기본 False.
- 확인한 것: CPU selftest(합성 데이터 + toy 모델, `~/miniconda3/envs/lab07/bin/python run.py selftest`) 73개 통과, 실패 0, 로그 experiments/015_size_interchange/logs/selftest_*.log. 판정 규칙 경계값, 레벨 평균 = 013 규칙, 관문, 가짜 교체 재현성, moved 수식 vs 독립 numpy, 복사 predictor moved = 0, 편집 위치(z 부분만, 행동 좌표 불변), 계획된 oracle 에서 실제 교체 moved ≈ 1 / 가짜 ≈ 0, 합성 단위로 aggregate 끝까지(검출, 미검출, (b) = (a), 부분 관문, 관문 0쌍, 단위 누락). selftest 의 숫자는 결과가 아님.
- 비용 추정(추정, 실측 없음): measure 약 1.7시간(범위 1.5~2.5), 013 실측 12627 s 에 순전파 수 비율 0.49 를 적용. fit/aggregate 는 CPU 수 초~수 분.
- 사람 확인 필요 항목은 experiments/015_size_interchange/CHANGES.md (관문 분할 1회 사용, 가짜 교체의 크기 미조정과 목표 간 공유, 무작위 방향의 패치 공통 방향, 판정 조건 4 의 점추정 사용, 관문 0쌍일 때 measure 를 막지 않음). 가짜 교체 shift 가 실제 shift 보다 작을 가능성은 한계로 README/CHANGES 에 기록, fit.json 에 비율 기록.
- 해석: 없음 (결과 없음). 미검증: 실제 체크포인트·Colab 환경.

## 2026-11-16 / size_explicit / 설계 문서 작성 (실행 없음) (메인 세션)
- 변경점: notes/specs/size_explicit_design.md 신규(후보 S1-S5). notes/hypotheses.md 끝에 `## 후보 (size_explicit, 미확정, 사람 선택 대기)` 절 추가(기존 내용 수정 없음). 입력은 notes/research/{prior,stats,skeptic}_size_explicit.md(같은 날 작성, 이미 있었음)와 reporter 의 notes/lit_review.md size_explicit 절. 코드, 실험 폴더, 학습/추론, GPU 사용 없음. results.json 값 확인만 lab05 python 으로 읽기 전용 수행.
- 결과: 없음(설계만).
- 지침서와 다른 점(설계 문서 9절): 002 의 (a), (b) 는 총 900 에피소드(2000 통제는 003 만), A1 을 "면적 외 정지 단서" 로 재정의(num_hist 1), A2 는 별도 후보로 두지 않음, 015 의 copy-through 해석 방향이 분석가 간에 갈림, R(013) 이 pilot: true / dirty 로 남아 있음, 이 로그에 015 실행 완료 항목이 없음.
- 사람 결정 대기: 후보 선택과 순서; /review-experiment 015_size_interchange 실행(014 도 리뷰 전); A2 를 닫을지; S4 의 주 지표·arm·seed 수·데이터량·GPU 승인; 각 후보 문턱; 새 held-out 에피소드; S1 과 S3 병합 여부.

## 2026-11-18 / 015_size_interchange / 리뷰(prior, stats, skeptic)와 보고서 (reporter; 실행은 2026-11-12)
- 실행(로그 기준, 이 항목이 처음 기록): 2026-11-12 Colab NVIDIA L4(results.json `environment`), 코드 git_head 5de36fb, `git_status_dirty: true`(원인 미확인), `pilot: false`. 로그 시각: measure 09:22:44 시작, 단위 6개 각 약 1692-1701 s, 마지막 12:12:33 완료, aggregate 12:13:01. 같은 날 이전 measure 1회가 DINOv2 가중치 다운로드 SSL 인증서 만료로 실패, 3분 뒤 재실행 성공(조치 미기록). Colab selftest 94 통과/2 실패(원인 미확인). attempts 모두 0, missing_units 없음. 실행 주체: config 주석은 "Claude 가 colab CLI", hypotheses 는 "사용자가 Colab" 으로 문서가 엇갈림.
- 변경점: reports/015_size_interchange.md 신규. 코드, 설정, results.json, 리뷰 파일 수정 없음.
- 결과(results.json): verdict `criterion_met`, 4조건 모두 충족. 6쌍 모두 관문 통과(d split-half cosine 20회 평균 0.954-0.980). (b) seed 0/1/2 판정 지표 1.4514/1.4964/1.4773(CI 하한 모두 > 0), 평균 1.4750 ≥ 0.10, (b) 1.4750 > (a) 1.4628, 6방향 (b) seed 평균 1.31-1.82 모두 > 0. random-init 의 같은 지표 (b) 1.5115/1.5197/1.5144 로 학습된 값보다 큼. 복사통과 진단 CT 는 6쌍 모두 -2.17 ~ -2.64.
- 해석(리뷰 근거만): 세 분석가 일치 = 판정 계산 재현, moved 값 1.0-1.85 는 "T 쪽 이동"이 아니라 부분 통과 + CT 기준점 기하로 읽힘(척도 정의역 밖), random-init 이 판정 기준을 통과(skeptic 손 계산)하므로 판정이 귀무를 못 걸러냄, (b)-(a)=+0.0123 은 seed 간 sd(약 0.022) 이하라 증거 아님, `verdict.reading` 문구는 과함. 따라서 읽을 수 있는 것은 "사전 규칙이 기계적으로 충족됨"까지이며 크기 사용은 뒷받침되지 않음(추정 아님: 수치 직접 확인; 원인 설명은 추정).
- 갈림: 학습 < random-init 의 증거 수준(prior 가설과 맞지 않는 방향 / stats p=0.065 n=3 약한 증거, 크기 사용 반대 증거 아님 / skeptic 6개 모두 작음, 구별 불가), 원인(stats 선형 부분 통과 모형 / skeptic 부분 통과, 평균 회귀, 분포 밖 감쇠 3가지), 불확실성 평가(CI 가 가짜 추첨 변동 미반영: skeptic M2 / stats 결론 불변), d 의 의미(stats 신뢰도 높음 / skeptic 크기 외 차이 혼입 가능), 다음 실험(prior 환산 + d 투영 맞춘 가짜 + 직교/평행 분해 + 짝 시뮬레이터 / stats 보정 지표 + 입력 shift 를 빼지 않는 지표 + seed 증가 / skeptic 통과율 CI + d-직교 교체 + 크기 모르는 선형 예측기).
- 사람 결정 3건은 보고서 8절(verdict 해석과 주장 확정 / 후속 선택과 GPU 승인(hyp 후보 S2 포함) / 재현성 정리: git dirty, selftest 실패 2개, SSL 재실행, 승인·실행 주체 기록, 낡은 README 문구, 미커밋).

## 2026-11-18 / 016_size_static_history / 코드 작성 완료, 실행 안 함 (experimenter)
- 변경점: experiments/016_size_static_history/ 에 run.py, src/exp016/{base,data,lib,stages,selftest}.py, colab/{build_notebook.py,exp016_colab.ipynb}, config.yaml, README.md, CHANGES.md 작성. config 는 사용자 확정값(hypotheses.md 016 Confirmation record) + 제안값, `pilot: true` 유지. 002/004/005 코드는 import 만 하고 수정하지 않음. 커밋 안 함.
- 단계: check, export_meta(CPU, Colab; 로컬에 `mask_feat` 가 없어 추가한 단계), stage0(mask 특징만의 R² 표, 표현을 열지 않음, config 절 해시로 창/문턱 고정), extract(GPU, seed 1·2 `pred_out6` + random-init 1235/1236, 노트북 `APPROVED_EXTRACT_016` 기본 False, 미실행), analyze_s1, analyze_s2, aggregate(판정, `results.json`, interpretation null), selftest. `selftest` 를 뺀 모든 단계 `--dry-run` 지원.
- 확인한 것: CPU selftest (`~/miniconda3/envs/lab07/bin/python run.py selftest`, 합성 데이터) 96개 통과, 실패 0, 로그 experiments/016_size_static_history/logs/selftest_20261118-154113.log (앞선 3개 로그는 selftest/구현 오류로 실패한 실행이며 남겨 둠). 로컬 캐시 4개를 메모리 맵으로 열어 확인: 모두 (1800, 8, 196, 384) float16, 프레임 [0,1,2,3,8,9,10,11], 행 0-899 train / 900-1799 test(9종 x 100), 010 tasks 의 900 입력과 행→레벨, s 일치. 로컬에 없는 것: mask 특징, 행동, 픽셀, seed 1·2 의 pred_out6.
- 구현 중 발견·수정: 안쪽 leave-one-level-out 의 판독기 절편이 보류 레벨 라벨과 음의 상관을 만들어 크기 정보 없는 합성 표현에서 D_S1 이 약 −0.05 로 나옴 → ŝ_z 를 절편 뺀 기울기 부분으로 변경, 같은 합성 세계에서 |D| < 0.02 (CHANGES 2번, 사람 확인 필요).
- 비용(추정): GPU extract 약 5분 (005 feat 실측 137 s/체크포인트 기준), 로컬 CPU analyze_s1 약 1시간(순열 귀무 50회 포함), analyze_s2 수 분. 스모크(진짜 표현 + 가짜 mask, 값은 결과 아님)로 경로와 소요 시간만 확인.
- 해석: 없음 (결과 없음). 미검증: Colab 노트북, export_meta, extract (GPU/Drive/체크포인트 없는 기계에서 작성). 사람 확인 필요 항목은 experiments/016_size_static_history/CHANGES.md.

## 2026-11-18 / 016_size_static_history / 본 분석 실행 완료 (experimenter)
- 실행 사실: Colab L4 에서 export_meta, extract 를 Claude(colab CLI, 사용자 지시 2026-11-18) 가 실행 (Colab selftest 97/97, 로그 experiments/016_size_static_history/logs/colab_20261118/). 결과를 ~/mylab_cache/exp016/ 에 둠. 로컬 CPU(conda lab07, 코드 커밋 0807bff, config `pilot: false`)에서 check OK -> stage0 (약 2 s) -> analyze_s1 -> analyze_s2 (156 s) -> aggregate (2 s) 순서로 실행, 전부 성공 (재시도 없음).
- analyze_s1: 17:05:39 시작, 18:49:34 종료 (벽시계 약 104 분). 로그에 17:47:38 -> 18:41:23 사이 약 54 분 공백이 있다 (이 기계가 멈춘 것으로 추정; 로그 외 확인 없음). 공백을 뺀 실제 계산 시간은 약 50 분 (추정).
- 결과 파일: experiments/016_size_static_history/results.json (+ results/{stage0,s1,s2}.json, s1_sse.npz). release_checklist: pilot_is_false true, git_status_dirty_is_false true.
- 판정 status (results.json 기록): S1 criterion_not_met, S2 criterion_not_met. `interpretation: null`.
- 해석: 없음 (/review-experiment 를 거친다).

## 2026-11-18 / 016_size_static_history / 리뷰 종합 보고서 작성 (reporter)
- 변경점: reports/016_size_static_history.md 신규. 코드, 설정, results.json, 리뷰 파일, 위 실행 항목 수정 없음. 새 측정이나 재계산 없음.
- 결과(results.json): S1 D_S1 0.00808 (문턱 0.03, CI [0.00479, 0.01124], seed 별 0.00631/0.00821/0.00972) criterion_not_met. random-init predictor 초과 R² 0.0811 ≈ DINO 인코더 0.0812, `detection_wording_allowed: false` (enc_rand 0.0306, pred_rand 문턱 이상). S2 D_S2 -0.0322 (CI [-0.0571, -0.0099]) criterion_not_met, group_cv D -0.0093 (CI 0 포함).
- 해석(리뷰 근거만): 세 분석가 일치 = 판정 재현과 견고함, 초과 R² 대부분이 random-init predictor 에도 있음, pixel16 기준선 고장 (a248 한 레벨 폭주, 음성 대조 아님), S1 reading "더하지 않는다" 는 과장, S2 DINO 이득은 프레임 순서와 무관, D_S2 부호는 프로토콜 의존. 읽을 수 있는 것은 "사전 문턱 미달" 까지.
- 갈림: D_S1 0.008 의 의미 (prior 인코더 통과 + 증분 의미 불명 / stats 재적합 2회 중 seed 0 음수, 귀무 편향 +0.0017 로 D>0 확신 중간 / skeptic 다음 프레임 예측 대안), 초과 R² 가 면적 외 단서를 재는가 (prior, skeptic 은 M 모형 약함 지적, stats 는 별도 항목 없음), S2 부호 견고성과 원인 (prior 천장 효과 / stats r 민감도 r=8 +0.065 ~ r≥20 음수, 레벨 CI 0 포함 / skeptic 끝 프레임 선택, 최고 단일 프레임 기준이면 부호 반전), pixel16 원인 (stats α/규제 / skeptic 저분산 열 추정), 문구 규칙 설계 (stats 만 구조적 불가능 지적), 다음 단계 (prior S3 우선 + CPU 보완 / stats 제안 없음 / skeptic CPU 3종).
- 절차 문제: 사전 고정(stage0 17:05:38) 이전 가짜 mask 스모크 로그 (skeptic 단독), S2 reading 문장 출처 오기와 미검정 (skeptic 단독), README.md modified 상태 (기록된 dirty false 와 불일치), 입력 해시 저장소 밖, 재적합 부트스트랩 2회만 완료 (stats).
- 사람 결정 3건은 보고서 8절 (판정 문구 수정 여부와 논문 주장 / 후속 CPU 재분석과 GPU 승인(S3) / 정리 작업: README, 커밋, .gitignore, 스모크 로그, 해시).

## 2026-11-18 / 017_anchor_spring / 코드 작성, selftest, Stage 0 (P0, CPU) (experimenter; 학습/GPU 없음, 커밋 없음)
- 변경점: experiments/017_anchor_spring/ 에 `src/exp017/{base,anchor,amodel,core,data,world,gpu_stages,stage0_p0,analysis,stages,selftest}.py`, `run.py` (단계: check, stage0, cost, manifest, tracks, stage1, train, evaluate, analyze, aggregate, selftest; 종료 코드 4 = 전제 누락, 시도 소모 안 함; 단계별 attempts.json 최대 3회), `config.yaml` 확장 (pilot: true 유지, 문턱 잠정값 그대로, `loss.chosen` null), `CHANGES.md` (확인 필요 19항목), `README.md`, `colab/build_notebook.py` + `colab/exp017_colab.ipynb` (공개 저장소 clone + REPO_REF checkout, 모든 GPU 셀 `APPROVED_*` False). 다른 실험 파일은 수정하지 않고 exp002 모듈만 import. GPU 작업, 학습, 커밋은 하지 않았다.
- 코드에서 확인한 가정: predictor 는 가변 토큰 길이를 받지 않음 (pos_embedding[:, :n] 과 전역 NUM_PATCHES/NUM_FRAMES 로 만든 `.to('cuda')` 인과 마스크; 실제 branch 클래스로 200 토큰 입력 예외 확인), 그래서 같은 층을 명시적 key padding mask 로 통과시키는 `attn_forward` 사용 (K = 0 이면 branch 출력과 일치, selftest). 천 mask 함수 = exp002 `masks.cloth_mask` (HSV, cv2). decoder 는 코드상 (b) 체크포인트에 저장됨 (`_keys_to_save`), 체크포인트 파일은 이 기계에 없어 내용 미확인. 학습은 1-step teacher forcing (슬라이스 시작 = 모든 원시 프레임, 에피소드당 55개, 1857 step/epoch, 총 27855 step = 002 와 같음).
- selftest: lab07 (cv2 없음) passed=179 failed=0 skipped=1 (실제 HSV mask 점검 skip), stage-0 venv (cv2 있음, 실제 branch vit.py 점검 포함) passed=180 failed=0 skipped=0. 개발 중 실패(기록): 첫 완주에서 2건 (CHANGES.md 부재; `check` 가 전제 누락에서 0 으로 끝남 -> 수정), kNN 테스트의 동률 처리 오류(테스트 수정). 로그 `experiments/017_anchor_spring/logs/selftest_*.log` (selftest 안의 CLI 점검이 만든 analyze_/check_/train_ 로그도 같은 폴더에 있음).
- Stage 0 (P0, CPU, `python run.py stage0`, 약 51분): CoTracker3 offline (코드 commit 82e02e8029753ad4ef13cf06be7f4fc5facdda4d, 가중치 HF facebook/cotracker3 scaled_offline.pth; **버전 선택과 라이선스 확인 필요**), 256 px, K=32, 9레벨 x 1 에피소드. 숫자는 `results/stage0_p0.json`: 합성 알려진 변환 오차(천 크기 단위) 평균 0.0092 (축척 0.8) / 0.0070 (축척 1.25); 정지 구간(원시 0..3) 변위 중앙값 0.39 px (p95 2.8, 224 px 기준); 순환 오차 중앙값 11.5 px (p95 38.1); 가시 비율(vis >= 0.5, boolean) 매크로 프레임 0/1/2 = 1.0/0.62/0.035, 이후 0.01~0.045; 가시 여부 무관 mask 안 포함 비율 0.77~1.0; 추적 궤적 자체의 2D 간선 길이비 중앙값 0.90 (간선의 14~50% 가 1.05 초과), 추적 궤적에 평가한 hinge 평균 0.0059 (천 크기² 단위). 로컬 1800 에피소드 모두 첫 0이 아닌 액션 인덱스 3, 프레임5/프레임0 mask 면적비 평균 0.964 (±10% 안 99.9%), 프레임10 은 28.7%. 에피소드당 CPU 시간 평균 319 초 (순방향 + 역방향 점검, 다른 CPU 작업과 겹침).
- 검증 못 한 것: branch 모델 생성 (`world.build_world`, hydra instantiate), 학습 루프와 resume, 002 로더 래핑 (`AnchorSliceDataset` 은 가짜 로더로만 시험), 체크포인트 저장/로드, `tracks`/`stage1`/`train`/`evaluate` 의 실제 경로, Colab 노트북 전부, GPU 시간/VRAM 전부, 002 (b) 체크포인트 재현 점검 (코드 없음), attentive probe 와 ablation (구현 안 함), CoTracker 의 GPU 실행. analyze/aggregate 는 합성 입력으로만 시험.
- 해석: 없음 (실험 결과가 없고, Stage 0 숫자는 사실 기록).

## 2026-11-18 / 017_anchor_spring / GPU 스모크 (tracks 4 에피소드, stage1) 시도: 미실행 (experimenter)
- 승인 기록: notes/hypotheses.md 017 "GPU 승인" (A tracks 스모크 4, B stage1 7변형 x 5 step x 3 에피소드만). 실행 시도: `colab new -s exp017 --gpu L4` 가 Claude Code 권한 분류기에 의해 거부되어 Colab 세션을 만들지 못했다 (우회하지 않음). GPU 측정값 없음, results/stage1.json, tracks_smoke.json, cost.json 의 측정 기반 추정 갱신 없음.
- 준비한 것: 코드 tarball (git HEAD 0807bff + 작업 트리가 dirty: 017 폴더 전체 untracked; tgz sha256 3655e30d0f8cd45aee6a903948b322949d30759e4b7ccc458891208c8070e711 는 STAGE0 재실행 전 트리 기준이므로 업로드 직전 다시 만들어야 함), 데이터 tarball (로컬 cloth_sim 부분집합 sha256 0f0fe927...), `colab/colab_cli_smoke.py` (push 없이 업로드한 tarball 로 환경 구성, 미니 캐시 생성, tracks 스모크, manifest, stage1 7변형), stage1 에 체크포인트 저장/로드 왕복 점검 추가 (selftest 는 이 변경 후 다시 돌리지 않음).
- 수정: STAGE0.md "Total wall seconds: 46" 원인 = 지표 추가 후 재실행이 에피소드를 캐시에서 읽어 `wall_seconds` 가 그 호출의 시간만 쟀음 (첫 실행 3068 초). 키를 `wall_seconds_this_invocation` + `episode_seconds_sum_from_cache_files` (2870 초) 로 바꾸고 STAGE0.md, stage0_p0.json 재생성, CHANGES.md 20번에 기록.
- 해석: 없음.

## 2026-11-18 / 017_anchor_spring / GPU 스모크 실행 결과 (experimenter; 승인 범위 (A) tracks 4, (B) stage1; 학습 없음, 커밋 없음)
- 실행: 사용자 지시로 만든 Colab 세션 exp017 (L4) 에서 colab CLI 로 `colab/colab_cli_smoke.py` 실행. 코드 = push 없이 tarball (sha256 8ca540292e79d889e37100bb9f04230a63cd1f035819b08f6f84347bc78383f3, git HEAD 0807bff, dirty), 데이터 = 로컬 ~/cloth_sim 부분집합 업로드 (Drive 데이터와 같다는 가정 미검증), 002 캐시 = 4행 미니 캐시. 전부 스모크 전용, 판정에 쓰지 않음. 로컬 selftest 는 stage1 변경 후 179 통과 / 0 실패 / 1 skip. attempts 모두 0 (재시도 없음).
- 측정 (results/stage1.json, tracks_smoke.json): tracks 영상당 평균 1.54 s (4개, L4, 256 px, 32점). stage1 step 시간 중앙값 (첫 step 제외) M0 0.844, M1 0.865, M2 0.866, M3 0.863, M2-rand 0.866, M2-nosup 0.868, M3-remask 0.932 s; 첫 step 약 2.5~2.7 s. 최대 VRAM M0/M1 5491 MiB, anchor 변형 5955~5967 MiB. predictor 파라미터 19,964,232 (해석적 값과 일치), anchor 모듈 211,134. 체크포인트 저장/로드 왕복 7변형 모두 ok (최대 차 0.0), 파일 351.6~354.0 MB. branch 모델 생성, 002 로더 래핑, 학습 step 은 실제 branch 코드로 실행됨. tracks 스모크의 가시 비율 (4개) 매크로 프레임 0/1/2 = 1.0/0.594/0.023, 이후 0~0.008 (Stage 0 CPU 결과와 같은 양상).
- 측정 기반 추정 (cost.json `measured_gpu_estimates`, 스모크 기준이라 불확실): C tracks 1800 에피소드 약 0.77 h; D 파일럿 11 run x 3714 step 약 9.8 h; E 본 실행 21 run x 27855 step 약 141.7 h (run 당 6.5~7.2 h), evaluate 미측정. 컴퓨트 유닛 18.42 -> 18.23 (스모크 세션 0.19 CU). step 시간이 데이터 로딩 병목인지 미분리.
- 세션 exp017 은 `colab stop` 으로 종료함, `colab sessions` 에 활성 세션 없음 확인.
- 해석: 없음.

## 2026-11-24 / 020_spatial_drift / 코드 작성, CPU selftest, 스모크 준비 (experimenter; GPU/Colab 미사용, 학습 없음, 커밋 없음)
- 승인 범위: notes/hypotheses.md 후보 P 확정 기록 (2026-11-24): 가설, 문턱, 002 (a)(b) 사용, GPU = Colab L4 4 에피소드 스모크만. 이번 작업은 코드, CPU selftest, 스모크 준비까지이고 `colab` 명령은 실행하지 않았다.
- 변경점: experiments/020_spatial_drift/ 에 `run.py` (단계: check, selftest, stats, mkmini, prep, extract, analyze, smoke_report; 종료 코드 4 = 전제 누락, 단계별 attempts.json 최대 3회), `src/exp020/{base,metrics,readouts,calib,prep,extract,analyze,verdict,stages,selftest}.py`, `colab/{make_smoke_bundle.sh,colab_cli_smoke.py}`, `config.yaml` 에 구현 파라미터 추가 (모두 제안, `criteria` 는 불변), `README.md`, `CHANGES.md` (확인 필요 19개), `data/action_stats.json`. 002 (common, model_io, masks) 와 018 (evalcore, stages.action_stats_from_manifest) 는 import 만 했다. 다른 실험, thread0, ~/acwm_phys_src 는 수정하지 않았다.
- 확인한 사실: 002 캐시 tokens_dino (1800,13,196,384) fp16, part=train 900 (a060/ind/a160 x 300) + test 900; 실제 Drive 에서 에피소드 2개를 범위 읽기로 읽어 frames_u8 의 HSV 면적이 mask_feat 과 일치 (722/308/233, 1108/1706/754); model_latest.pth 앞부분에 decoder 키 문자열이 있음 (전체 로드는 안 함); hydra.yaml num_hist 1, frameskip 5, normalize_action true; 브랜치 vit.py 는 .to('cuda') 고정 (CPU rollout 불가). 6개 run 의 manifest 로 action_stats.json 생성 (각 900 에피소드). Drive 가 한때 rate limit (403) 을 냈다.
- selftest (`python run.py selftest`): lab07 (cv2 없음) passed=57 failed=0 skipped=2 (cv2 HSV 점검 1개, cv2 가 필요한 단계 연결 통합 시험 1개); cv2 가 있는 ~/mylab_cache/exp017/venv_stage0/bin/python 에서 passed=59 failed=0 skipped=0. 개발 중 실패 (기록): 첫 완주 54 통과 / 2 실패, 둘 다 테스트 코드 오류 (fp16 정규화 후 합성 토큰 충돌, 기대 에피소드 수 오기) 였고 테스트만 수정했다. 로그 experiments/020_spatial_drift/logs/selftest_*.log.
- 합성 데이터 시험 항목: S_k (보존 1, 상수 붕괴 0, 거듭제곱), 영 면적 제외와 개수, 군집 부트스트랩 (에피소드 단위 통째 재추출), 영역 분할 (모든 패치 정확히 1회, 기하 기대값), 부호 있는 변화 (지움 음수, 채움 양수, 같으면 0), 부호 거리, erase/fill rate, C1/C2/C3 (이상적 판독기 통과, 맹목/잡음 계수/절반 크기 판독기 실패), 출처-평가 에피소드 분리 assert, H020-a/b 판정 분기 (met, not_met, not_evaluable 사유별), H020-c 라벨, 결과 분기표 B1-B5, pilot 차단, 불완전 평가 시 not_evaluable, 토이 VWorldModel (브랜치 클래스) 추출 루프 (open-loop 수동 rollout 일치, tf1 첫 프레임 = 첫 rollout step, 잡음 norm 일치), 미니 캐시 비트 동일성, 행동 통계.
- 실행하지 않은 것 / 못한 것: 실제 체크포인트 로드, 실제 디코더 출력, GPU 시간/VRAM (측정값 없음), 본 추출, 실제 캐시에 대한 prep (코드만 합성 캐시로 시험), mkmini 전체 (읽기 2 에피소드만 실제 Drive).
- 결과: 없음 (실험 결과가 아니다). 해석: 없음.

## 2026-11-24 / 020_spatial_drift / H020-b ID 크기 대조 구현 (experimenter; CPU 분석 코드만, GPU/Colab 없음, 커밋 없음)
- 근거: notes/hypotheses.md 후보 P "변경 및 구현 확정 기록 (2026-11-24)" (사용자 승인). CHANGES.md 확인 필요 19항목은 그대로 승인됨으로 표기.
- 변경점: `src/exp020/analyze.py` (ind 가짜 경계 라벨, `q_regions`, `boot_matched`, `region_block` 의 `H020b_matched` 와 `ind_control_empty_pseudo_regions`, 판정 입력에 matched 병합), `src/exp020/verdict.py` (`h020b`: 원래 세 조건 AND 짝지은 차 세 조건, `original_criterion_only`, 대조 누락/NaN 은 not_evaluable), `src/exp020/selftest.py`, `src/exp020/extract.py` 의 주석 1줄 (예측 저장량 4.6 TB -> 약 19.5 GB/모드, 코드 변경 없음), `config.yaml` 주석, README.md, CHANGES.md. prep, readouts, calib, `criteria` 불변.
- selftest: lab07 passed=63 failed=0 skipped=2; cv2 venv (~/mylab_cache/exp017/venv_stage0) passed=65 failed=0 skipped=0. 기존 시험 변경 1건: `H020-b branches` 의 도우미가 matched 필드를 포함. 새 시험: 일반 가장자리 번짐 (원 기준 통과, 새 기준 불통과), 진짜 지움/채움 (새 기준 통과), 대조 없음 (not_evaluable), 군집 짝 재추출, 가짜 경계 라벨과 빈 영역 계수, 판정 분기.
- 결과: 없음 (실험 결과가 아니다). 해석: 없음.

## 2026-11-24 / 020_spatial_drift / 스모크 데이터 경로를 마운트된 Drive 로 변경 (experimenter; GPU/Colab 미사용, 커밋 없음)
- 경위: 로컬 `colab/make_smoke_bundle.sh` (rclone 으로 미니 캐시 범위 읽기 + 체크포인트 2개 다운로드) 가 느려서 코디네이터가 중단했다. 로그에 rclone "directory not found" 실패 1회 (18:16:36) 가 보였다. 사용자 요청으로 Colab 에 마운트한 Drive (`/content/drive/MyDrive/exp002_work`, 읽기 전용) 에서 읽는 방식으로 교체했다. ~/mylab_cache/exp020/bundle 은 사용하지 않는다.
- 변경점: `colab/colab_cli_smoke.py` 재작성 (setup 이 마운트/파일 확인, 미니 캐시 `mkmini_local`, 체크포인트 3개 파일 x 2 run 복사와 크기/sha256/시간 기록, check/selftest 실패 시 SETUP_FAILED 와 smoke 거부, pack 에 Drive 내용 없음), `colab/make_code_bundle.sh` 신설 (`make_smoke_bundle.sh` 삭제), `src/exp020/prep.py` 에 추가만 (`local_fetch`, `contiguous_runs`, `build_mini_local`), `run.py`/`stages.py` 에 `mkmini_local` 단계, selftest 1개 추가 (마운트 방식 = 가짜 원격 방식과 바이트 동일), README.md, CHANGES.md.
- selftest: lab07 passed=64 failed=0 skipped=2, cv2 venv passed=66 failed=0 skipped=0. 개발 중 실패 1건 (기록): 새 시험이 작은 합성 파일에 1024 B 헤더 읽기를 하다 short read 로 실패, `local_fetch(strict=False)` 로 수정.
- code020.tgz: ~/mylab_cache/exp020/code_bundle/code020.tgz (sha256 은 sha256.txt, 마지막 빌드 기준). 자격 증명 문자열 검색 결과 없음, 폴더 밖 경로 없음.
- 결과: 없음. 해석: 없음.

## 2026-11-24 / 020_spatial_drift / 본 추출 경로 준비 (experimenter; 준비만, GPU/Colab 미사용, 커밋 없음)
- 승인 기록: notes/hypotheses.md 후보 P "본 추출 승인 (2026-11-24)" (스모크 성공 조건부). 이 작업은 실행 없이 경로만 준비했다. 스모크 setup 은 Colab 세션 exp020 에서 별도 진행 중이었고 건드리지 않았다.
- 변경점: 새 `colab/colab_cli_main.py`, `src/exp020/driver.py`, selftest 1개, CHANGES.md. config.yaml (pilot true, gpu_main_extract false), extract/readouts/calib/metrics/verdict/analyze 는 불변. 코드 tarball 을 ~/mylab_cache/exp020/code_bundle_main/code020.tgz (sha256 302bfb52a1c718196de11313ba4decd5829160ba6bac29670672c15aab5f9ad8, 186,990 B) 로 새로 만들었고 스모크용 code_bundle 은 그대로다 (sha256 36e54e54...). 이 tarball 의 config 는 아직 pilot: true 이므로 사람이 config 를 바꾼 뒤 다시 만들어야 한다.
- selftest: lab07 passed=65 failed=0 skipped=2, cv2 venv passed=67 failed=0 skipped=0.
- 결과: 없음. 해석: 없음.

## 2026-11-24 / 020_spatial_drift / config 승인 전환 후 selftest 2건 수정 (experimenter; 시험 코드만, 커밋 없음)
- 사실: 사용자 승인으로 config.yaml 이 `pilot: false`, `approved.gpu_main_extract: true` 로 바뀐 뒤 venv_stage0 selftest 가 passed=65 failed=2 skipped=0 이었다 (실패: preflight 의 미승인 확인, driver 의 거부 확인). 원인은 두 시험이 config.yaml 의 미승인 상태를 가정한 것이다.
- 수정: `src/exp020/selftest.py` 의 두 시험이 deepcopy 한 미승인/승인 설정을 명시적으로 쓴다 (config.yaml, 다른 코드 불변). 결과: lab07 passed=65 failed=0 skipped=2, venv_stage0 passed=67 failed=0 skipped=0.
- 진행 중인 본 실행 번들 (sha256 c2d03c453e2af29ddad2e229f60d8389d79efba5c1573278f351fdec08255a27) 은 수정 전 selftest 를 포함하며 다시 만들지 않았다.
- 결과: 없음. 해석: 없음.

## 2026-11-24 / 020_spatial_drift / 본 실행 완료 (메인 세션 기록)
- 실행 사실: Colab L4 세션 exp020 (Drive 마운트, 사용자 로그인), 코드 번들 sha256 c2d03c453e2af29ddad2e229f60d8389d79efba5c1573278f351fdec08255a27 (미커밋), config `pilot: false`. 순서: 스모크(4 에피소드 x 2 모델, 통과) -> data(19 파일 8.52 GB) -> prep(48.8 s) -> extract 6 모델 (365~370 s/모델) -> analyze(73.0 s) -> pack -> 다운로드(sha256 87a7cc50..., 원격과 일치) -> 세션 종료. 컴퓨트 유닛 17.44 -> 15.01 (세션 전체).
- 사고: 18:57:57 multi_60_ind_160:0 의 colab exec 가 "Connection was lost" (원격 시작 전, 원격 로그 없음, attempts 소모 없음). 로컬 실행 스크립트가 이를 감지하지 못해 약 25분 GPU 유휴. 제한 시간과 재시도를 넣은 스크립트로 이 모델부터 재개, 나머지 재시도 없음. 로그 experiments/020_spatial_drift/logs/colab_20261124_main/ (실패 로그 포함).
- selftest: config 플래그 변경 뒤 config 상태를 가정한 2건 실패 -> selftest 만 수정(experimenter), 측정 코드는 스모크와 바이트 동일.
- 결과(results.json): status main, interpretation null. 조건 (a), ol_feedback: 유효 판독기 0개 (RD, RP, RK 모두 C1~C3 전부를 통과하지 못함), H020-a not_evaluable, H020-b not_evaluable, 분기 B5_unresolved_valid_lt_2. 유효성 제외 시 drop 기준은 3개 판독기 모두 true (results.json `drop_criterion_met_ignoring_validity`).
- 위치: npz 와 tar 는 ~/mylab_cache/exp020/main_dl (저장소 밖), results.json 과 로그, 메타는 experiments/020_spatial_drift.
- 해석: 없음 (/review-experiment 대상).

## 2026-11-24 / 020_spatial_drift / 리뷰 종합 보고서 작성 (reporter)
- 변경점: reports/020_spatial_drift.md 신규. 코드, 설정, results.json, README.md, 리뷰 파일, 위 실행 항목 수정 없음. 새 측정이나 재계산 없음 (리포터가 직접 대조한 것: results.json verdicts_main 과 code_version, analysis/c3_cells.csv 의 a248 실패 행, results/main/tgz_sha.json).
- 결과(results.json): 공식 판정 유효 판독기 0개, H020-a/b not_evaluable, 분기 B5_unresolved_valid_lt_2 (바꾸지 않음). 유효성 무시 시 drop 기준은 세 판독기 모두 true (기술용, 판정 아님).
- 해석(리뷰 근거만): 세 분석가 일치 = 판정 재현과 견고성, C3 가 판독기 실패와 검사 실패를 가르지 못함, 판독기 합의는 독립 증거가 아님, a026 의 큰 영향. 갈림 = C3 실패 원인 (stats 허용치/배경 패치 오차 집중, skeptic 전제 위반과 (b) 정량 모순, prior 분모/오프-매니폴드와 S 를 낮추는 위양성), H020-b D1 읽기 (prior ID 경계 바깥 쪽, stats/skeptic 오차 없는 persistence/tf1 에서도 양), ol_reset 의미. 대조 기록: c3_cells.csv 상 a248 실패 4칸 (모두 (a), seed 1/2, RP 3 + RK 1, 음의 변화) 이므로 prior 의 "a248 모두 통과" 는 seed 0 읽은 범위에서만 맞음.
- 절차 문제 기록: 스모크 비용 조건 문구와 판정 기록 불일치, 미커밋 코드와 code_version null, tgz_sha.json 이 스모크 번들 sha, README "미실행", 연결 끊김과 유휴 약 25분, selftest 2건 실패 수정 (본 번들은 수정 전), H020-b 대조 추가 시점. 018 의 S_12 공동 주지표는 정의 대상 없음 (선택지는 보고서 5.5절, 추천 없음).

## 2026-11-24 / 020_spatial_drift / 탐색 재분석 R020 (experimenter, 사후 탐색, 판정 없음)
- 변경점: experiments/020_spatial_drift/reanalysis/ 신규 (run_r020.py, config_r020.yaml, results_r020.json, r1~r4 CSV, fig1~4, selftest_r020.log). src/exp020, config.yaml, results.json, analysis/ 수정 없음. README 상태/결과 줄 정정, colab_cli_main.py docstring 텍스트 정정, CHANGES.md 추가. 계획: hypotheses.md "탐색 재분석 계획 R020" (사용자 "Go"). 한계 (계획 기록): 예측 토큰의 참 면적을 모르므로 R1 은 판독기 오류와 모델 오류를 가르지 못하고, 섭동 토큰의 패치 점수가 없어 C3 원인도 가르지 못한다.
- 입력: 로컬 npz 6개 + cov.npy (실제 면적 = 256 * sum(cov[900:1800]); 002 캐시 mask_feat/episodes.json 은 로컬에 없음). 재현: S, C1, C2, C3 를 results.json 과 대조, 최대 절대 차 0.0 (문턱 1e-6). selftest 42/42. 부트스트랩 2000, seed 20241124, 에피소드 군집.
- 결과 (모두 results_r020.json 과 CSV): 조언 규칙 (ind, tf1, RD 와 RK, k=1..12, 점추정 A/A_real in [0.9, 1.1], 조건 2 x seed 3 x 판독기 2 x k 12 = 144칸): 위반 2칸 = single_ind s1 RK k12 (0.8998), multi_60_ind_160 s1 RK k3 (1.1018). 규칙 문구상 분기 = "모든 k 에서 구간 안" 이 아님. R2: C1 CI 위치 (240 항목: 완전히 안 228, 경계 걸침 12 (모두 RP_all9), 밖 0), C2 (48 항목: 안 12 (모두 RK), 걸침 7, 밖 29), C3 (192 항목: 안 92, 걸침 56, 밖 44). R3 와 R4 수치는 results_r020.json.
- 해석: 없음 (interpretation null). 이 재분석은 /review-experiment 대상이다.

## 2026-11-24 / 021_c3_decompose / 코드 작성, 실행 없음 (experimenter)
- 변경점: experiments/021_c3_decompose 신규 (config.yaml, run.py, src/exp021, colab/{colab_cli_smoke.py, colab_cli_main.py, make_code_bundle.sh}, data/ref020_c3.json, README.md, CHANGES.md). 설계 notes/specs/c3_decompose_design.md 의 판정 규칙과 c3_tol 0.1 은 그대로. 020 코드는 import 만 했고 experiments/020_spatial_drift 아래는 수정하지 않았다 (020 results.json 은 읽기만, sha256 6ea98d1a...).
- 실행한 것: mkref (020 results.json -> data/ref020_c3.json, 192 칸), check, selftest. selftest: lab07 passed=25 failed=0 skipped=1 (cv2 없음), venv_stage0 passed=26 failed=0 skipped=0. 최대 RSS 각 0.61 GB, 1.24 GB.
- 실행하지 않은 것: colab 명령 전부, GPU, Drive, 커밋/푸시. 스모크와 본 실행 없음. 실제 모델에서 020 C3 재현 (재현 점검 1e-3) 은 미확인. 코드 번들 sha256 ea8ef057e3be5b1b9ea15e46d9923beb018c2fcffea3618eeca64b6bfd47519e (~/mylab_cache/exp021/code_bundle/code021.tgz, 미커밋 코드, 이후 파일을 고치면 다시 만들어야 함).
- 결과: 없음. 해석: 없음. 사람의 확인 필요 목록은 experiments/021_c3_decompose/CHANGES.md.

## 2026-11-25: 021_c3_decompose 본 실행 (Colab T4; 해석 없음, 리뷰 전)
- 변경: L4 요청 4회, T4 요청 1회 실패(503) 뒤 T4 2번째 요청에서 세션이 열렸다. 사용자 승인 "yes proceed with t4". 코드, 판정 규칙, 허용오차는 그대로. pilot false, approved.gpu true (커밋 faef2fd, 번들 bf3bda1d). 번들에 든 `018_size_oracle_cond/src` 는 git 에 없어 커밋만으로는 코드가 고정되지 않는다(번들 sha256 이 고정).
- 실행: 스모크 통과(재현 검사는 스모크에서 안 됨: not_checked_smoke). 메인 세션이 "스모크가 재현 여부를 보여 준다"고 사용자에게 잘못 말했고, 대신 모델 1개만 먼저 뽑아 full arm 만 020 과 비교했다(32칸 통과, 최대차 0.000305). 이후 나머지 5 모델, analyze, pack.
- 결과(results.json, sha256 86ca7128): 재현 검사 pass (192칸, 실패 0, 최대차 0.00066). 기계 라벨 **unresolved**. 판정 12칸 중 B_only 흔들림 0, C_only 흔들림 10 (안 흔들린 2칸: 시드 1 의 k=8, RD 와 RK). test_side 는 C_only 12/12 가 조건이라 성립하지 않았다.
- 비용: 잔량 15.01 → 14.50 CU (0.51, 상한 3). 세션 종료 확인. readout_params.npz 를 `~/mylab_cache/exp021/main_dl/` 에 보관.
- 해석: 없음. `/review-experiment 021_c3_decompose` 대기. 020 판정과 문턱은 바뀌지 않는다.

## 2026-11-25 / 021_c3_decompose / 리뷰 종합 보고서 작성 (reporter)
- 변경점: reports/021_c3_decompose.md 신규. 코드, 설정, results.json, 리뷰 파일, 기존 log 항목 수정 없음. 새 측정이나 재계산 없음 (리포터가 직접 대조한 것: results.json 의 verdict_main 12칸, reproduction_check, error_split_table 일부 패치 수, provenance, gpu).
- 결과(results.json): 라벨 unresolved (B_only 흔들림 0/12, C_only 10/12; 안 흔든 칸은 seed 1 k=8 의 RD, RK), 재현 점검 pass (192칸, 최대차 0.00066), T4, 0.51 CU. 020 판정과 문턱, 021 판정 규칙은 바꾸지 않았고 020 에 소급하지 않았다.
- 해석(리뷰 근거만): 일치 = 라벨과 재현 정확, B_only 문턱의 약 1/58 이하, C 는 196 중 약 113 패치로 "천 근처" 아님, 라벨은 판독기/전제 결함의 증명이 아님, 12칸은 독립 아님. 갈림 = B_only 0 의 의미와 배경 오차 설명의 약화 정도 (prior 약화 / stats 구성상 거의 보장 추정 / skeptic 좁은 음성 결과, 천 읽기 미시험), C 증가 원인, own 팔 해석. 한 명만 = skeptic (test_side 가 사전 산술상 닿기 어려웠음, C_only 는 full 재진술, 사전 등록 시점과 재시도 규칙 문제), stats (공여 군집 CI 에서 C 하한>0 이 8/12, RK 면적 증가 97% 이상이 C 안 천 없는 패치), prior (문헌, 018/019 함의). 읽은 범위 차이: skeptic 은 npz 미독, prior 는 a026 k=12 중심.
- 사람 결정: 021 후속, 018 S_12 처리와 019 승인 (미결, 추천 없음), 절차 판정.

## 2026-11-25 / 022_step_block_heatmap / 코드 작성과 스모크, 본 실행 없음 (experimenter)
- 변경점: experiments/022_step_block_heatmap 신규 (run.py, src/exp022, colab 드라이버, config `impl:` 절 추가, README, CHANGES). 006/004/002 코드는 import 만 (수정 없음). config 설계 값 변경 없음, pilot true, approved.gpu_main false.
- 실행: CPU selftest 77/77 (점검 4개 실패 케이스 포함). Colab L4 스모크 (single_ind s0, 78 행): 점검 1-3 통과, 점검 4 not_checked_smoke, 패치 지도 assert 통과. extract 21.8 s, peak VRAM 0.88 GiB, Colab analyze 102 s. 세션 종료 확인, CU 14.50 -> 13.42. Drive 마운트 실패로 입력은 로컬 rclone 으로 만들어 업로드 (CHANGES 16).
- 본 실행 외삽 (실측 기반 추정): extract 6 모델 약 30 분, 데이터 복사 약 2-3 분 (021 실측 133 s / 8.9 GB), 세션 약 40-45 분 (CU 약 1.3-1.5), Colab 에서 analyze 까지 하면 +20-40 분 (CU 약 2.1-2.8, 상한 3). 다운로드: pooled.npy 6 x 0.8 GB = 4.8 GB (로컬 분석 시) 또는 분석을 Colab 에서 하면 수십 MB.
- 결과: 본 실행 없음. 해석: 없음.

## 2026-11-25 / 022_step_block_heatmap / 본 실행 (Colab L4; 해석 없음, 리뷰 전)
- 변경점: config pilot false / approved.gpu_main true (사용자 "승인해", 커밋 28fb354), selftest 항목 수정 (214db20, 번들 sha256 ecc7af1b...). 사용자가 Drive 마운트. 추출 체인 실행은 권한 시스템이 2회 거부 (사용자 재승인 "계쏙 승인" 뒤에도) 해서 사용자가 직접 실행했다. 우회 없음.
- 결과 (사실만): extract 6 모델 모두 완료 (모델당 293-297 s, peak VRAM 0.877 GiB). 점검 1: out vs predict/rollout 상대차 0.0 전 모델. 점검 2: 최악 상대차 1.7e-7 ~ 3.3e-7. 점검 3: step 1 세 모드 abs 차 0.0 (전 행, 전 모델). 점검 4 (006 재현, 288 비교): 최대 abs 차 7.3e-7 (transfer OL 8.0e-8, TF 8.4e-8, retrained OL 7.3e-7, TF 6.7e-7; 허용 0.005). 패치 지도 assert 통과. results.json 6.3 MB (interpretation, verdict null), 그림 20개 analysis/main/.
- 비용: 이 세션 잔량 13.42 (스모크 뒤) -> 11.21 CU (본 실행 세션은 코디네이터 기록상 08:09 UTC 시작 (13.42), 권한 거부 대기 중 유휴 과금 포함). 세션 종료 확인.
- 해석: 없음. `/review-experiment 022_step_block_heatmap` 대기.

## 2026-11-25 / 022_step_block_heatmap / 리뷰와 보고서 완료 (reporter)
- 사실: notes/reviews/022_prior.md, 022_stats.md, 022_skeptic.md 완료, reports/022_step_block_heatmap.md 작성. 새 측정 없음, 판정 없음 (후보 R 기술용).
- 정정: 비용은 실험 전체 3.29 CU (스모크 1.08 + 본 실행 2.21), config compute.cap_cu 3 을 실험 전체로 보면 초과. 본 실행만 보면 2.21.
- 확인 사실 (메인 세션): 스모크 872687e 와 본 실행 214db20 의 차이는 config 승인 플래그 2줄, selftest.py 1곳, 문서/로그/스모크 산출물. 후보 R 등록문 (notes/hypotheses.md) 은 미커밋. 권한 분류기 추출 시작 거부 2회, 사용자 수동 실행.
- 의견: 세 리뷰 일치(점검 4 는 파이프라인 동일성 확인, 기술용 유지, TF h0 하락은 입력 성질, OL 의 step/블록 하락은 같은 양, proprio 재설정 효과 없음은 자리표시자 파이프라인 한정, 패치 지도는 값 포화로 크기로 읽지 않음). 갈린 점은 OL 블록 안 하락의 해석 범위, retrained 대 fixed_ruler 블록 축 방향, single 대 multi 격차의 원인 귀속, 004 와의 비교 (보고서 5.2 에 나란히).

## 2026-12-01 / 023_phys_query / 코드 작성과 CPU selftest (experimenter)
- 변경점: experiments/023_phys_query 신규 (config.yaml 설계 문서 값 그대로, pilot true, approved.gpu_smoke / gpu_main false; run.py 단계 check / manifest / cache / train / evaluate / aggregate / selftest, GPU 단계는 승인 플래그 없으면 종료 코드 4; src/exp023 query, data, finetune, evalcore, stages, verdict, selftest; colab/ 스모크 드라이버, 번들 스크립트, 스모크 입력 도우미 (실행 안 함); README.md, CHANGES.md 에 설계 문서가 고정하지 않은 구현 선택 17개를 "확인 필요" 로 기록). 설계 문서 notes/specs/phys_query_design.md 와 hypotheses.md 후보 S 등록문을 함께 커밋.
- 결과 (selftest 와 check 의 개수만): `conda run -n lab07 python run.py selftest` 통과 22, 실패 0, 건너뜀 2 (브랜치 VWorldModel / datasets.traj_dset import 에 torchvision, einops 가 필요한데 현재 lab07 에 없음; Colab 에서 실행). `run.py check` 통과 (설정 일치 10, 브랜치 코드 가정 6, 마스크 설정). 데이터, 체크포인트, GPU 를 쓰는 실행은 하지 않았다. results.json 없음.
- 해석: 없음 (결과 없음). GPU 스모크와 본 실행은 사람 승인 대기.

## 2026-12-01 / 023_phys_query / GPU 승인 반영, Colab L4 세션 생성 3회 실패, 스모크 미실행 (experimenter)
- 승인 반영: config.yaml approved.gpu_smoke true, approved.gpu_main true, pilot true 유지 (스모크용), 승인 문구를 config 주석에 기록. 커밋 93ee567.
- 준비 (로컬): 002 (b) 체크포인트 s0/s1/s2 (hydra.yaml, train_manifest.json, model_latest.pth) 를 `rclone copyto gdrive:` 로 ~/mylab_cache/exp023/ckpt/ 에 받음. 코드 번들 code023.tgz sha256 469ac9cd4b44cde2b757a4d2bd53e2f72e321927445ea22455b8b40f33ad5582 (번들 시점 HEAD 93ee567). smoke_inputs023.tar (393 MB, 40 MB x 10 조각) 생성. 본 실행용 colab/colab_cli_main.py 작성 (미실행, 미커밋 시점). 본 실행 입력 tar (전체 cloth_sim + 체크포인트 3개) 로컬 작성 시작.
- 실행 시도: `colab new -s exp023 --gpu L4` 3회 모두 `ColabRequestError ... /tun/m/assign ... variant=GPU&accelerator=L4: Service Unavailable` (약 21:59, 22:02, 22:08 로컬 시각 부근). 세션 생성되지 않음 (`colab sessions`: No active sessions), 잔액 9.73 CU 유지 (시도 전후 동일). 인프라 오류 재시도 한도 3회 소진으로 중단. 다른 GPU 종류 (T4 등) 는 승인 범위 밖이라 시도하지 않음.
- 스모크 selftest, 캐시, 학습, 평가: 실행 안 함. 스모크 성공 조건 (1)-(3) 평가 불가. 본 실행 안 함. 결과 없음, 해석 없음.

## 2026-12-04 / 024_lehami_pusht_rope / 코드 작성과 로컬 확인, 실제 데이터 실행 없음 (메인 세션)
- 변경점: `lehami/` 신규 (모델, 합성 데이터, 지표, 학습, 평가, thread0 연결부 benchmarks.py, 실행기 experiment.py, 판정 verdict.py). `experiments/024_lehami_pusht_rope` 신규 (config.yaml: 학습 seed 0/1/2, planning seed 99, `approved: false`; run.py; README.md). hypotheses.md 에 후보 T 를 미확정으로 등록. thread0 코드는 수정하지 않았다 (확인에 쓴 커밋 11ba488).
- 결과 (통과 여부만, 측정 지표는 기록하지 않음):
  - lab07: `python -m lehami.evaluate --smoke_test` 통과. 합성 데이터 실험 스모크 (`lehami/configs/synthetic.yaml --smoke`, seed 2개, train / evaluate / plan / untrained) 종료 코드 0.
  - 임시 venv (lab07 위에 hydra-core 1.2.0, einops 0.4.1, gym 0.23.1, pymunk 6.8.0, torchvision 0.29.1 등; lab07 자체는 수정하지 않았고 venv 는 지웠다) 에서 thread0 의 실제 로더, DINOv2, MPC-CEM, PushT 시뮬레이터로 024 config 의 스모크: PushT 픽스처 (시뮬레이터로 만든 8 + 8 에피소드) seed 0/1 의 train / evaluate / plan 과 untrained 종료 코드 0, 세 planning 실행의 시작/목표 쌍 동일. Rope 픽스처 (형식만 맞춘 가짜 프레임) seed 0/1 의 train / evaluate 종료 코드 0.
  - baseline 단계: thread0 의 planning_main 을 모델 로더만 LeHami 어댑터로 바꿔 실행해 통과 (thread0 의 DINO-WM predictor 가 CUDA 를 요구). 빈 체크포인트 파일로는 단계가 종료 코드 1 로 실패하고 results 에 오류가 남는 것을 확인.
  - 판정 규칙 (`lehami/verdict.py`): 충족, 미충족, 스모크, 결과 누락, 단계 실패, 쌍 수 불일치, 대조 평균 0, 부동소수 경계의 동작 확인.
  - 실행하지 않은 것: 실제 PushT / Rope 데이터, GPU 와 AMP, Rope planning (FleX 없음), DINO-WM 체크포인트 로딩, 실제 Drive 업로드, Python 3.9 + torch 2.3 (문법 호환만 검사). results.json 없음.
- 작성 중 고친 것: 대조 단계 이름을 `null` 로 두었더니 YAML 이 빈 값으로 읽어 단계가 조용히 빠졌다. 이름을 `untrained` 로 바꾸고 config 의 모르는 단계 이름은 오류로 처리한다.
- 해석: 없음 (결과 없음). 가설 확정, 학습 설정, GPU 본 실행은 사람 승인 대기.

## 2026-12-04~05 / 024_lehami_pusht_rope, 025_lehami_alpha_sweep / RunPod 실행 준비와 PushT 본 실행 시작, 진행 중 (메인 세션)
- 승인: 024 `approved: true` (89fb36d, 사용자 "Smoke, then main if passing", 상한 $30), 025 가설 U 확정과 `approved: true` (f2ebc56, 사용자 "confirmation of the hypothesis on 025"). 실행 순서 PushT 024 → 025 → Rope (사용자 아침 마감, 2026-12-04).
- pod: 메인 세션이 만든 pod 는 모두 시작 실패 또는 품절로 삭제 (A40 1, L40S 3 (그중 1개는 생성 루프 버그로 생긴 중복), A100 1; A6000/L40 품절). 실제 실행은 사용자가 콘솔에서 만든 L40S pod `rmloujd1og6qax` ($1.09/h, 컨테이너 디스크 300 GB, cgroup cpu.max 13.6 코어, memory.max 125 GB). 메인 세션의 자동 설정 스크립트는 install_env 의 mujoco tar 소유권 오류로 3회 실패 후 중단, 이후 사용자가 수동 설정 (`--no-same-owner`).
- 실행 환경 (실행 중 프로세스의 /proc 환경, `/root/exp024/run_env.sh`): DINO_ENV=/workspace/dinowm/envs/dino_wm, DATASET_DIR=/workspace/dinowm/data, DINO_CKPT=/workspace/dinowm/checkpoints, DINO_WORK=/root/exp024/dinowm (TORCH_HOME, 프레임 캐시), thread0 11ba488.
- 스모크: PushT `--smoke --datasets pusht` 의 failed_stages `[]` (사용자 화면 확인). 이후 PushT 본 실행 시작 (f2ebc56 → bbe08b1).
- 속도 변경 (결과 데이터 불변 주장, 근거는 아래): num_workers 16 → 64 (eb220ae) 에서 seed 0 train 이 DataLoader worker SIGKILL 로 실패 (cgroup memory.peak = memory.max). 12 로 변경 (bbe08b1). epoch 1/2/3 time_s 1745/1799/2052 (epoch 3 은 캐시 빌드와 CPU 공유). 원인: 샘플마다 mp4 디코딩 (thread0/datasets/pusht_dset.py), 13.6 코어 상한.
- 프레임 캐시 (사용자 승인 2026-12-05): `lehami/frame_cache.py` (ddd3a52, 3b3b99e). 무압축 예상 327.9 GiB 가 여유 260.7 GiB 를 넘어 거부, 프레임별 zlib level 1 로 변경. 빌드 18685 + 21 에피소드, 12.1 GiB, 오류 0. `--verify 200`: 프레임 200, 아이템 36 비교, 불일치 0. `--check` 통과. epoch 3 저장 (16:39 UTC) 직후 중단, 3b3b99e 로 재시작 (16:40 UTC), "resuming after epoch 3", epoch 4 time_s 257.
- PushT 본 실행 시도 횟수 (CLAUDE.md 재시도 한도 기준): 1회째 64 workers 실패, 2회째 12 workers (캐시 적용 위해 epoch 경계에서 중단, 이어 하기).
- 해석: 없음 (결과 없음, 진행 중).

## 2026-12-05 / 027_lehami_proprio_rollout / 코드 작성과 CPU 회귀 확인, 실제 데이터 실행 없음 (experimenter 작성, 메인 세션 실행)
- 변경점: `lehami/` 9개 파일에 proprio (기본값 끔), config 섹션 (`--section`), 기준 실험 결과와의 비교 (`gain_over_reference`, `paired_difference` 의 `models`, cloth probe 의 기준 복사) 를 넣었다 (1단계, 다른 experimenter 세션). `experiments/027_lehami_proprio_rollout` 신규: config.yaml 과 README 뼈대 (메인 세션; seeds 0/1/2, `approved: false`), run.py, selftest.py, .gitignore, CHANGES.md, README 의 세 절 (2단계). 파일별 이전 / 이후 동작, 024 / 025 / 026 대비 config 차이, 명세와 다른 점은 `experiments/027_lehami_proprio_rollout/CHANGES.md` 에 있다. hypotheses.md 의 후보 W 는 메인 세션이 미확정으로 등록했다. 024 / 025 / 026 폴더와 thread0 는 수정하지 않았다.
- 결과 (통과 여부만, 측정 지표는 기록하지 않음; WSL, conda lab07, CPU, 변경 전 커밋 c0847a1 과 비교):
  - 비트 동일 학습 (`python -m lehami.train --synthetic ...` 2 epoch, 변경 전후): `metrics.jsonl` 이 `time_s` 를 빼고 같음, `best.pt` 의 `model_state` 72 개 텐서 모두 `torch.equal`, `model_config` 는 `proprio_dim: 0` 만 더해짐. 비교 스크립트 0 failed.
  - 변경 전 `best.pt` 가 새 `load_model` 로 읽힘.
  - 기존 selftest (변경 전과 같은 수): `lehami.evaluate --smoke_test` SMOKE TEST PASSED, 025 selftest 36 passed 0 failed, 026 selftest 74 passed 0 failed, `lehami.frame_cache_selftest` 20 passed 0 failed 1 skipped.
  - 1단계 새 기능 점검 스크립트 (`/tmp/exp027_step1_check_d.py`): 123 passed, 0 failed. 바뀐 `lehami` 파일 9개의 CR 바이트 0.
  - 새 selftest (`experiments/027_lehami_proprio_rollout/run.py --selftest`): 191 passed, 0 failed. 첫 실행은 189 passed, 2 failed (새 파일의 CRLF 줄바꿈을 잡은 검사 2건), LF 로 바꾼 뒤 다시 실행한 값.
  - 커밋 상태: 로컬 master 에 3fa040f (`lehami` 파일 7개, 027 폴더, 명세, notes) 와 ac8e32a (두 cloth 파일의 027 변경) 가 있고 push 하지 않았다 (사용자 결정: pod 의 024 / 025 / 026 이 끝난 뒤). 경위: 다른 세션의 커밋 bcb9482, e8ed67c 에 두 cloth 파일의 027 변경이 의존 파일 없이 들어가 origin/master 에서 026 이 실패했고 (e8ed67c 트리에서 026 selftest 종료 코드 1, TypeError), 그 세션이 f3faa88 로 되돌렸다. ac8e32a 를 꺼낸 트리에서 025 selftest 36 passed 0 failed, 026 74 passed 0 failed, 027 191 passed 0 failed.
- 실행하지 않은 것: 실제 PushT / cloth 데이터, GPU 와 AMP, pod, thread0 의 실제 로더 / `Preprocessor` / planner (proprio 경로, `plan.pairs_file`), 024 / 026 의 실제 기준 결과 읽기, 실제 Drive 업로드, Python 3.9 + torch 2.3 (문법 파싱만 검사), 스모크와 본 실행. results.json 없음.
- 해석: 없음 (결과 없음). 가설 후보 W 확정, GPU 실행은 사람 승인 대기.
- 커밋: experimenter 는 커밋하지 않았다. 메인 세션이 사용자 승인 뒤 경로를 지정해 커밋했다 (위 "커밋 상태"). index 에 staged 되어 있던 다른 작업은 건드리지 않았다. push 는 하지 않았다.

## 2026-12-05 / 028-041 (DINO-WM 베이스라인, 1차 / 2차 업그레이드) / 실험 14개 설계, 실행 없음 (메인 세션)
- 변경점: 사용자 계획서 (2026-12-05) 를 실험 폴더 14개로 나눴다 (`experiments/028_b1_dinowm_pusht` - `041_d2_dmc_ballcup_data`; 폴더마다 `config.yaml`, `README.md`, `.gitignore`). 공통 명세 `notes/specs/exp028_041_program_spec.md`, 가설 후보 X 를 `notes/hypotheses.md` 에 미확정으로 등록. 모든 config 는 `approved: false`. 사용자 선택 (질문 폼): 트랙 접두어 폴더명으로 028 부터 (계획서의 Exp 026 / 027 이 기존 026 / 027 폴더와 겹침), DMControl 수집은 태스크별 2개, 31a / 31b 분리, 설계 뒤 experimenter 구현까지.
- 코드로 확인한 것 (master 9d6f23b): Z_V 단일 프레임 / Z_K 차분 분리, 4 step rollout loss, 감쇠 게이트 옵션, N_K / N_V 개별 설정은 024 코드에 이미 있다. AdaLN-Zero, EMA, Z_V self-attention, CEM 탐색 러너, 효율 / 장기 rollout 측정, DMControl 전체는 없다. `thread0` 의 MPC 는 반복마다 성공을 판정하므로 action chunk 를 줄이면 판정 횟수가 늘어난다 (명세 4.2 에서 판정 시점을 고정).
- 결과: 없음. 계획서에 적힌 값 (024 평균 0.56, seed 별 0.68 / 0.40, vision-only DINO-WM 약 0.74) 은 로컬에 `results.json` 이 없어 확인하지 못했고 어떤 기준에도 쓰지 않았다.
- 해석: 없음. 가설 후보 X 확정, 문턱, GPU 실행은 사람 승인 대기. 구현은 experimenter 가 3단계로 진행 (1단계: 모델과 Push-T LeHami 실험, 2단계: 028 DINO-WM, 3단계: DMControl).
- 커밋: 하지 않았다.

## 2026-12-05 / 042_dino_feature_cache / CPU 스모크
- 변경점: `lehami/dino_feature_cache.py`에 frozen encoder 특징 캐시 구축·읽기와 opt-in Trainer 연결을 추가했다. 고정 배치를 사전 검증하고 선택적으로 배치 순서만 섞는다. 원본 thread0는 수정하지 않았고 028 러너에는 연결하지 않았다.
- 결과: 합성 CPU 스모크 두 개 모두 통과했다. `experiments/042_dino_feature_cache/results.json`: train/valid 특징·loss·gradient 최대 절대 차이 각각 0.0. `results_fast.json`: 특징·loss·gradient 최대 절대 차이 각각 0.0, 사전 검증 encoder 호출 10회, 이후 캐시 사용 두 epoch와 검증에서 0회. 미검증 샘플 shuffle 배치와 epoch 경계의 가중치 변경은 오류로 처리되었다.
- 한계: fast 스모크는 모의 모델과 모의 Trainer를 사용했다. 실제 DINO, GPU, 실데이터, 실제 Trainer 학습 경로는 미검증이다. 속도와 저장 공간은 미측정이다. epoch 중 `.data` 또는 공유 storage로 가중치를 바꾸면 즉시 감지된다는 보장은 없다. `approved: false`, 본 실행 없음.
## 2026-12-05 / 028_b1_dinowm_pusht, 024_lehami_pusht_rope / 승인과 결정 기록 (메인 세션)
- 사용자 승인: 028 의 1-GPU 스모크 1회 (`--smoke` 만; 본 실행 아님, `approved: false` 유지).
- 사용자 확인: 024 의 출력 (plan_pairs.pkl, baseline.json, 체크포인트) 과 pod `rmloujd1og6qax` 의 파일 (env, 데이터, 공개 체크포인트, 프레임 캐시) 은 남아 있지 않다. 다시 만들어야 한다.
- 결정: Push-T 평가 쌍은 028 의 `pairs` 단계가 thread0 방식 (planning seed 99, 50쌍) 으로 한 번 만들고, 이후 실험 (024 재실행, 031, 032 등) 이 같은 파일을 읽는다. DINO-WM 공개본의 `default` arm 은 028 에서 직접 실행한다.
- 결정 (사용자 "yes"): 024 재실행 = 3회째이자 마지막 시도 (CLAUDE.md 재시도 한도). 기존 승인과 상한 $30 안. 028 의 쌍 파일을 읽는다. 순서: 028 코드 / CPU 점검 → 새 pod 설정 스크립트 → 028 스모크 → 024 재실행.
- 해석: 없음 (결과 없음).
- 결정 (사용자, 2026-12-05): GPU 배치 (a). 4-GPU pod 에서 GPU 0 = LeHami 작업 순차 (024 seed 0/1/2 → 031 → 032/035/036/037 → DMControl LeHami), GPU 1-3 = DINO-WM (028; 남는 GPU 는 040/041 수집 후 029/030). 028 의 2-GPU 데이터 병렬 학습을 선택 옵션으로 추가 (experimenter A, 기본값 1-GPU, global batch 32 유지 → GPU 3개는 불가).
- 결정 (사용자, 2026-12-05): 1-GPU pod 를 거치지 않고 4-GPU pod 에서 바로 설정 (`pod_setup.sh`) 과 스모크를 한다. pod 는 실험자 A/B/C 의 코드가 끝나고 커밋 / push 된 뒤에 빌린다 (대기 중 과금 방지).
- 결정 (사용자, 2026-12-05): 4-GPU pod 와 network volume 은 메인 세션이 runpodctl 로 만든다.

## 2026-12-05 experimenter C: Push-T 실험 코드 완성 (실행 없음)
- 변경: 024 3차 시도 (외부 쌍 파일 `plan.pairs_file` = 028 의 `plan_pairs.pkl`, 없으면 planning 단계만 waiting, sha256 기록), 031 (`lehami/pusht_tune.py`), 032/035/036/037 (`lehami/pusht_runner.py`, `pusht_eval.py`, `pusht_protocol.py`, `pusht_mpc.py`). 각 폴더의 CHANGES.md 에 파일, 편차, GPU 에 필요한 것.
- 결과: 실행한 것은 CPU 합성 selftest 뿐이다. 024 16/0, 031 50/0, 032 80/0, 035 81/0, 036 82/0, 037 81/0. 기존 025 36/0, 026 74/0, 027 191/0, `lehami.evaluate --smoke_test`, frame_cache 20/0/1 은 변경 전후 같다. 새 옵션 없는 `lehami.train --synthetic` 은 9d6f23b 와 metrics / best.pt 가 비트 단위로 같다. GPU, pod, thread0 실제 경로, 실제 데이터는 실행하지 못했다. `results.json` 없음, 모든 config `approved: false` (024 는 true).
- 결정 (사용자, 2026-12-05): 후보 X 확정 (notes/hypotheses.md). 028-041 의 코드 (experimenter A/B/C) 커밋 / push 승인. 040/041 수집은 로컬 CPU (약 6-7 시간 추정) 대신 GPU pod 에서 한다. config 의 `approved` 는 스모크로 비용을 잰 뒤 본 실행 승인 때 바꾼다.
