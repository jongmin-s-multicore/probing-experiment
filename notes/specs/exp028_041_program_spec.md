# 실험 028-041 공통 명세: DINO-WM 베이스라인, 1차 / 2차 모델 업그레이드, 공정 비교 프로토콜

- 작성: 메인 세션 (Copilot), 2026-12-05. 사용자 계획서 (2026-12-05, "실험 024~025 이후의 전체 실험 계획") 를 실험 폴더 14개로 나눈 것이다.
- 상태: 설계. 가설과 문턱은 모두 메인 세션의 제안값이고 사용자 확정 전이다 (`notes/hypotheses.md` 후보 X). 모든 config 는 `approved: false`.
- 이 문서는 experimenter 의 구현 계약이다. 각 실험의 `config.yaml` 값 (seed, 판정 기준, 프로토콜) 과 이 문서가 다르면 구현하지 말고 `CHANGES.md` 에 적어 보고한다.
- 이 문서를 쓰기 전에 본 결과: 024 / 025 / 026 / 027 의 측정 결과는 보지 않았다 (로컬에 `results.json` 이 없다). 계획서에 적힌 값 (024 평균 0.56, seed 별 0.68 / 0.40, vision-only DINO-WM 약 0.74) 은 사용자가 준 값이고 로컬 파일로 확인하지 못했다. 이 문서와 config 의 어떤 기준에도 쓰지 않는다. 기준은 실행 시점에 기준 실험의 결과 파일에서 읽는다.

## 1. 실험 목록과 계획서 ID 의 대응

계획서의 Exp 026, 027 은 이미 있는 `026_lehami_cloth_size`, `027_lehami_proprio_rollout` 과 번호가 겹친다. 기존 폴더는 바꾸지 않고 028 부터 새 번호를 쓴다 (사용자 선택 2026-12-05: 트랙 접두어 폴더명, DMControl 수집 2개 분리, 31a / 31b 분리).

| 폴더 | 계획서 ID | 트랙 | 데이터 | 내용 | 학습 seed |
|---|---|---|---|---|---|
| `028_b1_dinowm_pusht` | B-1 | 베이스라인 | Push-T | vision-only DINO-WM 학습과 planning, proprio 포함 공개본은 참고 행 | 0 |
| `029_b2_dinowm_cartpole` | B-2 | 베이스라인 | Cartpole-swingup | 040 데이터로 DINO-WM 학습, 수직 정지 목표 MPC | 0, 1, 2 |
| `030_b3_dinowm_ballcup` | B-3 | 베이스라인 | Ball-in-cup-catch | 041 데이터로 DINO-WM 학습, 컵 안 정지 목표 MPC | 0, 1, 2 |
| `031_s1_pusht_cem_tune` | Exp 026 | 1단계 | Push-T | 024 체크포인트로 CEM 설정 탐색 (재학습 없음) | 024 의 0, 1, 2 |
| `032_s1_pusht_upgrade1` | Exp 027 | 1단계 | Push-T | 1차 모델 (U1) 학습과 planning | 0, 1, 2 |
| `033_s1_cartpole_upgrade1` | Exp 028 | 1단계 | Cartpole-swingup | U1 학습, λ_K = 0 대 λ_K > 0 | 0, 1, 2 |
| `034_s1_ballcup_upgrade1` | Exp 029 | 1단계 | Ball-in-cup-catch | U1 학습과 planning | 0, 1, 2 |
| `035_s2_pusht_upgrade2` | Exp 030 | 2단계 | Push-T | 2차 모델 (U2, vision-only) 학습과 planning | 0, 1, 2 |
| `036_s2_pusht_damping` | Exp 031a | 2단계 | Push-T | U2 + 감쇠 게이트 | 0, 1, 2 |
| `037_s2_pusht_proprio` | Exp 031b | 2단계 | Push-T | U2 + proprio | 0, 1, 2 |
| `038_s2_cartpole_upgrade2` | Exp 032 | 2단계 | Cartpole-swingup | U2 학습, 033 이 고른 λ_K | 0, 1, 2 |
| `039_s2_ballcup_upgrade2` | Exp 033 | 2단계 | Ball-in-cup-catch | U2 학습과 planning | 0, 1, 2 |
| `040_d1_dmc_cartpole_data` | (수집 규칙) | 데이터 | Cartpole-swingup | SAC 학습 과정에서 3 구간 궤적 수집 | 0 |
| `041_d2_dmc_ballcup_data` | (수집 규칙) | 데이터 | Ball-in-cup-catch | 같은 규칙 | 0 |

## 2. 코드에서 확인한 것 (2026-12-05, 로컬 master 9d6f23b)

계획서의 문구와 현재 코드가 어긋나는 곳이다. 해석이 아니라 코드 사실이다.

1. Z_V 단일 프레임 / Z_K 차분의 입력 분리는 024 모델에 이미 있다 (`lehami/models/lehami_world_model.py` 의 `TokenExtractor`). 계획서는 이것을 2차 업그레이드에 넣었지만 1차 모델과 2차 모델의 차이가 아니다.
2. multi-step rollout loss 도 024 에 이미 있다 (`train.rollout_horizon: 4`, open-loop rollout 을 매 step 추출 토큰과 비교). 계획서의 "2~4 step" 은 024 의 값 안에 있다.
3. 감쇠 게이트는 옵션으로 있고 꺼져 있다 (`model.damping: false`, `LeapfrogCrossAttentionStep.gamma`).
4. `num_k_tokens`, `num_v_tokens` 는 따로 설정할 수 있다 (024 는 8 / 8).
5. proprio 토큰은 027 의 코드로 들어와 있다 (`model.proprio`, 기본값 끔). 027 은 가설 미확정이고 실행한 적이 없다.
6. 없는 것: AdaLN-Zero 행동 주입, EMA 가중치, drift 뒤 Z_V self-attention, CEM 설정 탐색 러너, planning 시간 / 메모리 측정, 10 / 20 / 40 step open-loop 평가, DMControl 환경 / 데이터 수집 / 데이터 로더 / MPC, DMControl 과 vision-only Push-T 의 DINO-WM 학습 러너.
7. `thread0/planning/mpc.py` 는 실행하지 않은 나머지 계획 (`actions[:, n_taken_actions:]`) 을 다음 CEM 의 평균 초기값으로 넘긴다. 기본 설정은 `horizon == n_taken_actions == 5` 라 넘길 것이 없다. warm-start 는 `horizon > n_taken_actions` 일 때만 의미가 있다.
8. `thread0` 의 MPC 는 반복마다 시뮬레이터의 성공 판정을 읽고, 한 번이라도 성공하면 그 에피소드를 성공으로 센다. `n_taken_actions` 를 줄이면 판정 횟수가 늘어 성공률이 planner 의 질과 무관하게 올라갈 수 있다 (4.2 절에서 고정).
9. λ_K 는 planning 비용에서 Z_K 항의 가중치이고 config 의 `objective.alpha` 와 같은 것이다 (025 의 표기).
10. 로컬 WSL 에는 GPU 가 없다 (`nvidia-smi` 출력 없음). GPU 실행은 pod 에서 한다.

## 3. 모델 정의

| 이름 | 정의 | config 에서 달라지는 키 |
|---|---|---|
| U0 | 024 의 모델 그대로 | (기준) |
| U1 (1차) | U0 + AdaLN-Zero 행동 주입 + EMA 가중치. rollout loss 는 U0 와 같은 4 step | `model.action_injection: adaln_zero`, `train.ema.decay: 0.999` |
| U2 (2차) | U1 + N_V > N_K + drift 뒤 Z_V self-attention 1층 | `model.num_v_tokens: 16`, `model.num_k_tokens: 8`, `model.v_self_attention_layers: 1` |
| U2 + 감쇠 | U2 + 감쇠 게이트 | `model.damping: true` |
| U2 + proprio | U2 + 027 의 proprio 토큰 | `model.proprio: true`, `model.loss_kwargs.proprio_weight: 1.0` |

새 키의 의미 (기본값은 U0 와 같은 동작이어야 한다):

- `model.action_injection`: `tokens` (기본, U0: 행동 토큰 U 를 force block 의 context 에 붙인다) 또는 `adaln_zero`. `adaln_zero` 에서는 U 를 context 에 붙이지 않고, force block (`CrossAttentionBlock`) 의 LayerNorm 을 행동 임베딩 c 로 조건화한다: 정규화 뒤 `(1 + Δγ(c)) * x + Δβ(c)`, 그리고 attention 과 MLP 의 residual 가지에 `α(c)` 를 곱한다. `Δγ`, `Δβ`, `α` 를 내는 마지막 선형층은 0 으로 초기화한다 (초기에는 force 가 0 이고 leapfrog step 은 Z_V 의 drift 만 남는다). velocity block 에는 넣지 않는다 (U0 에서 행동이 Z_K 를 거쳐서만 Z_V 에 닿는 것과 같게).
- `train.ema.decay`: 0 이면 끔 (기본). 0 보다 크면 optimizer step 마다 모델 가중치의 지수 이동 평균을 갱신하고, 체크포인트에 원 가중치와 EMA 가중치를 모두 저장한다. `train.ema.use_for_eval: true` 이면 `evaluate`, `rollout_long`, `plan`, `efficiency` 가 EMA 가중치를 쓴다. 학습 재개는 EMA 상태도 이어 받는다.
- `model.v_self_attention_layers`: 0 (기본) 또는 1. sub-step 의 drift (Z_V 갱신) 직후 Z_V 토큰끼리의 pre-norm self-attention block 을 한 번 적용한다 (residual).
- `num_v_tokens != num_k_tokens` 가 모든 경로 (추출, rollout, loss, planning 비용, 판독) 에서 동작하는지 selftest 로 확인한다.

제안값이고 튜닝하지 않은 것: EMA decay 0.999, N_V 16 / N_K 8, AdaLN-Zero 를 force block 에만 넣는 것, rollout 4 step 고정 ("2~4" 를 batch 마다 무작위 길이로 읽지 않았다).

## 4. 공정 비교 프로토콜 (계획서 4절)

### 4.1 통일 조건

- 입력: vision-only 끼리 비교한다. proprio 를 쓰는 모델 (DINO-WM 공개본, 037) 은 별도 행이다.
- 인코더와 해상도: 모든 모델이 frozen DINOv2 ViT-S/14, 224 x 224.
- 데이터: 같은 데이터셋, 같은 train / val 분할, 같은 frameskip (Push-T 5, DMControl 은 기록 step 기준 1).
- 평가 쌍 / 초기 상태: 같은 파일. Push-T 는 024 의 `plan_pairs.pkl` (planning seed 99, 50쌍). DMControl 은 5절.
- 학습량은 같게 맞출 수 없다 (모델과 학습 코드가 다르다). optimizer step 수, 표본당 프레임 수, 학습 wall-clock 을 모든 모델에 대해 기록한다.

#### DINO-WM 학습 비용 절감 (요청 사항, 미구현)

- 학습할 때 decoder 를 끄는 경로를 지원한다. `has_decoder: false` 와 함께
  `model.train_decoder: false` 를 지정해야 체크포인트 저장 시 없는 decoder optimizer 를
  참조하지 않는다. 기존 decoder 손실은 detach 된 latent 를 사용하지만, 초기화와 난수
  사용까지 포함한 학습 동등성은 검증 전이다. 영상은 simulator 프레임으로 따로 만든다.
- frozen DINO 특징 캐시는 결정적 변환과 동일한 encoder 가중치·모드·정밀도에서만 사용한다.
  Push-T 기본 transform 은 resize, center crop, normalize 이다. 단, 기존 모델의
  `train()` 은 frozen encoder 도 train 모드로 바꾸므로 특징의 결정성을 별도로 검증해야
  한다. 캐시와 원 경로의 특징, loss, gradient 및 작은 학습 결과를 비교하고, 데이터 분할,
  frame ID, 전처리, encoder 가중치 해시, 저장 dtype 이 다르면 거부한다.
- 혼합정밀은 선택 옵션으로 구현하고 사용 여부와 dtype 을 기록한다. 수치적 차이가 있으므로
  원 경로와 정확히 같다고 간주하지 않는다. 비용 절감이나 공정성은 검증 전 주장하지 않는다.
- proprio Push-T 의 공개 체크포인트와 024 평가 결과는 입력 조건, 쌍, 설정 및 출처를 검증한
  경우에만 재사용한다. vision-only 및 DMControl 기준선에는 해당하지 않는다.
- 028/029/030 의 실제 학습 runner 와 위 최적화는 아직 구현되지 않았다.

### 4.2 Push-T 의 planning 예산과 성공 판정

- 예산: 에피소드당 실행 행동 50개 (frameskip 5 에서 env step 250). 024 의 `max_iter 10 x n_taken_actions 5` 와 같다. `n_taken_actions = k` 이면 `max_iter = 50 / k`.
- 성공 판정: 실행 행동 5개마다 한 번, 모두 10번 (`success_check.every_actions: 5`). `k < 5` 인 설정도 같은 10 시점에서만 성공을 판정하고 에피소드를 멈춘다. `k = 5` 에서는 024 와 같은 동작이다. 판정 시점을 맞추지 않은 값은 보고하지 않는다.
- 탐색 쌍과 평가 쌍을 나눈다. 설정 선택은 planning seed 100 의 20쌍 (025 의 탐색 쌍과 같은 방식) 에서만 하고, 평가 쌍 (seed 99, 50쌍) 은 선택에 쓰지 않는다.

### 4.3 planner 비교의 세 arm

모든 Push-T 모델 실험 (028, 032, 035, 036, 037) 이 같은 이름의 arm 으로 planning 한다.

| arm | 설정 | 용도 |
|---|---|---|
| `default` | `thread0` 의 `pusht_mpc` (H 5, k 5, S 300, top 30, opt 30, 10 반복) | DINO-WM 저자가 정한 설정. 024 의 값과 바로 비교된다 |
| `tuned` | 031 이 고른 설정 (`experiments/031_s1_pusht_cem_tune/outputs/selected_planner.json`) 을 모든 모델에 같게 | 같은 CEM 하이퍼파라미터 비교. LeHami 로 고른 설정이라 LeHami 에 유리할 수 있다 |
| `wallclock` | LeHami 만. `tuned` 설정에서 S 를 {300, 600, 1200, 2400, 4800} 중 측정한 계획 시간 (ms / 실행 행동) 이 DINO-WM `default` 의 값을 넘지 않는 가장 큰 값으로 | 같은 시간 예산 비교. 판정에 쓰지 않고 보고한다 |

- DINO-WM 과의 우열을 판정하는 기준은 `default` 와 `tuned` 두 arm 에서 모두 충족해야 한다.
- `wallclock` 의 S 는 탐색 쌍 2개로 시간을 재서 정하고 (성공률은 보지 않는다), 정한 뒤 평가 쌍에서 한 번 실행한다.

### 4.4 planning 효율 (`efficiency` 단계)

- rollout 토큰 수: DINO-WM 은 프레임당 패치 토큰 수 x context 프레임 수 (코드에서 읽는다), LeHami 는 N_V + N_K (proprio 토큰 포함 시 따로 표기).
- 계획 시간: MPC 의 계획 한 번 (CEM 전체) 의 wall-clock 을 `torch.cuda.synchronize()` 뒤에 재고, 실행 행동 수로 나눈 ms / 행동. world model rollout 만의 시간과 전체 (인코딩, 비용 계산 포함, 시뮬레이터 제외) 를 따로 기록한다. 에피소드 1개, 계획 5번의 중앙값, 첫 번은 버린다.
- 추가 요청: 기존 배치 planning 의 누적 시간을 배치의 에피소드 수로 나눈 에피소드당
  **배분 평균 시간**도 기록한다. 각 배치 크기, 측정 범위 및 simulator 평가 포함 여부를
  함께 기록한다. 이는 독립 실행한 개별 에피소드의 실제 지연 시간이 아니며, 위의 단일
  에피소드 효율 측정과 별개다. 이 추가 기록은 아직 구현되지 않았다.
- GPU 메모리: 같은 구간의 `torch.cuda.max_memory_allocated()`.
- 조건: 다른 작업이 없는 GPU, 같은 GPU 모델, 같은 arm 설정. GPU 이름과 드라이버를 결과에 적는다. GPU 모델이 다르면 서로 비교하지 않는다.

### 4.5 open-loop 장기 rollout (`rollout_long` 단계)

- 검증 분할에서 실제 행동으로 10 / 20 / 40 step open-loop rollout. 시작은 프레임 한 장 (planner 와 같은 조건) 과 모델의 history 전체 두 가지.
- 모델마다 latent 공간이 달라 (DINO-WM 은 패치 특징, LeHami 는 Z 토큰) latent MSE 를 모델 사이에 직접 비교할 수 없다. 두 지표를 쓴다.
  1. 상태 판독 오차 (주 지표): 실제 프레임을 인코딩한 latent 에서 시뮬레이터 상태 (Push-T: agent 위치, 블록 위치와 각도. Cartpole: cart 위치, pole 각도의 sin / cos. Ball-in-cup: 컵과 공의 위치) 를 읽는 ridge probe 를 학습 분할에서 학습하고, 예측 latent 에 적용한 오차. 물리 단위라 모델 사이에 비교된다. step 0 (실제 프레임) 의 판독 오차를 함께 보고한다.
  2. 상대 latent 오차 (보조): `MSE(예측_t, 실제_t) / MSE(실제_0, 실제_t)`. 분모는 시작 latent 를 그대로 둔 예측의 오차다. 모델 안에서만 의미가 있다.
- Push-T 는 가장 짧은 에피소드가 49 프레임 (frameskip 5 에서 9 프레임) 이라 10 / 20 / 40 step 은 긴 에피소드에서만 잴 수 있다. horizon 마다 쓴 에피소드 수를 보고한다.

### 4.6 통계 보고

- 모든 값을 seed 별로 보고하고, 평균과 표준편차 (ddof 1) 를 함께 적는다. seed 3개이므로 유의성을 주장하지 않는다.
- 모델 사이의 차이는 같은 평가 쌍 / 초기 상태 위의 짝 차이로 계산하고 쌍 bootstrap 95% 구간 (10,000 회, seed 0) 을 함께 보고한다. 판정은 config 의 문턱으로 하고 구간은 보고용이다.
- Push-T 50쌍의 이항 표준오차는 약 0.04-0.07 이다. 문턱 0.05-0.10 의 차이는 이 범위 안이다.

## 5. DMControl

### 5.1 환경과 데이터 (040, 041)

- `dm_control.suite` 의 `cartpole` / `swingup`, `ball_in_cup` / `catch`. 한 에피소드는 env step 1000, action repeat 4 (같은 행동을 env step 4번), 기록 step 250. 기록 step 마다 224 x 224 RGB 프레임, 행동, 물리 상태 (qpos, qvel), 보상 (4 env step 의 합과 마지막 값) 을 저장한다.
- 정책: 상태 입력 SAC (torch 로 직접 구현, 새 의존성은 dm_control 과 mujoco 뿐). agent seed 0. env step 300,000 까지 학습하며 10,000 step 마다 정책을 저장하고 잡음 없이 10 에피소드 평가한다.
- 수집 (900 에피소드, 계획서의 500-1,000 안):
  - `early` 300: 균등 무작위 행동.
  - `mid` 300: 평가 return 이 [200, 600] 인 저장 정책들 (여러 개면 고르게 나눠 쓴다) + 행동 잡음 표준편차 0.1.
  - `late` 300: 평가 return 800 이상인 마지막 저장 정책 + 행동 잡음 표준편차 0.3.
  - 구간에 맞는 저장 정책이 없으면 가장 가까운 것을 쓰고 `band_missed: true` 를 남긴다 (수용 기준 미달).
- 분할: 에피소드 단위 9 : 1 (seed 0), 구간별로 층화.
- 목표 이미지: Cartpole 은 cart 가운데, pole 수직, 속도 0. Ball-in-cup 은 공이 컵 안에 정지한 상태. 물리 상태를 직접 설정해 렌더링한 한 장을 데이터셋과 함께 저장하고, 모든 실험이 이 파일을 읽는다.
- 산출물: `outputs/dataset/` (프레임은 `lehami/frame_cache.py` 와 같은 무손실 압축), `manifest.json` (에피소드 목록, 구간, 분할, 파일 sha256, 전체 sha256). 이 데이터를 쓰는 모든 실험은 `--check` 에서 manifest 의 sha256 을 읽어 결과에 기록하고, 같은 태스크의 실험끼리 값이 다르면 판정이 `not_evaluable` 이다.
- 수용 기준 (가설이 아니라 데이터 점검): 구간별 에피소드 수가 맞다, `band_missed` 가 없다, `late` 구간의 평균 return 이 600 이상이다, 전체 기록 step 중 목표 근처 (5.3 의 `reach` 조건) 의 비율이 0.10 이상이다.

### 5.2 MPC (모든 DMControl 모델 실험)

- 새 러너 (`dmc_mpc`). 모델과 무관한 CEM 한 벌을 DINO-WM 과 LeHami 가 어댑터로 같이 쓴다. `thread0` 의 `MPCPlanner` 는 쓰지 않는다 (매 반복 처음부터 다시 시뮬레이션하고 성공 시 멈추는 구조라 return 측정에 맞지 않는다).
- 평가: 초기 상태 20개 (`env.reset` seed 1000-1019), planning seed 99, 에피소드 전체 (기록 step 250) 를 멈춤 없이 실행.
- 탐색용 초기 상태: seed 2000-2009 (10개). 설정이나 λ_K 를 고를 때만 쓴다.
- CEM (제안값, 튜닝 안 함): H 10, k 5, S 300, top 30, opt 10, warm-start 켬. 두 모델에 같다. 값의 근거는 DINO-WM 의 계획 시간이다 (추정, 스모크에서 잰다).
- 관측 이력: 계획 시점마다 두 모델 모두 최근 프레임 2장을 받는다 (에피소드 첫 계획은 첫 프레임을 두 번).
- 비용: LeHami 는 `MSE(Z_V) + λ_K * MSE(Z_K)` (목표 이미지 한 장의 Z_K 는 움직임 없는 값). DINO-WM 은 시각 latent 의 MSE (`thread0` 의 objective, proprio 항 없음). 둘 다 계획의 마지막 step 에서.
- `wallclock` arm 과 `efficiency`, `rollout_long` 은 4절과 같다.
- 대조: `random` (같은 초기 상태에서 균등 무작위 행동, planner 없음).

### 5.3 지표

- `return`: env 보상의 합 (0-1000).
- `reach`: 보상이 문턱 이상인 env step 이 한 번이라도 있는 에피소드의 비율. 문턱은 Cartpole 0.8, Ball-in-cup 1.0 (보상이 0 / 1).
- `hold`: 마지막 env step 200 개 중 보상이 문턱 이상인 비율의 에피소드 평균.

### 5.4 λ_K (033, 034, 038, 039)

- 분산비 `r` 은 025 의 정의대로 학습 seed 마다 검증 분할에서 잰다 (`r = Var(Z_V 의 상태 간 차이) / Var(Z_K 의 상태 간 차이)`).
- 033 의 판정 arm: λ_K = 0 과 λ_K = r. 결과를 보고 고르지 않는다.
- 033 은 탐색용 초기 상태에서 λ_K ∈ {0, 0.3r, r, 3r} 의 평균 return 을 재고 가장 높은 배수를 `outputs/selected_lambda.json` 에 쓴다 (동률이면 작은 배수). 038 은 이 배수를 자기 `r` 에 곱해 쓴다.
- 034, 039 는 자기 탐색용 초기 상태에서 {0, r} 중 하나를 고른다.

## 6. 의존 관계와 GPU 배정

의존은 파일로만 한다. 단계 단위로 보면 학습은 대부분 바로 시작할 수 있고, planning 과 판정이 기다린다.

| 실험 | 바로 시작할 수 있는 단계 | 기다리는 단계와 필요한 파일 |
|---|---|---|
| 040, 041 | 전부 | 없음 |
| 031 | 전부 | 024 의 `outputs/pusht/s{0,1,2}/train` 체크포인트와 `plan_pairs.pkl` |
| 028 | `train`, `default` arm, `rollout_long`, `efficiency` | `tuned` arm ← 031 |
| 032, 035, 036, 037 | `train`, `evaluate`, `rollout_long`, `default` arm | `tuned`, `wallclock` arm ← 031, `wallclock` 과 판정 ← 028, 판정 ← 기준 실험 (032 ← 031, 035 ← 032, 036 / 037 ← 035) |
| 029, 033, 038 | 없음 | 전부 ← 040. 033 / 038 의 판정 ← 029, 038 의 planning ← 033 |
| 030, 034, 039 | 없음 | 전부 ← 041. 034 / 039 의 판정 ← 030 |

- 처음에 동시에 띄울 수 있는 것: 028, 031, 032, 035, 036, 037, 040, 041 (GPU 8개). 040 / 041 이 끝나면 029, 030, 033, 034, 038, 039 (GPU 6개).
- 실험마다 GPU 1개: `run.py --gpu N` 이 torch 를 불러오기 전에 `CUDA_VISIBLE_DEVICES` 를 정한다. seed 3개는 그 GPU 에서 차례로 돈다.
- 기다리는 단계는 필요한 파일이 없으면 실패가 아니라 `waiting` 으로 기록하고 종료 코드 2 로 끝난다. 같은 명령을 다시 실행하면 끝난 단계는 건너뛰고 이어 간다.
- pod 가 다르면 기준 실험의 출력은 Drive (`gdrive_rw:exp028_041_work/<실험 이름>`) 에서 받는다 (`run.py --fetch-deps`).

## 7. 구현 규칙 (experimenter)

1. 기본값 불변: 새 키를 주지 않으면 024 / 025 / 026 / 027 의 동작이 비트 단위로 같아야 한다. 027 때와 같은 확인을 한다 (변경 전후 `python -m lehami.train --synthetic` 의 `metrics.jsonl` 과 `best.pt` 텐서 비교, 025 / 026 / 027 selftest 의 통과 수 유지).
2. 024-027 폴더와 `thread0` 는 수정하지 않는다. DINO-WM 학습에 필요한 새 env / dataset 설정은 `lehami/` 안에 두고 hydra override 나 search path 로 넣는다.
3. 커밋과 push 는 하지 않는다. pod 에서 024 / 025 / 026 이 origin/master 로 돌고 있고 로컬 master 는 3 커밋 앞서 있다. index 에 staged 된 다른 작업 (`experiments/001_*`) 은 건드리지 않는다.
4. 줄바꿈은 LF. Python 3.9 문법.
5. 폴더마다 `run.py` (`--check`, `--smoke`, `--selftest`, `--gpu`, `--stages`, `--force`, `--no_upload`, `--fetch-deps`), `selftest.py` (CPU, 실제 데이터와 `thread0` 없이), `.gitignore`, `CHANGES.md`. 공통 코드는 `lehami/` 에 두고 폴더의 `run.py` 는 얇게 둔다.
6. `approved: false` 이면 본 실행을 거부한다. `results.json` 은 실제 실행의 결과로만 쓴다. 빈 결과나 자리 표시 값을 쓰지 않는다. 스모크는 `results_smoke.json`.
7. config 의 seed, `criteria`, 프로토콜 값은 바꾸지 않는다. 코드가 읽는 키 이름을 바꿔야 하면 값은 그대로 두고 `CHANGES.md` 에 적는다.
8. experimenter 는 결과를 해석하지 않는다. 통과 여부와 실행하지 못한 것을 `notes/log.md` 에 적는다.
9. 판정 규칙 (`lehami/verdict.py` 에 추가):
   - `mean_gain`: seed 평균(이 실험) − seed 평균(기준) ≥ `margin`. 같은 평가 쌍 / 초기 상태, 같은 arm. `arms: [default, tuned]` 처럼 여러 arm 이면 모두 충족해야 한다.
   - `seed_range_ratio`: (seed 간 최대 − 최소)(이 실험) / (seed 간 최대 − 최소)(기준) ≤ `max_ratio`. 기준의 범위가 0 이면 `not_evaluable`.
   - `gate`: 전제. 미달이면 그 실험의 판정이 `not_evaluable`.
   - 기준 결과가 없거나 실패, 쌍 / 초기 상태 / 데이터 sha256 / planner 설정이 다름, 스모크: `not_evaluable`. 경계 허용차 1e-9.

## 8. 확인 필요 (사용자 결정 대기)

1. 가설 후보 X 의 모든 문턱 (Push-T 0.05 / 0.10 / 0.00, DMControl return 50 / 100, hold 0.10, 범위 비 0.5).
2. 3절의 제안값 (EMA decay, N_V / N_K, AdaLN-Zero 위치, rollout 4 step 고정).
3. U1 은 AdaLN-Zero 와 EMA 를 한꺼번에 넣는다. 어느 것이 원인인지 주장하려면 단일 요인 대조가 더 필요하다 (지금은 없다).
4. 028 의 DINO-WM 학습 seed 는 1개다 (학습 비용 미측정). DINO-WM 쪽에는 seed 간 표준편차가 없다.
5. 028 의 학습 설정은 공개 체크포인트의 `hydra.yaml` 을 그대로 쓰고 proprio 만 뺀다. 비용은 스모크로 재서 보고한다.
6. Push-T 에서 λ_K 는 0 으로 둔다 (025 의 결과를 보지 않았다).
7. DMControl 의 action repeat 4, 수집 구간의 return 경계, CEM 설정, 평가 초기 상태 20개.
8. 목표 이미지 한 장으로 swing-up 을 푸는 MPC 가 두 모델 모두에서 실패할 수 있다 (추정). 029 / 030 의 gate (DINO-WM return − random return ≥ 100) 가 이를 걸러 내고, 그때는 비교 자체가 `not_evaluable` 이다.
9. dm_control (mujoco) 과 `thread0` 환경의 mujoco-py 가 같은 conda 환경에서 함께 동작하는지 (pod 에서 확인 필요).
10. 027 (`027_lehami_proprio_rollout`) 과 037 의 관계: 037 은 027 의 proprio 코드를 쓰지만 rollout 구간은 4 로 둔다 (035 와의 차이가 proprio 하나가 되게). 027 을 따로 실행할지는 사용자 결정이다.
