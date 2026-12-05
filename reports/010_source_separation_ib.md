# 실험 010_source_separation_ib 보고서

- 작성: reporter, 2026-11-11
- 지위: **탐색적 대조 실험, 사전 판정 기준은 H-f TOST 하나뿐.** 005 의 "학습된 predictor 와 random-init predictor 가 비슷하다(ours ~ random)" 가 인코더 표현 때문인지 predictor 때문인지를 보려는 설계다. Δ = 0.05 와 과제 시드 [2000, 2001, 2002] 는 결과를 보기 전에 사용자가 확정했다(hypotheses.md 010 "확정 기록"). "원인 위치" 에 대한 판정 규칙은 사전에 없다(README 12행 "사전 기준 없음", 확정 기록은 H-f TOST 만 정의; skeptic C1).
- 사용자 확인(2026-11-11, log.md): **본 실행은 config `pilot: true` 상태 그대로 진행했다.** 그래서 `rj: pilot` 이 true 로 남아 있다. 이 결과를 본 결과로 인정할지는 8절에 둔다.
- 입력: experiments/010_source_separation_ib/{config.yaml, README.md, CHANGES.md, results.json, analysis/{stats_power_effect.txt, stats_power_effect.json, stats_recompute_check.json, fig_power_hf.png}}, notes/reviews/010_prior.md, 010_stats.md, 010_skeptic.md, notes/hypotheses.md ("010" 절 390-395행), notes/log.md (2026-11-11 010 항목), reports/009_positive_control_depth.md (형식).
- **README.md 는 결과 상태의 근거로 인용하지 않았다.** README 는 "코드 작성만, 미실행, 승인 대기"(1행), "Colab 에서는 실행된 적 없다"(44행), "성공 기준: 사전 기준 없음"(12행) 등 실행 후 갱신되지 않은 문구를 갖고 있다. 방법의 의도만 config.yaml 과 대조해 썼다.
- 이 보고서는 새 측정을 하지 않았다. 수치 출처 표기:
  - `rj:` = results.json 의 키 경로. **리포터가 직접 연 범위**: 최상위 필드(`pilot`, `task_seeds_used`, `head_seeds`, `eval_n_inputs`, `tost_delta`, `normalization`), `analysis.representation_scores` 중 pred_out6/random R-IB 행, `analysis.H_f_tost.enc_k12/ours` 앞부분, `analysis.pairwise_differences` 앞 3개 항목, `config_sha256`, `config005_sha256`, `environment`, `code_version`, `interpretation`. 나머지 `rj:` 값은 세 분석가가 results.json 에서 읽었다고 밝힌 값, 또는 stats 의 재계산 출력(`sp:`)과 log.md 가 같은 값을 보여 주는 경우다. 표에 "직접" 이라고 적지 않은 값은 이 중 하나다.
  - `sp:` = analysis/stats_power_effect.txt (리포터가 열어 읽음. stats 가 ib_scores.csv 와 predictions npz 로 독립 재계산, results.json 과의 차는 stats 가 최대 0 으로 보고(`stats_recompute_check.json`, 리포터는 열지 않음)). 이 파일의 `pairwise` 목록은 results.json `analysis.pairwise_differences` 와 같은 값이며, 리포터가 앞 3개 항목을 results.json 에서 직접 대조해 일치를 확인했다.
  - `cfg:` = config.yaml (읽음). `log:` = notes/log.md. `hyp:` = notes/hypotheses.md.
  - `(prior/stats/skeptic n절)` = 해당 분석가가 계산했거나 확인했다고 밝힌 값을 옮긴 것. 별도 표시가 없으면 리포터가 대조하지 않았다.
  - 열지 않은 것: results/ib_scores.csv, results/predictions/*.npz, results/colab/*.json, logs, 코드(`src/exp010/*`, 005 `src/exp005/*`, 004 `src/exp004/*`), 005 results. 코드 줄 번호 인용은 skeptic 의 인용이다. results.json 의 `representation_scores` 와 `pairwise_differences` 의 나머지 항목은 전수 열람하지 않았다.
- 표기: "추정" 또는 "미확인" = 분석가 또는 리포터가 확인하지 못한 주장. 세 분석가는 서로의 파일을 읽지 않고 독립 작성했다. prior 의 문헌 인용은 Vafa et al. 2025 와 DINO-WM 만 초록 수준으로 존재를 확인했고 나머지는 기억 기반 미열람이다(prior 상단, 2.4절, 5절). 이 보고서는 문헌을 근거로 쓰지 않았다.
- 용어: 아래 `supported/refuted/inconclusive` 는 TOST 규칙(90% CI 가 (-Δ, Δ) 안이면 supported, 전부 밖이면 refuted, 그 외 inconclusive)이 붙인 이름이다. 이 단어는 "가설이 입증/기각되었다" 는 뜻이 아니다(분석가 공통 우려, 5절).
- 이 보고서의 어떤 제안도 승인이 아니다. 사람이 결정할 사항은 8절에 모았다.
- 실행 사실(log.md 2026-11-11, `rj`): 사용자 Colab NVIDIA L4(`rj: environment.gpu`), 코드 `d6b03665b8b52659bd845e5c98e676ffc2c6fe98`(`rj: code_version.git_head`), `git_status_dirty` true. 004 `enc_cache` 와 005 `feat` 를 재생성(캐시 4개가 Drive 에 없었음; 188.7 s, 134.5 s), 본 heads 11568.2 s(105 단위 = 과제 시드 3 x head 시드 5 x 표현/기준 모델 묶음, log 기재), report 16.5 s(4200 ib 행), attempts heads 0, report 0 (`log:`). 본 heads 11568.2 s 는 약 3.21 시간(산술)으로 README 추정 3-3.5 시간 안이다.

---

## 1. 한 문단 요약

005 에서 학습된 predictor(ours)와 random-init predictor(random)가 비슷했던 이유를 가르기 위해, 네 표현(학습된 인코더 최종 층 `enc_k12` ours, random-init 인코더 `enc_k12` random, `pred_out6` ours, `pred_out6` random)에 005 와 같은 head/과제/지표(5-A, 5-C)를 적용하고 과제 시드 3개 x head 시드 5개로 H-f TOST(Δ 0.05)와 표현 간 차이를 계산했다. **저장된 판정은 H-f 네 표현 모두 `refuted`** 이다: `enc_k12/ours` d = -0.0880, `enc_k12/random` -0.3025, `pred_out6/ours` -0.0999, `pred_out6/random` -0.0903 (`rj: analysis.H_f_tost`, `sp:`). 표현 간에는 인코더를 random-init 으로 바꾸면 D-IB 가 0.154 떨어지는 반면(enc ours - enc random, refuted), `pred_out6/random` 은 `enc_k12/ours` 와 R-IB -0.0014, D-IB -0.0008 차이로 사실상 같다(`rj: analysis.pairwise_differences`). 학습된 predictor 는 random predictor 보다 R-IB 가 +0.0321 높고 CI [0.0265, 0.0378] 이 0 을 제외하지만 Δ 안이라 `supported` 로 표시되었다. **세 분석가는 계산이 맞고(stats 는 CSV 와 npz 로 독립 재현), 이 결과로 "predictor 학습이 크기 정보를 만들지 못했다" 도 "원인은 인코더" 도 말할 수 없다는 데 일치한다.** 일치하는 핵심: random predictor 는 학습된(고정) 인코더 토큰을 입력받는 잔차 구조라 입력 정보를 거의 통과시킬 것으로 보이며, 그래서 "ours ~ random" 의 random 은 약한 대조군이었을 가능성이 높다(prior 추정, skeptic 추정, 둘 다 직접 측정은 없음). 또 H-f 의 `refuted` 는 "면적 휴리스틱을 쓴다" 는 증거가 아니다(정규화 때문에 휴리스틱 없는 모델의 d 도 0 이 아니다: 선형 oracle -0.158, 면적 head -0.166, 무정보 +0.884). 005 의 H-f `supported` 가 010 에서 `refuted` 가 된 것은 데이터가 아니라 허용폭 규칙이 바뀐 결과다(같은 과제 시드 2000 에서 |d| 가 005 0.0872, 010 0.0887). **갈리는 곳**: (1) 원인 위치의 말투(prior 는 predictor 대조 설계 쪽이라고 읽고, skeptic 은 "분리 불가, 사후 해석" 으로 보고, stats 는 인코더 단계의 D-IB 차이가 predictor 출력에서 사라진 형태로도 읽되 무게를 낮게 둠), (2) 작은 predictor 효과(R-IB +0.032)의 의미, (3) 다음 단계의 우선순위. 결과는 과제 시드 3개(df = 2), 체크포인트 1개, random-init 시드 1개, `pilot: true`, `git_status_dirty: true` 의 조건에서 나왔다. 확신 수준: 계산 재현은 높음(stats), 큰 효과(인코더 random 의 D-IB 하락, enc random 의 d)의 실재는 중간(stats), "ours ~ random" 과 H-f `refuted` 는 낮음~중간(stats), 원인 분리 불가는 높음(skeptic C1), 문헌 연결은 낮음(prior).

---

## 2. 배경과 가설

- 배경: 005 는 5-A/5-C 지표(R-IB, D-IB)에서 학습된 predictor 가 random-init predictor 와 구별되지 않는 결과를 냈다. 005 의 H-f 는 허용폭 `|d| <= 2 x max(sd_head)` 로 `supported` 였고(|d| 0.0872, 허용폭 0.0905; prior 가 reports/005 에서 인용, 리포터 미대조) 이 규칙이 시드 노이즈에 의존한다는 지적이 있었다(reports/005 는 리포터가 이 작업에서 열지 않음, 미확인).
- 질문(hyp: 010): 005 에서 학습된 predictor 와 random-init predictor 가 비슷한 것이 인코더 표현 때문인가 predictor 때문인가.
- 방법(초안 → 확정; hyp: 010): 005 와 같은 head, 과제, 평가 입력(n_eval 900)으로 네 표현을 비교하고, 과제/라벨 시드를 3개로 늘려 변동에 포함. H-f 를 사전에 정한 Δ 로 TOST 판정, 표현 간 D-IB/R-IB 차이를 과제 시드 포함 sd 와 함께 보고.
- 사전 확정 기록(2026-11-10, 사용자 "가설은 제안대로", "010 결과는 아무것도 보지 않음"; hyp: 010 395행): Δ = 0.05, 과제 시드 [2000, 2001, 2002], 판정은 H-f TOST (90% CI 가 (-Δ, Δ) 안이면 supported, 전부 밖이면 refuted, 그 외 inconclusive, 단위 3 미만 not_evaluable). **같은 행에 "GPU 실행 승인은 별도로 받지 않았다(미승인)" 가 남아 있다.**
- 이 실험이 주장하는 것: 네 표현의 5-A/5-C 점수, 과제 시드 변동을 포함한 차이, H-f TOST 상태의 수치다(README 13행). 이 실험은 "원인 위치" 를 판정하는 사전 규칙을 갖지 않는다. "predictor 가 크기를 배우지 못했다" 도, "면적 휴리스틱을 쓴다/안 쓴다" 도 주장하지 않는다(5.1절).
- 참고(반드시 알아야 할 구조; skeptic C1, prior 2.4절): "ours" 인코더는 world model 이 학습한 것이 아니라 **고정(frozen) DINOv2 ViT-S/14** 이다(skeptic, `004/CHANGES.md:19`, `004/src/exp004/stages.py:111` 인용; prior 는 이를 확인하지 못했다고 적고 "확인 필요" 로 남김). 따라서 enc ours 대 enc random 은 "DINOv2 사전학습 대 random ViT" 비교다. 리포터는 코드를 열지 않았으므로 이 사실은 skeptic 의 주장으로 옮긴다.

---

## 3. 설정과 방법 (config 기준)

| 항목 | 값 | 출처 |
|---|---|---|
| 대상 모델 | 002 조건 `multi_60_ind_160`, 학습 seed 0 하나 (캐시 재생성 시 `feat.train_seed` 0, `random_init_seed` 1234) | `cfg:` base; README 30행; skeptic I2 |
| 네 표현 | `enc_k12` ours (004 캐시 `tokens_k12`), `enc_k12` random (`rand_k12`), `pred_out6` ours (005 `feat_pred_out6.npy`), `pred_out6` random (`feat_pred_out6_rand.npy`) | `cfg:` representations |
| 하위 실험 | 5-A, 5-C만 (R-IB, D-IB, D-IB_area=, D-IB_area≠, R-IB_fold). 5-D 는 실행 안 함 | `cfg:` subexps, seeds 주석 |
| 시드 | 전역 0, head [0..4], 과제(task_a) [2000, 2001, 2002], 평가 입력 seed 1000 (고정), `eval.n_inputs` 900 | `cfg:`; `rj: task_seeds_used, head_seeds, eval_n_inputs` |
| 정규화 | R: iid, D: const, `min_gap` 0.05 | `rj: normalization` |
| 판정 | H-f TOST: 단위 = 과제 시드(head 시드 평균), Δ 0.05, α 0.05(단측), `pair_group_hf` all, 표현 간 비교는 `all`, `ood_any` 에서 R-IB, D-IB. df = 2, t 임계값 2.92 | `cfg:` tost; `rj: tost_delta, H_f_tost.*.t_crit` |
| 성공 기준 | 사전 기준 없음 (H-f TOST 상태만 기록) | README 12행; hyp: 010 395행 |
| 실행 환경 | Colab NVIDIA L4 (23.66 GB), Python 3.9.25, torch 2.0.1+cu117, conda 미사용(venv), sklearn null | `rj: environment` |
| 코드 버전 | `git_head` d6b03665b8b52659bd845e5c98e676ffc2c6fe98, `git_status_dirty` **true**, `requested_ref` master, repo_url 공개 저장소. config sha256 ec729572... , config005 sha256 4a6bba0b... | `rj: code_version, config_sha256, config005_sha256` |
| `pilot` | **true** (config 의 "본 실행 전까지 true (사람이 바꾼다)" 가 본 실행 후에도 그대로. 사용자가 이 상태로 본 실행을 진행했다고 확인) | `rj: pilot`; `cfg:` 4행; `log:` |
| 특징 캐시 | 4개 모두 Drive 에 없어 수정 없는 004 `enc_cache`, 005 `feat` 로 재생성. 원래 파일이 없어 비트 단위 비교는 못 함. 로그의 plan 줄 일치만 확인(`plan_lines_equal_to_original_logs` true) | `log:`; README 52행 |
| 005 config sha | 005 config.yaml 의 현재 sha256 이 005/results.json 의 값과 다름, 원인 미확인 | README 52행; CHANGES.md 9행 |

실행에 관한 주의:
- 평가 입력(900개), 학습 시드(0 하나), random predictor 초기화(1234 하나), random 인코더 초기화(하나)는 **고정**이다. TOST 단위인 과제 시드 3개는 5-A 레벨 라벨과 D_k 만 바꾼다(`cfg:` seeds; README "알려진 한계" 1번; stats 2.3절; skeptic I2).
- 노트북은 config `pilot: true` 이면 본 실행을 거부하도록 되어 있다(README 50행). 사용자가 어떤 방식으로 이를 열었는지(`ALLOW_MAIN_WITH_PILOT_TRUE` 등)는 이 입력들에서 찾지 못했다(미확인).
- 본 실행 로그는 `logs/colab_20261110/` 에 있다고 log.md 가 적고 skeptic 이 일부(`heads_20261110-120440.log`)를 읽었다. 리포터는 열지 않았다.

---

## 4. 결과

CI 는 과제 시드 3개(df = 2)에 대한 90% 신뢰구간이다. **독립 반복 단위는 과제 시드 3개이다.** head 시드 5개는 과제 시드 안의 반복이고 독립 단위가 아니다(stats 2.3절). 이 단위에는 평가 입력, 모델 학습 시드, random-init 시드의 변동이 들어 있지 않아서, 보고된 CI 는 실제 불확실성보다 좁을 가능성이 크다(stats 2.3절 추정, skeptic I2, prior 2.3절 추정).

### 4.1 H-f TOST (`rj: analysis.H_f_tost.<layer>/<model>`, pair group all)

d = D-IB_area= - D-IB_area≠ (head 시드 평균 후 과제 시드 3개의 평균). Δ = 0.05, 판정 상태는 모두 `refuted`.

| 표현 | d 평균 | 90% CI | 상태 | 단위 sd | 단측 p (H0: abs(d) <= 0.05) | 출처 |
|---|---|---|---|---|---|---|
| enc_k12/ours | -0.0880 | [-0.1082, -0.0678] | refuted | 0.0120 | 0.0158 | `rj` 직접 (평균, CI, sd), `sp:` hf_refute_p |
| enc_k12/random | -0.3025 | [-0.3195, -0.2854] | refuted | 0.0101 | 0.00027 | `sp:`; CI 는 prior 2.2절 |
| pred_out6/ours | -0.0999 | [-0.1381, -0.0617] | refuted | 0.0227 | 0.0312 | 같음 |
| pred_out6/random | -0.0903 | [-0.1176, -0.0630] | refuted | 0.0162 | 0.0249 | 같음 |

- 과제 시드별 d: pred_out6/ours -0.0887, -0.0850, -0.1260; pred_out6/random -0.0856, -0.0770, -0.1084 (`sp:` H_f_d_by_model).
- 기준 모델의 같은 d (`sp:` H_f_d_by_model; 기준 모델 행은 두 layer 에서 같은 값): 면적 head(area) -0.1661, 선형 oracle(oracle_linear) -0.1583, 무정보(noninf) +0.8842, MLP oracle 0.0 (정의상), const 0.0. 즉 정규화 때문에 "참 상태를 읽는 모델" 의 d 도 0 이 아니다(skeptic C2, prior 2.2절).
- 면적 head 의 d(-0.1661)를 기준 간격으로 보면 `pred_out6/ours` 는 그 값의 0.60 배, `enc_k12/ours` 0.53 배, `pred_out6/random` 0.54 배, `enc_k12/random` 1.82 배이다. Δ = 0.05 는 이 간격의 0.30 배 (`sp:` H_f_d_ratio_to_area_gap, delta_over_area_gap).
- ours - random 의 d 차이: pred_out6 에서 -0.0096, 90% CI [-0.0221, 0.0030], p = 0.156. enc_k12 에서 +0.2145, CI [0.2062, 0.2227], p = 0.00017 (`sp:` d_ours_minus_random_*).
- 005 와의 대조(과제 시드 2000, pred_out6/ours): d 는 005 -0.08718, 010 -0.08866. head 시드 쌍 차 -0.00148, 쌍 se 0.00333, paired t = -0.44 (`sp:` repro005_d_ours). random: 005 -0.08800, 010 -0.08564, 차 +0.00236, t = 1.92 (`sp:` repro005_d_random). `log:` 의 "005 0.0872 대 010 0.0887" 과 일치.

### 4.2 표현별 점수 (pair group all, 과제 시드 3 평균; `sp:` scores_all, 값은 `rj: analysis.representation_scores` 의 `mean`)

| 모델 | R-IB | D-IB | 비고 |
|---|---|---|---|
| enc_k12 ours | 0.7160 | 1.0344 | |
| enc_k12 random | 0.7014 | 0.8807 | |
| pred_out6 ours | 0.7496 | 1.0190 | |
| pred_out6 random | 0.7174 | 1.0352 | R-IB 는 `rj` 직접 (0.71742), 단위 sd 0.0142, head 내 sd 0.0050 |
| area (면적 head) | 0.7677 | 1.0510 | 모든 표현보다 높음 |
| oracle_linear | 1.000 (R-IB) | 0.7756 | |
| noninf | 0.000 (R-IB) | 1.6089 | |
| oracle (MLP) / const | 1.0 / 1.0 (R-IB) | 1.0 / 0.0 (D-IB) | 정규화 기준 |

- D-IB 는 const(raw 0)와 MLP oracle(raw 0.3113)을 기준으로 정규화되어 **상한이 없다.** 무정보 모델이 1.609, 면적 head 가 1.051 로 oracle(1.0)보다 높다(`sp:` oracle_raw_all_mean; stats 2.4절; skeptic I3; prior 2.1절). D-IB 점수 1 근처는 "물리 상태를 안다" 가 아니다.
- R-IB 는 [noninf 0, oracle 1] 안에 있고, 네 표현이 0.701-0.750 에 모여 있으며 모두 면적 head(0.7677)보다 낮다(`sp:`; prior 2.1절 R-IB 퍼짐 0.701-0.750).

### 4.3 표현 간 차이 (a - b, pair group all, 과제 시드 단위; `rj: analysis.pairwise_differences`, Δ 0.05)

| a - b | R-IB 평균 [90% CI] 상태 | D-IB 평균 [90% CI] 상태 |
|---|---|---|
| enc ours - enc random | +0.0147 [-0.0042, 0.0335] supported (직접) | +0.1537 [0.1156, 0.1918] **refuted** |
| enc ours - pred ours | -0.0335 [-0.0353, -0.0318] supported (직접) | +0.0154 [0.0112, 0.0195] supported |
| enc ours - pred random | -0.0014 [-0.0075, 0.0047] supported (직접) | -0.0008 [-0.0099, 0.0083] supported |
| enc random - pred ours | -0.0482 [-0.0666, -0.0298] **inconclusive** | -0.1383 [-0.1729, -0.1037] **refuted** |
| enc random - pred random | -0.0160 [-0.0289, -0.0032] supported | -0.1545 [-0.1871, -0.1220] **refuted** |
| pred ours - pred random | +0.0321 [0.0265, 0.0378] supported | -0.0162 [-0.0254, -0.0070] supported |

(출처: `sp:` pairwise, 앞 3개 R-IB 행은 `rj` 직접 대조. `log:` 2026-11-11 의 상태와 일치. prior 는 enc random - pred ours 의 R-IB 를 0.0483 로 적었으나 `rj` 값은 -0.0482 이다. 반올림 차이다.)

- p (비보정, `sp:` pairwise `p_zero`): R-IB pred ours - pred random 0.0036, D-IB 0.0358; R-IB enc ours - enc random 0.151; enc ours - pred random R-IB 0.573, D-IB 0.814.
- ood_any 에서도 판정이 같다고 log.md 가 적었다. `sp:` 의 pairwise 24건(2 그룹 x 6 쌍 x 2 지표) 합계는 supported 16, refuted 6, inconclusive 2 (`sp:` delta_sensitivity "0.05"). ood_any 의 R-IB pred ours - pred random 은 +0.0279 [0.0198, 0.0360] supported (`sp:`).
- 해석 한계: all 과 ood_any 는 중첩(ood_any 쌍이 all 의 부분집합)이고 6개 쌍 차이는 네 표현 평균에서 파생된 선형 결합이라 독립 24건이 아니다(stats 2.6절; skeptic I3).

### 4.4 통계 검정력과 민감도 (`sp:`; stats 2.2, 2.6절)

- df = 2 에서 `supported` 가 가능하려면 참 평균 0 이어도 단위 sd < 0.0297 이어야 한다(`sp:` max_sd_for_any_support_n3_mu0). sd 추정치 자체의 90% 범위는 추정값에 [0.578, 4.415] 를 곱한 구간이다(`sp:` sd_ci90_factor_df2). 예: `pred_out6/ours` 의 sd 0.0227 은 참값이 약 0.013-0.100 일 수 있다(stats 산술).
- 참 평균 0 일 때 `supported` 확률: sd 0.010 → 99.9%, 0.0227 → 64%, 0.030 → 40% (`sp:` power_equiv_n3, Monte Carlo 40000회, 정규 가정). sd 0.0227 에서 단위 수가 늘면 n = 4: 90%, 5: 98%, 6: 99.6% (`sp:` power_equiv_vs_n).
- `refuted` 검출력: 참 평균 -0.088 이면 sd 0.012 → 95%, 0.0227 → 60% (`sp:` power_refute_n3).
- **Δ 민감도 (`sp:` delta_sensitivity)**: H-f 는 Δ <= 0.05 에서 4/4 `refuted`, Δ = 0.08 과 0.10 에서 enc_k12/random 만 `refuted` 이고 나머지 셋은 `inconclusive`, Δ = 0.15 에서 셋 `supported` + enc_k12/random `refuted`. pairwise 24건은 Δ = 0.03 에서 supported 8 / refuted 8 / inconclusive 8, Δ = 0.05 에서 16 / 6 / 2.
- **다중 비교 (`sp:` pairwise_status_change_bonf28)**: H-f 4건 + pairwise 24건 = 28건을 보정하지 않았다. Bonferroni 28 (df = 2 t 임계값 16.69)로 보정하면 pairwise 는 supported 16 → 5 (11건 inconclusive), refuted 6 → 0 (전부 inconclusive). H-f 는 enc_k12/random 만 `refuted` 로 남고 나머지 셋은 `inconclusive`(예: pred_out6/ours CI [-0.318, 0.118]). stats 는 이 임계값이 매우 보수적이라고 덧붙였다.
- 분산 성분(`sp:` varcomp): pred_out6 의 d 는 과제 시드 간 변동이 우세(ICC 0.64, 0.59), enc_k12 는 head 잡음이 우세(ICC 0.23, 0.04). D-IB all 의 분산 성분 추정치는 음수(0 으로 간주).
- 지표 의존성(`sp:` corr15_metrics): D-IB 와 D-IB_area≠ 의 15셀 상관 0.999-1.000 (pred_out6/ours 0.999, enc_k12/ours 1.000). 그래서 D-IB 와 H-f 의 d 는 독립 증거가 아니다(stats 2.6절).

### 4.5 005 재현과 캐시 재생성 영향 (`sp:` repro005*)

- 과제 시드 2000, pred_out6 의 700행 비교(키 완전 일치): 기준 모델(area, oracle, oracle_linear, const, noninf)은 raw 가 비트 단위로 같다(`baselines_bitidentical` true). ours/random 은 raw 최대 차 0.00669, score 최대 차 0.0221. 500행은 정확히 일치(`raw_exact0`).
- head 시드별 score 차(010 - 005)의 RMS: ours R-IB 0.0018, D-IB 0.0058; random R-IB 0.0030, D-IB 0.0052 (`sp:` repro005_score_diff_by_metric). stats 는 이를 Δ 의 16% 이하이며 결론을 바꿀 크기는 아니라고 본다(stats 3절 C).
- random 쪽 D-IB 평균 차가 +0.0038 이고 pred ours - pred random 의 D-IB 차(-0.0162)의 약 1/4 이라는 지적은 skeptic 의 산술이다(I5). 비트 일치는 확인되지 않았으며 GPU 비결정성은 추정이다(stats 2.5절, skeptic I5).

### 4.6 진단 결과의 요약 (실행 건전성)

- 재현: stats 가 `ib_scores.csv` 로부터 TOST/pairwise 28건의 평균, sd, CI 양끝, 상태를 재계산했을 때 results.json 과 최대 절대차 0, 상태 불일치 0 (`stats_recompute.py` 출력, stats 2.1절). predictions npz 4200행을 독립 구현으로 다시 계산했을 때 raw 최대 차 1.8e-7, score 최대 차 3.4e-6 (float32 수준; stats 1절).
- skeptic 은 라벨 매핑(`MODELS = (("real","ours"),("rand","random"))`)과 캐시 경로, 파일럿 예측의 분리, 시드 처리를 코드에서 읽고 뒤바뀜이나 버그를 찾지 못했다(S6, S7; 리포터 미확인).
- `ib_scores.csv` 는 4200행 = 2 layer x 7 model x 5 metric x 4 group x 15 (과제 3 x head 5), 결측 0 (stats 2.1절). layer 별 `area/oracle/oracle_linear/noninf/const` 행은 같은 값의 복제라 표본 수로 세면 안 된다(stats 2.1절).

---

## 5. 분석가 의견 종합

세 분석가는 서로의 파일을 읽지 않고 독립 작성했다.

### 5.1 세 명이 일치한 점

1. **수치는 계산된 대로 맞다.** prior(results.json 직접 읽기), stats(독립 재구현, 최대 차 0 및 3.4e-6), skeptic("코드 버그 없음", 확신 높음).
2. **"원인은 인코더" 또는 "predictor 가 크기를 배우지 못했다" 로 쓰면 안 된다.** prior 1절 2번(학습된 predictor 가 R-IB 를 +0.032 올린다), stats 3절 A, B(우연/포화와 구분되지 않음), skeptic C1(사전 판정 규칙 없는 사후 해석, 인코더 원인 문장 금지).
3. **`pred_out6/random` 이 `enc_k12/ours` 와 사실상 같은 것은 random predictor 가 입력 특징을 보존하기 때문일 가능성이 높다.** prior 2.1절과 3절 1번(추정, "주 해석"), skeptic C1(random predictor 의 입력이 학습된 인코더 z 이고 잔차 구조, 추정). 두 분석가 모두 출력-입력 유사도(CKA 또는 선형 복원 R²)를 직접 잰 적이 없다고 적었고 측정을 제안한다. stats 는 이 기전을 따로 논평하지 않았다(5.2절 1행 참조).
4. **H-f `refuted` 를 "면적 휴리스틱을 쓴다" 의 증거로 읽으면 안 된다.** prior 2.2절(방향이 random-init 인코더, 면적 head, 선형 oracle 에서도 같다. 지표가 교란됨), skeptic C2(귀무값이 0 이 아님), stats 2.4절과 5절(d 를 oracle(0)과 area(-0.166) 사이의 위치로 보고하는 것이 Δ 판정보다 정보가 많다는 제안). 표현 강도는 5.2절 2행.
5. **005 의 `supported` 와 010 의 `refuted` 는 데이터가 아니라 판정 규칙(허용폭)이 달라서 갈렸다.** prior 2.2절("005 supported 는 허용폭 의존이었음이 확인됨"), skeptic 핵심 판단 3, stats 2.5절(재현: d -0.0872 대 -0.0887, 차이는 잡음 범위)와 2.6절(Δ 민감도에서 결론이 Δ 에 의존).
6. **pairwise `supported` 는 "차이가 없다" 가 아니라 "차이가 Δ 안" 이다.** 일관되게 0 이 아닌 차이가 있다: pred ours - pred random 의 R-IB +0.0321 (CI 가 0 을 제외). prior 1절 2번, stats 1절 3번, skeptic 핵심 판단 4번.
7. **D-IB 는 상한 없는 포화 지표이며(무정보 1.609, 면적 head 1.051 > 모든 표현), 그 위의 차이를 "표현의 구별 능력" 으로 읽는 것은 보장되지 않는다.** prior 2.1절, stats 2.4절과 3절 B, skeptic I3. 005 리뷰에서 지적된 문제가 고쳐지지 않았다(skeptic 핵심 판단 5).
8. **통계 단위가 약하다.** 과제 시드 3개(df = 2), 모델 학습 시드·random-init 시드·평가 입력 고정이라 CI 가 실제보다 좁을 가능성이 있다(추정). prior 2.3절, stats 2.3절, skeptic I2.
9. **28건 TOST(H-f 4 + pairwise 24)를 보정하지 않았다.** prior 2.3절, stats 2.6절, skeptic S3.
10. **`pilot: true` 와 `git_status_dirty: true` 를 인용 전에 정리해야 한다.** prior 3절 6번, stats 2.5절과 5절 6번, skeptic I6, S2.

### 5.2 의견이 갈린 점 (하나로 합치지 않음)

| 쟁점 | analyst-prior | analyst-stats | analyst-skeptic |
|---|---|---|---|
| **원인 위치를 어떻게 말하는가** | 005 의 "ours ~ random" 은 predictor 쪽 대조의 설계에서 나온 것으로 **읽힌다**(추정). 인코더를 바꾸면 D-IB 가 크게 달라지는데(+0.154) 005 의 random 은 진짜 인코더 입력을 받는 random predictor 라 "학습 없는 표현" 이 아니라 "실제 DINOv2 특징을 거의 통과시키는 대조" 였을 가능성이 높다(1절 1번). 비교 기준은 random predictor 가 아니라 enc ours(입력 그대로)가 더 적절하고 그 차이(pred ours - enc ours)는 R-IB +0.0335(부호 주의: 표 4.3 의 a - b 는 enc - pred 라 -0.0335), D-IB -0.0154 로 CI 가 0 을 제외한다(2.1절). 확신 중간 | 005 의 pred_out6 에서 ours ~ random 인 것은 "인코더 단계에서는 D-IB 차이가 있던 것이 predictor 출력에서 사라진 형태" 라고 읽을 수 있다고 적되, D-IB 가 포화 지표라 이 해석의 무게는 낮다고 함(1절 4번, 3절 D). random predictor 의 입력 통과 가설은 논평하지 않음 | **원인 분리 불가 (치명, 확신 높음).** random predictor 가 학습된 인코더 z 를 입력받는 잔차 구조이므로 pred_out6/random ~ enc_k12/ours 는 구조상 예상된 결과이고, 이 비교가 알려 주는 것은 "predictor 출력이 이 판독에서 입력과 비슷하다" 뿐. "원인은 인코더" 문장 금지. "원인이 인코더에 있다기보다 predictor 출력이 입력과 비슷한 쪽" (C1, 추정). 2x2(random 인코더 x 학습/random predictor)가 없다 |
| **H-f `refuted` 의 의미** | 모든 표현에서 부호가 같고 random-init 인코더에서 가장 크므로 d 는 크기 사용 여부가 아니라 "특징의 입력 연속성" 을 잴 수 있다(추정). "refuted 도 면적 휴리스틱 증거 아님, 새 정보는 random 인코더에서 격차가 3배 이상 크다는 것"(2.2절). 확신 낮음 | 계산은 맞음. 단측 p 0.016-0.031(df = 2), 네 개 중 셋은 α = 0.05 바로 안쪽. 방향 "refuted" 는 Δ = 0.05 선택에 의존(Δ >= 0.08 에서 셋 `inconclusive`). 보고서에 Δ 의존을 명시하라고 제안(2.6절). 확신 낮음~중간 | TOST 가 "d = 0" 과의 동등성을 검정하지만 "휴리스틱 없음" 에 해당하는 d 값이 정해져 있지 않다. 그래서 `refuted` 도 `supported` 도 H-f 의 원래 의미를 판정하지 못함(C2, 확신 높음). enc random 의 d(-0.302)가 면적 head(-0.166)보다 더 음수라 d 는 면적 사용량의 단조 척도가 아님 |
| **작은 predictor 효과(R-IB +0.032)의 의미** | 실재하는 방향성 있는 효과로 읽을 수 있으나 predictor 초기화 시드 1개, 학습 시드 1개라 일반화 불가. 시드 변동으로 설명될 수 있음(1절 2번, 3절 3번) | 방향 차이가 검출되나(과제 시드 3개 모두 같은 부호, 비보정 p = 0.0036) Bonferroni 28 이면 소실. 3개 모두 같은 부호도 우연확률 2 x (1/2)^3 = 0.25. 시드 운과 구분 못 함(3절 A) | 별도로 ind 그룹(oracle 이 유효한 유일한 그룹)에서 R-IB pred ours 0.6792 대 pred random 0.6381 (차 +0.041)이 보인다고 지적(I4). 그러나 ind 는 사전 등록 비교(`pair_group_cmp: [all, ood_any]`)에 없고 CI 도 없어 사후 관측이며 확증 근거로 쓰지 말라고 함. 리포터 미대조 |
| **Δ = 0.05 의 정당성** | R-IB 에서 네 표현이 0.701-0.750 에 모여 Δ 가 전체 퍼짐(최대 0.0482)과 비슷해 R-IB `supported` 는 정보량이 거의 없다. D-IB 에서는 random 인코더 격차 0.154 대비 민감도가 있다(2.3절). 근거는 점수 단위의 관습값이고 확정 기록에 근거가 없다 | Δ 는 사전 확정이므로 바꾸지 않되 head 내 잡음(0.01-0.05)과 같은 크기라 TOST 가 잡음에 쉽게 걸린다. 면적 기준 간격(0.166)의 30%(3절 E). Δ 민감도 표를 보고서에 첨부 | Δ 는 005 결과를 본 뒤 정했다(hyp: 395행 "010 결과는 아무것도 보지 않음" 은 010 결과에 한정, 005 결과와 리뷰는 본 뒤). 시드 2000 은 005 와 같은 시드. 실제로 005 값에 맞춰졌는지는 알 수 없다(추정, I1). 같은 Δ 가 raw 단위로 부분집합마다 다른 엄격도를 가짐(noninf raw 약 0.5 가정의 산술, 추정) |
| **재생성 캐시의 영향** | 시드 2000 에서 d 가 거의 같게 재현된 것은 재생성 캐시가 대체로 동등하다는 약한 증거(3절 6번) | 영향은 score RMS 0.002-0.008 로 Δ 의 16% 이하, 결론을 바꿀 크기가 아님(3절 C) | 차이는 표현 특징 파일로 좁혀지며, random 쪽 D-IB 차 0.0037 은 pairwise D-IB 차(-0.016)의 약 1/4 (I5, 확신 중간~높음) |
| **`git_status_dirty` 원인** | 무엇이 dirty 였는지 미확인(3절 6번) | 미확인(2.5절) | 코드 변경의 증거가 아닐 가능성이 큼: `git status --porcelain -- .` 가 untracked 도 센다. 실행 로그가 저장소 안 `logs/` 에 쓰이고 `.gitignore` 에 `logs/` 가 없다(추정). 플래그는 "로그 생성" 과 "코드 수정" 을 구분 못 하고 사후 확인 불가(I6, 확신 중간) |
| **전체 확신도** | 위치 판단 중간 / 일반화와 H-f 의미 낮음 / 문헌 연결 낮음 | 계산 재현성 높음 / 큰 효과 실재 중간 / "pred_out6 ours ~ random(Δ 0.05)" 낮음-중간 / H-f `refuted` 낮음-중간 / 전체 낮음-중간 | C1, C2 높음 / I1-I3 높음 / I4 중간 / I5 중간~높음 / I6 중간. "수치는 계산대로" 높음, "그 수치가 가설의 질문에 답한다" 낮음 |

### 5.3 한 명만 지적한 점

- prior 만:
  - 인코더 학습 효과가 지표에 따라 다르다: D-IB 는 구분(+0.154)하는데 R-IB 는 거의 구분하지 못한다(+0.0147, CI 가 0 포함). random-init ViT 의 R-IB 는 학습된 인코더의 약 98%(0.7014/0.7160, 산술). R-IB 가 입력 연속성에 민감하다는 설명은 추정(2.1절).
  - 빠진 baseline/대조: random predictor 초기화 시드 여러 개, 인코더 x predictor 2x2, 크기 직접 probe(선택성 포함), 지표의 positive control, 학습 시드가 다른 체크포인트(4절).
  - 문헌 정합 후보(Hewitt & Liang 2019, DINOv2, Saxe et al. 2011 류의 random-init 대조 문제)와 인용 정리(4절). 전부 기억 기반 미열람, Vafa et al. 2025 와 DINO-WM 은 초록 수준만 확인.
  - DINO-WM 에서 인코더가 고정인지 확인이 필요하다는 점(2.4절). 고정이면 enc ours 대 random 은 "world model 학습 효과" 가 아니라 "DINOv2 사전학습 효과" 이다(skeptic 은 코드로 고정이라고 확인했다고 주장, 5.2절 상단 참고).
  - 다중 비교에서 판정이 Δ 에서 먼 항목은 영향이 작을 것이라는 서술(2.3절, 추정).
- stats 만:
  - 검정력·효과 크기·Δ 민감도·Bonferroni 보정 표(4.4절), 분산 성분과 ICC, sd 추정치의 90% 범위(df = 2 에서 0.58-4.4 배).
  - 해석 가능한 효과 크기 범위 제안(데이터에서 나온 제안, 사전 확정 아님): |Δscore| < 약 0.02 는 head 잡음 수준, 0.02-0.05 는 작은 방향성 차이, 0.05 이상은 큰 차이(2.4절 추정).
  - 지표 의존성: D-IB 와 D-IB_area≠ 의 상관 0.999-1.000, 표현 간 공통 head 잡음(15셀 상관 R-IB 0.50-0.81, D-IB 0.35-0.91) (2.6절).
  - 005 재현 상세(baseline 비트 동일, ours/random 은 raw 최대 차 0.0067), 같은 head 시드에서 d 의 부호가 섞여 체계적 편향로 보기 어렵다는 관찰(2.5절).
  - **정규화 혼용 주의**: R 은 iid 기준, D 는 const 기준이라 두 지표의 점수를 직접 비교하거나 합치면 안 된다. `score_alt` 민감도는 확인하지 않았다(3절 F).
- skeptic 만:
  - **C2**: 정규화 분모(MLP oracle raw)가 area= 쌍과 area≠ 쌍에서 달라 H-f 의 귀무값이 0 이 아님. 기준 모델 d 표(4.1절의 세 기준값).
  - **I3**: 5-A 학습 풀이 3개 레벨(a060, ind, a160)뿐이라 나머지 6개 레벨의 라벨은 원리적으로 예측 불가. 그래서 면적 head 가 모든 표현을 이기고, enc random 의 낮은 D-IB(0.881)는 "크기를 덜 구별" 과 "레벨 간 예측이 더 일정" 두 해석으로 갈린다. all 그룹은 OoD 쌍이 대부분(9레벨 중 6개 OoD)이라 all 과 ood_any 의 일치는 독립 확인이 아니다.
  - **I4**: ind 그룹 효과(위 5.2절 3행).
  - **S1**: 낡은 상태 문구(README 1-3, 43-44행, config.yaml 2행, hypotheses.md 390, 395행)와 GPU 승인 기록이 실행 전에 남아 있지 않음(승인 기록은 실행 뒤 log.md 의 사용자 확인뿐).
  - **S4**: hyp: 392행은 `seeds.tasks_a, seeds.d` 를 바꾼다고 적었으나 실제로는 5-D 를 실행하지 않아 `tasks_a` 만 바뀌었다(`cfg:` 25행 주석이 5-D 미사용을 확인).
  - **S5**: q(면적 10분위)를 입력 프레임 t 의 마스크로 계산하는데 pred_out6 은 다음 프레임 latent 예측이라 5-C 에서 enc 와 pred 비교 시 한 step 어긋남. 영향은 작을 것으로 추정(prior 도 두 특징의 프레임 위치가 같은지 "미확인" 으로 3절 5번에 적음. 이 점은 두 명이 공통으로 언급).
  - **S7**: 파일럿 예측이 섞이지 않았고(`results_pilot` 분리) 시드 처리에 버그를 찾지 못함. GPU 결정성 설정(cudnn deterministic)은 없음.
  - **과장 경고 문구 제안**(6절): `refuted`/`supported` 를 그대로 쓰지 말고 H-f 는 "d 가 0과 ±0.05 안에서 동등하지 않음(이 지표의 귀무값은 0 이 아님)", pairwise 는 "차이가 ±0.05 안, 그리고 CI 가 0 을 제외하면 함께 표시", 005 의 `supported` 와 010 의 `refuted` 를 "뒤집혔다" 고 쓰지 않을 것.
- 두 명만:
  - prior, skeptic: random predictor 의 입력 통과 기전과 그 직접 측정(CKA 등)의 필요성(5.1절 3번). 측정은 둘 다 제안.
  - prior, skeptic: enc_k12 와 pred_out6 의 프레임 위치가 다를 수 있다는 문제(S5, prior 3절 5번).
  - stats, skeptic: 학습 시드/random-init 시드 변동이 TOST 단위에 없다는 점(stats 3절 D, skeptic I2). prior 도 2.3절, 3절 3번에서 언급하므로 사실상 세 명 공통(5.1절 8번).
  - prior, stats: `pilot: true` 로 본 실행된 것은 사용자가 확인했으므로 해석 문서에 명기만 한다(stats 5절 6번). skeptic S2 는 "사람이 정한 상태 표시와 결과의 지위가 맞지 않는다" 며 지위를 사람이 결정해 기록하라고 함.

---

## 6. 한계와 위험

- **원인 분리가 설계상 안 된다.** 인코더 대조는 갈리는데(D-IB +0.154) predictor 대조는 안 갈린다. 그러나 random predictor 는 고정 인코더의 토큰을 입력받으므로, "random" 두 칸(random 인코더, random predictor)이 같은 종류의 대조가 아니다(prior, skeptic). 2x2(random 인코더 + 학습/random predictor)가 없다(skeptic C1, prior 4절).
- **"ours" 인코더는 world model 이 학습한 것이 아니다**(skeptic 의 코드 인용; prior 는 미확인으로 두고 확인 필요). 인코더 대조의 효과는 world model 학습과 무관한 사실일 수 있다.
- **H-f 지표의 의미가 불분명하다.** 귀무값이 0 이 아니고(선형 oracle -0.158, 면적 head -0.166, 무정보 +0.884), 크기에 매끄러운 모든 표현이 d < 0 으로 나온다(skeptic C2, prior 2.2절). `refuted` 는 "면적 휴리스틱 사용" 의 증거가 아니다.
- **검정력 한계.** df = 2 에서 `supported` 는 sd < 0.0297 이어야 가능하고, 보정(Bonferroni 28)하면 H-f 는 1건, pairwise 는 supported 5건만 남는다(`sp:`). H-f 의 방향은 Δ = 0.05 선택에 의존한다(`sp:` delta_sensitivity).
- **표본 단위.** 모델 학습 시드 1개, random predictor 초기화 1개(1234), random 인코더 초기화 1개, 평가 입력 900개 고정. 과제 시드 간 sd 는 0.001-0.01 로 작고 이는 평가 입력이 고정인 결과일 수 있어 CI 가 좁다(prior 2.3절, stats 2.3절, skeptic I2). head 시드 내 sd(skeptic: 0.031-0.033, D-IB)가 과제 시드 간 sd 보다 4-5배 크다(`rj: sd_within_task_seed_over_head_seeds`, 리포터 미확인).
- **D-IB 포화.** 무정보 1.609, 면적 head 1.051 이 oracle 보다 높다. 5-A 학습 풀이 3개 레벨뿐이라 OoD 쌍의 라벨은 예측 불가. 표현 간 차이(0.015 수준)가 면적 head 아래에서 일어난다(skeptic I3, stats 2.4절).
- **재생성 캐시.** 비트 일치 미확인. 기준 모델은 005 와 비트 동일, 표현 쪽은 raw 최대 차 0.0067 (stats). random 쪽 D-IB 차 0.0038 은 pairwise D-IB 차의 약 1/4 (skeptic 산술).
- **분포/위치 불일치 가능성.** enc_k12 와 pred_out6 이 같은 입력/프레임 위치인지 미확인(prior 3절 5번, skeptic S5). enc 와 pred 를 비교하는 항목(예: enc ours - pred ours)에 위치 효과가 섞였을 수 있다.
- **절차 위험.**
  - `pilot: true` 가 본 실행 결과에 남아 있다(`rj: pilot`). 사용자가 이 상태로 진행했다고 확인했다. 결과의 지위(본 결과 vs 점검용)가 기록상 모호하다(004 와 009 에서도 같은 패턴; reports/009 6절).
  - `git_status_dirty: true`: 원인 미확인. skeptic 의 추정은 untracked 로그이나 Colab 상태가 사라져 사후 확인 불가.
  - GPU 승인의 사전 기록이 이 입력들에서 확인되지 않는다(hyp: 395행에 "미승인", skeptic S1). CLAUDE.md 는 큰 GPU 실험 실행 전 사람 승인을 요구한다. 실제 승인이 구두였는지 여부는 이 입력들만으로는 모른다(미확인).
- **재현성.** `rj` 에 환경 버전, config sha256, git head 는 있다. conda 가 아닌 venv(Colab)에서 실행되었다(`rj: environment`; CLAUDE.md "Conda 환경" 규칙과 다름, 004, 009 와 같은 사실). 005 config.yaml 의 sha256 이 005/results.json 의 값과 다른 원인은 미확인.
- **리뷰 범위의 한계.** prior 는 results.json 일부와 baseline 모델 행 일부, CHANGES.md, ib_scores.csv, cost.json, 005 results.json 을 열지 않았다. skeptic 은 코드를 실행하지 않았다. stats 는 `scipy` 없이 df = 2 분위수를 닫힌 식으로 계산했다. 리포터는 CSV, npz, 코드, 로그를 열지 않았다.
- **미확인 목록**: `git_status_dirty` 의 원인; 고정 인코더 여부의 prior 쪽 확인(skeptic 주장만 있음); 출력-입력 유사도(CKA 등); 재생성 캐시와 원래 캐시의 비트 일치; GPU 승인의 사전 기록; `pilot: true` 로 본 실행을 연 방식; skeptic 의 ind 그룹 평균과 raw 단위 Δ 산술; results.json 의 sha256; prior 의 문헌 인용 전부(Vafa, DINO-WM 은 초록 수준만).

### 정정 사항 (고치지 않고 표시; 원문은 수정하지 않았다)

1. **README.md, config.yaml, hypotheses.md 의 낡은 상태 문구.** README 1-3행("코드 작성만, 미실행, 승인 대기"), 12행("성공 기준: 사전 기준 없음"; hyp: 395행 확정 기록은 H-f TOST 판정을 정의), 43-44행("코드는 합성 데이터 selftest 에서만 실행됨", "Colab 에서는 실행된 적 없다"), config.yaml 2행("GPU 실행 미승인, 미실행"), hypotheses.md 390행 제목("2단계 초안 ... 승인 대기, 코드 작성만 허용")과 395행("미승인")은 실행 후 갱신되지 않았다(skeptic S1; 리포터가 README, config, hyp 에서 직접 확인). 이 보고서는 이 문구를 결과 상태의 근거로 쓰지 않았다.
2. **hypotheses.md 392행의 시드 서술.** "과제/라벨 시드(seeds.tasks_a, seeds.d)를 3개 이상으로 바꿔" 라고 적었으나 실제로 바뀐 것은 `seeds.task_a` 뿐이다(`cfg:` 25행, 5-D 미실행; skeptic S4).
3. **log.md 2026-11-11 "ood_any 도 같은 판정".** 사실이지만 all 과 ood_any 는 중첩이라 독립 확인이 아니다(skeptic I3, stats 2.6절). log 원문은 수정하지 않았다.
4. **prior 의 수치 표기.** prior 2.3절은 enc random - pred ours 의 R-IB 차를 0.0483 으로 적었다. `rj` 값은 -0.04818 (표 4.3 에서 -0.0482)이다. 반올림 수준의 차이다.
5. **prior 의 부호 서술.** prior 2.1절 "pred ours - enc ours: R-IB +0.0335, D-IB -0.0154" 는 `rj` 의 a - b = enc ours - pred ours (R-IB -0.0335, D-IB +0.0154)의 부호를 뒤집은 표기이다. 값의 크기는 같다.
6. **prior 의 area 행 위치 서술.** prior 2.1절은 pred_out6 아래에도 area 행이 있는지 미확인이라고 했다. `sp:` scores_all 에 `R-IB|pred_out6/area` 와 `D-IB|pred_out6/area` 가 있고 enc_k12 와 같은 값이다(stats 2.1절은 layer 별 기준 모델 행이 복제라고 적음).
7. **예상 실행 시간.** README 추정 약 3-3.5 시간, 실제 본 heads 11568.2 s (약 3.21 시간, 산술)로 추정 범위 안이다.

### 표시만 하는 불일치 (고치지 않음)

1. **원인 위치의 서술 강도**(prior "읽힌다/추정", skeptic "분리 불가", stats 인코더 단계의 차이가 사라진 형태): 5.2절 1행.
2. **고정 인코더 여부**: skeptic 은 코드 인용으로 고정(frozen DINOv2)이라고 쓰고, prior 는 "기억으로는 고정이나 미확인" 이라고 적었다. 리포터는 확인하지 못했다.
3. **ind 그룹 효과의 지위**: skeptic 은 사후 관측이라며 "검정 안 됨" 으로만 표시하라고 하고, prior 와 stats 는 ind 그룹을 따로 논평하지 않았다.

---

## 7. 다음 단계 후보 (제안만, 사전 등록 값은 바꾸지 않는다)

010 은 확정 설정의 실행이 끝났다. 아래는 모두 새 사전 등록과 사람 승인을 전제로 하며 010 의 판정이나 005 의 판정을 바꾸자는 제안이 아니다.

**CPU 로 가능할 수 있는 확인 (비용 거의 없음; 특징 파일이 Colab 쪽에 있어 로컬 가능 여부는 미확인)**
1. **입력-출력 유사도 직접 측정**(prior 6절 3번, skeptic 5절 1번): pred_out6 ours/random 과 enc_k12 ours 사이의 토큰 수준 CKA 또는 선형 복원 R². random predictor 가 입력을 통과시키는지 직접 확인한다. skeptic 은 이것을 다른 후속보다 먼저 하라고 제안했다(결과에 따라 010 비교의 의미가 정해진다고 함).
2. **확인 사항 정리**(prior 6절 2번): 고정 인코더 여부, enc_k12 와 pred_out6 의 프레임 위치, `git_status_dirty` 원인, `pilot: true` 처리 방침.
3. **H-f 보고 방식**(stats 5절 4번, skeptic 5절 2번): d 를 0 이 아니라 oracle(0)과 area(-0.166) 사이의 위치로 보고하고 기준 모델을 같은 과제 시드 단위로 함께 제시. 또는 D_k 에 9레벨을 모두 넣어 oracle 을 강하게 하는 방안(reports/005:225 권고를 skeptic 이 인용). 둘 다 사전 등록 필요.

**GPU 가 필요한 후속(승인 대상, 비용은 분석가들이 추정하지 않음)**
4. **표현 인스턴스 변동 포함**: world model 학습 seed 0/1/2, random predictor 초기화 3개 이상, 인코더 x predictor 2x2 (prior 6절 4번, stats 5절 3번, skeptic 5절 3번). 분석가 셋이 모두 제안하지만 구체 설계가 다르다: stats 는 predictor 학습 시드 2-3개 + random-init 시드 2-3개, skeptic 은 학습 시드 3개 + random init 3개 이상 + ind 그룹을 사전 등록 비교에 포함.
5. **과제 시드/head 시드 증가**(stats 5절 2번): 과제 시드 3 → 6 이상(n = 6, sd 0.0227 이면 참 평균 0 에서 동등성 지지 확률 99.6%), D-IB 는 과제 시드 분산이 0 에 가까워 head 시드를 5 → 10 이상으로 늘리는 쪽이 더 싸다. 다른 두 분석가는 이 제안을 논평하지 않았고, skeptic 과 prior 는 "인스턴스 변동이 더 중요한 빠진 단위" 라는 입장이다(리포터 정리, 합의 아님).
6. **지표 쪽**(prior 6절 5번, 4절): 크기 직접 probe(선택성 포함)와 D-IB 용 positive control 로 "지표가 0.01-0.03 격차를 감지하는가" 를 먼저 정한 뒤 Δ 재논의. 지표별 Δ 를 사전 정당화하되, 사후 변경 시 값과 이유를 결과보다 먼저 기록한다(prior).
7. **D-IB 재정규화 또는 보조 지표화**(stats 5절 4번): D-IB 를 area/noninf 기준으로 재정규화하거나 포화 임계(0.95)를 넘으므로 D-IB 결론은 보조로만 쓰는 방침을 사람이 결정.

**저비용 정리**
8. 보고서와 논문 문구에서 `refuted`/`supported` 를 단독으로 쓰지 않고 CI, 단위 수 3, Δ 민감도 표를 함께 첨부(stats 5절 1, 5번; skeptic 6절). 005 와 010 의 H-f 를 "뒤집혔다" 고 쓰지 않음.
9. 낡은 상태 문구 갱신(정정 1, 2). 다음 실행부터 code_version 을 tracked 파일 기준(`git status --porcelain --untracked-files=no` 또는 `git diff --stat HEAD`)으로 바꾸거나 `logs/` 를 `.gitignore` 에 넣기(skeptic 6절). 이번 실행의 dirty 원인은 "확인 불가" 로 남긴다. 재생성 캐시 sha256 을 `cache_record.json` 과 비교(stats 5절 6번).
10. 문헌은 원문 확인 후에만 보고서에 인용(prior 6절 6번).

**다른 실험과의 연결 (리포터 정리, 분석가 합의 아님)**
11. 009 보고서 7절 8번은 010 을 "004 의 특이성 문제(random-init 도 평평)와 같은 맥락" 이라고 적었다. 010 의 결과(random 대조가 입력을 통과시키는 구조일 가능성)는 004, 005 의 random-init 대조에도 같은 의문을 제기할 수 있으나, 이것은 세 분석가가 010 에서 직접 논한 결론이 아니다(skeptic 은 005 의 random predictor 구조를 reports/005 229행 I3 에 이미 적혔다고 인용). 004, 005 판정을 바꾸자는 제안이 아니다.

---

## 8. 사람이 결정해야 할 사항

1. 결과 지위와 인용 범위: `pilot: true` 상태로 진행한 이 실행을 본 결과로 인정할지(false 로 기록할지) 점검용으로 둘지, `git_status_dirty` 를 "미확인" 으로 표기할지, H-f 를 `refuted` 단독이 아니라 "지표 귀무값이 0 이 아니며 Δ 에 의존, 탐색적" 으로만 쓰고 "원인은 인코더" 와 "predictor 가 크기를 못 배웠다" 를 쓰지 않을지.
2. 갈린 해석의 처리: 원인 위치를 prior 처럼 "predictor 대조 설계 쪽(추정)" 으로 가설 수준에서 쓸지, skeptic 처럼 "분리 불가, 사후 해석" 으로 둘지(stats 의 다른 독해 포함), 정정 사항 1-3 (낡은 상태 문구, 시드 서술) 의 반영 방식과 GPU 승인 기록 보완.
3. 후속 실행: CPU 입력-출력 유사도 확인(7절 1번)을 먼저 할지, 인스턴스 변동 포함 2x2 재실험(7절 4번)과 시드 증가(7절 5번)의 범위와 GPU 승인, Δ 와 지표(D-IB 포화)의 사전 재정의.
