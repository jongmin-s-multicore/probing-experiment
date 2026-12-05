# 010_source_separation_ib 리뷰 (회의론자 관점)

작성 2026-11-11. 읽은 것: experiments/010 전체(results.json, results/, logs/colab_20261110/, config.yaml, README.md, CHANGES.md, run.py, src/exp010/, colab/build_notebook.py), notes/hypotheses.md 390-395행, notes/log.md 338-343행, 005 `src/exp005/{stages,feats,ibmetrics,tasks,heads}.py`, 004 `src/exp004/deep.py`, reports/005_inductive_bias_probe.md. 다른 분석가의 010 리뷰는 읽지 않았다. 코드는 실행하지 않았다. "확인"은 파일을 읽고 확인한 것이고, "추정"은 읽은 내용에서 추론한 것이다. 수치는 results.json(`/experiments/010_source_separation_ib/results.json`, 이하 rj)에서 가져왔다. 표시한 산술은 리뷰어가 rj 값으로 직접 계산한 것이다.

## 0. 핵심 판단

1. **이 설계로는 "인코더 대 predictor" 원인을 분리할 수 없다.** random predictor 는 학습된(frozen DINOv2) 인코더 토큰을 입력받는 잔차(residual) 구조다. 그래서 pred_out6/random 이 enc_k12/ours 와 거의 같아지는 것은 구조상 예상되는 결과다. 실측도 그렇다. R-IB 차이 -0.0014, D-IB 차이 -0.0008이다. 결국 이 비교에서 정보가 있는 것은 "pred ours 대 enc ours", 즉 predictor 가 입력을 얼마나 바꾸는가 하나뿐이다. "원인은 인코더"라는 결론은 사전 등록된 판정 규칙이 없는 상태에서 나온 사후 해석이다.
2. **H-f 의 "refuted" 네 개는 "면적 휴리스틱을 쓴다"는 뜻이 아니다.** d = D-IB_area= - D-IB_area≠ 는 셋 중 어느 것이 "휴리스틱 없음"에 해당하든 귀무값이 0이 아니다. 참 상태 s 를 읽는 linear oracle 의 d 는 -0.158, 무정보 잡음 모델은 +0.884, 면적 전용 head 는 -0.166이다. 0과의 동등성을 검정하는 TOST 는 이 지표에 맞지 않는다.
3. **005 의 H-f supported 와 010 의 refuted 는 데이터가 아니라 판정 규칙이 바뀌어서 갈린다.** 같은 과제 시드 2000 에서 pred_out6 ours 의 |d| 는 005 가 0.0872, 010 이 0.0887 로 거의 같다(log.md:342). 005 는 허용폭 2×sd ≈ 0.0905, 010 은 Δ = 0.05 이다.
4. **pairwise 의 "supported"(동등) 중 여럿은 0이 아닌 차이가 일관되게 있다.** 예: pred ours - pred random 의 R-IB 차이는 +0.032, 90% CI [0.026, 0.038]이다. "supported" 는 "차이가 ±0.05 안"이라는 뜻일 뿐이다. Δ 는 005 결과를 본 뒤 정했고, 세 과제 시드 중 2000 은 005 와 같은 시드다.
5. D-IB 의 oracle 이 약한 문제(005 리뷰 지적)는 고쳐지지 않았다. 무정보 모델이 1.61점, 면적 전용 head 가 모든 표현보다 높다. 따라서 D-IB 차이를 "표현의 구별 능력"으로 읽는 것 자체가 보장되지 않는다.

## 1. 치명

### C1. 비교 구조가 원인 분리를 허용하지 않는다 (확인 + 추정)
- 근거(확인)
  - random predictor 의 입력은 학습된 인코더 z 다. `005/src/exp005/feats.py:47-52` 는 `z_all = M.encode_batch(base_model, ...)` 로 real 과 rand 가 같은 z 를 쓰고 predictor 만 바꾼다. `005/src/exp005/stages.py:165` 가 `models = {"real": model, "rand": DP.random_init_predictor(...)}` 를 만든다. 이미 reports/005 229행(skeptic I3)에도 적혀 있다.
  - predictor 는 잔차 구조다. `004/src/exp004/deep.py:61-63` 의 `x = attn(x) + x; x = ff(x) + x` 다음에 `exit_out` 으로 `transformer.norm` 을 적용한다(68-69). random init 은 PyTorch 기본 `reset_parameters` 에 `pos_embedding ~ randn` 이다(deep.py:97-107).
  - "학습된 인코더"는 world model 이 학습한 것이 아니다. frozen DINOv2 ViT-S/14 다(`004/CHANGES.md:19`, `004/src/exp004/stages.py:111` "the frozen encoder is taken from it"). 그러니 enc ours 대 enc random 은 "DINOv2 사전학습 대 random ViT" 의 비교다. world model 학습이나 물리와는 무관하다.
  - 2x2 가 아니다. "random 인코더 + 학습 predictor", "random 인코더 + random predictor" 칸이 없다(config.yaml:17-19).
- 근거(rj 수치). pred_out6/random 이 enc_k12/ours 와 거의 같다.
  - `analysis.pairwise_differences` (a=enc_k12/ours, b=pred_out6/random): R-IB all mean -0.00139, CI90 [-0.0075, 0.0047]. D-IB all -0.00083, [-0.0099, 0.0083].
  - ind 그룹 평균(`analysis.representation_scores`): D-IB 는 enc ours 0.7762, pred random 0.7766. R-IB 는 0.6293, 0.6381.
- 추정: 무작위 잔차 블록 6개와 고정 위치 오프셋, 최종 LayerNorm 을 거친 출력은 입력 토큰 정보를 대부분 보존하는 "근사 항등 + 혼합" 변환이다. 위 수치가 이 추정과 맞는다. 다만 출력과 입력의 유사도(CKA 등)를 직접 잰 적은 없으므로 검증되지 않았다.
- 결과
  - "005 의 ours ≈ random" 은 사실상 "pred ours ≈ enc ours" 와 같은 말이다. 원인이 "인코더에 있다"기보다 "predictor 출력이 이 과제에서 입력과 비슷하다"는 쪽이다.
  - 이것도 예상할 수 있는 일이다(추정). predictor 는 teacher-forcing 으로 다음 프레임 DINOv2 latent 를 예측하도록 학습됐다. num_hist 1(`005/src/exp005/tasks.py:2`)이고 프레임 간 변화가 작으면 출력이 입력에 가까운 것이 학습 목표상 자연스럽다.
  - 사전 등록 측면: hypotheses.md:391 의 질문은 "인코더 때문인가 predictor 때문인가"다. 그런데 판정 규칙은 H-f TOST 하나뿐이다(hypotheses.md:393, 395). 원인 위치에 대한 판정 기준은 없다. README:12 도 "성공 기준: 사전 기준 없음"이다. 따라서 원인 위치에 대한 어떤 결론도 사후 해석이다.

### C2. H-f 지표의 귀무값이 0이 아니다. "refuted" 의 의미가 정의되지 않는다 (확인)
- d 는 정규화 점수의 차이다. 그런데 정규화 분모(MLP oracle raw)가 area= 쌍과 area≠ 쌍에서 다르다(`005/src/exp005/stages.py:365`, `ibmetrics.py:87-92`). 그래서 면적 의존과 무관한 모델의 d 도 0이 아니다.
- 기준 모델의 d (rj `analysis.representation_scores`, pair_group all, 리뷰어 산술 eq - neq)

| 모델 | D-IB_area= | D-IB_area≠ | d |
|---|---|---|---|
| noninf (입력 무관 i.i.d.) | 2.4489 | 1.5647 | +0.884 |
| oracle_linear (참 s 입력) | 0.6253 | 0.7836 | -0.158 |
| area (면적 특징만) | 0.8932 | 1.0593 | -0.166 |
| oracle (MLP, 분모 자신) | 1.0 | 1.0 | 0 (정의상) |
| enc_k12 ours / random | | | -0.088 / -0.302 (`analysis.H_f_tost`) |
| pred_out6 ours / random | | | -0.100 / -0.090 |

- 해석
  - 상태 s 만 읽는 linear oracle 도 d = -0.158 로 "refuted" 영역에 있다. 크기 레벨과 면적 10분위가 강하게 상관하기 때문이다. 레벨이 다르고 q 가 같은 쌍은 이웃 크기다(005 CHANGES.md 12, reports/005:176).
  - 잡음은 d 를 양으로, s 에 매끄러운 모델은 음으로 민다. 그래서 d 는 "면적 의존"이 아니라 "MLP oracle 과 얼마나 닮았는가"와 "잡음 수준"이 섞인 양이다.
  - enc random 이 면적 전용 head(-0.166)보다 더 음수(-0.302)다. 이는 d 가 면적 사용량의 단조 척도가 아니라는 직접 증거다.
- 결론: 이 TOST 는 "d = 0" 과의 동등성을 검정한다. 그러나 "휴리스틱 없음"에 해당하는 d 값이 정해져 있지 않다. 그래서 refuted 도 supported 도 H-f 의 원래 의미("휴리스틱 아님", reports/005:29)를 판정하지 못한다.

## 2. 중요

### I1. 판정이 Δ 에 민감하다. Δ 는 005 결과를 본 뒤 정했다 (확인)
- 확정 시점: hypotheses.md:395 는 "010 결과는 아무것도 보지 않음"이라고 적었다. 그러나 005 결과와 리뷰는 본 뒤다. 005 에서 H-f 격차는 0.0872, ours - random R-IB 차이는 +0.0318 이었다(reports/005:76, 93). 첫 과제 시드 2000 은 005 와 같다(config.yaml:23). 세 단위 중 하나는 이미 본 데이터다.
- H-f 경계(rj `analysis.H_f_tost.*.ci90`): ci90 상한은 enc ours -0.0678, pred ours -0.0617, pred random -0.0630 이다. Δ 가 약 0.062~0.068 이상이면 세 개가 inconclusive 로 바뀐다(리뷰어 산술). 005 식 허용폭(약 0.09)이면 supported 쪽이다.
- pairwise(rj `analysis.pairwise_differences`)
  - enc ours - pred ours, R-IB all: CI [-0.0353, -0.0318]. Δ = 0.03 이면 refuted, 0.05 면 supported.
  - pred ours - pred random, R-IB all: [0.0265, 0.0378]. D-IB all: [-0.0254, -0.0070]. 둘 다 0을 제외한다. 즉 학습 predictor 와 random predictor 는 일관되게 다르다. 그래도 "supported" 로 표시된다.
- 척도 문제: Δ = 0.05 는 정규화 점수 단위다. raw 단위로는 분모에 따라 달라진다. noninf raw ≈ 0.5 를 가정한 근사(리뷰어 산술)로 MLP oracle raw 를 역산하면 all 약 0.31, area= 약 0.20, area≠ 약 0.32 다. 그래서 Δ 는 raw 로 area= 쌍에서 약 0.010, area≠ 쌍에서 약 0.016 이다. 같은 Δ 가 부분집합마다 다른 엄격도를 갖는다.

### I2. 분산 단위가 "표현 인스턴스" 변동을 포함하지 않는다 (확인)
- TOST 단위는 과제 시드 3개다(stats.py:81-97, config.yaml:32). 고정된 것은 다음과 같다.
  - 평가 입력 900개(seeds.eval 1000, README:41)
  - world model 학습 seed 0 하나(cache_record.json `config_values.005.feat.train_seed` 0)
  - random predictor 초기화 하나(random_init_seed 1234)
  - random 인코더 초기화 하나(002 probe_impl.random_init)
- 과제 시드 간 sd 가 작다. D-IB all pred ours 는 0.0072, pred random 0.0058이다. 그래서 CI 가 좁고 "supported/refuted" 가 쉽게 나온다. 그러나 이 CI 는 "이 특정 체크포인트, 이 특정 random draw" 에 대한 것이다. "학습된 predictor 일반 대 random-init 일반"으로 일반화할 근거가 아니다.
- 비교: head 시드 내 sd(0.031~0.033)가 과제 시드 간 sd 보다 4~5배 크다(rj `sd_within_task_seed_over_head_seeds`). 이는 측정 잡음이 표현 차이와 같은 크기라는 뜻이다.

### I3. D-IB 해석의 함정이 그대로 남아 있다 (확인)
- 5-A 학습 풀은 3개 레벨뿐이다(`results/tasks_meta_ts2000.json` `pool_levels_used_5A` = a060, ind, a160). 나머지 6개 레벨의 라벨은 원리적으로 예측할 수 없다(reports/005:121).
- noninf 점수: D-IB all 1.6089, ood_any 1.6813(rj). 잡음이 많을수록 점수가 올라간다.
- 면적 전용 head 가 모든 표현보다 높다(all): R-IB 0.7677 대 표현 최댓값 0.7496(pred ours), D-IB 1.0510 대 최댓값 1.0352(pred random). 표현 간 차이(0.015 수준)가 "면적 5개 특징" 기준선보다 아래에서 일어난다.
- "enc random 의 D-IB 가 낮다(0.881)" 는 해석이 둘로 갈린다. 크기를 덜 구별한다고 볼 수도 있고, 레벨 간 예측이 더 일정하다(상수 쪽)고 볼 수도 있다. const 기준 정규화에서는 두 해석을 구분할 수 없다. oracle 이 유효한 ind 그룹에서도 enc random 이 낮다(0.5840 대 enc ours 0.7762). 그래서 "DINOv2 사전학습이 학습 레벨 간 구별을 높인다" 는 해석은 ind 에서 그나마 성립한다(추정). 그러나 이것은 world model 과 무관한 사실이다.
- all 그룹은 OoD 쌍이 대부분이다(9레벨 중 6개 OoD). 그래서 all 과 ood_any 가 같은 판정을 내는 것은 독립적인 두 확인이 아니다(log.md:341 "ood_any 도 같은 판정").

### I4. 사전 등록 비교에서 빠진 ind 그룹에 predictor 효과가 보인다 (확인, 검정 없음)
- `pair_group_cmp: [all, ood_any]`(config.yaml:34)라서 ind 는 TOST 하지 않았다. rj 평균으로 리뷰어가 산술한 값은 다음과 같다.
  - R-IB ind: pred ours 0.6792, pred random 0.6381, enc ours 0.6293. pred ours - pred random = +0.041, pred ours - enc ours = +0.050.
  - D-IB ind: pred ours 0.7951, pred random 0.7766.
- oracle 이 의미 있는 유일한 그룹에서 학습 predictor 가 R-IB 를 Δ 수준만큼 올린다. "ours ≈ random 이므로 predictor 는 기여하지 않는다" 는 요약은 이 그룹을 빠뜨린 것이다. 다만 사후 관측이고 CI 도 없다. 확증 근거로 쓰지 말고 "검정 안 됨"으로만 표시해야 한다.

### I5. 캐시 재생성으로 005 와 정확히 같지 않다. 차이의 출처는 특징 파일로 좁혀진다 (확인 + 추론)
- 과제 시드 2000 에서 base 모델은 005 와 소수 넷째 자리까지 같다. area D-IB all 은 rj 1.04302(`representation_scores` area/D-IB/all `per_task_seed_mean.2000`), 005 는 1.0430(reports/005:124)이다.
- 표현 행은 다르다. pred ours 1.01152 대 1.0106, pred random 1.02905 대 1.0253, H-f |d| 0.0887 대 0.0872(log.md:342).
- 추론: head 학습과 과제와 정규화는 재현되고(area 와 oracle 이 같음) 표현 특징만 다르다. 재생성한 4개 캐시가 원래 캐시와 비트 단위로 같지 않다는 뜻이다(GPU 비결정성 등으로 추정). 차이 크기(0.001~0.004)는 Δ 보다 작다. 하지만 random 쪽 D-IB 차이 0.0037 은 pairwise D-IB 차이(pred ours - pred random -0.016)의 약 1/4이다.
- 005 config sha256 이 005 results.json 의 값과 다른데 원인은 확인되지 않았다(README:52, CHANGES.md:9). area 가 재현되므로 head 와 과제 설정은 같다고 보는 것이 자연스럽다(추정).

### I6. `git_status_dirty: true` 는 코드 변경의 증거가 아닐 가능성이 크다. 그러나 이 플래그로는 확인할 수 없다 (확인 + 추정)
- `stages.py:66` 은 `git status --porcelain -- .`(experiments/010 폴더)로 dirty 를 판단한다. untracked 파일도 dirty 로 센다.
- 실행 로그는 저장소 안 `experiments/010_source_separation_ib/logs/` 에 쓰인다(Colab 로그 1행 `/content/mylab010/experiments/010_source_separation_ib/logs/heads_...log`; base.py:45). `.gitignore` 에는 `logs/` 가 없다(`.gitignore` 1-13행).
- report 단계는 check, selftest, heads 로그가 생긴 뒤에 실행된다. 그래서 코드를 바꾸지 않았어도 dirty 가 true 일 가능성이 높다(추정).
- 문제는 이 플래그가 "로그 생성"과 "코드 수정"을 구분하지 못한다는 점이다. 원래 Colab 세션이 없어졌으므로 사후 확인도 불가능하다.

## 3. 사소

- S1. 낡은 문구가 남아 있다. README:1-3, 43-44("미실행, 승인 대기", "Colab 에서는 실행된 적 없다"), config.yaml:2("GPU 실행 미승인, 미실행"), hypotheses.md:390, 395("GPU 실행 승인은 별도로 받지 않았다(미승인)"). GPU 승인 기록은 실행 뒤 log.md:339 의 사용자 확인뿐이다. CLAUDE.md 의 "GPU 실험 실행 전 승인" 이 실행 전에 기록되지 않았다.
- S2. `pilot: true` 가 남아 있다(rj `pilot`). 계산에는 영향이 없다(005 코드에서 pilot 은 기록용일 뿐이다. `005/src/exp005/stages.py:38, 537`). 그러나 사람이 정한 상태 표시와 결과의 지위가 맞지 않는다.
- S3. 다중 비교: H-f 4개와 pairwise 24개, 합계 28개 TOST 를 보정하지 않았다.
- S4. hypotheses.md:392 는 "seeds.tasks_a, seeds.d" 를 바꾼다고 적었다. 실제로는 5-D 를 실행하지 않아 tasks_a 만 바꿨다(config.yaml:25). 표현만 다르다.
- S5. q(면적 10분위)는 입력 프레임 t 의 마스크로 계산한다(`005/src/exp005/stages.py:69-70`). pred_out6 은 다음 프레임 latent 예측이다. 5-C 에서 enc 와 pred 를 비교할 때 시점이 한 step 어긋난다. 영향은 작을 것으로 추정한다.
- S6. 라벨 매핑과 캐시 경로는 맞다. `MODELS = (("real","ours"),("rand","random"))`(stages.py:21) 과 `feats.layer_path`(005 feats.py:19-23)가 real 을 tokens_k12, feat_pred_out6 에, rand 를 rand_k12, feat_pred_out6_rand 에 연결한다. compute_metrics 도 같은 이름을 쓴다(005 stages.py:351). 뒤바뀜은 찾지 못했다.
- S7. 파일럿 예측이 섞이지 않았다. 파일럿은 `results_pilot` 로 분리됐다(build_notebook.py:183, 486). 본 실행 ts2000 seed0 의 소요 시간이 143 s 로 전체 100 과제와 맞다(logs/colab_20261110/heads_20261110-120440.log:22-23). 시드 처리(head `_seed(seed, task)`, 과제 `SeedSequence([seed, k])`, noninf `6000 + head seed`)에서 버그는 찾지 못했다. GPU 결정성 설정(cudnn deterministic)은 없다.

## 4. 대안 해석

1. **근사 항등 가설 (C1).** "pred ours ≈ pred random ≈ enc ours" 는 random predictor 가 잔차 구조상 입력을 보존하고, 학습 predictor 도 다음 프레임 latent(≈ 현재 latent)를 출력하기 때문이다. 원인이 "인코더에 있다"는 증거가 아니다. 이 비교는 "predictor 는 이 판독에서 입력을 거의 바꾸지 않는다" 이상을 말하지 못한다.
2. **판독 포화 가설 (I3).** 면적 전용 head 가 모든 표현을 이긴다. 학습 풀이 3레벨이라 OoD 라벨은 예측할 수 없다. 그래서 head 가 읽는 것은 주로 면적과 크기의 매끄러운 함수이고, 표현 간 차이는 그 위에서의 잡음 수준 차이다. enc random 의 낮은 D-IB 는 "random ViT 특징에서 head 가 면적을 덜 깨끗하게 뽑는다"로도 설명된다.
3. **규칙 변경 가설 (핵심 판단 3).** 005 의 H-f supported 와 010 의 refuted 의 차이는 판정 규칙(2×sd 대 Δ 0.05) 때문이다. 측정값은 같다.
4. **q-s 상관 가설 (C2).** d < 0 은 크기에 매끄러운 모든 모델(linear oracle 포함)에서 나타난다. 면적 휴리스틱 사용의 증거가 아니다.

## 5. 이 결과를 믿으려면 필요한 추가 실험 (최대 3개)

1. **입력과 출력 유사도, 그리고 2x2 완성.** pred_out6 ours/random 과 enc_k12 ours 사이의 토큰 수준 CKA 또는 선형 재구성 R² 를 잰다(CPU, 기존 캐시로 가능. 캐시가 Drive 에 남아 있다면). 가능하면 "random 인코더 → random predictor" 칸을 추가한다. pred random ≈ enc ours 가 구조적 항등성 때문인지 먼저 확인해야 "원인 위치" 를 말할 수 있다.
2. **H-f 귀무 분포 보정.** d 의 기준을 0 대신 "s 만 읽는 모델"(oracle_linear, 레벨 lookup oracle)과 "면적만 읽는 모델"(area) 사이에 놓는다. 그리고 각 표현의 d 가 어느 쪽에 가까운지 같은 과제 시드 단위로 보고한다. 또는 D_k 에 9레벨을 모두 넣어 oracle 을 강하게 만든다(reports/005:225 권고). 둘 다 사전 등록과 사람 승인이 필요하다.
3. **표현 인스턴스 반복.** world model 학습 seed 0/1/2 와 random init seed 3개 이상으로 같은 비교를 해서 인스턴스 간 분산을 TOST 단위에 넣는다. 함께 ind 그룹을 사전 등록 비교에 넣는다(I4).

## 6. 사람에게 제안할 다음 단계

- 보고서와 논문 문구에서 "refuted" 와 "supported" 를 그대로 쓰지 않는다.
  - H-f: "d 가 0과 ±0.05 안에서 동등하지 않음(이 지표의 귀무값은 0이 아님)" 으로 쓴다.
  - pairwise: "차이가 ±0.05 안", 그리고 CI 가 0을 제외하는 경우를 함께 표시한다.
  - "원인은 인코더" 라는 문장은 쓰지 않는다. 사전 판정 규칙이 없고 C1 의 구조 문제가 있다.
- 005 의 H-f supported 와 010 의 refuted 를 "뒤집혔다" 고 쓰지 않는다. 규칙이 달라서다.
- 기록 정리: README, config.yaml:2, hypotheses.md 010 절의 낡은 상태 문구를 고친다. GPU 승인 시점 기록을 남긴다. `pilot: true` 결과의 지위(본 결과로 인정할지)를 사람이 결정해 기록한다.
- 재현성: code_version 을 tracked 파일 기준(`git status --porcelain --untracked-files=no` 또는 `git diff --stat HEAD`)으로 바꾸거나, logs/ 를 .gitignore 에 넣는다. 다음 실행부터 적용한다. 이번 실행의 dirty 원인은 "확인 불가"로 남긴다.
- 5절 1번(CPU 로 가능할 수 있음)을 다른 후속보다 먼저 한다. 결과에 따라 010 비교의 의미 자체가 정해진다.

## 7. 확신도

- C1(원인 분리 불가): **높음.** 코드 구조(random predictor 가 학습 인코더 z 를 입력받음, 잔차 구조, frozen DINOv2)는 파일로 확인했다. pred random 과 enc ours 의 거의 같은 점수는 rj 에서 직접 나온다. 단 "근사 항등" 기전 자체는 직접 측정하지 않았다(추정).
- C2(H-f 귀무값 ≠ 0): **높음.** 기준 모델의 d 가 rj 에서 직접 계산된다.
- I1(Δ 민감도), I2(분산 단위), I3(D-IB 포화): **높음.** 수치와 설정에서 직접 나온다. Δ 를 005 를 보고 정했다는 것은 기록 시점(hypotheses.md:395 대 reports/005)에서 확인된다. 그러나 Δ 선택이 실제로 005 값에 맞춰졌는지는 알 수 없다(추정).
- I4(ind 그룹 효과): **중간.** 평균 차이만 있고 CI 가 없으며 사후 관측이다.
- I5(캐시 비동일): **중간~높음.** area 재현과 표현 행 불일치는 수치로 확인했다. 원인(GPU 비결정성)은 추정이다.
- I6(dirty 원인): **중간.** logs 가 추적되지 않는다는 점과 code_version 의 판단 방식은 확인했다. 실제 dirty 파일 목록은 확인할 수 없다.
- 전체적으로 "수치 자체는 계산된 대로 맞다(코드 버그 없음)"는 높음이다. "그 수치가 가설의 질문에 답한다"는 낮음이다.
