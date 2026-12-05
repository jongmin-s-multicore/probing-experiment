# CHANGES / 구현 선택 (experimenter, 2026-11-19)

사용자 확정값 (`notes/hypotheses.md` 018 Confirmation record, 2026-11-18) 은 그대로 썼다: 가설, 성공 기준 (설계 문서 제안값), 학습 seed 5개 (N, O x 5 = 10 run), 학습 900 에피소드 (002 와 같음), GPU 승인, 순서 (0단계 -> 실측 비용과 sd_N 보고 -> 본 학습).
아래 **확인 필요** 는 사람이 결과를 보기 전에 승인하거나 바꿔야 하는 구현자 제안이다. 이 문서는 사실과 선택만 적고 해석은 하지 않는다. `config.yaml` 은 `pilot: true` 유지. 다른 실험의 파일은 import 만 하고 수정하지 않았다.

## 코드에서 확인한 가정 (branch commit 5a640be, `~/acwm_phys_src`)
- F14: 데이터 `get_frames` 는 `torch.zeros(len(frames), 1)` 를 proprio 로 주고 `proprio_dim = 1` (`check` 가 소스 문자열로 확인). 따라서 N arm 은 "상수 0 조건" 이고 002 와 입력이 같다. O arm 은 이 0 을 c 로 바꾼다 (`CondDataset.get_frames` 가 기반 클래스의 proprio 가 0 벡터임을 assert 한 뒤 교체).
- F15: `z_loss` 는 action 차원만 빼고 proprio 차원을 포함, rollout 은 예측 z 전체를 되먹이고 action 차원만 교체. `z_visual_loss` 는 `loss_components` 로 로그에 남는다 (`check` 가 문자열로 확인). 따라서 주 rollout 은 매 step proprio 채널을 `proprio_encoder(c)` 로 다시 쓰고, 코드 기본 동작은 보조 (`feedback`) 로 잰다.
- VWorldModel 은 `proprio_dim x num_proprio_repeat` 채널을 `[-(proprio+action) : -action]` 에 둔다 (`separate_emb`). `evalcore.set_cond_slot` 이 같은 슬라이스만 덮어쓴다 (selftest: 실제 branch `VWorldModel` 클래스, 토이 인코더/predictor 로 시험).
- `VWorldModel.eval()` 은 self 를 반환하지 않는다 (None). selftest 작성 중 알게 된 사실이며 코드에는 영향 없음.
- 002 (b) 체크포인트 파일은 이 저장소에 없고 Drive (`exp002_work/train_runs/outputs/exp002_multi_60_ind_160_s{0,1,2}/checkpoints/model_latest.pth`, 각 368 MB) 에 있다. Drive 의 목록으로 존재를 확인했다 (rclone, 읽기 전용).
- 002 학습 로그 (Drive `train.log`) 의 epoch 간 시각 차이: s0 epoch 2-5, 7-15 와 s1 epoch 1-8, 10-14 는 516-530 s 이고, 중간에 끊긴 구간 (1629, 6054, 2533 s) 이 있다. 어느 GPU 인지는 기록에서 확인하지 못했다. 이 값은 비용 추정의 교차 점검용이다 (본 학습의 측정값이 아님).

## 확인 필요 (제안값)
1. **조건 변환:** `c = scale x log(명목 면적비) + offset`, scale 1.0, offset 0.0 (config `cond`). 값 범위: 학습 레벨 -0.513 (a060) / 0 (ind) / +0.470 (a160), 평가 레벨 전체 -1.351 (a026) ... +0.908 (a248). 크기 1 의 입력이 DINO 특징 (visual 384 채널) 대비 작은 값인지, scale 을 키워야 하는지는 확인하지 않았다 (가설문은 "log 명목 면적비, 고정 변환" 이라고만 한다).
2. **주입 방식:** proprio 슬롯 (`Conv1d(1 -> 10)`, 패치별 tile). 가설대로 모델 코드는 바꾸지 않았다. 학습률은 branch 기본 (proprio 인코더는 `action_encoder_lr` 5e-4 로 학습, 002 와 같음).
3. **E12 정의 세부:** 분자/분모는 196 패치 x 384 채널 제곱합 (float64), 에피소드별 비 -> 레벨 평균 -> 9레벨 같은 가중 평균. 분모가 0 인 에피소드는 assert 로 중단. 목표 z 는 저장된 동결 DINOv2 의 토큰 (uint8 로 반올림한 프레임에서 계산, 002 Q1 캐시와 같은 관례; 저장은 float32). 시작 입력 z_0 은 프레임 0 토큰 + 평가 조건의 proprio 임베딩 + 프레임 0 의 action 임베딩 (branch `_rollout` 과 같음).
4. **주 rollout 의 조건 처리:** `main` = 프레임 0 입력과 매 step 예측 뒤에 조건 임베딩을 다시 씀 (행동 임베딩은 branch `replace_actions_from_z` 와 같이 step k 에 `acts[:, k]`). `feedback` = 조건 재설정 없음. N arm 의 `main` 도 같은 코드로 proprio 입력 0 의 임베딩을 다시 쓴다.
5. **섞기 (mixed) 정의:** 9개 레벨의 seed 18001 고정 derangement (모든 레벨이 다른 레벨의 값을 받음), 입력 시작 프레임과 매 step 재설정 모두에 그 값을 사용. 에피소드 단위 임의 섞기가 아니라 레벨 단위다. 학습 분포의 조건값 주변 분포는 보존되지만 평가 레벨 9종에 학습 밖 값 (a026, a040, a200, a248) 이 다른 레벨에 배정된다.
6. **고정 (fixed):** 학습 에피소드 (a060/ind/a160 각 300) 의 c 평균 (= (c_a060 + 0 + c_a160)/3 = -0.0143).
7. **"seed 범위 밖" 의 읽기:** 모든 O seed 의 E12(main) 가 N seed 의 최솟값보다 작음 (각 O seed < min over N seeds). **"N 수준 이상" 의 읽기:** O seed 평균 E12(mixed) >= N seed 평균 E12(main). 두 읽기 모두 가설문에서 조작적 정의가 확정되지 않았다. seed 별 값은 results 에 모두 남는다.
8. **반증 분기의 "불변" 문턱:** `criteria.mixed_unchanged_rel_tol` 은 null (사람이 고정). 그때까지 분기는 `not_evaluable` 로 보고된다.
9. **sd_N:** `criteria.sd_N` 은 null. `stage0_g.json` 의 `sd_E12_across_seeds` (3 seed, ddof 1, 9레벨 같은 가중 E12 의 sd) 를 사람이 config 에 옮기기 전에는 판정이 `not_evaluable`. 재학습한 N arm (5 seed) 의 실제 sd 와는 다를 수 있다 (002 체크포인트는 학습 코드의 `val()` 패치가 다르고, seed 수가 3개이며, 재개 run 이 섞였다 (reports/002 3절)). 3개 값의 sd 는 불확실하다.
10. **보조 지표 중 구현하지 않은 것:** 006 방식의 step 12 전이 판독 R² (visual 384 차원) 와 디코더를 쓴 open-loop 면적비 (붕괴 run 제외 규칙) 는 0단계에서 만들지 않았다 (본 학습 이후 필요 시 추가). 구현한 보조 지표: 층별 E12, E_k 곡선 (k=1..12), 1-step teacher-forced 오차 (visual MSE 와 복사 대비 비), `feedback` 모드, proprio 인코더 norm 과 조건 임베딩 거리.
11. **random-init 대조:** predictor 만 004 `deep.random_init_predictor` (seed 1234 + 학습 seed) 로 새로 초기화하고, 인코더/proprio 인코더/action 인코더는 해당 run 의 것을 쓴다. O run 위에서는 `main`, `mixed`, `fixed`, N run 위에서는 `main` 만 잰다. 이것은 구조적 반응의 귀무이고, N 과 O 의 random-init 값 차이를 어떻게 판정에서 빼는지는 정해지지 않았다 (설계 문서 7절에서 사람이 정하는 항목).
12. **새 held-out 에피소드 (설계 17번):** 평가는 001-015 와 같은 test 100 에피소드를 다시 쓴다 (hypotheses 018 이 002 와 같은 앞 100개를 지정). 새 held-out 은 만들지 않았다.
13. **본 학습 운영:** 한 run 은 약 15 epoch, `save_every_x_epoch 1` 로 모델 파일을 epoch 마다 저장한다 (resume 용, 002 와 같음; run 당 약 5.5 GB 가 쌓이고 DONE 후 `colab_tools.py prune` 이 epoch 5/10/15 와 latest 만 남긴다). 노트북 H 셀은 한 run 당 연속 3회 실패 시 중단한다.
14. **Colab 경로:** 이번 0단계는 Colab CLI 세션 (L4) 에서 코드/데이터를 tarball 로 올려 실행했다 (push 없음). 데이터는 로컬 `~/cloth_sim` 사본 (학습 3 레벨의 앞 300 에피소드 + test 9 x 100) 이고 "Drive 의 데이터와 같다" 는 가정은 검증하지 않았다 (017 과 같은 가정). Colab 업로드 API 는 약 100 MB 이상의 단일 파일에서 HTTP 500 을 냈고 40 MB 조각으로 올렸다.
15. **노트북 `exp018_colab.ipynb`:** 코드를 저장소에서 clone 하므로 사람이 commit/push 해야 동작한다. Colab 에서 실행된 적 없다.

## 이번 작업에서 생긴 일 (그대로 기록)
- 개발 중 selftest 실패 (기록): 첫 완주 12 통과 / 7 실패. 원인은 (1) `VWorldModel.eval()` 이 None 을 반환해 토이 모델 생성이 None 이 됨 (테스트 코드 오류), (2) 토이 모델의 `image_size=4` 가 `Resize(0)` 가 됨 (테스트 코드 오류), (3) float32 로 저장된 proprio 와 float64 기댓값의 비교 (테스트 오류). 모두 테스트 수정. 모델/평가 코드 변경 없음.
