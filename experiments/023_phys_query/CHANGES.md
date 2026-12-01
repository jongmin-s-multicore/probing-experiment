# CHANGES / 구현 선택 (experimenter, 2026-12-01)

설계 문서 (`notes/specs/phys_query_design.md`) 의 값 (arm, 문턱, step 수, lr, seed, 부트스트랩) 은 그대로 썼다. 아래는 설계 문서가 고정하지 않아 구현자가 정한 것이다. **확인 필요** 항목은 GPU 실행 전에 사람이 승인하거나 바꾼다. 해석은 적지 않는다. 다른 실험과 `~/acwm_phys_src` 는 import 만 하고 수정하지 않았다.

## 확인 필요
1. **action / proprio 인코더 lr**: 설계 문서 2.6 은 "predictor / action_encoder / proprio_encoder lr 5e-5 (002 와 같음)" 이다. 그러나 002 학습 명령은 `training.predictor_lr` 만 바꿨고 (018 `build_cmd` 와 같은 override 목록), 브랜치 `conf/train.yaml` 의 `action_encoder_lr` 는 5e-4 이며 이것이 action / proprio 인코더를 학습한다. 문서의 문자 그대로 세 개 모두 5e-5 로 구현했다 (`config train.lr_action_encoder`, `lr_proprio_encoder`). 002 와 같게 하려면 이 둘을 5e-4 로 바꾸면 된다.
2. **옵티마이저 상태**: base 체크포인트의 옵티마이저 상태는 읽지 않고 AdamW 를 새로 만든다. 002 는 predictor 와 (action + proprio 인코더) 에 옵티마이저 2개를 썼고, 여기서는 param group 4개를 가진 AdamW 하나 (동치, torch 기본 wd 0.01). fp32, autocast 없음, gradient clipping 없음 (브랜치 train.py 에 없음). accelerate 미사용.
3. **slice 순서**: 브랜치 로더는 생성 시 한 번 `np.random.permutation` 한 순서를 모든 epoch 에서 재사용한다. 여기서는 epoch 마다 `RandomState(1000 x seed + epoch)` 로 새로 섞는다 (arm 과 무관하게 같음, seed 마다 다름). 마지막 batch 는 부분 batch (DataLoader drop_last False 와 같음). 학습 slice 수는 train 단계에서 브랜치 `count_train_slices` 와 같은지 assert 한다 (Colab 에서만 가능; 로컬 lab07 에는 einops 가 없다).
4. **학습 분할 재현**: 0.9/0.1, seed 42 의 `torch.randperm` 분할을 `data.split_indices` 로 복제했다. 브랜치 `split_traj_datasets` 와의 일치는 selftest 항목이 확인하지만 로컬 lab07 에서는 브랜치 import (einops) 가 안 돼 **건너뜀 (SKIP)**. Colab selftest 에서 처음 실행된다.
5. **캐시 입력 관례**: 학습 캐시는 transform 출력 (uint8 반올림 없음) 을 인코딩해 live `encode_obs` 와 직접 비교 (tol 1e-3) 한다. 평가 캐시는 018 처럼 uint8 로 반올림한 프레임을 인코딩 (fp32). 두 캐시의 입력 정밀도가 다르다 (영상 프레임은 원래 uint8 이라 차이는 작을 것으로 추정; 측정 안 함). 프레임 0 마스크는 transform 출력이 [-1,1] 범위라는 001/018 의 관례 (`model_io.to_u8`) 를 가정해 uint8 로 되돌려 HSV 규칙에 넣는다 (로컬에서 검증 불가; 스모크의 `mask_empty_episodes`, `mask_patches_kept_mean` 로 확인).
6. **질의 모듈 세부** (설계 문서는 "K=4, d=384, 학습 2D 위치 임베딩, cross-attn 1층 4 head, 평균, MLP -> 16, Linear(16 -> 10) 0 초기화" 까지만): 토큰에 LayerNorm, key = LN(토큰) + 위치 임베딩, value = LN(토큰), 질의에는 위치 임베딩 없음, 질의와 위치 임베딩 초기값 N(0, 0.02^2), `nn.MultiheadAttention` (잔차 없음, FFN 없음), MLP = Linear(384,128) - GELU - Linear(128,16) (`query.mlp_hidden` 128 은 임의 선택).
7. **z_phys 의 더하는 위치**: 학습에서 Q / Q-obj 는 slice 의 두 프레임 (입력 t, 대상 t+5) 모두의 proprio 임베딩에 같은 delta 를 더한다 (설계 문서 "모든 프레임"). 대상은 base 와 같이 detach.
8. **Q arm 의 입력**: 196 패치 전부 (배경 포함). Q-obj 의 마스크 임계는 덮임 비율 >= 0.25 (포함), 덮임 = 224 마스크를 16x16 블록으로 평균.
9. **학습 시 질의 모듈 입력**: 학습 캐시는 fp16, 질의 입력은 fp32 로 변환. 평가의 `fixed_train_mean` 은 학습 부분 810 에피소드의 프레임 0 토큰 (fp16 캐시) 에서 그 arm 의 모듈로 계산한 z_phys 평균.
10. **난수**: 루프 시작 전 `torch.manual_seed(finetune seed)` (dropout 등 확률 연산, 질의 모듈 초기화 이후), 질의 초기화 seed = 23000 + seed. 체크포인트에 torch RNG 상태를 저장해 재개한다 (selftest: 6 step + 재개 == 8 step 일치; CPU 토이).
11. **판독 (기술용)**: ridge alpha 1.0 (특징 표준화), 지표 = leave-one-level-out 의 fold 밖 예측 전체에 대한 R2 와 MAE (레벨별 MAE 도 저장). 상한 비교 특징 = 프레임 0 의 평균 패치 토큰 384 차원 (모든 arm 의 JSON 에 같은 값).
12. **판정 세부**: "합친 r" = 3 seed 평균 E_X 대 3 seed 평균 E_N 의 상대 차 (seed 별 r 의 평균이 아님). 부트스트랩 재표본은 레벨 안 에피소드를 복원 추출 (모든 arm, seed, mode 에 같은 행), CI = 2.5/97.5 백분위. H023-b 의 "합친 증가분" = seed 평균 증가분, 레벨 내 조건은 seed 별로 3/3 요구 (엄격 부등호 `< 0.5 x` 레벨 간 증가), H023-c 합친 차 = 합친 r_Q-obj - 합친 r_Q. 경계 비교에 1e-12 허용 오차. H023-b 는 a 가 성립하지 않으면 `not_evaluated_a_not_met` 이고 계산값은 `descriptive` 로 남긴다.
13. **평가 캐시**: 018 의 캐시를 재사용하지 않고 023 용으로 새로 만든다 (프레임 0 마스크 덮임 포함). 인코더 지문이 학습 캐시, 체크포인트와 같은지 assert.
14. **캐시 재개**: 학습 캐시는 25 에피소드마다 진행 파일을 쓰고 끊기면 이어서 만든다 (`progress.json`, `cov0_partial.npy`).
15. **승인 거부는 `--dry-run` 에도 적용** (cache / train / evaluate). `manifest`, `check`, `aggregate`, `selftest` 는 승인 불필요.
16. **스모크**: 학습 48 에피소드 (16/레벨) 의 캐시, arm 당 50 step (체크포인트 25 step 마다), 평가 3 에피소드/레벨 (27행). 스모크의 학습 캐시 행동 정규화 통계는 base run 의 `train_manifest.json` (900 에피소드, 메타데이터 전체 필요) 에서 가져오므로, 스모크 입력 tar 는 3 학습 split 의 metadata.pt 전체를 포함한다 (`colab/make_smoke_data.py`). 본 실행에서는 main manifest 가 이 통계를 재현하는지 assert.
17. **Colab**: `colab/` 는 작성만 했고 실행하지 않았다. 번들은 `approved.gpu_smoke: true` 가 들어간 config 를 요구한다 (사람이 승인 후 설정; 드라이버는 config 를 고치지 않는다). 002 체크포인트는 Drive 에만 있어 `make_smoke_data.py` 는 `--ckpt-root` 가 필요하다.

## selftest 에서 알게 된 환경 사실
- 현재 conda `lab07` (Python 3.10.22, torch 2.14.1) 에는 einops, torchvision, hydra, cv2, decord 가 없다. 018 selftest 로그 (2026-11-19) 의 lab07 은 Python 3.9 였다. 그래서 브랜치 `VWorldModel` 과 `datasets.traj_dset` 를 쓰는 selftest 2항목은 건너뛰고, 같은 공식을 쓰는 einops 없는 토이 대역 (`selftest.make_toy`) 으로 대신 검증했다. 환경은 수정하지 않았다.
