# CHANGES / 구현 선택 (experimenter, 2026-11-24)

사용자 확정값 (`notes/hypotheses.md` 후보 P 확정 기록, 2026-11-24) 은 그대로 썼다: H020-a/b/c, 문턱 (S 하락 0.2, C1 [0.9,1.1], C2 [0.8,1.2], C3 ±0.1, 유효 판독기 >= 2), 설계 문서 2절 A~F, 002 (a)(b) 사용, GPU 승인 범위 = Colab L4 4 에피소드 스모크만.
`config.yaml` 의 `criteria` 는 수정하지 않았고 (selftest 가 리터럴 값을 assert), 아래 **확인 필요** 항목은 모두 구현자가 결과를 보기 전에 고정한 제안값이다. 이 문서는 사실과 선택만 적고 해석은 하지 않는다. `config.yaml` 은 `pilot: true`, `approved.gpu_main_extract: false` 유지. 다른 실험과 thread0, ~/acwm_phys_src 의 파일은 import/읽기만 했다. commit 하지 않았다 (사용자 지시).

## 확인한 사실 (이 세션)
- 002 캐시 `q1_tokens` (Drive): tokens_dino.npy shape (1800, 13, 196, 384) float16 (헤더 직접 읽음), 파일 크기 3,522,355,328 B = 헤더 128 + 1800 x 1,956,864 (frames_u8 도 같음). episodes.json 1800 행: part=train 900 (a060/ind/a160 각 300), part=test 900 (9 레벨 x 100). 행 키: id, part, level, name, split, dir, rank_in_level, role, nominal_log_area. mask_feat (1800,13,3) float32, actions_raw (1800,60,6) float32. meta.json 의 encoder_fingerprint 와 source_run (exp002_multi_60_ind_160_s0).
- 범위 읽기 검증 (`prep.npy_header` + `rclone_fetch`, 실제 Drive): tokens_dino/frames_u8 헤더 길이 128, 에피소드 900 (test a026 rank 0) 과 1000 (test a040 rank 0) 의 블록을 읽어 토큰이 모두 유한하고 (평균 |z| 1.98, 1.96), frames_u8 의 프레임 0/6/12 에 002 HSV 마스크를 적용한 면적이 mask_feat 과 정확히 일치했다 (a026: 722/308/233, a040: 1108/1706/754). 따라서 오프셋 계산 (헤더 + 행 x 1,956,864) 과 프레임/마스크 규칙은 실제 캐시에서 확인됐다. 이 확인에 약 8 MB 를 읽었다 (3.5 GB 캐시 다운로드 없음).
- 체크포인트 `exp002_single_ind_s0/checkpoints/model_latest.pth` 첫 4 MB 의 pickle 에 키 문자열 `decoder`, `predictor`, `proprio_encoder`, `action_encoder`, `epoch` 가 있다 (바이트 검색). 파일 전체를 로드해 확인한 것은 아니다. 코드는 `load_world_model` 이 `payload["decoder"]` 를 읽고 `model.decoder is not None` 을 assert 한다. hydra.yaml: num_hist 1, num_pred 1, frameskip 5, normalize_action true, decoder VQVAE (quantize false), concat_dim 1, proprio/action_emb_dim 10.
- 6개 run 의 train_manifest.json (Drive) 로 `data/action_stats.json` 을 만들었다 (`python run.py stats`, ~/cloth_sim 의 metadata.pt 사용): 각 run 900 에피소드, single_ind 3개는 sha256 101baeb8..., multi 3개는 9a779fc3... 로 seed 간 동일. 행동 raw 값은 매우 작다 (평균 ~1e-4, 표준편차 6e-4 ~ 8e-4).
- 브랜치 (commit 5a640be): `models/vit.py` 의 attention mask 는 `.to('cuda')` 고정 (`check` 가 문자열로 확인) -> CPU rollout 불가, extract 는 CUDA 없으면 preflight 로 멈춤 (exit 4). `VQVAE.forward` 는 (b t (h w) e) 입력을 받아 (b*t, 3, H, W) 를 내고 코드는 `img, _ = decoder(z.reshape(n,1,196,384))` 로 호출하며 출력 shape (n,3,224,224) 를 assert 한다. `replace_actions_from_z` 는 action 채널만 교체.
- Drive 가 2026-11-24 중에 rate limit (403 rateLimitExceeded) 을 냈다. `rclone_fetch` 에 재시도 (최대 6회, 지수 대기) 를 넣었다.
- selftest 개발 중 첫 실행 54 통과 / 2 실패 (테스트 코드 오류: (1) 비슷한 방향의 합성 토큰이 fp16 정규화 후 충돌, (2) 기대 에피소드 수 90 을 45 로 잘못 씀). 테스트만 수정, 측정/판정 코드 변경 없음. 로그 selftest_20261124-165838.log, -165925.log 가 그 실행이다.

## 확인 필요 (제안값) - 아래 19개 전부 사용자가 2026-11-24 그대로 승인 (hypotheses.md 후보 P 변경 및 구현 확정 기록)
1. **출처 에피소드 (프로토타입, 문턱, f, 은행)**: test 에피소드를 `rank_in_level % 2` 로 2 fold 교차 적합. 평가 에피소드는 항상 다른 fold 의 에피소드로 적합한 파라미터만 쓴다. 대안은 train 분할 에피소드인데 캐시의 train 분할은 a060/ind/a160 (각 300) 3 레벨뿐이라 9 레벨 버전을 만들 수 없다. 그래서 RP ind 버전만 part=train ind 300 을 쓴다. fold 당 50 에피소드/레벨이라 은행 100,000 패치는 그 안의 약 1.15M 패치 중 균일 무작위 부분집합이다.
2. **판정에 쓰는 RP = all9 (교차 적합)**, rp_ind 는 보고만. 이유: ind 만으로 만든 프로토타입은 큰 천 가장자리 패치의 모양이 학습에 없어 C1 에서 레벨별 편향이 날 수 있다고 추정했다 (미확인). 유효 판독기 개수는 RD, RP(all9), RK 만 센다. 결과를 본 뒤 바꾸지 않는다. 다른 버전으로 계산한 판정은 `sensitivity_other_rp_version` 으로 같이 저장된다.
3. **RP 면적 단위**: 원형 점수 s 를 픽셀 면적으로 바꾸기 위해 출처 에피소드에서 (s, 패치 덮임률) 의 PAV 단조 회귀 f 를 만들고 면적 = 256 x sum f(s) 로 정의했다 (400 bin). 이진 문턱 면적은 쓰지 않는다 (작은 천 a026 은 약 2.7 패치라 이진 계수가 거칠다). 문턱 tau (Youden J) 는 erase/fill rate 에만 쓴다.
4. **RK**: k=10, 코사인, fp16 (GPU), 이웃 덮임률의 평균. 은행은 출처 fold 의 모든 레벨/프레임에서 균일 추출한 것이라 전경 비율이 사전 확률로 들어간다 (층화 안 함).
5. **C1 정의**: 프레임 1..12 를 합친 레벨별 평균 면적비가 9 레벨 모두 [0.9,1.1] 이고 레벨 평균 면적의 기울기도 [0.9,1.1]. "9 레벨 모두" 는 가설 문구 ("레벨별 A/실제 면적") 의 읽기다. a026 은 약 2.7 패치라 C1 이 엄격하다. 통과 못 하면 그 판독기는 무효로 기록된다 (결과를 본 뒤 조정하지 않음).
6. **C2 정의**: a248 지움 (R2), a026 채움 (R2'), 에피소드 앞 24개, k in {1,4,8,12}, 항목당 공여 후보 최대 64 에피소드 (같은 fold, 시드 무작위). 지움 공여 = 덮임률 정확히 0 인 같은 위치 패치 (모든 레벨 에피소드), 채움 공여 = 덮임률 >= 0.99 인 같은 위치 패치 (명목 면적비 >= 1 인 레벨). 공여 패치가 없는 패치는 교체하지 않고 (참 변화 계산에서도 뺀다) `n_replaced` 로 기록한다. 이식한 토큰은 공여 에피소드 문맥의 토큰이라 DINO 의 전역 문맥과는 맞지 않는다 (알려진 한계, 판독기에 불리하게 작용할 수 있음).
7. **C3 정의**: ind test 에피소드 앞 24개의 `ol_feedback` 오차를 쓴다. (a) 조건 검증에는 (a) 모델의 오차, (b) 에는 (b) 모델의 오차 (모델마다). 판정 기준 `|sum(A_pert)/sum(A_real) - 1| <= 0.1` 은 (레벨, k) 마다 모두 만족해야 한다.
8. **유효 = 조건의 세 seed 모두 C1~C3 통과**. 한 seed 라도 실패하면 그 조건에서 그 판독기는 무효. 설계 문서는 "판독기는 C1~C3 를 모두 통과해야 유효" 라고만 한다 (seed 단위 집계는 구현자의 선택).
9. **판정 기준 모드 = `ol_feedback`** (코드 기본 proprio 처리), `ol_reset` 은 같은 판정 함수로 따로 계산해 `secondary_mode` 로 보고. 설계 문서는 두 처리를 모두 재라고만 하고 어느 쪽이 판정용인지 정하지 않았다. 둘이 다르면 분리해 보고된다.
10. **H020-b 는 조건 (a) 로 판정**하고 (b) 는 `exploratory_condition_b`. 가설문에 조건 명시가 없어 H020-a 와 맞췄다. RP 와 RK 가 둘 다 유효해야 평가 가능 ("RP 와 RK 에서 같아야 함" 의 읽기). 큰 천 = a200+a248 합침, 작은 천 = a026+a040 합침, 차이의 CI 는 합친 에피소드의 군집 부트스트랩.
11. **영역 정의 세부**: 천 = 패치 덮임률 >= 0.5 (config regions.cov_threshold), ID 경계 = 실제 덮임률 지도의 무게중심 기준 선형 1/sqrt(명목 면적비) 축소 후 >= 0.5. 명목 면적비 (a248 2.479 등) 는 002 config 의 값이고 프레임별 실제 면적비가 아니다 (실제 면적도 시간에 따라 변한다, 설계 1절 1항). 설계 문서의 "sqrt(면적비) 로 축소/확대" 의 방향은 ID 에서의 면적 = 실제 / 비 가 되는 선형 계수 1/sqrt(비) 로 읽었다. 천이 한 프레임에 하나도 없으면 그 프레임은 전부 R3.
12. **영 면적 처리**: 레벨 평균 예측 면적이 0 이하이거나 NaN 인 레벨을 회귀에서 제외하고 제외 수를 `n_excluded_levels` 로 저장 (바닥값 없음). 남은 레벨 < 3 이면 S 가 NaN, 그 판정은 not_evaluable.
13. **S_k 의 분모 = 같은 프레임 k 의 실제 마스크 면적 레벨 평균**. teacher-forced 의 S_k 도 같은 정의 (예측 프레임 k = 실제 프레임 k-1 에서 1-step).
14. **noise 기준선**: 실제 토큰 + 등방 가우시안, 패치 평균 norm 을 ol_feedback 의 (에피소드, 프레임) 오차에 맞춤. 디코딩은 비용 때문에 하지 않는다 (RD 는 NaN). 설계 문서는 "가능하면 싼 기준선" 이라고만 했다.
15. **H020-c 라벨 규칙**: A/A_ind 를 [0.9,1.1] 이면 converged_to_ID, 그 밖에서 실제 비 (k=12 실제 레벨 평균 면적 / ind) 를 기준으로 큰 천은 < 0.9 overshoot, (1.1, 실제 비] compressed, > 실제 비 no_compression; 작은 천은 대칭. 설계 문서는 "지나침/못 미침" 이라고만 한다. "실제 비" 를 넘는 경우 (no_compression) 라벨은 구현자가 추가했다.
16. **결과 분기표 라벨**: B1 (유효 >= 2, a 와 b 성립), B2 (RD 만 하락, RP/RK 는 하락 기준 미충족; "불변" 을 "하락 기준 미충족" 으로 읽음), B3 (RP/RK 하락, RD 가 C3 실패), B4 (a 성립, b 불성립), B4x (a 성립, b not_evaluable), B5 (유효 < 2). 비배타 목록과 우선순위 (B5, B1, B4, B4x, B2, B3) 첫 항목을 같이 낸다. 설계 문서의 표 문구를 코드로 옮긴 것이라 문구 해석이 다르면 바뀐다.
17. **파라미터**: 부트스트랩 2000회 seed 20 (impl default), batch_episodes 8, decode_batch 64, kNN query_chunk 2048, 은행 100,000/fold, 보정 에피소드 24, k {1,4,8,12}. 모두 근거 없는 impl default 이고 스모크 VRAM/시간으로 조정할 수 있다 (그 경우 config 변경을 기록).
18. **스모크 규모**: 4 에피소드 (a026, ind, a160, a248 의 rank 0), 모델 2개 (single_ind s0, multi_60_ind_160 s0), 미니 캐시 = 9 레벨 x test rank 0..3 + part=train ind 앞 16 (출처/공여용), 은행 20,000. 이 규모에서는 평가 레벨이 4개뿐이라 모든 판정이 not_evaluable 로 나오는 것이 정상이다 (스모크 목적은 시간, VRAM, 오류 확인과 본 추출 비용 외삽).
19. **본 추출 승인 장치**: `extract` (--smoke 없이) 는 `approved.gpu_main_extract` 가 false 이면 preflight 로 멈춘다. 사람이 값을 true 로 바꿔야 한다.

## H020-b 에 ID 크기 대조 추가 (2026-11-24, 사용자 승인, 분석 코드만; extract/prep/readouts/calib 와 `criteria` 는 불변)
- 이유 (사용자 기록): 예측 오차가 있으면 실제 천 패치는 점수가 내려가고 배경은 올라가는 쪽으로 치우치고 가장자리가 중심보다 더 흐려지므로, 원 기준은 수축 없이도 통과할 수 있다.
- 구현: 모든 ind 평가 에피소드에 비교 레벨의 명목 면적비 (큰 천 a200 2.0, a248 2.479; 작은 천 a026 0.259, a040 0.399) 로 `metrics.region_labels` 가짜 경계 라벨을 만들고 (`analyze.build_info` 의 `ctrl_labels`), 같은 `q_regions` 로 Q 를 구해 D1 = Q_R1 - Q_R2, D3 = Q_R3 - Q_R2, small D = Q_R2' - Q_R3. 짝지은 차 = (OOD 에피소드 D 평균) - (ind 대조 D, 두 비율을 합친 평균). 부트스트랩: OOD 에피소드 군집 재추출, ind 에피소드는 두 가짜 비율을 함께 가진 군집으로 재추출 (`analyze.boot_matched`), config bootstrap n, seed 의 별도 RandomState (기존 통계가 쓰는 추출은 바뀌지 않음).
- 판정: H020-b criterion_met = RP, RK, 3 seed 전부에서 원래 세 CI 하한 > 0 그리고 세 짝지은 차 CI 하한 > 0. 대조가 없거나 NaN 이면 not_evaluable. 원 기준만의 결과는 `original_criterion_only`. 결과 분기표는 새 H020-b 상태를 쓴다.
- 보고 (판정 제외): 같은 짝지은 차를 `ol_reset`, `tf1`, `noise`, `persistence` 모드에도 `regions.<readout>.<mode>.H020b_matched` 로 저장. ind 대조의 빈 가짜 영역 수 (에피소드 x 비율 x 프레임 칸 수, 한 번도 비지 않은 적 없는 에피소드 수) 는 `ind_control_empty_pseudo_regions`.
- 한계 (사용자 기록과 같음): ind 는 (a) 의 학습 크기라 오차 크기 자체가 OOD 보다 작을 수 있어 완전한 귀무는 아니다. 또 큰 천의 가짜 경계는 ind 천 (6x6 패치) 에 적용돼 R2 가 좁은 고리가 된다 (패치 수가 OOD 보다 적어 분산이 크다).
- 구현 선택 (모호한 점): (1) ind 대조의 "두 비율을 합친 평균" 은 유한한 (에피소드, 비율) 값 전체의 평균이다 (한 비율에서 영역이 비면 그 값만 빠진다). (2) 두 비율이 모두 NaN 인 ind 에피소드는 군집에서 제외한다. (3) persistence 모드에도 계산된다 (판정 제외). (4) 영역이 한 번도 비지 않은 경우만 Q 가 값을 가진다 (기존 규칙).
- 기존 selftest 변경: 단 하나, `H020-b branches` 의 `pb()` 도우미가 이제 `matched` 필드를 포함한다 (기준이 바뀌어 필요). 나머지 기존 시험은 그대로 통과. 새 시험 6개 (대조 a-d, 가짜 경계 라벨, 대조 판정 분기).

## 스모크 데이터 경로 변경 (2026-11-24, 사용자 요청: 로컬 다운로드 대신 Colab 에 마운트한 Drive)
- 로컬 `make_smoke_bundle.sh` 다운로드는 느려서 중단했고 (rclone "directory not found" 실패 1회가 18:16:36 에 보임), 마운트 방식으로 교체했다. `make_smoke_bundle.sh` 는 삭제.
- `colab/colab_cli_smoke.py`: 올리는 것은 `code020.tgz` 뿐. setup 이 `/content/drive/MyDrive/exp002_work` 마운트와 필요한 파일 12개 (캐시 6개, run 2개 x 3개) 를 확인하고 없으면 `/content/SETUP_FAILED` 에 이유를 쓰고 비0 종료. 미니 캐시는 `run.py mkmini_local` (prep.py 에 추가한 `build_mini_local`, 연속 행은 한 번에 읽음, 52 에피소드 선택 규칙은 기존과 같음, 3.5 GB 파일은 복사하지 않음). 체크포인트는 hydra.yaml, train_manifest.json, model_latest.pth 만 복사하고 크기/sha256/시간을 `drive_copy_manifest.json`, `timing_cli.jsonl` 에 기록. check 또는 selftest 가 실패하면 SETUP_OK 가 생기지 않아 smoke 단계가 거부한다. pack 은 Drive 내용을 포함하지 않는다. `/content/drive` 아래에는 쓰지 않는다 (코드에 assert).
- `colab/make_code_bundle.sh`: code020.tgz 만 만든다 (020 폴더 + data/action_stats.json, 002 src/config/requirements, 018 src; logs, results, 캐시, __pycache__ 제외).
- prep.py 변경은 추가만 (`local_fetch`, `contiguous_runs`, `build_mini_local`). 적합 코드, readouts, calib, metrics, verdict, analyze, criteria 는 그대로. 새 단계 `mkmini_local` 은 run.py/stages.py 에 연결.
- selftest: 마운트 방식 미니 캐시가 가짜 원격 방식과 바이트 동일, 원본 파일 mtime 불변, 연속 행 병합 확인 (새 시험 1개).
- 검증하지 못함: 실제 Colab 마운트 경로 이름 (`/content/drive/MyDrive/exp002_work`, 사용자 지시 그대로), 마운트된 Drive 의 읽기 속도 (첫 접근 지연), setup 전체 (Colab 에서 실행된 적 없음).

## 본 추출 경로 준비 (2026-11-24, 사용자 승인 "스모크 성공 시 본 추출"; 코드는 준비만, 실행 안 함)
- 새 파일 `colab/colab_cli_main.py` (단계 code, data, prep, extract (RUN=cond:seed, 호출당 모델 1개), analyze, pack) 과 `src/exp020/driver.py` (순수 함수: 승인 플래그 검사, 이어받기 복사 계획, 디스크 검사, 부분 추출 검출/삭제, pack 필터). `colab_cli_smoke.py` 와 extract/readouts/calib/metrics/verdict/analyze 코드, config 는 변경하지 않았다.
- 본 실행 거부 조건: config `pilot` 가 false 가 아니거나 `approved.gpu_main_extract` 가 true 가 아니거나 `criteria` 가 사용자 확정 값과 다르면 pack 을 제외한 모든 단계가 종료한다. (config 는 지금 pilot: true, gpu_main_extract: false 그대로. 사람이 두 값을 바꾼 뒤 `make_code_bundle.sh` 를 다시 돌려 `/content/code020_main.tgz` 로 올리고 STEP=code 를 실행한다.)
- 스모크와 분리: EXP002_CACHE=/content/cache002_full, EXP020_CACHE=/content/cache020_main (하위 `main`), 출력 results/main (스모크는 results/smoke). 시간 기록 `timing_main.jsonl`, 복사 기록 `drive_copy_manifest_main.json`.
- 이어받기/부분 쓰기: data 는 크기가 같은 파일을 건너뛰고 `.part` 로 복사한 뒤 rename. extract 는 npz+json 쌍이 읽히면 건너뛰고, 아니면 (npz 만 있음, 잘린 zip, eval_idx 없음) 지우고 다시 한다. extract 코드는 바꾸지 않았으므로 npz 를 임시 이름으로 쓰지는 않고, json 이 npz 뒤에 쓰이는 순서를 이용한 검출이다. 단계 키 attempts (최대 3회) 는 단계 단위라 모델 6개가 같은 `stage:extract` 키를 공유한다 (연속 실패만 센다, 성공하면 0).
- 디스크: 복사 약 8.5 GB (tokens_dino 3.52 + frames_u8 3.52 + 체크포인트 6개 약 2.2, 스모크의 2개는 크기가 같으면 건너뜀) + 출력. 복사 전 `필요 x 1.15` 이상의 여유를 검사 (출력 1 GB 가산).
- pack: results/main (npz, json), attempts, logs, results.json, 시간/복사 기록 (크기 + sha256), prep meta, cov.npy. 토큰, 프레임, 체크포인트 제외. 예상 크기는 스모크의 `npz_bytes` 로 정해진다 (아직 측정 없음). 추정: 모델당 압축 수십 MB, 합계 수백 MB 이하.
- selftest 1개 추가 (`driver` 함수들). 

## 승인 플래그 전환 후 selftest 수정 (2026-11-24)
- 사용자 승인으로 config.yaml 의 `pilot: false`, `approved.gpu_main_extract: true` 로 바뀐 뒤 selftest 2개가 실패했다 (venv_stage0: passed=65 failed=2 skipped=0): `preflight ... unapproved main extraction` 와 `main-run driver helpers`. 원인: 두 시험이 config.yaml 이 미승인 상태라고 가정했다 (테스트 코드 문제, 측정/판정 코드 아님).
- 수정: `src/exp020/selftest.py` 만. 두 시험은 이제 명시적으로 deepcopy 한 미승인 설정 (거부 확인, flag_problems 가 정확히 2개) 과 승인 설정 (수락 확인) 을 쓰고 config.yaml 의 상태와 무관하다. 단언은 약화하지 않았고 승인 설정 쪽 단언이 추가됐다. 수정 후 lab07 passed=65 failed=0 skipped=2, venv_stage0 passed=67 failed=0 skipped=0.
- 현재 진행 중인 본 실행 번들 (sha256 c2d03c453e2af29ddad2e229f60d8389d79efba5c1573278f351fdec08255a27) 에는 수정 전 selftest 가 들어 있다. 번들은 다시 만들지 않았다.

## 검증하지 못한 것 (실제 GPU/데이터 없이는 확인 불가)
- 실제 체크포인트 로드와 `model_latest.pth` 안의 decoder 내용 (코드는 assert 하지만 이 기계에서 실행 못 함).
- 실제 VQVAE 디코더의 출력 shape/값 범위, 디코더가 만드는 프레임에서 HSV 마스크가 얼마나 잡히는지.
- `build_z` (018) 와 `model.encode` 의 일치를 실제 DINOv2 로 확인하는 `verify_inputs` (토이 모델에서만 통과, 실제 모델은 스모크 첫 배치에서 assert).
- 2 GPU 시간 / VRAM 추정. 스모크 전에는 숫자가 없다 (stages.run_smoke_report 가 계산하는 공식만 있다).
- Colab 에서 torch 2.0.1+cu117 가 L4 (sm_89) 에서 동작하는지 (018 계획과 같은 환경, 미확인).
- mkmini / mkmini_local 전체 실행 (헤더 파싱과 에피소드 2개 읽기만 실제 Drive 에서 확인, 전체 조립은 로컬 가짜 원본으로 selftest).
- `stats` 는 실제 manifest 6개로 실행했으나 `action_stats_from_manifest` 결과가 학습 때 ManifestDataset 이 쓴 값과 같은지는 학습 로그와 대조하지 않았다 (018 과 같은 함수, 같은 가정).

## 2026-11-24 / 탐색 재분석 R020 와 README 상태 정정 (experimenter)
- 변경점: `reanalysis/` 신규 (run_r020.py, config_r020.yaml, results_r020.json, r1_A_over_Areal.csv, r2_c1/c2/c3.csv, r3_drops.csv, r4_rank_corr.csv, fig1~fig4 png, selftest_r020.log). `src/exp020`, `config.yaml`, `results.json`, `analysis/` 는 수정하지 않았다 (`src/exp020/metrics.py` 는 import 만, bytecode 쓰기 끔). README.md 상태/결과 줄을 "미실행" 에서 사실로 정정하고 삭제된 `make_smoke_bundle.sh` 언급을 `make_code_bundle.sh` 로 바꿨다. `colab/colab_cli_main.py` docstring 의 "NOT RUN" 을 "RUN 2026-11-24 ..." 로 바꿨다 (텍스트만). `colab/colab_cli_smoke.py` docstring 의 "NOT RUN" 은 그대로 둠.
- 사후 탐색: 020 결과와 세 리뷰를 본 뒤 세운 계획이다. 판정, 문턱, 018 기준을 바꾸지 않는다. interpretation null.
- 실제 면적: 002 캐시의 mask_feat.npy 와 episodes.json 은 로컬에 없다. real_area = 256 * sum(cov.npy[900:1800]) 로 재구성했다 (prep_meta.json 의 cov_vs_mask_feat_max_abs_diff_px = 0.0). 레벨 순서는 config 순서 x 100 으로 가정했고, results.json 의 C1 레벨별 비율 재현 (최대 차 0.0) 이 이를 확인한다.
- 로더 재현 (results.json 대비 최대 절대 차): S 276개 (6 모델 x 4 판독기 x 모드, 12 k; RD noise 는 results.json 에 S 가 없어 제외), C1 비율 216개 + 기울기 24개, C2 비율 48개, C3 rel_change 192개 모두 0.0. 문턱 1e-6.
- selftest 42/42 (합성 데이터, 정답을 아는 항목: 비율, 기울기, LOLO, 중앙값, 순위 상관, 군집 CI, 재현 함수의 섭동 검출, 조언 규칙의 위반 칸 보고).
- 실행 시간 약 3분 (CPU, venv_stage0). 결과 폴더 약 2 MB.
