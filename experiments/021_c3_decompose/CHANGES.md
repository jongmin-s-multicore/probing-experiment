# 021_c3_decompose CHANGES

작성 2026-11-24. 실험자 (에이전트) 가 코드를 쓰면서 한 선택과 확인 필요 목록이다. 결과 해석은 없다. 설계 문서의 판정 규칙, 문턱 (c3_tol 0.1), 항목 (a248/a026, 24 에피소드, k 1/4/8/12) 은 바꾸지 않았다.

## 구성
- `src/exp021/base.py` 020 base 의 import 와 경로 (020 코드가 읽는 `paths["cache020"]` 를 EXP021_CACHE 로, `paths["data"]` 를 020 data (action_stats.json, 읽기만) 로), config 검사, 본 실행 거부 규칙.
- `arms.py` 오차 분할 (체스판 거리 2), 팔 (full, B_only, C_only, perm, gauss, own, 배율), norm 비율.
- `extract.py` GPU 단계. 020 `Context`, `rollout_errors`, `build_cal_set`, `ReadoutSet`, `load_model`, `save_extract` 를 import. 항목/공여 후보/own 선택/팔 읽기만 새 코드.
- `reference.py` mkref 와 재현 점검. `analyze.py` 셀 표, 부트스트랩, 판정. `stages.py` 단계 연결 (020 `prep`, `mkmini_local`, `preflight` 재사용). `driver.py` Colab 드라이버 순수 함수.
- `colab/` 스모크/본 드라이버, 번들 스크립트. `selftest.py`.

## 확인 필요 (내가 한 선택, 모두 사람의 확인 대상)
1. 020 C3 재구성: `plan_items`, `make_cands` 는 020 `extract.calibration()` 의 클로저 코드를 같은 규칙으로 다시 쓴 것이다 (import 불가). 020 이 나중에 바뀌면 어긋난다. selftest 가 020 `calibration()` 과의 동치를 toy 에서 검사한다. 실제 모델에서의 동치는 본 실행의 재현 점검이 검사한다.
2. 재현 허용 오차 1e-3 은 설계 문서 값. GPU 비결정성 (fp16 kNN, 배치/커널 선택) 으로 이를 넘으면 `not_evaluable` 이 된다. 020 의 rollout 은 CUDA 로 돌았고 021 도 같은 배치 크기 (8, 항목 판독 48) 를 쓴다. 넘을지는 실행 전에 알 수 없다.
3. `own` 팔 정의: 설계 문서의 "같은 레벨의 다른 에피소드 오차" 를 "항목 레벨 (a248 또는 a026) 의 test 에피소드 중 rank_in_level < 24 이고 항목 자신이 아닌 에피소드의 자기 rollout 오차 (같은 프레임 k)" 로 읽었다. 항목 순서대로 RandomState(own_seed 13) 로 균등 선택. ind 오차가 아니라 항목 레벨 자신의 모델 오차다. 다른 해석 (ind 의 다른 에피소드) 이 맞다면 바꿔야 한다. 판정에 쓰이지 않는다.
4. `perm` 은 항목마다 패치 위치 순열 (RandomState(perm_seed 11) 하나를 항목 순서대로 소비). `gauss` 도 마찬가지 (seed 12). 설계 문서는 시드를 지정하지 않아 내가 정했다.
5. 배율 팔 이름: `B_x0.5 B_x2 C_x0.5 C_x2`. 1 배는 B_only, C_only 와 같으므로 중복 저장하지 않았다.
6. B/C 분할은 프레임 0..k 포함 (k 번째 프레임 포함), 덮임률 `> 0` (float16 cov 값 k/256 정확), 체스판 거리 2 (14x14 격자 경계 밖은 없음 처리). 기증 에피소드는 `build_cal_set` 이 고른 `err_ep` 의 ind 에피소드다.
7. 판정 칸의 판독기 RK 는 020 의 RK (kNN, 은행 100000 패치) 이고 RD 는 디코더 + HSV. RP (all9) 는 보고만. 판정 순서 의존: 하나라도 칸이 비면 `not_evaluable`.
8. `unresolved` 의 "지배적 성분" 은 흔들린 칸 수가 많은 쪽 (B, C, tie) 라는 기계적 서술자로만 기록했다. 설계 문서는 형식을 정하지 않았다.
9. 부트스트랩은 레벨/k 칸마다 에피소드 24 개를 군집 (항목 1 개) 로 리샘플. 같은 n 이면 모든 칸이 같은 인덱스를 공유 (쌍). 020 의 부트스트랩 (레벨 평균 기울기용) 과 단위가 달라 값이 직접 비교되지는 않는다.
10. prep 은 020 `run_prep` 을 그대로 호출해 EXP021_CACHE 에 쓴다. 020 팩에는 readout_params 가 없다 (확인: `~/mylab_cache/exp020/main_dl/x/main` 에 cov.npy, prep_meta.json 만; results.json 에는 파라미터가 없고 요약만). 020 prep 은 numpy 결정적이고 시드가 config 에 있어 같은 값이 나올 것으로 추정하지만 미확인이다. prep 은 020 의 tau, bank 평균 덮임, cov.npy sha256 과의 비교를 `prep_meta.json` 의 `comparison_with_020_prep` 에 기록만 한다 (판정에 불사용).
    020 cov.npy sha256 (로컬 사본 `~/mylab_cache/exp020/main_dl/x/main/cov.npy`): `mkref --cov020 <그 경로>` 로 ref 에 넣는다. cv2 버전이 다르면 달라질 수 있다 (추정).
11. 본 실행 거부: `pilot: false`, `approved.hypothesis: true`, `approved.gpu: true`, c3_tol == 0.1 == 020 값. 이 중 하나라도 아니면 preflight (exit 4) 와 Colab 드라이버가 거부한다. 스모크는 이 플래그와 무관 (설계 문서: 스모크 후 본 실행).
12. 스모크 구성: 항목 2개 (a248 rank 0 k=12 erase, a026 rank 0 k=12 fill), 모델 single_ind:0 하나, 020 미니 캐시 (9 레벨 x rank 0..3, ind train 16). ind 오차 에피소드 4, own 풀 4. 항목 수가 020 과 달라 재현 점검은 하지 않는다.
13. 컴퓨트 상한 3 CU 는 코드로 강제하지 못한다 (CU 를 읽을 방법을 확인하지 못했다). 누적 로그 초만 출력한다. L4 의 CU/시간 환율은 확인하지 않았다.
14. 스크립트가 쓰는 provenance: `GIT_COMMIT` 문자열은 번들이 만들어진 코드의 커밋이라고 사람이 넘기는 주장이며 코드가 검증하지 않는다. 번들의 `BUNDLE_INFO.txt` 에 git HEAD 와 번들 경로의 dirty 파일 수가 기록된다 (커밋 전에 번들을 만들면 HEAD 는 코드와 다를 수 있다).
15. 번들에 020 `colab/` 도 포함한다 (참조용). 020 results.json 은 번들에 넣지 않고 `data/ref020_c3.json` 만 넣는다 (sha256 기록).
16. 020 selftest 의 toy 모델/StubCtx 를 021 selftest 가 import 해서 쓴다 (020 selftest 는 수정하지 않음).
17. 로컬 Colab 환경 가정: 020 스모크/본과 같은 세션 (venv /content/venv021 은 새로 만든다, branch checkout 은 020 과 같은 commit 5a640be). 020 세션을 재사용하지 않고 새 세션을 가정했다.
18. 020 reanalysis 폴더 (다른 에이전트 작업) 는 읽지도 수정하지도 않았다. 020 `results.json` 은 읽기만 했다 (sha256 는 ref 에 기록; 작업 시점의 값이 `~/mylab_cache/exp020/main_dl/x/results.json` 사본과 바이트 동일함을 cmp 로 확인).

## 미검증
- 실제 모델/GPU 경로 (extract.run_extract, Colab 드라이버 전부, make_code_bundle 의 Colab 측 사용) 는 실행하지 않았다. 020 의 같은 패턴을 따랐고 CPU toy 모델 통합 (extract_model -> save -> analyze) 만 selftest 로 확인했다.
- 020 C3 와의 수치 동치 (실제 모델, 실제 데이터) 는 본 실행의 재현 점검에서만 확인된다.
- prep 이 020 과 같은 readout 파라미터를 만드는지.
- 실제 소요 시간, VRAM, 디스크, CU.

## 명령 순서 (정확한 순서; 작성자는 아래 중 colab 명령을 실행하지 않았다)
로컬 (CPU, 이미 실행한 것은 표시):
1. `cd ~/mylab/experiments/021_c3_decompose`
2. (실행함) `~/miniconda3/envs/lab07/bin/python run.py mkref --cov020 ~/mylab_cache/exp020/main_dl/x/main/cov.npy` -> data/ref020_c3.json (020 results.json sha256 6ea98d1a..., 020 cov.npy sha256 61706813...)
3. (실행함) `~/miniconda3/envs/lab07/bin/python run.py check`; `~/miniconda3/envs/lab07/bin/python run.py selftest`; `~/mylab_cache/exp017/venv_stage0/bin/python run.py selftest`
4. (사람) 코드를 커밋한다. 이 커밋 해시를 GIT_COMMIT 으로 쓴다. 번들: `bash colab/make_code_bundle.sh` -> `~/mylab_cache/exp021/code_bundle/code021.tgz`, sha256.txt. (README 의 sha 와 번들 sha 가 다르면 번들을 다시 만든 것이다.)
Colab 스모크 (GPU 승인은 설계 문서/사용자 지시; 스모크는 pilot true / approved.gpu false 그대로 가능):
5. `colab new -s exp021 --gpu L4`
6. (사람) 세션에서 Drive 마운트 (읽기 전용 사용, /content/drive/MyDrive/exp002_work 가 있어야 함)
7. `colab upload -s exp021 ~/mylab_cache/exp021/code_bundle/code021.tgz /content/code021.tgz`
8. `colab exec -s exp021 --timeout 3000 --env STEP=setup --env GIT_COMMIT=<hash> -f colab/colab_cli_smoke.py`   (venv, branch checkout, mini cache, ckpt single_ind_s0, check + selftest; /content/SETUP_OK)
9. `colab exec -s exp021 --timeout 1800 --env STEP=smoke -f colab/colab_cli_smoke.py`   (prep --smoke, extract --smoke, analyze --smoke)
10. `colab exec -s exp021 --timeout 600 --env STEP=pack -f colab/colab_cli_smoke.py` ; `colab download -s exp021 /content/out021_smoke.tgz <로컬 경로>` (출력의 PACK_SHA256 와 다운로드 파일 sha256 비교)
(사람) 스모크 결과 확인, 소요/VRAM 보고. 본 실행 전: config.yaml 에서 `pilot: false`, `approved.gpu: true` 로 바꾸고, 커밋, 번들 재생성 (새 sha256), 같은 세션에 다시 업로드.
Colab 본 실행:
11. `colab upload -s exp021 <새 code021.tgz> /content/code021.tgz`
12. `colab exec -s exp021 --timeout 600 --env STEP=code --env GIT_COMMIT=<새 hash> -f colab/colab_cli_main.py`   (플래그 거부 규칙 확인, provenance 기록)
13. `colab exec -s exp021 --timeout 3000 --env STEP=data -f colab/colab_cli_main.py`   (데이터 8.5 GB + 체크포인트 6개 복사, 재개 가능)
14. `colab exec -s exp021 --timeout 1800 --env STEP=prep -f colab/colab_cli_main.py`
15. 모델마다 한 번씩 (6회): `colab exec -s exp021 --timeout 3600 --env STEP=extract --env RUN=single_ind:0 -f colab/colab_cli_main.py` (RUN = single_ind:0, single_ind:1, single_ind:2, multi_60_ind_160:0, multi_60_ind_160:1, multi_60_ind_160:2)
16. `colab exec -s exp021 --timeout 1800 --env STEP=analyze -f colab/colab_cli_main.py`   (6 개 유효 추출 필요; results.json)
17. `colab exec -s exp021 --timeout 900 --env STEP=pack -f colab/colab_cli_main.py` ; `colab download -s exp021 /content/out021_main.tgz <로컬 경로>` ; `colab stop -s exp021`
18. (사람) 다운로드한 팩의 파일 sha256 를 pack_manifest_main021.json 과 비교. 로컬 재분석은 `python run.py analyze` (토큰 캐시 불필요; results/main/extract 에 팩을 풀고 data/ref020_c3.json 필요).
각 단계 재시도 최대 3회 (results/attempts.json). 3회 실패 시 중지하고 원인 보고.
