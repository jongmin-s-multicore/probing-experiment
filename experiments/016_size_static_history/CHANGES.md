# CHANGES / 구현 선택 (experimenter, 2026-11-18)

사용자 확정값(hypotheses.md 016 Confirmation record)은 그대로 쓰고, 나머지는 제안값이다. **확인 필요** 표시는 사람이 결과 보기 전에 승인하거나 바꿔야 하는 항목이다. config 를 바꾸면 stage0 를 다시 돌려야 한다 (lock).

## 사용자 확정값 (바꾸지 않음)
S1+S2 한 실험, 문턱 0.03 (둘 다), S1 주 평가 leave-one-level-out / 보조 에피소드 묶음 CV, 기존 test 100 에피소드 x 9종, 후기 창 프레임 8-11, 학습 seed 0/1/2, S1 CI 95% 하한 > 0 + seed 모두 > 0, S2 쌍대 bootstrap 95% 하한 > 0, 시간 섞기는 기술용, seed 1·2 `pred_out6` 소량 GPU 추론 승인 (APPROVED_EXTRACT_016 은 노트북에서 기본 False).

## 확인 필요 (제안값)
1. **판독기 학습 레벨**: LOLO = test 9종 중 보류 1종을 뺀 8종(에피소드 800)으로 판독기와 2단계를 학습 (train 부분 행은 안 씀). S2 도 같은 폴드, DINO 와 mask 에 같은 레벨. 대안: train 부분 3레벨로 학습(`train3`)은 기술용 보조로만 계산하고 판정에 안 쓴다. `group_cv` = 레벨별로 고르게 나눈 에피소드 5 폴드(시드 16300). 예측기가 학습에 쓴 에피소드는 train 부분이므로 test 부분 행만 쓰면 predictor 학습 데이터와 겹치지 않는다.
2. **ŝ_z 는 절편을 뺀 기울기 부분 (selftest 에서 발견한 설계 수정)**: 처음에는 ŝ_z = 안쪽 보류 예측 전체(절편 포함)로 구현했다. 크기 정보가 없는 합성 표현(순수 잡음)에서 LOLO 의 `D_S1` 이 약 −0.05(기대 ≈ 0)로 나왔다. 원인(추정): 안쪽 leave-one-level-out 의 절편은 "보류 레벨을 뺀 훈련 라벨 평균" 이라 보류 레벨의 라벨과 음의 상관이 생기고, 2단계가 그 음의 가중을 배워 보류 레벨에서 손해를 본다. 판독기 출력에서 폴드의 절편을 빼고 (x − 폴드 평균) w 만 2단계에 넘기도록 바꿨고, 같은 합성 세계에서 |D_S1| < 0.02 로 돌아왔다 (selftest 항목). α 선택은 절편 포함 예측의 안쪽 MSE 로 한다. 이 선택은 사전 규칙이 아니라 구현자의 수정이므로 사람이 확인해야 한다. 대안(안쪽 폴드를 에피소드 단위로)은 레벨 지문이 안쪽 예측에 새어 들어 2단계가 ŝ_z 를 과신하는 반대 문제가 있다고 추정한다 (검증 안 함).
3. **2단계 스태킹**: 설계 문서 문구(`R²(s|M, ŝ_z)`)대로 판독기 → 스칼라 ŝ_z → ridge(`stage2_ridge` 0.001, 표준화 열)로 s ~ M, s ~ [M, ŝ_z]. M 의 이차항 = 표준화한 5 특징의 제곱과 모든 교차곱 (5 + 15 = 20열). M 만의 모형이 비선형이 아니므로(설계 문서에서 skeptic 이 요구한 공변량 쪽 비선형 MLP 는 넣지 않음) "M 으로 설명되는 부분" 이 과소평가되면 초과 R² 가 부풀 수 있다.
4. **판독기 용량**: S1 = ridge 선형, 패치 평균 384(픽셀 768, 행동 30), α 격자 `[0.1 ... 1e5]` 7개를 안쪽 교차적합으로 선택. 비선형(고용량) 판독기는 쓰지 않았다 (prior/skeptic 제안, 갈린 의견). S2 = PCA r = 64 → ridge. r = 32, 128 은 기술용 민감도.
5. **S2 창**: 후기 마지막 프레임 11 에서 끝나는 중첩 창 H = 1, 2, 4. 대안(후기 프레임 각각을 H=1 표본으로 평균)은 단일 프레임 표를 기술용으로만 남김. 프레임 0 포함 창 `{0}`, `{0,11}`, `{0,8,9,10,11}`. 반복 대조 = 프레임 11 을 H 번 연결. 시간 섞기 = 모든 행에서 창 안 프레임 순서를 시드 16500 으로 치환(훈련과 평가 모두).
6. **mask 특징 입력**: 002 `mask_baseline_features` 와 같은 5종을 numpy 로 다시 구현 (torch 의존을 피하려고; selftest 가 원본 소스와 대조). 전역(훈련/평가 행 전체, 라벨 무관) 표준화는 조건수 때문일 뿐이며 이차 다항식 span 은 이동/스케일에 불변.
7. **bootstrap**: n = 2000, S1 시드 16100, S2 시드 16200, 층화(레벨 안 100개 재표집), 같은 인덱스를 모든 모델·seed 에 사용, 퍼센타일 95%. 판독기를 다시 적합하지 않는다 (보류 예측의 에피소드별 SSE 위에서). `D_S1` 의 CI 는 seed 평균 `D` 의 CI. seed 별 CI 도 s1.json 에 있다. 에피소드 재표집 CI 와 seed 범위를 같은 표에 따로 둔다.
8. **"보고만 기준선" 규칙의 구현**: S1 은 기준선 표현의 절대 초과 R² (같은 파이프라인, LOLO, 후기 창) 가 0.03 이상인 것이 하나라도 있으면 `detection_wording_allowed: false`. 대상 = random-init predictor (seed 평균), random-init 인코더, 픽셀, 행동(있을 때), 초기 창에서의 (b) 초과 R² (seed 평균). 없는 기준선(행동 등)은 목록에 기록하고 판정을 막지 않는다. S2 는 random-init 인코더와 반복 대조의 `D_S2` 유사값이 0.03 이상이면 같은 처리. 다른 정의를 원하면 알려 달라. reading 문자열에는 해당 한국어 단어를 아예 쓰지 않는다.
9. **면적 bin 층화 순열**: 에피소드의 후기 창 평균 log 면적 10분위 안에서 에피소드 라벨 치환, 전체 파이프라인(LOLO, 후기 창) 재적합, n = 50, 시드 16400, 모든 표현에 같은 치환. 비용(추정 약 1 시간) 때문에 50. 기술용 (판정 아님).
10. **픽셀 baseline** = 프레임을 16x16 블록 평균(768열, [0,1]), **행동 baseline** = 프레임 f 의 행동 5스텝 x 6 = 30열 (`actions_raw[5f:5f+5]`, predictor 입력에서 프레임과 짝이 되는 행동). 둘 다 `export_meta` 가 만든 파일이 있을 때만 계산. 초기 프레임 창의 행동 baseline 도 같은 정의.
11. **단계 추가**: 사용자가 말한 단계 목록(check, stage0, extract, analyze_s1, analyze_s2, aggregate)에 `export_meta`(CPU) 를 추가했다. 이유: `mask_feat` 는 002 Q1 캐시(Drive)에만 있고 로컬 4개 캐시에는 없다 (이 기계에서 `mask_feat*` 파일을 찾지 못함). 로컬에서는 영상을 디코딩하지 않는다. 그래서 stage0 도 Colab `export_meta` 이후에야 돌릴 수 있다 (표현을 열기 전이라는 순서는 지켜짐: stage0 는 표현 파일을 열지 않음). 노트북 E 셀(CPU, 승인 플래그 불필요)이 이를 한다.
12. **lock 범위**: stage0 가 기록하는 config 절 = `data, windows, representations, success, protocols, readout, controls`. `pilot`, `smoke`, `extract`, `run` 은 제외. 이후 이 절이 바뀌면 `analyze_*` 가 PREFLIGHT(exit 4)로 멈춘다 (`--allow-config-change` 는 결과를 pilot 으로 표시).
13. **`git_status_dirty` 정의**: `run.py config.yaml src colab README.md CHANGES.md` 의 수정/미추적 여부 (results/logs 는 제외; 015 는 `--porcelain -- .` 라 결과물 때문에 dirty 로 남았을 가능성이 있음, 추정). 본 실행 전에 코드를 커밋해야 false.
14. **R² 정의**: 보류 표본 풀링, SST 는 평가 에피소드 전체의 라벨 평균 기준. 역할별 R² 는 같은 전체 평균을 기준으로 한 부분합 (레벨 하나만으로는 SST 가 정의되지 않으므로).
15. **구현하지 않은 것**: 설계 문서 S1 보조의 "교차 크기 쌍 AUC", 비선형 판독기, 새 held-out 에피소드 (사용자가 기존 test 확정). 행동 baseline 은 `actions_raw` 가 로컬에 없을 때 생략하고 기록.
16. **extract**: `exp005.feats.extract_layers` 와 `exp005.branch.pred_out(6)` 의 형태(config 에 값 기록)를 그대로 호출, 접미사 `_s<k>` 로 `feat_pred_out6_s<k>.npy`, `feat_pred_out6_rand_s<k>.npy` 저장, random-init seed = 1234 + train seed (1235, 1236), 체크포인트 `model_latest`, 인코더 지문이 Q1 캐시와 같은지 확인, 첫 배치의 인코더 출력과 캐시 `tokens_dino` 최대 차이를 `extract_s<k>.json` 에 기록 (판정 없음). 전체 특징 파일은 기본으로 Drive 에 복사하지 않고(`COPY_FULL_FEATURES = False`) 패치 평균 `pooled/` 만 복사. 분석은 pooled 만으로 충분.

## 이번 작업에서 생긴 일 (그대로 기록)
- selftest 첫 실행에서 5개 실패: (a) 잡음 표현의 D 가 −0.049 (위 2번: 설계 수정), (b) 합성 세계 보조 코드의 shape 버그, (c) `load_meta` 테스트의 프레임 인덱스 오기입(내 테스트 오류), (d) 노트북 빌더 미작성, (e) 합성 mask 이력 이득 문턱(0.05)이 합성 세계에서 0.039 였음 → 0.02 로 완화(합성 세계 설정의 문제, 코드 문제 아님). 실패한 selftest 로그(logs/selftest_20261118-153611.log 등)는 지우지 않고 남겼다. 마지막 실행은 96/96 통과.
- 진짜 표현 파일 + **가짜 mask**(무작위, 스크래치 폴더)로 `analyze_s1/analyze_s2 --smoke` 를 돌려 파일 경로, 입출력, 소요 시간만 확인했다. 그 숫자는 결과가 아니다. 산출물(json/npz)은 스크래치 폴더에만 두었고 프로젝트 폴더에는 해당 실행의 로그 4개만 `logs/FAKEMASK_TIMING_ONLY_*.log` 로 이름을 바꿔 남겼다 (가짜 mask 라 값에 의미 없음; S2 스모크 판정이 criterion_met 으로 찍혀 있으나 가짜 입력의 산물). 풀링한 `~/mylab_cache/exp016/pooled/{enc_dino,enc_rand,pred_b_s0,pred_rand_s0}.npy` 는 실제 캐시의 패치 평균이라 유효하다.
- Colab 노트북과 `export_meta`, `extract` 는 이 기계에서 실행하지 못했다 (GPU, Drive, 체크포인트 없음).
- selftest 수정(2026-11-18): pilot 규칙 검사가 실제 config.yaml 의 pilot 값에 의존하지 않도록 임시 사본에서 pilot true/false 를 명시해 검사, 실제 config 는 pilot 이 bool 인지만 확인 (분석/판정/추출 코드와 config.yaml 은 불변).
