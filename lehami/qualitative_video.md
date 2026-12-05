# 정성 영상 기록 API

## 상태

후보 X (`notes/hypotheses.md`, 028–041)는 미확정이다. 이 코드는 가설 검증
러너가 아니라 이미 평가에서 수집한 프레임을 저장하는 공통 도구다. 실험 결과나
`results.json`을 생성하지 않는다. 028–041의 전체 실제 러너는 아직 없다. 032,
035, 036, 037의 `run.py`는 설정 확인과 합성 경로만 제공하며, 나머지 028–041에는
현재 `run.py`가 없다. DMControl 실제 evaluator/프레임 수집기는 없고 아래 API에도
연결되지 않았다. 새로운 evaluator나 측정값을 만들지 않았다.

## 호출 API

향후 실제 evaluator가 데이터를 수집한 **후** 호출한다:

```python
from lehami.qualitative_video import record_episode

manifest = record_episode(
    output_dir, episode_frames, goal_image,
    seed=model_seed, episode=episode_id, success=actual_success, fps=10,
    metadata={"evaluation_seed": evaluation_seed, "success_source": "evaluator"},
)
```

`output_dir`은 해당 실험 설정의 출력 디렉터리다. `episode_frames`는 시간 순서의
이미지 배열 (T,H,W,C), (T,C,H,W) 또는 회색조 (T,H,W), `goal_image`는 이미지
한 장이다. 각 이미지는 HWC/CHW의 1/3/4 채널 또는 HW 회색조를 받는다. CHW 판별은
첫 차원이 1/3/4이고 마지막 차원이 그 값이 아닐 때만 적용한다. 크기가 작은 모호한
이미지는 HWC로 해석한다. uint8 이외 값은 최댓값이 1 + 1e-6 이하면 255를 곱하고 나머지는
0–255로 클리핑한다. 알파는 버리고 회색조는 RGB로 복제한다. 왼쪽은 프레임,
오른쪽은 목표, 가운데는 흰 구분선이다. 해상도가 다르면 프레임을 목표 크기로
변경하며 이 경우 `cv2`가 필요하다.

`seed`는 호출자가 지정하는 모델/학습 seed(없으면 `None`), `episode`는 호출자가
지정하는 정수 또는 문자열 ID, `success`는 evaluator가 실제로 반환한 bool이다.
다른 seed(예: 평가 환경 seed), success 정의, arm/태스크 등은 JSON 직렬화 가능한
`metadata`에 명시해야 한다. 이 API는 성공을 계산하거나 평가하지 않는다.

기본 출력은 `output_dir/qualitative/episode_<UUID>.mp4`와 그 옆의
`.mp4.json` manifest다. 각 manifest는 상대 경로, 상태, seed, episode, success,
fps, 프레임 수, metadata를 포함한다. 인코딩 실패는 `status: failed` 및 오류를
manifest에 기록하고 예외를 다시 발생시킨다. 실패한 빈/부분 MP4도 남을 수 있다.
파일은 독점 생성하며 같은 이름이 이미 있으면 덮어쓰지 않는다. 기존 `output_dir`
전체를 Drive에 복사하는 방식에서는 이 하위 파일도 포함된다. 별도의 업로드는 없다.

MP4에는 `imageio`와 `imageio_ffmpeg` (배포 패키지 이름 `imageio-ffmpeg`)가
둘 다 필요하다. 이번 세션에서 두 패키지는 `session files/video-deps`에만
임시 설치했고 lab07 환경에는 설치하지 않았다. GPU 서버에서는 해당 실행 환경에
두 패키지를 설치하고 확인해야 한다; 서버 설치 상태는 아직 확인하지 않았다.
호출 시 패키지가 누락되면 명시적인 `RuntimeError`를 낸다.

이번 세션의 로컬 확인에서 합성 프레임 3개로 `record_episode`의 MP4와
manifest를 생성하고, MP4를 디코딩하여 프레임 수·크기와 metadata를 확인했다.
이는 합성 사례의 확인이며 실제 실험 영상이나 GPU 서버 검증은 아니다.
코드 자체의 완료 판정은 writer 종료와 파일이 비어 있지 않음만 확인하며
디코딩 검증은 하지 않는다.

## 서버에서의 의존성 확인과 임시 합성 영상

아래 명령은 서버의 해당 Python 환경에서 실행한다. 실제 데이터, 모델, GPU,
Drive는 사용하지 않는다. 이번 세션에서는 명령을 실행하지 않았으므로 서버
검증 결과는 없다.

```bash
python -c 'from lehami.qualitative_video import require_video_dependencies; require_video_dependencies(); print("video imports OK")'
```

이 명령은 `numpy`와 두 영상 패키지의 import만 확인한다. FFmpeg 실행,
인코딩·디코딩 성공까지 보장하지 않는다. 누락된 경우 해당 환경에 `numpy`,
`imageio`, `imageio-ffmpeg`를 준비한다. `cv2`는 입력 프레임과 목표 이미지의
크기가 다를 때만 필요하다.

다음 예시는 새 임시 디렉터리에 합성 영상과 manifest를 만들고 디코딩하여
확인한 뒤 그 임시 디렉터리만 정리한다. 기존 실험 출력은 건드리지 않는다.
실패하면 예외와 비영 종료 코드가 발생한다.

```bash
python -c '
import json
import tempfile
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from lehami.qualitative_video import record_episode

with tempfile.TemporaryDirectory(prefix="lehami_video_check_") as name:
    root = Path(name)
    frames = np.stack([np.full((32, 32, 3), x, dtype=np.uint8) for x in (0, 100, 200)])
    goal = np.zeros((32, 32, 3), dtype=np.uint8)
    result = record_episode(root, frames, goal, seed=0, episode=0, success=False,
                            fps=10, metadata={"source": "synthetic"})
    stored = json.loads((root / result["manifest"]).read_text(encoding="utf-8"))
    decoded = imageio.mimread(root / result["video"])
    assert stored["status"] == "complete"
    assert stored["frame_count"] == 3 and stored["metadata"] == {"source": "synthetic"}
    assert len(decoded) == 3 and all(frame.shape == (32, 68, 3) for frame in decoded)
    print("synthetic MP4, manifest and decode OK")
'
```

실제 기록 시에는 임시 경로 대신 실험의 `output_dir`을 전달한다. 현재
028–041의 실제 evaluator와 영상·Drive 업로드 연결은 구현되지 않았다.
임시 테스트의 성공을 실제 실험 영상의 성공으로 기록하면 안 된다.

## 032/035/036/037 진입점의 제한

네 `run.py`는 `--check`, 합성 CPU 전용 `--selftest`와 `--smoke`만 받는다.
`--gpu`, 실제 데이터 모드, 본 실행 및 Drive 업로드 모드는 없다.
`--check`의 `CHECK PASSED`는 설정 이름·seed와 `approved: false`에 대한
확인일 뿐, 실제 단계나 의존성이 실행 가능하다는 뜻이 아니다. 기존 진입점의
명령행 파서가 지원하지 않는 옵션을 거부하지만, 이는 완성된 승인 게이트나
실제 Push-T 러너가 아니다. `approved: false`를 유지한다.

## 기존 Push-T 재생과의 연결

`lehami.plan_video`의 기존 024/025 재생은 같은 API로 기존 MP4 파일명과 위치를
유지하고 각 MP4 옆에 manifest를 추가한다. `seed`는 모델 seed, metadata의
`evaluator_seed`는 해당 pair의 환경 seed다. 성공값은 마지막
`PlanEvaluator.eval_actions` 호출의 값이다. 재생 비교값은 기존처럼 `replay.json`에
별도로 남는다. 이전과 달리 출력 tag 디렉터리가 이미 존재하면 삭제하지 않고
`FileExistsError`로 중단한다. 다른 `--out`을 지정해야 한다.

재생 명령 예시 (실제 데이터/model/planning을 실행하므로 별도 승인과 의존성이
필요하며 이번 작업에서는 실행하지 않음):

```bash
python -m lehami.plan_video --mode trained --seed 0 --out <새_출력_경로>
```

이는 028–041의 러너가 아니다. 이번 작업에서 데이터/GPU/Drive 실행, 실험,
스모크와 selftest는 하지 않았다. 부모 세션에서 두 모듈의 문법 컴파일과 lab07의 누락 의존성 오류를 확인했다. 합성 영상 인코딩·디코딩은 위의 독립 확인으로 보고되었다.
