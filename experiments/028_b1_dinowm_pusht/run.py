"""실험 028 진입점: 이 폴더의 config.yaml 로 lehami.dinowm_runner 를 실행한다.

    source thread0/repro/env.sh
    python experiments/028_b1_dinowm_pusht/run.py --selftest            # CPU, thread0 / 데이터 / GPU 없이
    python experiments/028_b1_dinowm_pusht/run.py --check               # 경로, 패키지, 의존 파일 (없으면 WAITING, 종료 코드 2)
    python experiments/028_b1_dinowm_pusht/run.py --smoke --gpu 0      # 아주 작게 -> results_smoke.json (GPU 승인 필요)
    python experiments/028_b1_dinowm_pusht/run.py --gpu 0               # 본 실행 (approved: true 필요)

다른 인자: --stages, --force, --no_upload, --fetch-deps, --reuse-024-baseline. 종료 코드: 0 완료, 1 실패, 2 기다리는 단계가 있음.
--gpu 는 torch 를 부르기 전에 CUDA_VISIBLE_DEVICES 를 정한다. --gpus 1,2 는 그 목록으로 정하고 train 단계를 두 프로세스 (accelerate launch, data parallel) 로 돌린다.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--selftest" in argv:
        sys.path.insert(0, str(HERE))
        import selftest

        return selftest.main([a for a in argv if a != "--selftest"])
    if "--gpu" in argv:  # before torch is imported
        os.environ["CUDA_VISIBLE_DEVICES"] = argv[argv.index("--gpu") + 1]
    if "--gpus" in argv:
        os.environ["CUDA_VISIBLE_DEVICES"] = argv[argv.index("--gpus") + 1]
    from lehami import dinowm_runner
    from lehami.experiment import load_config

    smoke = "--smoke" in argv
    code = dinowm_runner.main(["--config", str(HERE / "config.yaml"), *argv])
    cfg, _ = load_config(HERE / "config.yaml", smoke)
    name = "results_smoke.json" if smoke else "results.json"
    source = Path(cfg["output_dir"]) / name
    if "--check" not in argv and source.is_file():
        shutil.copyfile(source, HERE / name)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
