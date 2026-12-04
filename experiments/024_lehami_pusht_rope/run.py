"""실험 024 진입점: 이 폴더의 config.yaml 로 lehami.experiment 를 실행하고 results.json 을 이 폴더에 둔다.

    source thread0/repro/env.sh
    python experiments/024_lehami_pusht_rope/run.py --check     # 경로, 패키지, 업로드 대상만 확인
    python experiments/024_lehami_pusht_rope/run.py --smoke     # 모든 단계를 아주 작게 -> results_smoke.json
    python experiments/024_lehami_pusht_rope/run.py             # 본 실행 (config 의 approved: true 필요) -> results.json

다른 인자 (--datasets, --stages, --force, --no_upload) 는 lehami.experiment 로 그대로 넘긴다.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from lehami import experiment  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check", action="store_true")
    args, rest = parser.parse_known_args(argv)
    flags = [flag for flag, on in (("--smoke", args.smoke), ("--check", args.check)) if on]
    config = HERE / "config.yaml"
    code = experiment.main(["--config", str(config), *flags, *rest])

    cfg, _ = experiment.load_config(config, args.smoke)
    source = Path(cfg["output_dir"]) / "results.json"
    if not args.check and source.is_file():
        shutil.copyfile(source, HERE / ("results_smoke.json" if args.smoke else "results.json"))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
