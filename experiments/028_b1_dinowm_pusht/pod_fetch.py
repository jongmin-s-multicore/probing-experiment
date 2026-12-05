"""Downloads the two OSF files experiment 028 needs (the Push-T dataset and the released checkpoints) with thread0's
own downloader (``thread0/repro/setup/osf_download.py``: range requests, resume, OSF md5 check) and records URLs,
sizes, OSF md5 and the local sha256.

    python3 experiments/028_b1_dinowm_pusht/pod_fetch.py <dest_dir> <record.json>

Source: the authors' OSF project bmw48 (the view-only link of thread0/README.md). ``outputs.zip`` holds the released
checkpoints of PointMaze, PushT and Wall (about 0.95 GB); only ``outputs/pusht`` is unpacked by pod_setup.sh.
Expected values read from the OSF API on 2026-12-05: pusht_noise.zip 2785304515 bytes md5 0e8c60fe4b22efc67774334b29e894e8;
outputs.zip 953204628 bytes md5 5f21e8306df578d292f92d0028c4cc31. A different value is reported, not hidden.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "thread0" / "repro" / "setup"))
import osf_download as osf  # noqa: E402

WANT = ["pusht_noise.zip", "outputs.zip"]
EXPECTED = {"pusht_noise.zip": (2785304515, "0e8c60fe4b22efc67774334b29e894e8"),
            "outputs.zip": (953204628, "5f21e8306df578d292f92d0028c4cc31")}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main():
    dest, record = Path(sys.argv[1]), Path(sys.argv[2])
    listing = []
    osf.list_files(osf.API, listing)
    info = {n: (s, m, u) for n, s, m, u in listing if n in WANT}
    missing = set(WANT) - set(info)
    if missing:
        raise SystemExit(f"not in the OSF listing: {missing}")
    osf.GROUPS["exp028"] = WANT
    sys.argv = ["osf_download.py", str(dest), "--only", "exp028"]
    t0 = time.time()
    osf.main()  # resumes, verifies size and OSF md5 (SystemExit on mismatch)
    out = {"project": "https://osf.io/bmw48/?view_only=" + osf.VIEW_ONLY, "api": osf.API,
           "downloaded_at": time.strftime("%F %T"), "download_seconds": time.time() - t0, "files": {}}
    for name in WANT:
        size, md5, url = info[name]
        path = dest / name
        out["files"][name] = {"url": url, "size": size, "osf_md5": md5, "sha256": sha256(path),
                              "matches_expected_2026_12_05": (size, md5) == EXPECTED[name]}
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
