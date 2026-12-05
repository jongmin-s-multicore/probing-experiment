"""Export PNG figures/tables from index.html using headless Chrome."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from PIL import Image, ImageChops

DEFAULT_CHROME = "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe"
TARGETS = [
    ("fig1_h_a_r2", "cA1", "Figure 1. H-a: R² of size readout from encoder tokens"),
    ("fig2_h_b_rollout", "cB1", "Figure 2. H-b: size readout R² across rollout steps"),
    ("fig3_layer_change", "cL", "Figure 3. R² change across predictor layers, relative to layer 0 (unseen sizes)"),
    ("fig4_h_c_steering", "cC", "Figure 4. H-c: primary steering effect vs 95th percentile of random directions"),
    ("fig5_4c_activation_shift", "cD1", "Figure 5. 4c: activation-shift ratio to the ind noise floor"),
    ("tab1_verdicts", "tVerdict", "Table 1. Verdicts"),
    ("tab2_h_a", "tA", "Table 2. H-a, late frames (judged)"),
    ("tab2b_h_a_early", "tAe", "Table 2b. H-a, early frames (not judged)"),
    ("tab3_h_b", "tB", "Table 3. H-b and condition (a) drops by seed"),
    ("tab3b_rollout_by_step", "tBd", "Table 3b. Mean R² by rollout step (unseen sizes)"),
    ("tab4_layer_change", "tL", "Table 4. R² change relative to layer 0 (unseen sizes)"),
    ("tab5_h_c_steering", "tC", "Table 5. H-c primary steering by cell"),
    ("tab6_4c_activation_shift", "tD", "Table 6. 4c activation shift and next-frame error"),
    ("tab7_analyst_assessments", "tR", "Table 7. Assessment by analyst (translated from the report)"),
]
JS_INJECT = (
    "<script>document.documentElement.setAttribute('data-theme','light');"
    "const t=$(\"%s\");const box=t.tagName==='TABLE'?t.closest('.tw'):t.closest('.card');"
    "box.querySelectorAll('details').forEach(d=>{if(!d.contains(t))d.remove()});"
    "const h=document.createElement('h2');h.textContent=%r;h.style.margin='0 0 10px';h.style.fontSize='17px';"
    "const m=document.querySelector('main');m.style.padding='16px';m.style.maxWidth='%dpx';"
    "m.replaceChildren(h,box);draw();</script></body>"
)


def _wslpath(p: Path) -> str:
    return subprocess.check_output(["wslpath", "-w", str(p)], text=True).strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path, help="Output directory for cropped PNGs")
    ap.add_argument("--index", type=Path, default=Path("index.html"), help="Source index.html path")
    ap.add_argument("--chrome", default=DEFAULT_CHROME, help="Headless Chrome executable")
    args = ap.parse_args(argv)

    base = args.index.read_text(encoding="utf-8")
    work_dir = args.index.resolve().parent
    png_dir = work_dir / "png"
    png_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_html = work_dir / "_export_tmp.html"

    try:
        for name, tid, title in TARGETS:
            width = 1100 if tid not in ("tA", "tAe", "tBd", "tL", "tC") else 900
            tmp_html.write_text(base.replace("</body>", JS_INJECT % (tid, title, width)), encoding="utf-8")
            raw_png = png_dir / f"{name}.png"
            raw_png.unlink(missing_ok=True)
            url = "file:///" + _wslpath(tmp_html).replace("\\", "/")
            subprocess.run(
                [
                    args.chrome, "--headless=new", "--disable-gpu", "--no-first-run",
                    r"--user-data-dir=C:\Windows\Temp\cc_v", "--hide-scrollbars",
                    f"--window-size={width},1900", "--force-device-scale-factor=2",
                    "--force-color-profile=srgb", "--virtual-time-budget=3000",
                    f"--screenshot={_wslpath(raw_png)}", url,
                ],
                capture_output=True, timeout=90, check=True,
            )
            with Image.open(raw_png) as raw_im:
                im = raw_im.convert("RGB")
            bg = Image.new("RGB", im.size, im.getpixel((2, 2)))
            bb = ImageChops.difference(im, bg).getbbox()
            if bb is not None:
                pad = 24
                bb = (max(0, bb[0] - pad), max(0, bb[1] - pad), min(im.width, bb[2] + pad), min(im.height, bb[3] + pad))
                im = im.crop(bb)
                cut = bb[3] >= 3800 - 1
            else:
                cut = False
            im.save(args.out_dir / f"{name}.png", optimize=True)
            print(name, im.size, "cut?", cut)
    finally:
        tmp_html.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
