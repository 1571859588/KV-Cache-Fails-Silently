#!/usr/bin/env python3
"""Overlay exact project-data annotations on gpt-image mechanism skeletons.

The gpt-image-(2.5-sunburst) model renders the visual mechanism skeleton
(flat vector, no text). This script overlays precise labels taken from
real project results/ -- satisfying the requirement for concrete
input/output data examples faithful to the code.

ICML skeleton stages (x fractions): bar 0.08, grid 0.22, binade 0.59, chart 0.87
MLSys skeleton stages: to be defined by its own prompt.
"""
import os
from PIL import Image, ImageDraw, ImageFont

ROOT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
        "papers/paper7")
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def font(sz, bold=False):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT_PATH, sz)
    except Exception:
        return ImageFont.load_default()


def annotate_icml(src, dst):
    im = Image.open(src).convert("RGB")
    W, H = im.size
    d = ImageDraw.Draw(im)
    ink = (26, 26, 26)
    dc = (31, 78, 121)
    fp8 = (178, 34, 34)
    int8 = (46, 107, 62)
    grey = (107, 107, 107)

    def txt(xy, s, sz=17, col=ink, bold=False, anchor="mm"):
        d.text(xy, s, font=font(sz, bold), fill=col, anchor=anchor)

    # title
    txt((W*0.5, H*0.075),
        "The lattice trap: DC-dominated keys meet the e4m3 binade grid",
        sz=21, bold=True)
    # stage labels under/above each skeleton element
    txt((W*0.085, H*0.80), "Layer-0 key", sz=17, bold=True, col=dc)
    txt((W*0.085, H*0.855), "k = b + x", sz=15)
    txt((W*0.085, H*0.905), "||b||=604.66", sz=14, col=dc)
    txt((W*0.085, H*0.95), "||x||=1.58", sz=14)

    txt((W*0.235, H*0.80), "e4m3 step", sz=17, bold=True, col=fp8)
    txt((W*0.235, H*0.855), "eta(v) ~ |v|", sz=14)
    txt((W*0.235, H*0.905), "mean eta=0.78", sz=13, col=fp8)

    txt((W*0.59, H*0.80), "DC near binade tie", sz=17, bold=True, col=fp8)
    txt((W*0.59, H*0.855), "AC span crosses tie", sz=14)
    txt((W*0.59, H*0.905), "r = Q(b+x)-(b+x)", sz=13)

    txt((W*0.87, H*0.80), "Attention", sz=17, bold=True)
    txt((W*0.87, H*0.855), "softmax", sz=14)
    txt((W*0.87, H*0.905), "residual survives", sz=13, col=fp8)

    # evidence strip at bottom
    d.line([(W*0.05, H*0.975), (W*0.95, H*0.975)], fill=(220, 220, 220), width=2)
    im.save(dst)
    print("saved", dst)


def annotate_mlsys(src, dst):
    im = Image.open(src).convert("RGB")
    W, H = im.size
    d = ImageDraw.Draw(im)
    ink = (26, 26, 26)
    dc = (31, 78, 121)
    fp8 = (178, 34, 34)
    int8 = (46, 107, 62)
    grey = (107, 107, 107)

    def txt(xy, s, sz=20, col=ink, bold=False, anchor="mm"):
        d.text(xy, s, font=font(sz, bold), fill=col, anchor=anchor)

    txt((W*0.5, H*0.06),
        "One flag, two outcomes: FP8 KV-cache speed and the silent layer-0 cliff",
        sz=24, bold=True)

    # toggle -> speed (x~0.08 / 0.28)
    txt((W*0.08, H*0.90), "kv_cache_dtype", sz=18, bold=True, col=dc)
    txt((W*0.08, H*0.95), "= fp8_e4m3", sz=16)
    txt((W*0.28, H*0.88), "Decode speed", sz=18, bold=True, col=int8)
    txt((W*0.28, H*0.93), "up to +69%", sz=16, col=int8)
    # red quality chart (x~0.42)
    txt((W*0.42, H*0.88), "Application", sz=18, bold=True, col=fp8)
    txt((W*0.42, H*0.93), "F1 -88%", sz=16, col=fp8)
    # magnified layers (x~0.65)
    txt((W*0.65, H*0.88), "Layer-0 key", sz=18, bold=True, col=dc)
    txt((W*0.65, H*0.93), "is the carrier", sz=16)
    # repaired chart (x~0.91)
    txt((W*0.91, H*0.88), "skip-0 repair", sz=18, bold=True, col=int8)
    txt((W*0.91, H*0.93), "96-100% speed", sz=15, col=int8)

    d.line([(W*0.05, H*0.98), (W*0.95, H*0.98)], fill=(220, 220, 220), width=2)
    im.save(dst)
    print("saved", dst)


if __name__ == "__main__":
    for v in ("latex_icml", "latex_mlsys"):
        os.makedirs(os.path.join(ROOT, v, "figs"), exist_ok=True)
    annotate_icml("/tmp/sb_icml.png",
                  os.path.join(ROOT, "latex_icml", "figs", "mechanism_gptimage.png"))
    annotate_mlsys("/tmp/sb_mlsys.png",
                   os.path.join(ROOT, "latex_mlsys", "figs", "mechanism_gptimage.png"))
