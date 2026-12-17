#!/usr/bin/env python3
"""Batch figure generator (Sivia imagegen-first, gpt-image-2.5-sunburst).
Lean prompts (low text density) to avoid long renders. Never overwrites.
Usage: python3 gen_figs_batch.py <name...>
"""
import base64, json, os, subprocess, sys, time
from PIL import Image
import numpy as np

ENDPOINT = "https://127.0.0.1:18864/v1/images/generations"
KEY = "sk-4b6abb35fd08a3f00ba071096cfdd22c"
MODEL = "gpt-image-2.5-sunburst"
SIZE = "1024x1024"
ROOT = os.path.dirname(os.path.abspath(__file__))
ICML = os.path.join(ROOT, "..", "latex_icml", "figs")
MLSYS = os.path.join(ROOT, "..", "latex_mlsys", "figs")

P = {}
P["icml_fig1"] = (ICML, "quarot_smoothquant__fig1.png",
 "Clean academic figure, white background, thin black and grey outlines, flat vector, no gradients, "
 "no shadows, no big title. Three panels left to right. Panel one: a tall navy bar for a large fixed "
 "offset, a thin pale strip beside it for a small per-token content signal, and a small grid where "
 "the offset repeats down one highlighted pale-blue column with tiny changes. Panel two: a horizontal "
 "number line whose tick spacing doubles from left to right, a solid rust dot exactly between two "
 "ticks, and a grey double arrow crossing that midpoint. Panel three: eight small cells on a thin "
 "zero baseline with short rust bars alternating above and below the line. Colors navy, rust orange, "
 "green, grey. Small labels only.")

P["icml_fig2"] = (ICML, "kivi_qserve__fig2.png",
 "Clean academic 2x2 grid figure, white background, thin outlines, flat vector, no gradient, no "
 "title. Rows labelled INT8 and FP8. Columns labelled symmetric and asymmetric zero-point. Each cell "
 "holds one number: 1.597, 1.597, 4.00, 1.60. The 4.00 cell is rust orange and reads cliff; the other "
 "three cells are pale blue and read immune. A thin dashed navy line at 1.60. On the right a narrow "
 "column with two small rust chips reading MXFP8 and NVFP4. Colors navy, rust orange, green, grey. "
 "Small labels.")

P["icml_fig3"] = (ICML, "bitdecoding_foscar__fig3.png",
 "Clean academic step-plot figure, white background, thin outlines, no title. Horizontal axis alpha "
 "from 0.96 to 1.02, vertical axis error on a log scale. A rust stair-step line for FP8 e4m3 that "
 "jumps high at alpha one, and a grey stair-step line for FP8 e5m2 with its own dip near 0.98. A pale "
 "green band marks the low-error zone. A thin vertical line at alpha one. A short arrow note four "
 "point zero to one point six five. A dashed navy BF16 line. Colors navy, rust, green, grey.")

P["icml_fig4"] = (ICML, "activationpatching__fig4.png",
 "Clean academic dumbbell figure, white background, thin outlines, no title. Two rows. Row one "
 "labelled zero the bias: a navy circle and a rust square close together joined by a short line. Row "
 "two labelled inject a matched bias: again a navy circle and a rust square close together. Thin grey "
 "arrows show the gap shrinking and staying small. A grey bracket on the right reads necessary but "
 "not sufficient. Horizontal axis an error score. Colors navy, rust, slate.")

P["icml_fig5"] = (ICML, "kvtuner__fig5.png",
 "Clean academic scatter figure, white background, thin outlines, no title. Horizontal axis a "
 "weight-only mass on a log scale, vertical axis the FP8 minus BF16 error gap on a log scale. About "
 "ten points as circles, squares and triangles in muted colors; three high rust points sit above a "
 "dashed zero line. A translucent grey vertical band marks a threshold. A small inset box with a tiny "
 "curve and the words AUC one point zero. Colors navy, rust, green, grey.")

P["mlsys_fig1"] = (MLSYS, "witcert__fig1.png",
 "Clean academic three-step decision flow, white background, thin outlines, few boxes, thin grey "
 "arrows, no title. Step one pre screen in seconds. Step two scan in five minutes, drawn as a tiny "
 "per-layer sparkline with one tall rust spike at the first layer. Step three repair, branching into "
 "two small chips skip the first layer and per-channel zero-point. Underneath one thin long bar "
 "labelled capacity check. Colors navy, rust, green, grey.")

P["mlsys_fig2"] = (MLSYS, "qserve_distserve__fig2.png",
 "Clean academic two-panel figure, white background, thin outlines, no title. Left panel time per "
 "token versus batch: a navy line and a rust line both flat then jumping up sharply at a point where "
 "the BF16 cache overflows, with a small note minus sixty nine percent. Right panel a single thin "
 "stacked bar split into three segments labelled weight read, cache read, preemption penalty. Colors "
 "navy, rust, green, grey.")

P["mlsys_fig3"] = (MLSYS, "longbench__fig3.png",
 "Clean academic grouped bar figure, white background, thin outlines, no title. Nine task groups "
 "along the bottom with short rotated labels. Each group has three thin bars, navy BF16, rust FP8, "
 "green skip first layer, each with a small error bar. Most groups show tall navy and green bars with "
 "a short rust bar; one group is tagged eighty seven to seven percent. Colors navy, rust, green, grey.")

P["mlsys_fig4"] = (MLSYS, "kvtuner__fig4.png",
 "Clean academic figure with two stacked panels, white background, thin outlines, no title. Top "
 "panel a cliff model: layer index along the bottom, error drop along the side, one very tall rust "
 "bar at the first layer with a small argmax tag and a thin dashed threshold line, all other bars "
 "flat grey. Bottom panel a safe model: same axes, all bars flat grey. Colors rust, grey, navy.")

P["mlsys_fig5"] = (MLSYS, "kivi_kvquant__fig5.png",
 "Clean academic Pareto scatter, white background, thin outlines, no title. Horizontal axis cache "
 "memory overhead, vertical axis quality. Labelled points: BF16 high right, FP8 low, skip first layer "
 "high left, plus smaller points for key-only, centering, zero-point and alpha rescale. Marker size "
 "grows with engineering cost. A thin convex frontier line through the best points, worse region "
 "shaded very pale. Colors navy, rust, green, slate.")

P["mlsys_fig6"] = (MLSYS, "qserve__fig6.png",
 "Clean academic figure with two side by side panels, white background, thin outlines, no title. "
 "Left panel error versus alpha: a rust line for FP8, a navy BF16 flat line, a green skip line, and a "
 "marked point where the rust line drops back down at the end. Right panel task score versus alpha: "
 "the same three lines, but the rust line stays low even after the left panel recovers. Colors navy, "
 "rust, green, grey.")


def trim_save(img, dst):
    img = img.convert("RGB")
    a = np.asarray(img); m = a.min(axis=2) < 245
    ys, xs = np.where(m)
    if len(xs):
        p = 22
        img = img.crop((max(0, xs.min()-p), max(0, ys.min()-p),
                        min(img.width, xs.max()+p), min(img.height, ys.max()+p)))
    img.save(dst, format="PNG")


def gen(name, tries=2):
    outdir, fname, prompt = P[name]
    os.makedirs(outdir, exist_ok=True)
    dst = os.path.normpath(os.path.join(outdir, fname))
    if os.path.exists(dst):
        print("SKIP", fname); return True
    open("/tmp/_gp.json", "w").write(json.dumps(
        {"model": MODEL, "prompt": prompt, "size": SIZE, "n": 1, "response_format": "b64_json"}))
    for _ in range(tries):
        if os.path.exists("/tmp/_gr.json"):
            os.remove("/tmp/_gr.json")
        subprocess.run(["curl", "-sk", "--noproxy", "*", "--max-time", "95", ENDPOINT,
                        "-H", f"Authorization: Bearer {KEY}", "-H", "content-type: application/json",
                        "--data-binary", "@/tmp/_gp.json", "-o", "/tmp/_gr.json", "-w", "%{http_code}"],
                       capture_output=True, text=True)
        try:
            j = json.load(open("/tmp/_gr.json"))
            open("/tmp/_graw.png", "wb").write(base64.b64decode(j["data"][0]["b64_json"]))
            trim_save(Image.open("/tmp/_graw.png"), dst)
            print("OK", fname, os.path.getsize(dst)); return True
        except Exception as e:
            print("RETRY", name, str(e)[:70]); time.sleep(12)
    print("FAIL", name); return False


if __name__ == "__main__":
    ns = sys.argv[1:] or list(P)
    for i, n in enumerate(ns):
        if n in P:
            gen(n)
        if i != len(ns)-1:
            time.sleep(6)
