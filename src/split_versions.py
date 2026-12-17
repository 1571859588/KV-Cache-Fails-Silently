"""Restructure the two paper7 versions so they are genuinely different
papers, not the same 19-page text with a different cover.

ICML (The Lattice Trap): main = intro/related/protocol/mechanism/
closing/conclusion;  speed/fix/app/autoskip/deployment -> appendix.
MLSys (When It Pays): main = intro/related/protocol/speed/break/fix/
app/autoskip/deployment/conclusion; mechanism deep-dive + closing ->
appendix (kept as a 1-paragraph 'why' summary in main).

Operates on section boundaries; preserves all content and labels.
"""
import re, sys

BASE = "/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/papers/paper7/"


def split_sections(text):
    # find \section{...} starts
    matches = list(re.finditer(r"^\\section\{([^}]*)\}", text, re.M))
    bounds = [(m.start(), m.group(1)) for m in matches]
    preamble = text[:bounds[0][0]]
    secs = {}
    for i, (start, name) in enumerate(bounds):
        end = bounds[i + 1][0] if i + 1 < len(bounds) else len(text)
        secs[name] = text[start:end]
    return preamble, secs, [n for _, n in bounds]


def rebuild(path, main_names, app_names, summary_main=None):
    s = open(path).read()
    # remove an existing appendix if re-running
    if "\\appendix" in s:
        s = s[:s.index("\\appendix")]
        if not s.rstrip().endswith("\\end{document}"):
            s = s.rstrip() + "\n\\end{document}\n"
    preamble, secs, order = split_sections(s)
    # strip bibliography/enddocument from the last section block; they
    # are re-appended at the very end after the restructuring.
    for k in secs:
        secs[k] = secs[k].replace("\\bibliography{refs}", "")
        secs[k] = secs[k].replace("\\end{document}", "")
    # insert \appendix before first appendix section
    body = ""
    for name in order:
        if name in main_names:
            body += secs[name]
    app = ""
    kept_app = [n for n in order if n in app_names]
    if kept_app:
        app = "\\appendix\n" + "".join(secs[n] for n in kept_app)
    enddoc = "\\end{document}"
    if enddoc in preamble:
        preamble = preamble[:preamble.index(enddoc)]
    # summary paragraph (short 'why') goes right before appendix for MLSys
    if summary_main:
        app = summary_main + app
    out = preamble + body + app + "\n\\bibliography{refs}\n\n" + enddoc + "\n"
    open(path, "w").write(out)
    print(f"{path}: main={len(main_names)} secs, appendix={len(kept_app)} secs")


ICML_MAIN = {
    "Introduction", "Related Work", "Analytical Model and Measurement Protocol",
    "Why Layer 0: Mechanism by Falsification (Q5)",
    "Closing Experiments: Format Law Across Scales and Stacks",
    "Conclusion",
}
ICML_APP = {
    "When It Pays: Speed Attribution (Q1--Q3)", "The Fix, with Baselines (Q4)",
    "Application Evaluation (Q4)", "AutoSkip: The Sensitivity Scanner (Q5)",
    "Layer-Granularity Ablation and Robustness", "Deployment Guidance",
    "Limitations, engineering guidance, and open questions",
}
MLSYS_MAIN = {
    "Introduction", "Related Work", "Analytical Model and Measurement Protocol",
    "When It Pays: Speed Attribution (Q1--Q3)",
    "When It Breaks: The Silent Application Cliff (Q4)",
    "The Fix, with Baselines (Q4)", "Application Evaluation (Q4)",
    "AutoSkip: The Sensitivity Scanner (Q5)", "Deployment Guidance",
    "Limitations, engineering guidance, and open questions", "Conclusion",
}
MLSYS_APP = {
    "Why Layer 0: Mechanism by Falsification (Q5)",
    "Closing Experiments: Format Law Across Scales and Stacks",
    "Layer-Granularity Ablation and Robustness",
}
MLSYS_SUMMARY = r"""
\paragraph{Why does it break? (one-paragraph summary.)}
Layer-0 keys of the affected family carry a large DC offset from
$k_{\mathrm{proj}}$ bias (DC/AC $\approx 20$); floating-point steps
grow with magnitude, so e4m3 spends its mantissa on the DC and the
rounding residual becomes content-coupled at the AC scale, surviving
softmax averaging. A per-channel zero-point absorbs this DC, which
is why INT8 and zero-point FP8 do not cliff and why KIVI/KVQuant/
KVTuner never saw it. The full mechanism, the format $2\times2$,
the binade sweep, and the weight-only predictor are in Appendix~A
(for brevity; a companion theory paper develops them fully).
"""

if __name__ == "__main__":
    rebuild(BASE + "latex_icml/main.tex", ICML_MAIN, ICML_APP)
    rebuild(BASE + "latex_mlsys/main.tex", MLSYS_MAIN, MLSYS_APP,
            summary_main=None)
    # MLSys summary goes at start of the mechanism appendix instead
    p = BASE + "latex_mlsys/main.tex"
    s = open(p).read()
    s = s.replace("\\appendix\n", "\\appendix\n" + MLSYS_SUMMARY + "\n", 1)
    open(p, "w").write(s)
