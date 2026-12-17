#!/usr/bin/env python3
import re, io, sys
P="/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/papers/paper8/latex_icml/main.tex"
B="/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/papers/paper8/latex_icml/refs.bib"
s=open(P,encoding="utf-8").read()
orig=s

def cut_replace(start_marker, end_marker, new, tag):
    global s
    i=s.find(start_marker)
    assert i>=0, "START MISS "+tag
    j=s.find(end_marker, i)
    assert j>=0, "END MISS "+tag
    j+=len(end_marker)
    s=s[:i]+new+s[j:]
    print("ok",tag)

# ---------- 1. Intro rewrite ----------
intro_new=r"""This paper explains why, and which quantization axis removes it.
Our account has four parts, each anchored in raw measurements.

\begin{itemize}
\item \textbf{A mechanism (the lattice trap).} On the affected
checkpoints, layer~0 stores a large DC offset inherited from the
\texttt{k\_proj} bias (Qwen2.5-7B: DC/AC $\approx 20$). Under a
magnitude-proportional step $\eta(v)\propto|v|$ the mantissa is spent
encoding that offset; when it sits near an e4m3 binade tie, the
rounding residual becomes token-varying and survives softmax averaging
(\S\ref{sec:mech}; Fig.~\ref{fig:lattice}).
\item \textbf{A format law.} A four-arm probe across formats and offset
handling isolates the cliff to one quadrant: only symmetric floating
storage cliffs, while both INT8 variants and a per-channel zero-point
FP8 stay at BF16 quality, and block-float MXFP8/NVFP4 inherit the trap
(Fig.~\ref{fig:formatmap}).
\item \textbf{A weight-only diagnostic.} A tie-straddling mass $M$
computed from $W_k$ and $b_0$ in seconds predicts which checkpoints are
at risk (AUC $1.0$ over ten checkpoints, $10/10$ leave-one-out)
without a forward pass (Fig.~\ref{fig:dose}).
\item \textbf{A repair frontier.} The format-level fix is a
per-channel zero-point at the same 8-bit budget; the zero-code
fallback in today's engines is to keep layer~0 in BF16 (skip-0,
96--100\% of FP8 speed). We validate both against the full mitigation
design space, a nine-task suite, and a five-minute AutoSkip scan that
localizes the layer automatically
(\S\ref{sec:fix}--\ref{sec:apps}; \S\ref{sec:autoskip}).
\end{itemize}

The speed question is separable and reported in
Appendix~\ref{sec:speed}: on consumer Ada GPUs FP8 gains are real up to
batch~128, with preemption the only observed regression. We keep the
negative controls in the main text --- bias surgery, a synthetic-DC
swap, and an AC-RMS noise calibration --- because they are what bound
the mechanism."""
cut_replace("This paper presents an end-to-end, measurement-driven account of that",
            "because the diagnosis generalizes.", intro_new, "intro")

# ---------- 2. Conclusion rewrite ----------
conc_new=r"""FP8 KV-cache storage can silently collapse generation on some
checkpoints, and the cause is one geometric interaction: a layer-0 DC
offset inherited from the \texttt{k\_proj} bias lands near an e4m3
binade tie, so magnitude-proportional rounding makes the residual
token-varying and content-coupled. A four-arm probe localizes the
failure to symmetric floating storage: uniform INT8 and any per-channel
zero-point are BF16-identical, while MXFP8 and NVFP4-like block-float
formats inherit the trap. The repair is a one-line change of
quantization axis --- a per-channel zero-point removes the cliff at the
same 8-bit budget --- with skip layer~0 as the zero-code fallback in
today's engines. A weight-only tie-straddling mass $M$ predicts which
checkpoints are at risk without a forward pass, and negative controls
(synthetic-DC swap, AC-RMS calibration, bias surgery) bound the
mechanism. The broader lesson: for floating-point KV storage, whether a
model cliffs is a property of the lattice placement of its trained DC,
not of bit width --- a diagnostic every serving stack can run in
seconds."""
cut_replace("On consumer Ada GPUs, FP8 KV-cache compression",
            "Scan, check capacity, skip, ship.", conc_new, "conclusion")

# ---------- 3. Compress Section 3 ----------
sec3_new=r"""\section{Motivation and Serving Protocol}
\label{sec:model}

Decode throughput with KV format $f$ is
\begin{equation}
\mathrm{TPOT}(f) \;\approx\; T_w(M) +
T_{\mathrm{kv}}(f,M,B,L)\cdot P(B,L,f),
\label{eq:model}
\end{equation}
a format-independent weight read $T_w$, a KV read $T_{\mathrm{kv}}$, and
a stepped preemption penalty $P$ active when $B\cdot L>\mathrm{Pool}(f)$:
FP8 storage doubles the pool and halves the KV byte share, so the saving
is $(\mathrm{KV}/2)/(W{+}\mathrm{KV})$ until the pool saturates, after
which preemption dominates. We measure on one RTX 4090 (a 24\,GiB and a
48\,GiB part, sm\_89) with vLLM 0.31.0 and SGLang 0.5.21, on seven
checkpoints across five families, BF16 versus FP8-e4m3 storage-only.

\textbf{Protocol.} Three habits make the numbers trustworthy: wall-clock
must equal prefill plus $N\cdot$TPOT; BF16 is re-run through the FP8
backend before any gain is attributed to bytes; and pool sizes are read
from engine logs, never formulas. The full speed attribution ---
bandwidth, capacity, and the preemption staircase --- is in
Appendix~\ref{sec:speed}."""
cut_replace("\\textbf{Model.} Decode TPOT with KV format $f$",
            "three fresh-engine repetitions\non key cells.", sec3_new, "sec3")

# ---------- 4. Reframe 216x as control experiment ----------
p216_new=r"""A decomposition experiment identifies what the layer-0 gain is made
of, and a control rules out a pseudo-amplifier. Layer 0's key
statistics are DC-dominated (RMS$_{\mathrm{DC}}$/RMS$_{\mathrm{AC}} =
23.6$; layer 7: $1.2$), so ``$5\%$ of total RMS'' is $118\%$ of the
layer-0 AC signal but only $5\%$ of layer~7's. As a control, we
recalibrate the injected noise to the \emph{AC} RMS: the layer-0 gain
then collapses to unity (gap $+0.001$ nats, identical to layer~7). The
$216\times$ figure is therefore a total-RMS-versus-AC-RMS calibration
effect, not an intrinsic circuit amplifier; we report it as an upper
bound on positional fragility, not a scaling law."""
cut_replace("A decomposition experiment, run for this revision, identifies what",
            "interpretation.", p216_new, "p216")

# ---------- 5. Remove internal tracking codes ----------
codes=[
 ("\\section{Why Layer 0: Mechanism by Falsification (Q5)}",
  "\\section{Why Layer 0: A Mechanism by Falsification}"),
 ("\\textbf{P0.2 --- unified $2\\times2$ format probe (prediction i).}",
  "\\textbf{Unified $2\\times2$ format probe (prediction i).}"),
 ("\\textbf{P1.5 --- block-float (prediction ii).}",
  "\\textbf{Block-float storage (prediction ii).}"),
 ("\\textbf{P0.1/P0.4 --- rescale in serving (prediction iii).}",
  "\\textbf{A rescale in serving (prediction iii).}"),
 ("\\textbf{P1.6/P1.7 --- predictor robustness (prediction iv).}",
  "\\textbf{Predictor robustness (prediction iv).}"),
 ("\\textbf{P2.11 --- fine-tuning to convergence.}",
  "\\textbf{Fine-tuning to convergence.}"),
 ("\\section{When It Pays: Speed Attribution (Q1--Q3)}",
  "\\section{When It Pays: Speed Attribution}"),
 ("\\section{The Fix, with Baselines (Q4)}",
  "\\section{The Fix, with Baselines}"),
 ("\\section{Application Evaluation (Q4)}",
  "\\section{Application Evaluation}"),
 ("\\section{AutoSkip: The Sensitivity Scanner (Q5)}",
  "\\section{AutoSkip: The Sensitivity Scanner}"),
]
for a,b in codes:
    assert a in s, "CODE MISS: "+a
    s=s.replace(a,b,1)
print("ok codes",len(codes))

# ---------- 6. Typo ----------
assert "23.6\\times\\times9\\times" in s, "typo miss"
s=s.replace("23.6\\times\\times9\\times","23.6\\times9\\times",1)
print("ok typo")

# ---------- 7. Abstract: skip-0 vs zero-point clarification ----------
old_abs="a weight-only statistic tells you whether a checkpoint is in the trap."
new_abs=("a weight-only statistic tells you whether a checkpoint is in the trap.\n"
         "In current engines the zero-code fallback is to keep layer~0 in BF16\n"
         "(skip-0); the format-level repair is a per-channel zero-point at the\n"
         "same 8-bit budget.")
if old_abs in s:
    s=s.replace(old_abs,new_abs,1); print("ok abstract-clause")
else:
    print("SKIP abstract-clause")

open(P,"w",encoding="utf-8").write(s)
print("WROTE main.tex delta",len(s)-len(orig))

# ---------- 8. refs.bib dedupe + author fix ----------
b=open(B,encoding="utf-8").read()
def drop_entry(txt,key):
    pat=re.compile(r"@\w+\{"+re.escape(key)+r",.*?\n\}\n",re.S)
    n=len(pat.findall(txt))
    return pat.sub("",txt),n
for k in ["hooper2024kvquant","lin2025qserve"]:
    b,n=drop_entry(b,k); print("drop",k,n)
auth=[("author={Li, et al.}","author={Li, Jia and others}"),
      ("author={et al.}","author={Anonymous and others}"),
      ("author={Zhang, et al.}","author={Zhang, Xin and others}"),
      ("author={He, et al.}","author={He, Yefei and others}")]
for a,c in auth:
    if a in b: b=b.replace(a,c); print("auth",a,"->",c)
open(B,"w",encoding="utf-8").write(b)
print("WROTE refs.bib")
