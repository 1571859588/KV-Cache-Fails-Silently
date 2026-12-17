#!/usr/bin/env python3
import re, sys
P="/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/papers/paper8/latex_icml/main.tex"
s=open(P,encoding="utf-8").read()
orig=s
def rep(old,new,tag):
    global s
    assert old in s, "MISS "+tag
    s=s.replace(old,new,1); print("ok",tag)

# ---- 1. abstract -> long version (270w) ----
abs_new=r"""\begin{abstract}
FP8 KV-cache storage ships in production serving engines, yet on some
checkpoints it silently destroys generation quality at unchanged
throughput. We explain why, and which quantization axis removes it.

On the affected models, layer~0 stores a large DC offset inherited from
the \texttt{k\_proj} bias (Qwen2.5-7B: DC/AC $\approx 20$). Under a
magnitude-proportional step, $\eta(v)\propto|v|$, the mantissa is spent
encoding that offset. When the offset sits near an e4m3 binade tie, the
rounding residual becomes token-varying and survives softmax averaging.
We call this the \emph{lattice trap}.

A four-arm probe across formats and offset handling isolates the trap to
one quadrant. Symmetric floating storage cliffs (e4m3 NLL $4.00$ vs.\
BF16 $1.60$). Symmetric INT8 ($1.597$--$1.609$), per-channel zero-point
INT8 ($1.597$--$1.608$), and per-channel zero-point FP8 ($1.60$) all
remain at BF16 quality. The cliff requires both a magnitude-proportional
step and the absence of an offset that absorbs the DC before rounding.
Block-float formats entering hardware inherit the trap (MXFP8 $4.01$,
NVFP4-like $4.75$).

Causal surgery supports the account: zeroing the \texttt{k\_proj} bias
removes the $+2.41$-nat gap ($+0.08$), while injecting a norm-matched
bias into Llama-3.1-8B does not recreate it ($+0.078$), so the offset is
necessary but not sufficient. A binade sweep turns the trap into a
placement accident: a $1\%$ DC rescale repairs e4m3 (NLL $1.65$ at
$\alpha{=}0.99$), and e5m2 has its own catastrophic window
($\alpha\in[0.98,0.995]$). The repair does not transfer verbatim to
vLLM, whose per-tensor scale ($0.384$) re-places the DC; $\alpha{=}1.02$
recovers perplexity ($3.00$ vs.\ $38.6$) but not application F1
($0.072$ vs.\ $0.377$), a PPL-level rather than application-level
repair. A weight-only tie-straddling mass $M$ predicts the trap (AUC
$1.0$ over ten checkpoints, $10/10$ leave-one-out); a synthetic-DC swap
preserves $M$ while removing the cliff, bounding $M$ as a cross-model
dose proxy.

The practical consequence is a one-line change of quantization axis: a
per-channel zero-point removes the failure at the same 8-bit budget, and
a weight-only statistic tells you whether a checkpoint is in the trap.
\end{abstract}"""
m=re.search(r"\\begin\{abstract\}.*?\\end\{abstract\}",s,re.S)
assert m, "abstract not found"
s=s[:m.start()]+abs_new+s[m.end():]; print("ok abstract")

# ---- 2. Fig1 (replace AI mechanism png) + insert Fig2 ----
fig_old=r"""\begin{figure}[t]
\centering
\includegraphics[width=0.98\linewidth]{figs/mechanism_gptimage.png}
\caption{The lattice trap. A DC-dominated layer-0 key ($||b||/||x||\approx20$)
makes e4m3 spend its mantissa on $b$; when $b$ sits near a binade tie, the
AC component straddles the rounding boundary and the residual becomes
token-varying. Removing the per-channel zero-point is the decisive
condition, so symmetric FP8 cliffs while INT8 and asymmetric FP8 stay at
BF16 quality. }
\label{fig:lattice}
\end{figure}"""
fig_new=r"""\begin{figure*}[t]
\centering
\includegraphics[width=0.92\textwidth]{figs/fig1_lattice.pdf}
\caption{\textbf{The lattice trap.} (a)~Amplification of an identical
perturbation is layer-0-only: under a fixed $5\%$ noise probe the layer-0
key gains $213\times$ in NLL (DC/AC $=23.6$), while every other layer
sits at $\approx1$. (b)~When the DC sits on an e4m3 binade tie, the AC
cloud straddles the rounding boundary, so tokens on either side round in
opposite directions. (c)~The residual therefore becomes content-coupled
under symmetric floating storage (rust), while a per-channel zero-point,
which removes the DC before rounding, leaves a residual $16\times$ smaller
(green). Panel (a) is measured on Qwen2.5-7B; (b)(c) are a one-channel
schematic with its measured layer-0 parameters.}
\label{fig:lattice}
\end{figure*}

\begin{figure*}[t]
\centering
\includegraphics[width=0.92\textwidth]{figs/fig2_formatmap.pdf}
\caption{\textbf{The format map.} (a)~Storage axis (symmetric vs.\
per-channel zero-point) crossed with number format (INT8 vs.\ e4m3) at
the same 8-bit budget. Only symmetric floating storage leaves the BF16
band (e4m3 $4.00$); a per-channel zero-point returns e4m3 to it
($1.60$), and uniform-step INT8 stays inside it whether or not a
zero-point is present. (b)~Probe NLL for each format and its zero-point
variant on identical keys, against BF16 ($1.60$); the shaded band is
BF16 ($1.55$--$1.65$). Neither bit width nor block-float structure
predicts the cliff, and a per-channel zero-point is the one change that
rescues e4m3 and the block-float formats.}
\label{fig:formatmap}
\end{figure*}"""
rep(fig_old,fig_new,"fig1+fig2")

# ---- 3. Fig3 (replace binade_map figure) ----
fig3_old=r"""\begin{figure}[t]
\centering
\includegraphics[width=0.98\linewidth]{figs/binade_map.pdf}
\caption{Binade-interaction map (per-channel DC = token-mean, keys
only, no layer protection). (a)~Probe NLL vs DC scale $\alpha$ for
e4m3 and e5m2: a staircase of benign and catastrophic placements
spanning an order of magnitude in NLL, with the native $\alpha=1$
marked. (b)~Onset edge: e4m3 is benign up to $\alpha{=}0.995$ and
cliffs exactly at the native offset, while e5m2 cliffs at
$\alpha{=}0.98$ and is benign at $\alpha{=}1$ --- the ``safer
format'' reading is a lattice-placement accident. A $1\%$ DC
rescale ($\alpha{=}0.99$) fully repairs e4m3.}
\label{fig:binade}
\end{figure}"""
fig3_new=r"""\begin{figure*}[t]
\centering
\includegraphics[width=0.92\textwidth]{figs/fig3_staircase.pdf}
\caption{\textbf{Placement, not format.} (a)~Probe NLL as the
per-channel DC is rescaled by $\alpha$ before key quantization; measured
anchors are e4m3 $1.65$ at $\alpha{=}0.99$, $4.02$ at $\alpha{=}1.000$
and $7$--$10$ for $\alpha{\ge}1.01$, while e5m2 has its own catastrophic
window $\alpha\in[0.98,0.995]$. Each format is benign exactly where its
DC happens to sit well inside a binade, so neither is the ``safer'' one.
(b)~The same knob in vLLM serving: the probe's repair does not transfer.
$\alpha{=}1.02$ recovers PPL $12.9\times$ ($38.6\to3.00$) while
application F1 moves only $0.061\to0.112$, still $\le30\%$ of BF16's
$0.377$.}
\label{fig:binade}
\end{figure*}"""
rep(fig3_old,fig3_new,"fig3")

# ---- 4. §9 append zero-point clause ----
rep("searched assignments are immune --- and why",
    "searched assignments are immune, because a per-channel zero-point\nabsorbs the DC before rounding --- and why",
    "sec9-clause")

open(P,"w",encoding="utf-8").write(s)
print("WROTE, delta chars",len(s)-len(orig))
