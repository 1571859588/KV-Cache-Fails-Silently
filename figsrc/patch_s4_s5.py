#!/usr/bin/env python3
import re
P="/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/papers/paper8/latex_icml/main.tex"
R="/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/papers/paper8/latex_icml/apevon/sec4_sec5_revised.txt"
s=open(P,encoding="utf-8").read()
rev=open(R,encoding="utf-8").read()

si=s.index("\\section{Why Layer 0")
ei=s.index("\\section{Conclusion}", si)
region=s[si:ei]
floats=[m.group(0) for m in re.finditer(r"\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}", region, re.S)]
assert len(floats)==6, ("floats", len(floats))

r0=rev.index("\\section{Mechanism: The Lattice Trap}")
body=rev[r0:].rstrip()

pairs=[
 ("\\eqref{eq:ulp}","\\eqref{eq:ulp_main}"),
 ("\\label{eq:ulp}","\\label{eq:ulp_main}"),
 ("\\eqref{eq:residual}","\\eqref{eq:resid_main}"),
 ("\\label{eq:residual}","\\label{eq:resid_main}"),
 ("\\eqref{eq:amp_gain}","\\eqref{eq:amp}"),
 ("\\label{sec:mechanism}","\\label{sec:mech}"),
 ("\\ref{sec:mechanism}","\\ref{sec:mech}"),
 ("\\ref{fig:lattice_trap}","\\ref{fig:lattice}"),
 ("\\ref{fig:dose_response}","\\ref{fig:dose}"),
 ("\\ref{fig:placement}","\\ref{fig:binade}"),
 ("\\ref{fig:two_factor}","\\ref{fig:twofactor}"),
 ("\\ref{fig:format_map}","\\ref{fig:formatmap}"),
 ("\\ref{tab:falsification}","\\ref{tab:falsify}"),
]
for a,b in pairs: body=body.replace(a,b)

hdr="\\section{Mechanism: The Lattice Trap}"
k=body.index(hdr)+len(hdr)
nl=body.index("\n",k)
new=body[:nl+1]+"\n"+"\n\n".join(floats)+"\n\n"+body[nl+1:]
s=s[:si]+new+s[ei:]
open(P,"w",encoding="utf-8").write(s)
print("OK body=%d floats=%d region_old=%d"%(len(body),len(floats),len(region)))
