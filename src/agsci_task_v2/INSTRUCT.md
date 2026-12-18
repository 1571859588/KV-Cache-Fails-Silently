# Instruction for this campaign

## Step 0 -- Review the paper before proposing anything

Read, in this order: `resources/PAPER/REAL_REVIEWS_DISTILLED.md` (what two
external reviews already found), `resources/PAPER/review_r6.md` (the deepest
internal review), then the paper itself `resources/PAPER/paper11_v3.tex`
(its Section I.2 is the prior campaign's work on this exact task). Write a
short critical review of the paper's screening story (what is solid, what
is weak, what is missing) as `REVIEW.md` in your output directory BEFORE
generating any idea. Do not edit the paper; this review is input for your
own idea selection.

## Step 1 -- Iterate new ideas on this (v2) task

You are NOT rediscovering campaign 1. The known baselines on this exact
15-checkpoint evaluator are in task.md (gated M + measured pre-RoPE AC =
0.828 is the frontier). Propose only ideas that could plausibly beat 0.828
or solve the open problems in resources/CONTEXT.md ("Campaign 1 outcome"):
the 3B ranking anomaly, the dithering-vs-frozen question, or combining the
weight and measured-AC channels. Every idea must remain within the task
rules (deterministic, data-driven, no label shortcuts; the evaluator's
swap check applies to the whole cache file, so use whatever arrays it
contains). Ground each idea in the mechanism literature summarized in
resources/CONTEXT.md rather than in generic statistics.
