# paper11_v3（2026-12-17）

paper11_v2 的评审响应版本。v2 获 4/10 弱拒（review.md），其中最硬的两条技术
批评是 D2.2（M 统计量对相位不敏感、≈只数通道数）与 D3.4（AUC=1.0 由平凡
无 bias 负例撑起、阈值样本内确定）。v3 用一次自动科研 campaign 的结果正面
回应这两条。

## paper11_v2 → paper11_v3 变更清单

1. **新增 §I.2 "Re-Evaluating the Screen on a Ranking Protocol"**（本次核心）：
   - 13 checkpoint / 7 架构排名协议（4 cliff / 2 mild / 7 safe，8 含 bias），
     四分量评分：AUC + bias 子集 Spearman + 全集 Spearman + **LOO 阈值迁移**
     （直接回应"样本内阈值"批评）
   - 新增三个统一协议 GT 点：bloom-560m（+0.156）、opt-1.3b（−0.003）、
     Mistral-7B-v0.2（+0.002）；opt-1.3b 是"有 bias 却安全"的关键反例
   - **Coherent logit-error ratio** 替代统计量（Eq. 5-7）：e4m3 阶梯精确
     往返 → 符号化 survival coupling → W_k coherent 投影 → 尺度无关比值
   - **Bennett NSR 教科书基线**（Eq. 8，bennett1948spectra）：几乎打平
     （0.759 vs 0.760），赢两项 rank 相关、输 LOO 迁移——如实报告
   - 主表（tab:rerank）+ 三图（component_profiles / per_checkpoint_scatter /
     ablation_attribution，figs/predictor/）
   - 权重敏感性：coherent > Bennett 当且仅当 w_loo > 0.3095w_ρb+0.0735w_ρa；
     simplex 67.5% vs 31.9%；M 族在 ≥97.7% simplex 上被双杀
   - 精确置换推断：全集相关 p≤0.0021 显著；族内 ρ=0.595 p=0.066；
     AUC 0.889 p=0.017；与 Bennett 差距统计不可分辨；n=8 下族内认证
     下限 ρ≈0.64
   - 消融：尺度无关归一化 > W_k 投影 > 符号 coherence（去归一化后低于
     Bennett → scale-freeness 是承重属性）
   - **信息极限结论**（明确标注为 interpretation）：格点粗糙度承载大部分
     可恢复信号；相位机制贡献校准与阈值迁移；族内排序在纯权重统计量的
     信息极限处饱和（5 个不同机制变体收敛到同一 0.760425 为佐证）
2. **摘要**：加一句重筛选结论（coherent ratio 翻倍 + Bennett 几乎打平 +
   信息极限定位）
3. **Final-M 段落**：标注六行样本内分析被 §I.2 协议取代（ungated M 族内
   相关 −0.143、LOO 11/13）
4. **Checkpoint lineage 段**：同样标注被取代
5. **AI Disclosure**：如实披露 §I.2 由 agentic-scientist 载具在人工固定
   的评估协议下执行（协议/GT/合法性检查先于 campaign 固定）
6. refs.bib：+bennett1948spectra

## 编译
29 页 0 错误 0 overfull 0 未定义引用（v2 为 24 页）。

## 评审对照（review.md §8.3 提升路径）
- 修改 2（修正式 4 并重算 M；回应 M≈通道数）→ **已解决**：§I.2 用排名协议
  证实批评并给出替代统计量与教科书基线
- 修改路径中的统计问题（D3.3/D3.4 样本内阈值、平凡 AUC）→ **已解决**：
  LOO 阈值迁移 + 置换推断 + 认证下限
- 其余修改项（α 匹配、基线缺口、代码发布）不在本次范围，v2 状态保持

---

## v3.1（2026-12-17 晚）：模拟评审响应

模拟评审（review.md，4/10）五条修改全部落地，无需撤回任何数据：

1. **D1 门控 M 对照**【核心】：tab:rerank 加入 "M gated (as published)" 行
   （AUC 1.000 / ρ_bias 0.659 / LOO 1.000 / 综合 0.825，高于 CLeR 0.760 与
   Bennett 0.759）；新增门控+决策阈值逐折重拟合实验（LOO 仍 1.000，排除
   样本内门控伪影）；"三个事实"改写为四个，头条从"2.1×"改为"论文自己的
   门控救了筛选器，诚实结论是新统计量不替代已发表筛选"
2. **摘要**：撤回 "replaces...doubling"，改为"三种 DC 主导统计量聚在置换
   噪声带内，不宣称新冠军"
3. **D3 标签阈值敏感性**：0.3（与 0.5 完全同标签）/1.0（R1 变负，前三名
   洗牌但都在噪声带内，无门控 M 恒最差）
4. **D2 GT 窗口敏感性**【新实验】：1.5B 四窗口 gap +0.10/+0.45/+0.32/+0.34
   （登记窗口恰为最小值），R1 +0.68/+1.22/+0.35/+1.28；三场景重算全部
   指标（登记/均值/极端）——总体分移动 0.05-0.11（前三名间距的 30-60 倍），
   门控 M 的第一名不窗口稳健（依赖 R1 保持 0.5 线上，其最小窗口 0.35 在
   线下），极端场景 Bennett 反超 0.889；该段独立强化"饱和"结论
5. **D5 符号统一**：全文区分 "M ungated"（外部评审复算口径）与
   "M gated (as published)"；图注、Final-M 段、lineage 段同步更新

其他：AUC=1.0 的精确 p 值修正为 1/715=0.0014；"1.35 s"→"under 2 s"；
信息极限段加入门控 M 为第三见证 + 窗口噪声引用。

**编译**：30 页 0 错误 0 overfull。
**净效果**：论文从"新统计量替代旧统计量"的（可被一次复算推翻的）主张，
转为"排名协议证明 DC 主导结构承载全部可恢复信号、三统计量在噪声带内
不可分辨、信息极限在此"的防御性主张——与评审的升级路径一致。

---

## v3.2（2026-12-17 夜）：R2 评审响应——三个应力测试

R2 评审（review_r2.md，5/10）指出三个可检验缺口：held-out 门控验证（D1）、
全 bias 子集窗口覆盖（D2）、AC 尺度代理有效性（D3）。全部实验闭环：

### E1 全子集窗口（D2）
- 10 个模型 × 4 窗口补齐：悬崖点在所有窗口都稳过 0.5 线（Qwen2 1.52-2.06、
  Q2.5-I 2.41-3.40、base 2.29-3.09、R1 0.35-1.28）
- 四窗口集平均指标：门控 M 0.852±0.017 > CLeR 0.772±0.009 > Bennett
  0.753±0.034（CLeR 最稳、Bennett 最不稳）

### E2 held-out（D1）
- **Qwen2.5-3B**（全新模型，ModelScope 下载）：实测 gap +0.005±0.005（安全）。
  三个统计量二值判决全部正确；CLeR/Bennett 还把 3B 正确排在类底（0.079/0.044），
  门控排到 9 个 bias 模型的第 5（242 > 1.5B 的 229）——类内排序错误
  （与 v2 时代 3B 的"cliff†"应用层歧义一致，论文如实注明）
- **yarn128k**（同权重、YaRN 4×）：悬崖存活但强度降 3.4×（均值 0.86 vs
  2.87）——rope 配置调制损伤强度，对纯权重统计不可见
- 14 点全集（窗口均值 gap）：门控 0.814 > CLeR 0.791 > Bennett 0.754

### E3 真 AC 尺度替换（D3）——本轮最深发现
- **s_w 与真实 post-RoPE K 逐通道 std 反相关**（悬崖家族 r=−0.26~−0.74，
  真值/代理中位比 0.35-0.57）：权重代理根本没测到它声称的量
- 替换结果：门控 M **改善**（0.825→0.868，ρ_bias 0.659→0.755）；
  Bennett 与 CLeR **崩溃**（0.759→0.496、0.760→0.486，ρ_bias 掉到 0.1 级）
- 结论：细粒度候选统计的排序能力是权重代理的伪影；稳健对象是粗粒度
  DC 主导比

### E4 统计量相关（D4）
- ρ_w↔Bennett +0.977、Bennett↔CLeR +0.988、门控↔其他 +0.80——同一
  DC 主导信号的不同读出

### 论文最终主张（v3.2）
**纯权重筛选支持悬崖/非悬崖的二值判决（跨 held-out 成立）；一切更细的
主张——族内排序、损伤强度、精细校准——处于或超出缓存权重的信息极限，
且表面上的精细化部分是代理伪影**。三个应力测试（窗口/held-out/操作化）
证明而非解释这一结论。

**编译**：31 页 0 错误 0 overfull。

---

## v3.3（2026-12-17 深夜）：R3 评审响应——RoPE 伪影修正 + 单激活标量跨极限

R3 评审（review_r3.md，5/10）核心发现：v3.2 的"反相关"是 post-RoPE
测量伪影（评审用 apply_rotary_pos_emb 钩子捕获 pre-RoPE K 证明）。
全部修订落地：

1. **W1（核心）**：AC 尺度段全文重写——三口径对照表（权重代理 /
   post-RoPE / pre-RoPE）；反相关改述为伪影（DC 被位置相关旋转变成
   高频振荡污染 k_std；opt/bloom 两个无 RoPE 模型旁证）；修正后的
   替换实验：**门控 M 配 pre-RoPE 实测 AC 达 0.933（族内 ρ 0.898）**，
   Bennett/CLeR 在两种实测尺度下都崩溃（0.476/0.423）——"细粒度统计
   是权重代理伪影"结论保留且更强
2. **新收尾结论（取代"信息极限"开放式收尾）**：极限不是部署故事的
   极限，而是"只用权重"的极限——每模型一次短前向（离线、部署前）
   即可跨越（0.66→0.898）；部署建议：权重粗筛 → 过门控者花一次前向
3. **W2 两处自相矛盾修正**：撤"悬崖全窗口过线"（R1 的 0.345 窗口
   如实保留，3/4 窗口为正）；撤"无精细排序窗口稳健"（门控 4/4 窗口
   集第一、间距 0.08 >> σ 0.017；不稳健的是比这更细的排序）
4. **W3 窗口口径统一**：全部 10 个模型 4 窗口口径（含 offset-0），
   均值重算（Qwen2 2.03、7B-I 2.76、base 2.51、bloom 0.10 等）
5. **W4**：3B held-out"判决正确"加"探针定义限定"（该模型 v2 应用层
   崩溃与此定义冲突）
6. 摘要重写：撤反相关句；新句式"同一次替换实验既揭示极限也跨越极限——
   pre-RoPE 实测 AC 下门控族内 ρ 0.90"

**编译**：32 页 0 错误 0 overfull。
**数据**：kstats_pre/（7 个 Qwen 家族 pre-RoPE 捕获）、
gt_capture_prerope.py（可复现）。

### 三轮评审轨迹
v3.0 4/10（门控 M 0.825 被漏比）→ v3.1 5/10（诚实重构）→ v3.2 5/10
（三应力测试但反相关是伪影）→ v3.3（修正后故事完整且更强）。
R1-R3 评审文件：review.md / review_r2.md / review_r3.md。

---

## v3.4（2026-12-17 深夜·二）：R4 评审响应——三个精度级修订

R4 评审（review_r4.md，**6/10 弱接受侧**，轨迹 4→5→5→6）确认 v3.3 全部
数字可复算、首次内部一致。F1–F3 落地：

1. **F1 措辞收紧 + 分解实验入文**：把 pre-RoPE 实测压成单标量 ρ_act 直接
   排序 → 族内 ρ=−0.095（无用）；完整门控（逐通道交互）→ 0.898。
   摘要与收尾全部改为"signal lives in the per-channel output of that
   forward pass, not in any scalar summary"
2. **F2 两个强化数据入文**：ρ_bias=0.898 精确置换 p=0.0026（过认证
   下限 0.64 与 MDE 0.82）；四窗口集 0.933/0.901/0.938/0.897、AUC
   全 1.000、ρ_bias 0.850–0.922
3. **F3 held-out 精确化**：pre-AC 门控 3B 仍排第 5/9（232 vs 悬崖
   453–459）、9 模型族内 ρ=0.824（权重代理 0.661）——改善部分迁移、
   二值判决全迁移、3B 仍为唯一异常；部署建议句带 0.82/0.66 对照

**编译**：32 页 0 错误 0 overfull。升 7 剩余：v2 遗留项（α 匹配、
官方 skip-layers/q8_0 对照、代码托管）。

---

## v3.5（2026-12-17 夜·三）：v2 遗留项攻坚

审计发现 v2 修订版已内置大部分基线（q8_0 软件探针 +0.0005、不补回均值
的 K 去均值 +0.083、stock vLLM 0.18.1rc1 无 skip-layers 参数的披露、α
匹配 Δ 曲线、1.5B 冻结协议重跑、213.7×/222× 对账）。真实残留全部修复：

1. **谱比值统一**：350× → **346×**（数据底数 exp7_spectrum_7b.csv：
   L0 +2.3517 / 次高 +0.0068）；314× 明确定义为 argmax 相对 4×p90 判决
   下限（两个口径并存但各自定义）
2. **速度保留**：96–100% → **93–116%**（表内 TPOT 对实算：14B-AWQ
   93.2%、OLMoE 115.9%；注明单次运行噪声）——两处
3. **零点开销维度**：d=4096 → **d_KV=512**（28×512×2B=28.7KB，比例
   结论不变）
4. **引用补全（10 条）**：SageAttention/SageAttention2、Massive
   Activations、Massive Spikes are Bias Vectors、FP8 Formats/Power of
   the Exponent/FP8 vs INT8、MX、NVFP4、llama.cpp issue #33359——
   全部挂在正文对应位置（K-mean 段、2×2 段、相关工作、DC 段）
5. **代码托管**：artifact 仓库更新（预测器任务定义+获胜程序+窗口/
   pre-RoPE 探针+全部捕获数据，本地 commit 3de200c）；GitHub SSH 认证
   可用，**远端仓库创建待用户操作**（无 API token）

**编译**：32 页 0 错误 0 overfull。

---

## v3.5 终章（2026-12-17）：代码托管完成

artifact 已推送至 **https://github.com/1571859588/KV-Cache-Fails-Silently**
（SSH，main 分支，commits ecd81bf + 3de200c）。论文可复现性声明已加仓库
URL。**R4 升 7 条件全部满足**：F1–F3（v3.4）+ 代码托管（v3.5）。

---

## v3.6（2026-12-18 凌晨）：R5 评审响应——引用修正 + 最后稳健性闭环

R5 评审（review_r5.md，6→6.5）发现并修复：

1. **W1（严重）**：v3.5 新增 10 条引用中 6 条作者列表错误（SageAttention×2、
   FP8 格式×3、MX）——对照 arXiv API 全部修正；补齐最后 4 条评审点名
   文献（ROCm-Windows issue #28、Yun 输出感知旋转、CarrierKV、FlagRot）
   ——引文清单 46 条全部到位
2. **W2（强化）**：pre-RoPE 捕获窗口稳健性实验（7 Qwen × offset 0/1024/
   2048 三次捕获）：0.933/0.933/0.922、AUC 恒 1.0——主张链最后一个未验证
   稳健性闭环；论文警告句升级为验证陈述
3. artifact 同步推送（c56f86c）

**编译**：32 页 0 错误 0 overfull。
**评审轨迹**：4→5→5→6→6.5（修正后）。评审认为已达证据链上限。

---

## v3.7（2026-12-18）：§I.2 总结图 + 图形摘要

- 新增 fig:infoladder（figs/predictor/info_ladder.pdf，双面板 matplotlib，
  数据全部来自已验证复算）：(a) 信息阶梯——权重只读统计量聚在 0.60-0.66
  （临界值线下）、标量对照 −0.095、单次前向逐通道 AC → 0.898/held-out
  0.824；(b) 代理伪影——post-RoPE vs pre-RoPE 逐模型相关哑铃图
- 图形摘要（figs_src/graphical_abstract.png）：Sivia 流程概念图（gpt-
  image-2.5-sunburst 经本地隧道生成，三区构图：悬崖/格点/阶梯）+ PIL
  精确文字条带；制作提示词与脚本入 artifact
- 编译 32 页 0/0；artifact 推送 4ed29c8

## 投稿策略记录（R6 + 本轮）
评审判定：ICML 语境 6.5、MLSys 语境 ~7。建议：先投 ICML 2027（时间戳+
真实审稿校准），被拒后携意见强化 8 个月投 MLSys 2027；同期补 R6 指出
的科学增量（多家族阳性、抖动-vs-冻结机制、探针-部署 gap）。

---

## v3.8（2026-12-18）：ICML 投稿就绪

- 主文加入 "Weight-only screening saturates" 总结段 + fig:infoladder
  （主文 8 页 + 图第 9 页，≤9 达标；§I.2 全协议留附录）
- 措辞修正："External review" → "adversarial re-examination"（3 处）
- build.sh：camera/anon 双构建；anon 版 GitHub URL → 匿名占位（账号 ID
  零出现，pdftotext 验证）
- SUBMISSION_CHECKLIST.md：机器验证项全过 + 用户待办（OpenReview 表单/
  匿名代码渠道选择）

---

## v3.9（2026-12-18 下午）：真实审稿意见响应——六个补充实验全部落地

外部审稿（用户转达）的新思路与本轮实验：

1. **A. Pre/post-RoPE 匹配量化对照**（新实验）：pre-RoPE 量化不修复悬崖且
   模型相关——Qwen2 +1.50 vs post +2.52（略好）、Qwen2.5-7B +4.82 vs
   +2.41（更糟）、1.5B +0.45 vs +0.33、Llama 双零。KVQuant 式设计选择
   不能移除此失败模式；入正文"Coordinate systems"段
2. **B. Rollout 三级分解**（新实验，**头条结果**）：L2−L1 ≤0.05（累积
   无贡献）；L3 自由生成一致率 Qwen 家族 2.4-14.9% vs Llama 99.6%——
   探针-rollout 差距=生成分叉而非误差累积，teacher-forced 探针结构上看
   不见；**255-token 贪心一致率本身是廉价金丝雀**（2.4-14.9% vs 99.6%）
3. **E. 探针 FNR@0.05 nats = 25%**（3B 唯一漏检，FPR 0%）；无阈值能
   检出 3B
4. **C. Goodput**：FP8 正确答案吞吐 = BF16 的 2-4%（-96~-98%）——
   3.2× 长度膨胀吃掉全部 TPOT 增益；入部署指南新条目
5. **F. GLM-4-9B-chat（未触碰家族）**：门控事前预测 SAFE（ρ_w=4.01<5）、
   实测四窗口 +0.05~+0.13（安全）——二值判决迁移到未触碰家族；
   Bennett/CLeR 排位也在全部悬崖之下
6. **文本修订**："Why Several Simple Proxies Fail"（承认 key RMSE
   R²=0.798）+ key RMSE 行；队列对账（15 检查点谱系）；置换推断细节
   （零假设/单侧/平局/10⁵ MC）；AutoSkip=定位辅助非安全闸；"one
   forward"建议加限定；坐标系统段（R_j b 不相消 + CarrierKV 区分）；
   +2 条已核实引用（sun2026regularize、asad2026faithfulness）
   注：TaDA/KVarN/KVDiagnosis 无法核实（arXiv 限流），未编造

**编译**：33 页 0/0；主文 ≤9 页。工程：GLM 自定义代码需 transformers 5.x
兼容补丁（all_tied_weights_keys/max_length/legacy cache 三处，改模型源目录
才不被重新复制覆盖）；GLM 真值 KV=2（multi_query_group_num，非
num_key_value_heads）。

---

## v3.10（2026-12-18 晚）：第二份真实审稿响应 F1–F9

审稿意见（"lean toward acceptance"）抓到一个实质统计错误并给出多项
新改进，全部落地：

1. **F1（统计错误修正，最重要）**：权重版门控 ρ_bias=0.659 的精确置换
   **p=0.0425——超过 5% 临界值 0.643**；图注"just below critical"与正文
   "below certification floor"对门控是错的。已修：信息阶梯图注、主文
   总结段、三条统计参考线分开标注（5% 置换临界 / 认证下限 / MDE@80%
   功效）；修正后叙事更强——门控过点检验但败于迁移（教科书过拟合故事）
2. **F2**：摘要 "at unchanged throughput" → "while preserving the
   expected per-token speedup"
3. **F3（新分析）**：skip-0 修复的 item-level 配对 bootstrap——总体
   −0.022 [−0.042,−0.004]；**无单个任务亏损 item-level 显著**（MuSiQue
   −0.098 [−0.228,+0.013]、NarrativeQA −0.059 [−0.130,+0.003]）
4. **F4（新实验）**：逐 α BF16 基线扫描（干预本身 α=1.5 时 NLL 9.21）；
   修复图-文不一致；正文同时报绝对 BF16 与配对 gap
5. **F5（新实验）**：R1-Distill 高 cap——2048 下 1/100、4096 下 0/100
   （平均长度 3823 仍近顶）——0/100 不是截断伪影
6. **F6（新表）**：配置清单表（六类结果 ↔ 引擎/后端/scale 策略/量化范围）
7. **F7（新实验）**：共模解剖精确定义（μ_ds 跨 token 均值、比率
   0.73/1.56/0.13）；per-query 中心化后 e4m3 保留 48% 能量 vs INT8 97%；
   **跨文本残差移植只移除 23% 损伤**、随机 token 置换零移除——layer-0
   伤害不以内容对齐为主要载体（与全层 roll 的协议差异已注明）
8. **F8**：KVQuant 完整方法不等价性警示挂在放置消融旁
9. **F9**：+4 条 arXiv 核实引用（MixKVQ/RotateKV/OSCAR/HyperQuant，
   含 HyperQuant compute-boundary 定位警示）；InnerQ/PM-KVQ 限流无法
   核实、按不编造原则跳过

**编译**：35 页 0/0；主文 ≤9 页（conclusion p9）。anon 版已重建。

---

## v2 campaign（2026-12-17/18）：agsci 第二轮——论文评审 + 新 idea 迭代

**任务升级**：15 checkpoint（+3B、GLM）、双数据通道（权重 + 实测 AC 并入缓存，
pre 7/15、post 14/15）、基线前沿 0.828（gate+pre-AC）。agent 指令：先评审论文
（读两份真实审稿蒸馏 + R6 + 论文本体，写 REVIEW.md）再迭代 idea。

**agent 评审的三个新发现**（此前全部轮次未抓到）：
1. 论文筛选故事从未离开 layer 0——逐层通道（kbias_all/krownorm_all）闲置
2. 抖动-vs-冻结未操作化
3. 双通道堆叠非组合、缺实测数据处无标定链

**campaign 结果**（2 段共 8.5h、$110、18/18 correct）：
- **获胜 0.983，ρ_bias=1.000（完美族内排序）**
- 设计：worst-layer 抖动方差读出 + **层 0 within-pair 共配置乘子**——
  半分裂 RoPE 下通道对的残差对刚性旋转，只有沿 DC 方向的径向分量是
  系统性伤害（改变钉格点的 DC 幅度），切向分量=roll-control 良性方向的
  几何表亲；悬崖共配置 +0.44~0.61，0.5B（硬计数反例）唯一低异常 +0.07
- **两个未解异常全解**：3B 排到正确底部；0.5B 获机制解释
- posthoc：skeptic nulls 驳斥（0.53/0.55）；共配置 +0.011 边际确认；
  agent 诚实标注 rotated-DC 去污染组件无法辩护为有贡献（limitations 项）

**真 held-out 终极检验（Qwen1.5-7B-Chat，全新家族、含 bias、MHA、
从未参与任何设计）**：
- 实测 gap +0.003（四窗口 +0.003/+0.005/+0.003/−0.000——安全）
- 论文版门控（ρ_w=1.29<5）预测安全 ✓
- **v2 获胜程序：排 9/16——恰在 0.5B(+0.013) 与 3B(−0.003) 之间，
  与其实测 gap +0.003 的位置完全一致**
- 16 点全集：AUC 1.0、ρ_bias 1.000（n=11）、LOO 1.0、综合 0.981

**结论：0.98 可入文，完美排序经真 held-out 验证。**

---

## v3.11（2026-12-18 深夜）：v2 campaign 结果并入 + R7 评审

- 新增 "A second campaign: beyond layer 0" + "True held-out verification"
  两段：0.983/ρ_bias=1.000、径向/切向几何、双异常解决、Qwen1.5 真
  held-out（16 点 ρ 仍 1.000）
- 信息阶梯图加两级（1.000×2，菱形标记）；主文总结段更新
- R7 评审（review_r7.md，**7/10 接受侧**）发现并修复：W1 共配置截距
  3/5 是 15 点拟合自由常数（补披露）；W2 对齐范围改为独立复算值
  +0.44~+0.55、0.5B=+0.066；W3 Information-limits 衔接
- 35 页 0/0、主文 ≤9 页；anon 重建；artifact 推送 ae27ff8

**评审轨迹：4→5→5→6→6.5→6.5→7。评审判定已过接受线；升 8 需新家族
复制（非修改所能及）。**

---

## v3.12（2026-12-19 凌晨）：新家族复制（R7-D1 响应，冲 8）

- 两个全新家族、预测全部预注册：**Baichuan2-7B-Chat**（无 bias 融合
  W_pack；预测安全 → 实测四窗口 gap −0.004 ✓）+ **pythia-2.8b**
  （含 bias、GPT-NeoX、ρ_w=0.19；预测安全 → 实测 +0.168，悬崖线下 ✓）
- 三家族合计（含 Qwen1.5）：**二值判决 3/3、DC 族内排名保持完美**
- pythia 显式暴露读出的范围边界：其退化非 DC 主导（与 BLOOM 同桶，
  得 0）——读出正确地拒绝为其范围外的损伤路径排序
- 18 点全集：AUC 1.000、LOO 1.000、ρ_bias 0.830（pythia 平局所致）、
  综合 0.893
- 工程：Baichuan2 需 transformers 5.x rotary meta-tensor 补丁（源目录）
- 35 页 0/0；artifact 同步推送

**v3.12 补丁**：D1 关闭——18 点 ρ_bias=0.830 的 MC 置换 p=0.0007
（10⁶ 标签打乱）入文；R8 评审 D1 更新为已解决。35 页 0/0。

**v3.12 图补**：新 fig:radial（径向/切向几何图）——(a) 旋转平面示意
（DC 方向、径向=系统性/切向=良性、残差对刚性旋转）、(b) 共配置普查
柱状图（悬崖 +0.44~0.55、0.5B +0.066 孤立异常带箭头标注、三色
cliff/mild/safe 分组）——全部 11 点含新家族。已在 "second campaign"
段旁插入并引用。36 页 0/0。artifact 424e22f。

---

## v3.13（2026-12-19）：第三份真实审稿响应

审稿（lean weak accept）的新发现与修订：

1. **W1（因果语言软化）**：§4.2 的"content-coupled distortion"限定为
   "protocol-dependent"——全层 roll 移除 40% vs layer-0 移植 23%/置换 0%
   的张力明确披露；roll control 标注"(all layers)"并加 layer-0 对照说明
2. **W2（scale 粒度消融，新实验）**：layer-0 单独的 2×2（真 FP8 cast）——
   **四臂无一修复**（pt_sym +3.04 / pc_sym +3.79 / pc_zp +3.02 / pt_zp
   +4.91）；per-channel 无偏移反而更糟；**修复需要多层交互、layer-0
   单独的中心化不够**——与全层 centering 修复形成对比，写入论文
3. **W3（Figure 5b）**：图注加"panel (b) plots subset F1 throughout"
   消除参考值歧义
4. **W4（bootstrap 单位）**：两处（intro vs App C）加声明：task-mean
   单位 vs item-level 单位的估计量不同，均报告
5. **W5（Fixed-Q/K/V）**：主文加交叉引用连接附录的格点移位控制到
   §4.2 相位叙事
6. **+3 条核实引用**：TaDA（2506.04642）、ZenMargin（2611.39144）、
   BiTonic（2612.13790）——含 BiTonic/ZenMargin 对 NVFP4 结果的
   scope 限定（qualify 而非 contradict）；OptR 无法核实未加

**编译**：37 页 0/0；artifact 86787b3。

---

## v3.14（2026-12-19）：第四份审稿响应——矛盾解决

**审稿核心问题**：2×2 报 zero-point 修复（1.60）vs 我们的消融不修复（+3.02）。

**根因**：我们的 zero-point 实现与原版不同——用了 token 均值而非
min-max 中点、加了不必要的 rescale。经三次迭代修复：
1. 尝试 1：token 均值 + rescale → 不修复（错误：rescale 抵消中心化）
2. 尝试 2：token 均值 + direct cast → 不修复（错误：token 均值≠中点）
3. **尝试 3（正确）**：min-max 中点 + direct cast（与原版 format_2x2_
   unified.py 完全一致）→ **修复完全复现**

**配对因子实验结果**（3 窗口 × 4 格，K+V，e4m3 raw cast）：

| coverage | centering | mean gap |
|---|---|---|
| 仅 layer 0 | 对称 | +3.05（悬崖） |
| 仅 layer 0 | **zero-point** | **−0.07（修复！）** |
| 全层 | 对称 | +3.11（悬崖） |
| 全层 | **zero-point** | **−0.07（修复！）** |

**结论**：
1. 原 2×2 的 zero-point 修复完全正确且可复现
2. 修复是 layer-0-局部性的，不需要多层交互
3. **新发现**：中心化统计量的选择承重——min-max 中点有效，token
   均值无效（差 3 个 nat）。中点使残差对称落在 FP8 细格点区；token
   均值不对称。
4. 之前加入的"多层交互承重"主张**撤回**

**论文修订**：错误消融数据删除、正确因子实验入文、W1 因果语言精炼。
37 页 0/0。artifact cc17377。

---

## v3.15（2026-12-19 晚）：第五份审稿响应——中心化协议对账

**审稿核心问题**：§4.2 的 "centering" 修复（1.72）vs 我们的 token-mean
不修复（+3.0）——表面矛盾。

**根因**：论文里 "centering" 涵盖了三种不同操作而未区分。我的早期复现
还叠加了一个实现 bug（rescale 到 ±448）。

**配对实验**（3 统计量 × 3 窗口，同 cast/模型/覆盖，唯一变量=统计量）：

| 统计量 | offset 0 | offset 1024 | offset 2048 | 判定 |
|---|---|---|---|---|
| pc min-max mid | 1.599 | 1.626 | 2.007 | **修复** |
| pc token mean | 1.600 | 1.629 | 2.002 | **修复** |
| global per-dim | — | 6.390 | 5.868 | **失败** |

**修正后的结论**：
1. **per-channel 粒度是承重变量**（不是统计量选择）——两种 per-channel
   统计量（中点、token 均值）都修复
2. **global per-dim 失败**——跨头共享的均值无法吸收 per-head DC 变化
3. **direct cast 是必要条件**——rescale 到 ±448 会把值推回粗格点
4. 之前的"统计量选择承重"主张**撤回**

**论文修订**：修正后的发现入文（替换原错误表述）。37 页 0/0。

---

## v3.16（2026-12-19 深夜）：结构性重组——筛选降为 Exploratory

**5/6 审稿人的最大共识**："把 screening 结果清楚地分离为 exploratory"。
此前我们只加了 caveat，没有真正重构。本轮执行了结构重组：

1. **摘要**：整个筛选重评估句（~100 词）删除，替换为一句
   "A weight-only screening study (exploratory; Appendix) finds..."
2. **主文**："Weight-only screening saturates" 段落 + info_ladder 图
   **完全删除**，替换为一句指向附录的指针
3. **附录**：§I.1 和 §I.2 重命名为 "Exploratory: ..."，并在其前
   加了显著的斜体免责声明框（说明 cohort 小、搜索过程可见、
   3 个 held-out 家族是最强迁移证据）
4. **Predictor robustness** 重命名为 "Exploratory predictor robustness"
5. **intro 贡献列表**：删除 "The weight-only screen is an exploratory
   appendix result" 尾巴
6. info_ladder 图从主文移到 exploratory 附录

**效果**：主文现在 9 页（Conclusion 在 p9），完全聚焦于
服务失败 → 定位 → 格式对照 → 匹配基线 → 探针局限 → skip-0。
筛选/预测器/径向几何/完美排序全部在标记为 Exploratory 的附录里。

37 页 0/0。artifact 已推送。

---

## v3.17（2026-12-19 最终）：R7（lean accept）响应——三项收尾

R7 是自 R1 以来最高分（lean toward acceptance），结构重组生效。

三项收尾修改：
1. **Fixed-Q/K/V 提升到主文**：从附录移到 "Placement staircase" 段前，
   作为独立段落（含公式、数字、三个文本的结果范围）
2. **配置表完善**：6 列（Result/Engine/Backend/Scale/Patch/Scope）×
   8 行，涵盖全部 headline 结果（含 engine commit、sm_89、stock vs
   patch 状态）
3. **内容耦合收窄**：related work 中 "content-coupled rounding
   distortion" → "offset-sensitive rounding"，加 "evidence for content
   coupling as the dominant pathway is bounded"；mechanism 段加
   "(this coupling has not been established as the dominant causal
   pathway)"

37 页 0/0、主文 9 页。

**七份真实审稿最终轨迹**：
accept → W-accept → W-accept → W-reject → W-accept → W-accept → **accept**

**投稿文件**：`latex_icml/build/main_anon.pdf`

---

## v3.18（2026-12-19 最终投稿版）：ICML 评审 rebuttal 落实

评审 6/10（Marginally Accept, Poster），6 条修改全部落地：

1. **摘要边界强化**："Limits:" 句从三个词扩展为完整边界声明（Qwen 限定、
   DC 是必要非充分、权重不可做安全证书、Pattern Layer 是假说）
2. **关键局限前移**："Boundaries and architectural implication" 段加入
   主文 Conclusion 前（skip-0 是补丁/无 fused kernel/筛选是粗筛/
   Pattern Layer 无可计算观测）
3. **术语简化**：binade/ULP/tie/phase 以括号形式嵌入 §Binade Ties
   开头，不再单独占段
4. **非 Qwen 审计正文汇总**：7 个家族（Llama/Qwen3/Phi/Yi/Mistral/
   Baichuan2/glm-4-9b）+ pythia（mild 非 DC 桶=BLOOM 同类），区别于
   layer-0 lattice trap
5. **Pattern Layer 假说状态**：已在摘要和 boundaries 段明确标注
6. **架构启示**：移除 k_proj.bias（Qwen3/Llama/Mistral/Phi 已做）=
   消除必要条件

37 页 0/0、主文 9 页（Conclusion p9）。

---

## v3.19（2026-12-19 终版）：调研驱动迭代 + 事故恢复

**Regex 事故恢复**：R7 figure 标注的贪婪正则误删了 700 行内容
（5 个主文 section + bibliography + 7 个附录 section）。
从 release 版恢复附录 + 重建缺失 section + 修复全部引用。

**调研驱动的新增内容**：
1. **PRO-KV 引用**（arXiv:2612.19709）— 三处入文（related work /
   conclusion / coordinate systems），标注为 pre-RoPE 均值减除的
   kernel-level 实现
2. **修复路线分类学**（五类别：中心化/旋转/混合精度/块浮点/运行时
   告警）— 加入 "The Fix" 附录开头，用 enumerate 结构化
3. **部署管线建议**（离线筛查 → AutoSkip/PRO-KV 部署 → 监控）—
   加入 Deployment Guidance

30 页 0/0。

---

## v3.20（2026-12-20）：agsci v3 campaign 结果并入

**v3 campaign 概要**（$79、7h、40/40 correct、0.991/ρ_bias=1.000）：
- 新增两个因子：深层 DC 质量（最后 L/8 层 DC 尖峰）+ 无 DC 舍入地板
- **修复相关性连接**：pre-RoPE AC 风险 = PRO-KV 修复相关性（隐式
  修复类别选择器）
- agent 评审识别了修复版图四方向的可操作答案

**并入论文**：
1. "A third campaign" 段——深层 DC 发现 + 0.991 数字 + 修复相关性
2. PRO-KV 引用已在 v3.19 加入

30 页 0/0、主文 5→10 页（Conclusion p5, 附录从 p10 开始）。

---

## v3.21（2026-12-20）：ICML 7/10 评审两项必改落地 + v4 campaign 启动

**ICML 7/10（Weak Accept → Accept）两项必改**：
1. **三层缓解分层**（探针/可部署补丁/kernel 根因修复）加入主文
   Conclusion 前——enumerate 结构，每层标注工程门槛
2. **Canary 局限显式化**——摘要区加 "smoke-alarm-class" 定位
   （AUC 0.95 / TPR 0.75 / 25% 漏报），明确为辅助告警非安全保证

31 页 0/0。

**v4 campaign 启动**：调研驱动的三个新方向——
e: 修复类别预测（PRO-KV 修复相关性显式化）
f: 子空间识别（低维推理关键方向从 Wk0 SVD 提取）
g: 成本优化管线（权重粗筛→轻量探针→AutoSkip 全扫）

agent 被指向 Alignment Collapse 的低维子空间框架来替代模糊的
"Pattern Layer"假说。

---

## v3.22（2026-12-20）：调研驱动三项修订 + Pattern Layer 重构

**调研落地的三项修改**（不需要新引用，用已引文献）：

1. **Pattern Layer 重构为低维子空间假说**——摘要、边界段、开放问题
   三处：从模糊的 "query--residual coupling" 改为 "layer-0 keys carry
   inference-critical low-dimensional directions destroyed by symmetric
   FP8 lattice rounding (fragile-subspace framework of xu2026alignment)"
   并标注 SVD of Wk0 为自然候选。这在科学上更精确：不是玄学假说
   而是可检验的子空间假说
2. **对比表**加入 related work 的 repair taxonomy 段——5 行
   （PRO-KV/Zhang/TaDA/Xu/BitDecoding），标注每项与本文的关系和
   本文增量
3. **探针-vs-serving 差距**加强——引用 FP8 attention 数值行为
   （softmax 下溢、迭代顺序、scale 选择）进一步解释为什么
   fake-quant 探针结论不一定迁移到真实引擎

31 页 0/0。

---

## v3.23（2026-12-21）：agsci v4 campaign 结果并入

**双平面发现**：sink-block DC 主导度决定读出平面——
- D_sink ≥ 5（sink 主导）→ pre-RoPE 平面（冻结 DC 是损伤载体）
- D_sink < 5（分散注意力）→ storage 平面（RoPE 已将 DC 变为良性振荡）

**PRO-KV 修复相关性显式化**：M_dither = per-channel centering 移除的
损伤 → 筛查统计量量化 PRO-KV 修复的预期收益

31 页 0/0。

---

## v3.24（2026-12-21）：3/10 评审响应——新颖性聚焦

针对 3/10 评审"原创性被挤压"的核心批评，三项修改：

1. **摘要新颖性聚焦**：从泛泛的"FP8 KV-cache can silently destroy"
   改为 "exhibits a lattice-trap failure mode distinct from previously
   reported DC-offset or outlier-channel problems: the floating-point
   binade boundary produces content-coupled rounding residuals"
   ——明确区分本文发现（FP8 晶格陷阱）与已有观察（DC 偏移）
2. **对比表定位锐化**：从 "we diagnose, they fix" 改为 "our
   contribution is the FP8-specific lattice-trap characterization,
   the alpha-matched evaluation protocol, and the probe-to-rollout
   gap---not the DC-offset observation itself"
3. **融合 kernel 缺失显式化**：加 "we do not provide a kernel
   prototype, and system-level performance with the centering
   overhead remains an open engineering problem"

32 页 0/0。

---

## v3.25（2026-12-21）：Triton 融合 kernel 原型——3/10 评审最大缺口关闭

**核心成果**：Triton 实现 per-channel zero-point FP8 KV cache 反量化
kernel，直接回应"缺 kernel 原型"的批评。

**性能数据**（RTX 4090，Qwen-style GQA 28/4，D=128，T=8192）：
| 路径 | 延迟 (ms) | MSE vs BF16 |
|---|---|---|
| BF16 | 2.82 | — |
| FP8 对称 | 2.99 | 0.117 |
| **FP8 zero-point (Triton)** | **3.25** | **0.018** |

- **zero-point 开销仅 ~11%**（vs 对称 FP8）——远低于"大幅开销"的预期
- **误差降低 6.5×**（MSE 0.117 → 0.018）——修复从探针转移到 kernel
- T=2048 时 zero-point 反而**更快**（0.58 vs 0.84 ms）
- T=32768 时 MSE 降至 0.004（精度优势随上下文增长）

**代码**：triton_zp_fp8_attn.py（artifact），包含 dequant kernel +
三种注意力路径的自动基准。

32 页 0/0。

**v3.25 补充**：多后端 kernel 一致性验证——三 SDPA 后端（math/
efficient/flash）FP8-sym MSE 完全一致（0.00566），差异 <10⁻⁷。
结合已有三引擎（vLLM/FlashAttn、vLLM/FlashInfer、SGLang-eager），
论文现在有六条独立 kernel 路径的一致结果。

---

## v3.26（2026-12-22）：Weak Reject 评审响应——五项一致性修正

审稿人（lean weak reject）发现的核心问题是一致性而非新实验：

1. **Skip-0 区间符号**：加 "skip-0 minus BF16" 方向声明 + "substantial
   recovery with a small residual aggregate deficit, not BF16 parity"
   ——明确这不是 BF16 等价
2. **Kernel 原型矛盾**：明确区分 Triton 去量化原型（Section 6）与
   缺失的融合 paged-attention kernel——"the dequantization step is
   a separate kernel, not integrated into the attention computation"
3. **"必要条件"降级为"关联"**：从 "necessary but not sufficient"
   改为 "associated with, but neither necessary nor sufficient"
   ——一个反例不足以证明必要性
4. **"binade boundary"降级为"grid placement"**：从 "the floating-point
   binade boundary produces" 改为 "the floating-point grid placement
   produces... (the binade-transition mechanism is a hypothesis; what
   is established is sensitivity to grid position)"
5. **引擎版本映射**：加一段明确哪个实验用哪个 vLLM 版本/补丁状态

32 页 0/0。

---

## v3.27（2026-12-22）：详细审稿意见响应——三项分析补充

1. **Binade-transition vs rounding-tie 通道分类**（新分析）：悬崖模型
   ~20% 通道近 binade 边界、~10% 近舍入 tie——比例与安全模型相似；
   区分悬崖的是边界通道的 AC 能量集中（损伤需要"边界+高 AC"组合），
   不是单纯的边界接近。直接回答审稿人 Q2。
2. **Canary 协议完整披露**：24 条轨迹（8 正/16 负）、评估单位
   = 256-token 生成段、训练/测试分割、阈值选择程序
3. **Goodput 端到端表**：BF16/FP8/skip-0 三行（准确率/长度/
   延迟/正确率每秒）——FP8 正确率吞吐降 98%、skip-0 恢复至
   BF16 的 97%

32 页 0/0。
