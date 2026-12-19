# 第四章 · 视觉 KV 预算分配与轮内刷新实验

当前预算分配实验在五来源自然问答上使用 Qwen2.5-VL-7B-Instruct。早期轮内刷新实验在 CharXiv 验证集上使用 Qwen3-VL-4B-Thinking。沿用 G1 按论文 ID 划分的 Dev 200 图和 Test 800 图，划分种子 42。早期问答取固定顺序的前 8 或 32 图，时序验证另取 Dev 索引 64–95（从 0 开始）。第三章的模型适配器、分页和冻结配置只读复用。结果和使用限制见[实验汇总](../../outputs/ch4_probe/README.md)。

## E5 真实卸载与跨请求在线分配

[实测结果与限制](../../outputs/ch4_probe/README.md#e5-真实卸载与跨请求在线分配) · [汇总数据](../../outputs/ch4_probe/e5_report.json) · [流程图](../../outputs/ch4_probe/e5_flow.png)

**决策位置**　首次图像轮按第三章标准档建立历史，只生成 1 个词元。真实问题轮的第 3 层先算首组评分。在调用第三章 GQA Top-K 前，用每请求独立的函数环境读取 4 个 KV 头的均分，暂停当前协程。CPU 从实时分数提取原 11 个统计量，结合视觉词元数的对数和缩略图主色箱占比是否达到一半，调用冻结的挽回和受损预测器。效用为挽回概率减去 2 倍受损概率。只允许 8.3%、20%、30%、50% 四档。以固定档的批总页数为等式约束，以该批固定档单题页数峰值和视觉 KV 峰值为上限，重排并列解的顺序沿用 42 加请求偏移量。Risk 走预热的 Numba 精确 DP，RiskDP、RiskPacked 和 RiskGreedy 分别走字典、位槽和单位成本贪心。

**恢复执行**　每个协程仍持有自己的问题前缀、位置、投影结果、策略及缓冲区。得到解后替换首组的临时 K，并更新本请求后续层组的召回率。继续用第三章原有 Top-K 和实际 CPU 卸载、回填、解码路径。没有第二次为预算运行模型。首组均值归并会额外做一次，D2H 同步、主色统计和等待状态均计入测量。每题断言只编码一张图、两轮各预填充一次、四组 K 一致，非 Full 路径的每层回填总字节数须与目标切片和驻留负载相符。调度批可容纳多个请求，GPU 始终逐个执行。

**边界与复核**　只用原开发集 S1、种子 42 的整图布局和训练 600 题的冻结推理系数。TabMWP 沿用数字协议。固定档 check 独立运行原选页函数，生成结束后才取出评分。历史断点没有完整页 ID，首组只能按存档分数检查 Top-K 集合。同机另跑固定四档，使用本机冻结代码从原版首组分数重算选档，逐题核对执行档的四组 ID、词元、答案和字节。对历史与当次的四档答案交叉套用两套选档，区分生成变化和分配变化。所有参考答案和评分都留在本地。

### 复现实验

GPU 环境为 L4 23,034 MiB、驱动 580.82.07、Python 3.13.18、PyTorch 2.14.1+cu130、torchvision 0.29.1+cu130、transformers 5.27.1、accelerate 1.16.0、Pillow 11.3.0、NumPy 2.4.6、SciPy 1.16.3、Numba 0.64.0、greenlet 3.5.6、nvidia-ml-py 13.620.70。模型为 [Qwen2.5-VL-7B-Instruct 冻结快照](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5)，5 个分片 SHA-256 均与官方元数据匹配。使用 BF16、SDPA、每页 4 个词元。冻结基线来自 Git 对象 `721b651`，脚本签名按相对路径与换行归一后的内容计算。

1. 保留本地原开发数据、冻结模型及历史断点。在仓库根目录生成无答案输入、仅供推理的系数和可复现的运行代码包。工作树中的第三章改动不参与打包。命令不会申请显卡。
2. 仅把 `outputs/raw/budget/e5/` 中的 `worker.zip`、`dev.zip` 和 `weights.npz` 放到独立 GPU 工作目录。解开 worker.zip，模型目录命名为 `Qwen2.5-VL-7B-Instruct`。在 GPU 工作目录设置 `PYTHONPATH=src`、OMP 和 BLAS 单线程，运行 `python -m experiments.ch4.e5_worker`。复核原版可单独运行 `python -m experiments.ch4.e5_control`，避免与测速进程同时运行。
3. 在本机生成队列，按阶段核验后再将对应 JSON 原子放入工作目录的 `queue/`。完成时重命名为 .done。每个批次先写临时文件后原子替换，续跑需保留同版本 result、queue 和输入。程序核验运行环境、代码、批次身份，碰到冲突即停止。
4. 将 GPU 端 result 树按原相对路径取回 `outputs/raw/budget/e5/result/`。本地校验签名、覆盖率、驻留、计数、同机与历史参考，计算按来源分层的图片配对和整批配对区间，各 5,000 次。归档只发布汇总数及图表。定长输出跳过评分。

```powershell
python -m experiments.ch4.e5_evidence
python -m experiments.ch4.e5_route
python -m experiments.ch4.e5_plan bundle
python -m experiments.ch4.e5_plan smoke --name 01-smoke
python -m experiments.ch4.e5_plan first --name 02-first
python -m experiments.ch4.e5_plan hundred --name 03-hundred
python -m experiments.ch4.e5_plan complete --name 04-complete
python -m experiments.ch4.e5_plan resources --name 05-resources
python -m experiments.ch4.e5_plan controls --name 06-controls
python -m experiments.ch4.e5_plan perf --sizes 1 20 --modes natural --name 07-core
python -m experiments.ch4.e5_plan perf --sizes 5 10 30 --modes natural --name 08-natural
python -m experiments.ch4.e5_plan perf --modes 32 --name 09-fixed32
python -m experiments.ch4.e5_plan perf --modes 64 --name 10-fixed64
python -m experiments.ch4.e5_plan stop --name 99-stop
python -m experiments.ch4.e5_report
python -m experiments.ch4.e5_report --publish
python -m experiments.ch4.e5_plot
```

**计时口径**　各档共用已解码、同时到达的输入。自然生成上限 64，定长 32/64 忽略 EOS。每个调度规模只用开发集首批，预热后 5 次轮换方法顺序。组批等待 T1 设为零，首词与末词时间包含图像轮和等待其他请求的时间，另存仅问题轮、剔除其他请求等待的服务时间。TPOT 按首词之后的实际解码步数加权。吞吐按整批墙钟计时，包含收尾与计量。T2/T11 包含子过程，CPU 与 CUDA 区间存在重叠。T10 的范围包括暂存和复制，纯 DMA 仅由独立 Profiler 抽样给出。每批 check 和 resources 前清空闲缓存，perf 每组第 1 轮清缓存、其后共享进程保留池。显存主比较以同口径 check 为准，NVML 峰值是采样下界。

## 异构视觉请求下的精确求解与风险控制

**暂定题目**　《面向异构视觉请求的KV缓存自适应预算分配与高效求解》。本轮完成 E1 至 E4。用原开发集复核算法，冻结两批独立 300 题和 CharXiv Test 800，未重新训练或调用 GPU。原协议、第三章实现和此前独立结论均保持不变。

**核心判断**　保留基于实际页数的跨请求调剂，把双向换档风险作为可调的质量偏好。位槽实现能在 Python 中还原字典 DP 的精确解并缩短求解时间。对照编译版后，应将它定位为无需 JIT 的实现选择。不能将其表述为最快算法、全新背包原理或在线推理提速。

[结果与边界](../../outputs/ch4_probe/README.md#异构视觉请求下的精确求解与风险控制) · [位槽示意](../../outputs/ch4_probe/solver_slots.png) · [计时](../../outputs/ch4_probe/solver_comparison.png) · [消融](../../outputs/ch4_probe/solver_ablation.png)

| 模块 | 用途 |
|---|---|
| [solver_study](solver_study.py)、[solver_boundary](solver_boundary.py) | E1/E2 交替计时、峰值和等额复核、独立目标核算、合成并列计数及回退诊断 |
| [solver_array](solver_array.py)、[solver_jit](solver_jit.py) | B2 完整数组表、B3 滚动行和 B4 双字整数编译基线 |
| [solver_ablate](solver_ablate.py)、[risk_solver](risk_solver.py) | A1 压缩字典、A2/A3 前向并列恢复、A4 原版按需恢复 |
| [risk_sensitivity](risk_sensitivity.py)、[risk_heterogeneity](risk_heterogeneity.py) | E3 风险权重和 E4 整图重组。预测与分配不接收答案，事后评价与上界另算 |

#### 精确求解的状态、编码和恢复证明

**模型与原始递推**　调度批含 $n$ 个请求，每个请求至多 $m=4$ 档。固定参考档 $r$ 给出总页数 $C=\sum_i c_{ir}$、页数峰值 $P=\max_i c_{ir}$ 和视觉 KV 峰值 $V=\max_i v_{ir}$。先保留 $J_i=\{j:c_{ij}\le P,\ v_{ij}\le V\}$。每行只选一档，行内顺序保持不变。令 $u_{ij}$ 为参考档下的换档效用，令 $F_i(t)$ 表示前 $i$ 行恰用 $t$ 页的最大效用。

$$
F_0(0)=0,\qquad F_0(t\ne0)=-\infty,\qquad
F_i(t)=\max_{j\in J_i,\ c_{ij}\le t}\{F_{i-1}(t-c_{ij})+u_{ij}\}.
$$

取 $F_n(C)$。不可达状态按负无穷处理。任一最优路径的最后一档确定前缀费用，若前缀可改得更好，则整条路径也能改得更好，故递推成立。固定档本身是可行见证。所有结论针对给定分数和严格等额约束，不能把所求最优值解释成真实答题正确率上界。

**费用压缩等价性**　令 $l_i,h_i$ 为过滤后最小与最大页数。取 $T=\min(C-\sum l_i,\sum h_i-C)$。第一项不大于第二项时，将费用改成 $d_{ij}=c_{ij}-l_i$，否则取 $d_{ij}=h_i-c_{ij}$。前 $i$ 行费用 $t$ 分别映射为 $t-\sum_{k\le i}l_k$ 或 $\sum_{k\le i}h_k-t$。两种映射均可逆，终点均为 $T$，转移均加上 $d_{ij}$。每个增量非负，删除 $d_{ij}>T$ 的弧及大于 $T$ 的状态不可能删除可行路径。保持行和档位遍历顺序后，等分时费用首次出现的先后也保持不变。严格等额是反向映射可直接使用同一终点的前提。

**精确整数化与槽宽**　二进制浮点输入按其精确分数表示，分母均为二的幂，取最大分母 $D$。在保留的弧上令 $a_{ij}=Du_{ij}-\min_j Du_{ij}$。每条解路径都减去同一行常数和，目标大小及并列关系不变。这里精确指给定浮点输入的数学和，模型计算分数时已有的舍入仍然存在。设

$$
S=\sum_i\max_j a_{ij},\qquad
w=\operatorname{bitlength}(S)+2,\qquad A=2^{w-2}>S,\qquad G=2^{w-1}=2A .
$$

规定零的位长为零。将 $T+1$ 个费用槽按低费在低位打包，$L_0=2^{(T+1)w}-1$，$U=\sum_{t=0}^T2^{tw}=L_0/(2^w-1)$。初始整数 $X_0=A$，仅费用零可达。由前行生成候选

$$
Y_j=\big((X_{i-1}\ll wd_{ij})\ \&\ L_0\big)+U a_{ij}.
$$

**无跨槽进位和借位**　整槽移位后空出的槽为零。设前 $i$ 行最大增量和为 $S_i$。归纳可知不可达槽位于 $[0,S_i]$，可达槽位于 $[A,A+S_i]$。不可达槽也可以统一加权，永远不能压过可达槽。最大值 $A+S<G$，加法不会碰到保护位。比较候选 $X,Y$ 时计算

$$
M=((X\mathbin{\vert}GU)-Y)\ \&\ GU,\qquad
H=M-(M\gg(w-1)),\qquad Z=Y\oplus((X\oplus Y)\ \&\ H).
$$

逐槽有 $1\le G+x-y\le 2G-1$，不会向邻槽借位。保护位为一当且仅当 $x\ge y$。对保留的槽从 $G$ 减一得到低 $w-1$ 位全一，其余槽为零，故 $Z$ 逐槽等于最大值。跨行归纳得到目标槽恰为可达奖励加最优非负整数和。目标槽低于 $A$ 时无可行解。

**回溯与并列路径**　保存每一行转移前的分数。回溯只取满足“前驱槽值加本档权值等于当前槽值”的可行弧，故每步都保留最优性，最终回到费用零。同一前驱费用的并列档取最先枚举者。不同前驱费用并列时，字典参考实现按费用首次插入顺序遍历，后续更高分只改值，不改插入顺序。归纳可知，费用的插入顺序等于首次到达该费用的档位串的字典序，理由是相同费用的所有路径具有相同的下一行可选弧，较晚前缀不可能先产生新费用。该次序可能与最终最高分路径的字典序不同。

从第 $i$ 行回溯时，将多个并列前驱的费用组成第 $i-1$ 行的位集合 $R_{i-1}$。从 $k=i-1$ 递减到 1，逐行取 $R_{k-1}=\bigvee_{j}(R_k\gg d_{kj})$，得到能通往并列前驱的所有更短前缀费用。从零顺向走，在每行选择第一条仍能到达集合的弧，即得到首次到达的前驱费用。该辅助路径只用于判定先后，真正的最优路径继续按保存的分数反推。辅助路径能接上已确定的后缀，故不会被参考算法的剩余费用上下界提前剪掉。这样同时保持目标与逐请求档位一致。

**复杂度与代价**　普通稠密 DP 有 $O(nm(C+1))$ 次标量转移，压缩后将 $C$ 换为 $T$。滚动行仅存 $O(T+1)$ 个分数，保留常规回溯指针另需 $O(n(T+1))$ 个档号。B1 字典按剩余费用上下界剪枝，只遍历存活状态，但构造路径元组还会复制前缀。费用压缩缩短稠密表宽上界，不保证减少可行前缀数。Numba 版 B4 用两个 64 位字比较有符号 128 位分数、滚动行和首次到达队列，逐格保存一个字节档号。适用的双精度输入非零指数跨度最多 60、请求数最多 2,048 时，缩放后绝对和小于 $2^{53+60+11}$，不越过符号位。越界或工作区估计过大时回退。

以下代价仅适用于实际执行位槽的批次。A4 在 $n<8$ 或 $n(T+1)w>8\times2^{20}$ 位时回退字典。A2/A3 对小批同样回退，并对单个打包整数和每格一字节的前驱表分别应用同一位数上限。令长整数每个存储单元为 $b$ 位，$L=\lceil(T+1)w/b\rceil$，$q=\lceil w/b\rceil$。位槽每次平移、加减和掩码均为 $O(L)$，构造重复增量的乘法花费记为 $\mathcal M(L,q)$，一次性生成 $U$ 的整除花费为 $\mathcal D(L,q)$。在已编码的输入上，主循环与普通回溯合计为 $O(\mathcal D(L,q)+nm[L+\mathcal M(L,q)])$，历史与工作字占 $O(nL)$ 个单元，另计输入和编码费用。槽宽固定在少量单元时，主循环约为 $O(nmL)$。若每步都要解决不同费用的并列，位集合恢复最坏另需 $O(n^2m\lceil(T+1)/b\rceil)$ 时间，临时空间 $O(n\lceil(T+1)/b\rceil)$ 可复用。A2/A3 预存并列顺序的槽额外带 $2n$ 位并向整字节取整，另存逐格档号。A4 避免每步维护宽次键，但保留分数历史，未保证内存更低。位槽并行借助解释器底层长整数循环，没有改变问题的伪多项式性质，也没有给出快于编译 DP 的理论保证。

#### 复算与审计

项目根目录下运行，需安装原第四章依赖。计时环境为 Windows、AMD Ryzen 7 5800H、Python 3.10.0、NumPy 1.26.4、Numba 0.60.0、llvmlite 0.43.0，另用 threadpoolctl 固定线程。绘图只读公开汇总，需要 Matplotlib 和中文字体。

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -m experiments.ch4.solver_study
python -m experiments.ch4.solver_boundary
python -m experiments.ch4.risk_sensitivity
python -m experiments.ch4.risk_heterogeneity
python -m experiments.ch4.solver_diagrams
python -m experiments.ch4.solver_plot
python -m experiments.ch4.risk_sweep_plot
python -m unittest discover -s experiments/ch4 -p "test_*.py"
```

前四条实验命令需要本地原开发生成记录、特征、冻结权重与分配断点。复算入口分别校验 `risk_dev.json`、训练权重指纹和源文件版本。历史 `fresh_v1/local` 中仅取原 600 题权重和开发指纹对应的分配，不读新图题目、答案或结果。E1 的 `--smoke` 只运行小规模自检。E1/E2 在 `natural_v1/local/solver`、E3/E4 在 `natural_v1/local/robust/risk_dev` 下按配置指纹分组缓存，完整运行按实验单元恢复，损坏或协议不符时报错。E1/E2 禁止同名覆盖不同测量。要重新计时，应在隔离的副本里使用空缓存和空的 E1/E2 输出位置，原始记录另存。不同机器的时钟读数不要求逐位复现。

基准提交 `2fdf9ef`。四份汇总内置完整 SHA-256、协议与源文件摘要，指纹前缀依次为 `62caca66a2a9`、`3b740d281770`、`d8b8fcd70175`、`54a7f272145e`。独立复核检查了目标值、并列顺序、资源约束、源标签隔离、配对统计与图表数据。335 项第四章单元测试通过，含穷举小例、极端数值、不可达总额、回退、代价重复、整图抽样和无答案决策检查。

## 相对固定档的双向换档风险与新图验证

[冻结协议](../../outputs/ch4_probe/risk_protocol.json) · [结果与限制](../../outputs/ch4_probe/README.md#相对固定档的双向换档风险与新图验证) · [开发数据摘要](../../outputs/ch4_probe/risk_dev.json) · [独立新图摘要](../../outputs/ch4_probe/risk_fresh.json)

**证据链**　初始代码为 `89b3cd7`。在 `3516f51` 封存候选、原训练和开发证据指纹、各依赖脚本摘要、模型数值指纹、开发选型和新数据清单。新图采集可与开发分析并行，选型完成前只核验生成进度、协议和特征，未给新题打分。原自然测试 300 题只使用盲输入与来源元数据排重，原答题结果不参与任何训练、校准或选择。CharXiv Test 800 未使用。

**数据与生成**　需要已有 natural_v1 本地原料、公开来源缓存、先导盲包、统一提示下的训练与开发标签及特征、robust_replay 断点。原始数据不在 Git。新包根目录为 `outputs/raw/budget/fresh_v1`。已构建者直接运行 `python -m experiments.ch4.fresh_data --verify`。从已有候选池重建时，先运行同模块 `--prepare` 再用 `--download` 取缺少的公开图片。固定 SHA 拒绝替换输入。下列步骤要求原环境和私有证据，公开汇总支持单独绘图。

- GPU 用原实验只读的第三章 `721b651`，Qwen2.5-VL-7B-Instruct，PyTorch 2.14.1+cu130，Transformers 5.27.1，L4。模型清单 SHA-256 为 `e13cccd127544c2053badc529a8b6dc58ddc9815aa831b8735392b50237c76dd`。只传脚本和三份 `upload/fresh/fresh-0N.zip`，每包只含图像与索引、图哈希、题干。沿用表格纯数字、其他短答的 64 词元协议。
- 运行 `python -u -m experiments.ch4.fresh_probe --model Qwen2.5-VL-7B-Instruct --out fresh_v1/run`，按 1、2、3 顺序为每包加上 `--pack fresh_v1/fresh-0N.zip --sha 对应的清单摘要`。按档记断点，每 10 题导出，100 题整包归档。六个路由档首组完整评分与第三层题段均值各自须完全一致。Full 常驻不采集这两个向量。采集 hook 有主机同步，不以这些运行时间评价在线性能。
- 取回三份完整导出到本地 `fresh_v1/run`，逐个比对日志 Export 的长度和 SHA，`local/exports.json` 保存包文件名至 SHA 的映射。盲分配从含参考的本地清单只取白名单元数据，模型只接收决策前特征，档位无权访问评分。所有非事后分配锁定后才关联参考。按批验证等额页数、单题页峰值和视觉驻留峰值。

**复核**　CPU 使用 Python 3.10、NumPy 1.26.4、SciPy 1.15.3、scikit-learn 1.7.2、threadpoolctl，Pillow 版本见冻结文件。历史复建顺序为 `risk_report dev`、`risk_report freeze`，仅在无已冻结协议的工作副本中运行。dev 会重建原训练预测，逐元素核对四个历史对照及十次重排的全部分配。原登记存在后拒绝重新选型，以下命令在有原始私有证据的本机验证一致性。再次运行评分只复核原指纹，不接受不同结果。

```bash
python -m experiments.ch4.risk_report verify
python -m experiments.ch4.risk_report blind
python -m experiments.ch4.risk_report score
python -m experiments.ch4.risk_cost
python -m experiments.ch4.risk_bench --include-blind
python -m experiments.ch4.risk_plot
python -m unittest discover -s experiments/ch4 -p "test_risk*.py"
python -m unittest discover -s experiments/ch4 -p "test_fresh*.py"
python -m unittest discover -s experiments/ch4 -p "test_floor*.py"
```

**决策与对照**　参考档为 j，候选档为 a，二元正确性为 Y。以同题真实配对结果拟合 W（j 错 a 对）和 L（j 对 a 错），包括降档挽回与升档反转。Pair 最大化预测 W−L，Risk 最大化预测 W−2L。后者的真实目标等价于最大化正确题数减去相对固定档受损的题数。先验 F0 仅用训练集四档正确率。RiskPrior、RiskGeo、RiskDir、AccJoint 是开发选型后加入的解释性对照，依次只用平均事件、图长与主色标记、目录，以及同一组特征直接预测各档正确率。其他候选和选择约束见协议。TQRA 为离散适配，见 [risk_reference.py](risk_reference.py)。同图交换仅衡量在相同两档下互换分配的影响。

**工程验证**　[risk_runtime.py](risk_runtime.py) 在已有首组 11 维目录描述、对数视觉长度和 32×32 缩略图主色箱占比的前提下，按一个参考档保留模型状态。无需将训练样本、来源、参考答案或浅层隐藏状态带入分配器。[risk_solver.py](risk_solver.py) 为精确等额求解的备选实现，冻结评估仍用旧 DP。先对每行可行成本取相对下界的超额或相对上界的节余，选择较窄状态轴。把二进制浮点分数通分为整数，每行减常数，按全路径最大分差留出不可达标记和保护位。长整数移位模拟增加页数，按槽比较分数，平分时回溯原前驱页数的首次到达顺序。小于 8 个请求或预计历史槽位超过 8 Mbit 时回退至旧 DP。计时不含描述统计提取、数据传输、组批、模型前向及排队。新图只核对动作，不参与计时或调优。

**可主张的改进**　[Signed Rescue Routing](https://arxiv.org/html/2609.07786) 已研究挽回与反转的分头预测，[Counterfactual Harm](https://arxiv.org/html/2204.12993) 给出相对默认选择的收益与损害，[Consequence-Sensitive Visual Token Compression](https://arxiv.org/html/2608.09176) 讨论共享视觉预算下的外部错误代价，[RAVEL-KV](https://arxiv.org/abs/2611.39925) 关注相对 Full KV 的质量下降风险。本实验将参考换为同一模型在当前资源下可执行的固定档，同时处理释放页数的降档和消耗页数的升档。首词生成前不能观察固定档是否正确，故从同题多档记录学习条件联合事件。严格等额与双峰值约束使用实际页成本。[TQRA](https://arxiv.org/html/2612.12334v1) 仅作思想适配，其 0.4 倍保底在本次校准上不会激活。位槽并行可参考 [SWAR](https://aggregate.org/SWAR/over.html)，本实现需要额外保留历史求解器并列访问次序。以上均不作首创声明。

## 预算分配收益来源与预测器失效诊断

基于 `79073bf` 的训练和开发证据进行 CPU 诊断。使用 Python 3.10、NumPy 1.26.4、scikit-learn 1.7.2、SciPy、threadpoolctl。保留原有 `natural_v1` 本地训练与开发包、统一标签、早期隐藏状态、纯文本、目录评分及 `robust_replay`、`core_replay` 断点。原开发集已反复分析，区间均为探索性。禁止用历史独立测试结果选择新方法。

```bash
python -m experiments.ch4.diagnose_cost
python -m experiments.ch4.diagnose_features
python -m experiments.ch4.diagnose_semantics
python -m experiments.ch4.diagnose_plot
python -m unittest discover -s experiments/ch4 -p "test_diagnose*.py"
```

- [成本与分配](../../outputs/ch4_probe/diagnose_cost.json)的 `panels.S1` 是混合开发 300 题，`S6` 为去表重组 240 题。P1–P9 和幂律对照遵守整批真实总 K 和两项峰值限制，每组 10 个整图布局。P2 仅近似固定页数。等成本、放宽峰值、真实得分单侧上界均为诊断，不能当成可部署的等额效果。F0 并列采用原优化器对浮点值的精确求和。每布局保存带指纹断点。
- [目录与加档](../../outputs/ch4_probe/diagnose_features.json)按原提示绑定首组四头评分，核验页数及回填字节。训练拟合探针，在开发计算 Spearman、按来源控制的相关、升级事件 AUC/AP/Brier 和整图配对区间。M1 档间差只用于排序。旧头部消融保留原提示标识，未混合计分。
- [语义对照](../../outputs/ch4_probe/diagnose_semantics.json)的 S1–S7 为特征编号，H 系列将纯文本换成浅层多模态，场景键为 `mixed` 和 `no_tables`。训练集拟合投影和模型，已知路线直接复用。同图预留一高一低档的诊断与原混合批的分配分别记录。
- [诊断图](../../outputs/ch4_probe/diagnose_mechanism.png)只需脱敏成本汇总、Matplotlib 与中文字体。

## 独立自然问答正式验证

使用 [natural_v1](../../outputs/ch4_probe/natural_v1.json) 原始划分。训练 600 题，开发 300 题，独立测试 180 图、300 题。沿用本地 Python 3.10、NumPy 1.26.4、scikit-learn 1.7.2 环境，单线程复算。[冻结协议](../../outputs/ch4_probe/final_protocol.json) 和 [脱敏结果](../../outputs/ch4_probe/final_budget.json) 可公开，原图、参考与逐题记录仅保存在本地。复画八图只需两个公开汇总 `final_budget.json`、`core_budget.json`、Matplotlib 和中文字体。

```bash
python -m experiments.ch4.final_plot
python -m unittest discover -s experiments/ch4 -p "test_final*.py"
```

**私有数据复核**　`final_lock` 从原训练证据恢复权重并对照已发布的开发预测。它拒绝覆盖不同的权重或注册记录。冻结后用 `final_audit.run()` 检查全部 12 个输入包与本地参考，按文件、解码像素、灰度缩略图、来源图、文档、表格和题目检查重复。所有留出请求进入评测。CharXiv 未参与。

**生成**　运行时只提供三份无答案输入包、固定代码和 Qwen2.5-VL-7B-Instruct。第三章取自 `721b651`，第四章原有依赖取自 `79073bf`。模型 revision 及五个分片的 SHA-256 见结果文件的 `evidence.model`。在隔离的 GPU 目录使用 `python -m experiments.ch4.final_probe --model Qwen2.5-VL-7B-Instruct --out run`，为每个包追加一对 `--pack holdout-0N.zip --sha SHA256`，按 1 至 3 的顺序传入清单摘要。每档保存进度，逐题原子发布，每十题及每百题导出。六个路由档首组选页前的四头完整评分必须逐元素相同。Full 常驻和全页回填分别生成。

**复算**　原机私有目录为 `outputs/raw/budget/natural_v1/local/formal/`。需要原始 `audit.json`、`weights.json`、`weights.npz`、三份百题导出和含全部导出摘要的 `generation-3.log`。导入器校验原始文件、七档记录、预选特征和成本。以下命令复核正式记录，不会在更换语料或环境后覆盖旧结果。

```bash
python -m experiments.ch4.final_collect holdout-01.zip --log generation-3.log
python -m experiments.ch4.final_collect holdout-02.zip --log generation-3.log
python -m experiments.ch4.final_collect holdout-03.zip --log generation-3.log
python -m experiments.ch4.final_report seal
python -m experiments.ch4.final_report score
```

`seal` 从本地元数据提取来源和任务，模型不使用参考答案、生成文本或实际得分。M1 只用 11 维首组目录，F3 的来源标签仅作诊断。每批按实际页数和两项峰值限制重放，封存全部非 Oracle 预测、批次、分配及均匀随机边际。允许余量的随机组为每种剩余量附加唯一四进制表示，使每个可行分配等权。`score` 复核盲锁后计算七档完整得分向量和 Oracle，再以整图和整批分别做配对统计。评分和图表均不参与路由。

`panels.S1` 为全体混合，`S6` 为去表格重新组批。`exact` 要求总 K 相等，`slack` 只要求不超总 K。两者均执行固定档单请求页数与视觉驻留峰值上限。主判据只读 `panels.S1.20.exact.decision`。统计以固定分配为条件，十次布局复用同一批题。每种子准确率、任务拆分、错误降档和可换档空间详见面板。求解时间的单位为毫秒每批，不含模型执行、组批和文件读写。

## 核心机制与基线验证

从 `82433ff` 的[混合请求回放](#混合请求鲁棒性验证)继续。只在原训练 600 题与开发 300 题上运行。复算需上轮本地训练输入、标签、预测和 `robust_replay` 断点，以及随仓库发布的两个上轮汇总。沿用原 Python 环境，不需要 GPU。只复画六张图可直接运行第四条命令，使用公开的 `core_budget.json`、`robust_budget.json` 和中文字体。

```bash
python -m experiments.ch4.core_replay
python -m experiments.ch4.core_bench
python -m experiments.ch4.core_report
python -m experiments.ch4.core_plot
python -m unittest experiments.ch4.test_core_models experiments.ch4.test_core_alloc
```

1. `core_models` 核对统一纯数字提示、训练与开发的图像、像素及文档隔离，复现 F0、F1、F4 的全部预测。来源只作诊断。C4 用训练熵四分位，C5 用训练四档累计质量的合并中位数，两者都是本地规则。C6 多分类保留四档全错类，累加前四类的后验概率。F8 在开发面板内移动完整目录行，逐行模型等价于移动该行的四档输出。全局和同来源按图长排序每十题一组的条件置换均不改变答题记录或预算。S6 只在评估时去掉表格。
2. `core_replay` 读取同一布局和原始求解顺序，按配置摘要保存预测、计划及 120 个布局断点。A3/A4 支持非相邻升级，A5 搜索页价，严格等额时按优先级和后缀可达性修复。附加的不等式组允许留余量，`core_slack` 对 A6/A7 使用同一上限重新优化。计时和内存抽测分开运行。汇总时会自动补齐缺少的基准测量。重复命令复用通过校验的断点。计时与内存因机器和负载而异。
3. [脱敏指标](../../outputs/ch4_probe/core_budget.json)的 `panels` 对应 F、C 系列，`sizes` 为 A 系列，`benchmark.ms` 按批大小、预算、方法索引。每个方法的 `predicted` 均按同一 M1 计算，`correct` 为实际得分。误降、按来源和任务的准确率、每档分布、单调性和同图交换见 `methods`。四档全错属于单调组。准确率和利用率为比例，比较为百分点。主要条件为 S1、约 20 题、20% 严格等额，五项比较各报按图和按批配对 95% 及 Bonferroni 99% 区间。
4. C4 仅借鉴 [ET-Prune 的熵信号](https://arxiv.org/html/2608.01979)，C5 为累计质量启发式，C6 与 [QPriv-VL](https://arxiv.org/html/2609.15671) 的删除率扫描方向不同。[VIP-Router](https://arxiv.org/html/2609.10346)、[QTSplus](https://arxiv.org/html/2511.11910) 与 [ATP-LLaVA](https://arxiv.org/html/2412.00447) 分别研究剪枝策略选择、长视频保留率与分层阈值。本地实验没有复现这些方法的完整剪枝路径。

## 混合请求鲁棒性验证

基于 `fc13223` 的[统一输出协议](#统一输出协议下的11维目录预算验证)做本地 CPU 回放。需要原机训练与开发标签、盲包引用、特征、`unified_routes.npz` 和原始版本的 [unified_budget.json](../../outputs/ch4_probe/unified_budget.json)。独立分区和 CharXiv Test 不参与。仅复现图形需脱敏汇总、绘图库及中文字体。验证环境为 Python 3.10、NumPy 1.26.4、scikit-learn 1.7.2、SciPy、threadpoolctl 和 Matplotlib。

```bash
python -m experiments.ch4.robust_replay --workers 5
python -m experiments.ch4.robust_report
python -m experiments.ch4.robust_plot
python -m unittest experiments.ch4.test_robust_replay experiments.ch4.test_robust_features experiments.ch4.test_robust_mechanism
```

1. 回放逐项校验上轮预测、真实评分和成本指纹。56 个配置各用 10 个固定种子，原图整组无放回，同批共享实际总 K、单题 K 上限和视觉驻留上限。每个 K 的原始回填记录核为 212,992 字节。四个真实档位之外只生成目标成本。按两项上限过滤，用位集求最近可达总额，等距取低，之后再做多重选择背包。随机基线取所有等额可行分配的均匀期望。
2. 断点保存在 `outputs/raw/budget/natural_v1/local/robust/<配置摘要>/`。同一命令校验并复用每个种子，输入或校验值变化时拒绝混用。汇总自动运行机制分析、特征扰动和单进程计时。主结果直接读封存分数。仅为解释及计时按原训练集复原系数，M1、M3 必须逐元素复现原分数。计时依赖本机及负载，会影响新运行的完整汇总指纹。
3. [脱敏结果](../../outputs/ch4_probe/robust_budget.json)中 `sizes`、`scenes`、`budgets` 分别按批大小、构成和总预算索引。`local` 按目标点限制双峰，`wide` 在同批所有资源点使用 50% 双峰。`composition` 对比 M1 相对固定档的增益变化，S2–S4 对同为 60 题的均衡子集，S8_wide 对 `budgets.wide`，其余对 S1。`mechanism` 列出分任务、图长及同图交换结果。`features`、`timings`、`evidence` 分别保存相关性和置换、求解成本、断点摘要。准确率用比例，比较差用百分点，节省率用百分数。
4. 主比较为约 20 题混合批的 20% 等额 M1 对固定档、图长和先验。按来源重采样原图，保留每张图在所有布局中的出现记录。批次区间混合十次布局内部的整批重采样，不将重排当作新数据。其余分析为探索性。[批大小和任务构成](../../outputs/ch4_probe/robust_batches.png) · [资源曲线](../../outputs/ch4_probe/robust_resources.png)

## 五来源自然问答集

2026-12-18 建成 `natural_v1`，720 图、1,200 题，全部来自五个公开数据源的训练部分。每个来源贡献训练 120 题、验证 60 题和独立留出 60 题。训练和开发分区已完成七档问答，独立留出分区尚未评估。[分片大小、校验值和分层计数](../../outputs/ch4_probe/natural_v1.json)可用于复核本机产物。图片、题干及答案均保留在 Git 忽略的 `outputs/raw/budget/natural_v1/`。

- VQA v2 取同图场景题与计数或读字题，TextVQA 取同图两个文字问题。两者均要求 10 个原标注中至少 8 个完全一致。保留全部人类答案。只按所需 ZIP 成员下载 TextVQA 图片。
- ChartQA 取人工训练原题。题型来自题干关键词，只用来描述构成。DocVQA 固定取公开训练集第 0 和 18 两个分片，每个 UCSF 文档选择一页两题，保留多个可接受答案。TabMWP 取一表一题的自由回答子集，查表和计算各半，用单元格数值核验官方答案。
- 按来源图号、原文档或无序表格内容分组。全局排除旧 222 图与新图之间、各分区之间的重复文件、解码 RGB、近似相同的缩略图和规范化题干。缩略图为 64×64 灰度图，平均绝对差不超过 0.25 时剔除。此检查不能保证语义或问句模板均不重合。未使用 CharXiv Test 800。

**复建与核验**　从仓库根目录运行，保留旧 32、150、40 图对应的盲包、清单和本地参考答案以作排除。使用 Python 3.10、NumPy、Pillow、requests 及 pyarrow。候选构建支持已有缓存，回读校验不联网。

```bash
python -m experiments.ch4.natural_scene
python -m experiments.ch4.natural_text
python -m experiments.ch4.natural_doc
python -m experiments.ch4.natural_table
python -m experiments.ch4.natural_dataset
python -m experiments.ch4.natural_dataset --verify
python -m experiments.ch4.natural_preview
python -m unittest experiments.ch4.test_natural_dataset
```

本地 `index.html` 只展示训练集。各分区的本地 `local/*.jsonl` 包含原始题号、分组、参考答案和 `uid`。推理只传所需的 `upload/<split>/*.zip`，优先取 `train-01.zip`。每包 100 题、60 图，仅含图片与 `inputs.json`。问题索引在包内从零开始。用分片 SHA-256 和包内索引联结结果，每个分片单独保存断点。决策时禁用来源、题序、题型、每图题数及其他请求的参考信息。保留旧实验的固定输入校验，新分片使用 `natural_pack.read_shard` 读取。

```bash
# 在上传端或 Colab 接收端使用同一条校验命令，只需 Python 标准库
python experiments/ch4/natural_pack.py outputs/raw/budget/natural_v1/upload/train/train-01.zip --sha ed6c42e05ed43dc983530c934537144c805bc2cb14efe24308e50d6bdd35aab1
```

### 统一输出协议下的11维目录预算验证

本轮复用下节的自然问答断点与表格数字提示结果。训练 600 题、开发 300 题。只有 TabMWP 改为仅输出最终数字，其余四个来源使用原短答提示，统一 64 词元上限和原主评分。两套原始结果按题、档位、提示及 SHA-256 绑定。只读取 train 和 dev，独立 300 题及 CharXiv Test 800 未使用。新数字回答不与旧提示特征配对。

**GPU 补提**　使用原 L4 和相同的 7B 权重、环境及第三章提交 `721b651`。工作目录应保留 `jobs.json`、九个无答案分片、数字提示的 `limits/run/<分片>/*.json` 与 `Qwen2.5-VL-7B-Instruct`。每题在 R20 与全页各做一次首词回放，校验首轮历史、第二轮首词、K 以及两档首组目录和浅层特征逐项一致。断点绑定数字回答摘要、提取脚本和特征内容。仅重放 180 道表格题。命令可重复运行，支持 `--keys train-01` 等分片选择。

```bash
# 在原 GPU 工作目录运行，逐题写入 NPZ，逐包生成 unified/<分片>.zip 并打印摘要
PYTHONPATH=src HF_HUB_OFFLINE=1 python -m experiments.ch4.unified_capture run

# 本机逐包校验。以首包为例，ZIP 也可用 .zip.b64，摘要始终取 ZIP 字节
python -m experiments.ch4.unified_capture collect train-01 unified/train-01.zip --sha <ZIP_SHA256>

# 本机收齐 train-01 至 train-06 与 dev-01 至 dev-03 后执行
python -m experiments.ch4.unified_budget
python -m experiments.ch4.unified_plot
python -m unittest discover -s experiments/ch4 -p "test_unified*.py"
```

**CPU 回放**　复用下节的本地依赖。四候选档按 8.3%、20%、30%、50% 排列。逻辑回归 C=0.2，目录保留全部 11 维，浅层只保留训练集拟合的前 6 个主成分。B7、B9 分别用图长、浅层预测各档正确率，B8 用训练均值。M1 用目录预测各档正确率，M2、M3 分别用目录预测错转对和净收益，M4 融合浅层与目录预测错转对。直接目标沿用下节的三个预算差值。按档预测值及两布局选档在读入开发评分前封存到本机 `local/unified_routes.npz`，重跑须一致。汇总仅保留统计量和校验摘要。

混合批次与原批内各来源独立等额分配均精确匹配总 K，沿用固定档在原批内的峰值页数和视觉驻留上限。B6 为均匀可行分配的精确期望。原始 15 批用五种子处理最优解平局，整图与整批配对重采样各 5,000 次。另在 `rebatch` 中按完整图片重排五次，重新计算各批约束。`attribution` 单列事后按两种输出格式计算训练先验的对照，以及 M1 在各来源的页数流向。开发集已用于探索，不作独立泛化或推理加速证明。[汇总与复核数据](../../outputs/ch4_probe/unified_budget.json) · [配对区间与资源曲线](../../outputs/ch4_probe/unified_budget.png)

### 共享目录特征与预算预测目标

沿用下节的自然问答 600 题训练和 300 题开发断点、盲包、本机参考及 `local/ablation_formatted.npz`。全部训练和分配在本地 CPU 运行，Python 3.10、NumPy 1.26.4、scikit-learn 1.7.2。开发集已经用于选型。独立 300 题与 CharXiv Test 800 均不使用。

```bash
python -m experiments.ch4.directory_experiment 1
python -m experiments.ch4.directory_experiment 2
python -m experiments.ch4.directory_plot
python -m unittest discover -s experiments/ch4 -p "test_directory*.py"
```

**第一阶段**　验证旧标签、900 对原始记录与特征、图像和文档划分。仅从首次决策前的首组四个 KV 头构造特征。D1 和 D2 分别保留头均值的 6 和 11 个主成分，D3 加入头间标准差，D4 逐头拼接，D5 在 D4 上加六对头的选页 Jaccard。参考 K 按图像几何取候选 20%，同分按页号升序。标准化与主成分变换仅拟合训练集，D2 至 D5 保留完整维度。先跑含先验在内的 18 个正确率配置，主要比较 20% 下 D5 与 D2、固定档、D4，以及浅层加 D5 与 D5。检查旧预测、规则与分配一致性。

**第二阶段**　只在 D2、D5 上各加错转对、净收益、单位新增回填 MiB 的净收益。主比较是 D5 净收益对 D5 正确率。针对 8.3%→20%、20%→30%、20%→50% 直接拟合，以 20% 为零点。二元与三类逻辑回归 C=0.2，单位成本岭回归 α=5，乘回已知增量 MiB 再优化。各题四档结果均保留，含由对变错。错转对目标只拟合正向事件。第二阶段重新核对第一阶段选档，在 `rescue_controls` 中另做同一错转对目标的五个输入对照，事后诊断单列。

每批精确等总 K，固定档决定单题峰值 K 和含目录视觉驻留上限。`mixed` 允许跨来源分配，`within_source` 还固定各来源在原批内的总 K，`regrouped` 按来源重组并另算每批上限。`allocation_space` 用所有可行分配的边际概率检查可换档题数。同图双问单独按每对一次 20% 和一次 50% 分配。报告五种子均值及按来源分层整图、整批配对重采样各 5,000 次的区间。缓存保存在本机 `local/head_*.npz`，重复执行校验输入与预测摘要。第二阶段合并发布[汇总](../../outputs/ch4_probe/directory_heads.json)、[对照图](../../outputs/ch4_probe/directory_heads.png)和[成本曲线](../../outputs/ch4_probe/directory_heads_pareto.png)。

**表格协议复核**　先在本机准备任务文件。所有旧截断都在 TabMWP，覆盖训练 120 表与开发 60 表。GPU 使用原 L4 环境、原模型和第三章代码版本，依赖与下节相同。仅需九个训练与开发盲包、第四章脚本及任务索引，无需答案。每档原子写入，重启同一命令可续算。用 `--keys train-01` 等限定分片，用 `--start`、`--stop` 指定分片内表格序号的左闭右开区间。

```bash
# 本机。生成 outputs/raw/budget/natural_v1/limits/jobs.json 并打印 SHA-256
python -m experiments.ch4.directory_limits prepare
# L4。jobs.json 和九个 zip 放在工作目录，模型目录名与原版一致
PYTHONPATH=src python -m experiments.ch4.directory_limits run --jobs jobs.json --sha cbddabe7f224ad8dff82d57a14945abddf678d2a1e2cf306b6641b31012f82f7 --packs . --model Qwen2.5-VL-7B-Instruct --out limits/run
# 各包单独导出 ZIP，根目录仅含 20 个原名 JSON。以首包为例，传回后用实际导出 SHA-256 校验
python -m experiments.ch4.directory_limits collect train-01 limits-train-01.zip --sha <ZIP_SHA256>
# 本机收齐 train-01 至 train-06、dev-01 至 dev-03 后运行
python -m experiments.ch4.directory_limits_report
python -m experiments.ch4.directory_plot --limits
```

原短答提示复用已结束轨迹，重算 162 条截断并比对前 64 个词元。数字提示单独重跑 180×7 档。读取真实贪心前缀核算 64、128、256，按相同提示及上限做预算对照。原提示下仅用同一上限的 600 / 300 题标签重训和评价 D2。另在 `endpoint_128` 事后检查自动识别的首尾一致补分对两个目标的影响，不验证中间推理，不替换主评分。新提示的结果只比较表格固定档。详见[评分汇总](../../outputs/ch4_probe/directory_limits.json)和[诊断图](../../outputs/ch4_probe/directory_limits.png)。

### 自然问答标签与预算消融

2026-12-18，沿用下节的七档 GPU 协议和首批断点。仅上传没有答案的训练、验证分片。训练 6 包共 600 题，开发验证 3 包共 300 题。每包单独传入 `natural_probe`，使用 [清单](../../outputs/ch4_probe/natural_v1.json) 中该包的 SHA-256，输出目录为 `run/<分片名>`。第三章代码取自提交 `721b651`，生成端第四章文件取自 `00f488b`。整包取回可直接放入本地数据目录。分段取回时，ZIP 根目录仅含区间内的 JSON 和 NPZ，文件名使用左闭右开区间，例如 `train-02_0_25.zip`。运行 `python -m experiments.ch4.natural_collect <导出文件> --sha <导出文件摘要>` 可防止覆盖不同结果，支持同名加 `.b64` 后缀。

**标签**　保留严格整答和格式复核两套七维得分。新规则在训练分片 1、2 上开发。TabMWP 接受明确数值及题目标注的单位。追加解释需首行数值和末句结论一致，排除不同金额、含糊语气和未确认的演算。允许重复题干中的年份和频数条件。DocVQA 只额外容许完整英文月日年日期中的日后逗号。空答和截断均为错。首行分数只作诊断。模型只学习前四档正确概率，保留加档后答错的情况。

**消融**　按图和来源分组，五种子各自嵌套抽取 100、200、400、600 题，每个来源等量。语义分别取独立文本前向或首组路由前的带图状态。目录取首组 11 项统计。PCA 仅拟合本次训练子集。主配置每类特征 6 维，600 题固定后单独改变语义维数（2、6、12、32、64）或目录维数（1、3、6、11）。同时比较纯语义 12 维和融合 6+6 维。规模与维数用逻辑回归，各模态的 600 题主配置加测两层 MLP 和梯度提升树。

**判定**　固定 20% 为主，比较浅层语义与固定档、浅层加目录与浅层语义。30% 和其余配置为探索。每批总 K 完全相同，峰值 K 与含目录视觉 KV 上限均取固定档。按来源分层、整图配对重采样 5,000 次。区间基于锁定分配，未校正多重比较。分别用严格和复核标签拟合，锁定两份分配后才读取验证参考答案，交叉判分。独立留出 300 题及 CharXiv Test 800 不参与。

```bash
# 工作目录为仓库根目录。Python 3.10，NumPy 1.26.4，scikit-learn 1.7.2
python -m experiments.ch4.natural_format
python -m experiments.ch4.natural_experiment lock
python -m experiments.ch4.natural_experiment score
python -m experiments.ch4.natural_ablation_plot
```

第一步仅读训练包。第二步还需验证包的无答案输入与 GPU 断点，分配及模型输出概率在本地 `local/ablation_*.npz` 封存。第三步重算并校验封存内容。计时只测 CPU 单请求投影及预测，未含模型特征提取和批量求解。

**评分敏感性**　[训练标签与统计](../../outputs/ch4_probe/natural_format_01-02-03-04-05-06.json)中 `strict` 为整答判分，`formatted` 为提交 `d61a5fd` 固定的主评分。六包完成后按训练集漏判增加 `extended`。后者补充常用千克单位、明确货币金额、百磅单价和由极值与减法同时确认的极差，保留主评分不变。三套标签分别拟合，三套预测分别在三种验证口径下判分。主表固定使用 `formatted` 训练和判分，其余八格用于检验评分依赖。图中的 Pareto 前沿只考虑标出的可实施候选，不含事后最优和 Full 常驻。

**验证判分前的选档摘要**　用 `31d3c17` 训练，每个口径 61 种配置 × 5 个种子，开发集 300 题。下列内容摘要绑定特征、训练标签、子集、预测概率、四档页数和两个资源点的分配。

| 训练口径 | 封存摘要 |
|---|---|
| 主评分 | `71072d59c7f059cee7d9f20b2fc17440b2ce5aa9c3a20b6c0e19ff7d549b5910` |
| 整答严格分 | `851e6e6a6045b3de07862a04cb7b8535aa6f3808bed6eb2d2495baacc0623c12` |
| 补充复核 | `f9970bfaf58f5a547ef85d443301f6e1ae20ffcba285b7579738dd27a6ccd9f5` |

### 自然问答首批七档验证

只使用训练分片 `train-01` 的 60 图、100 题。真实 GPU 端跑七档，每档独立重建相同会话，第二轮贪心短答最多 64 词元，测量顺序按输入包摘要和题号打乱。预热和重放不计入正式耗时。另用 20% 和全页各重放一次，要求首词可复现，浅层特征及首组目录分数逐元素一致。纯文本均值来自独立文本前向，在线部署需额外计费。每题完成后写入 JSON，特征单独写 NPZ 并绑定原始结果摘要。按相同参数重跑可断点续算。

1. 仅复用旧 300 题拟合的逻辑回归头。每 20 题设一个分界，遇同图双问后移一题。主检验按批匹配固定 20% 的总 K，限制最大 K 及含目录视觉 KV 最大驻留量。30% 为补充点。候选为 8.3%、20%、30%、50%。对照包括固定档、等额随机期望、调整至等额的题干规则、仅图长、纯文本、浅层语义、仅目录、两种融合和事后最优。五种子只用于同分时的选择。
2. 另测上轮多项关键词规则，默认 50%、触发时全页回填。学习策略分别用旧头预测全页相对 50% 增益超过 5 个百分点才全页回填。此阈值仅供探索。各策略总成本不同，逐项报告相对全页与常驻的得失，不能据此主张质量等效。
3. 固定选档后在本机核对参考答案。严格匹配完整回答，大小写、空白和句末句号规范化，截断、空答为错。VQA 与 TextVQA 采用众数，DocVQA 接受原始备选，数值型按数值等值，表格货币题允许前置美元符号。共识、文档 ANLS 和图表 5% 容差为本地敏感性分析。按来源分层以图重采样 5,000 次，区间以已锁分配为条件。只把四个双问来源纳入同图分析。结果用于训练集诊断。

```bash
# GPU 使用第三章版本 721b651，沿用旧 7B 权重版本和标准档配置。只需无答案分片。
export PYTHONPATH=src PYTORCH_ALLOC_CONF=expandable_segments:True
python -u -m experiments.ch4.natural_probe --pack train-01.zip --model ./Qwen2.5-VL-7B-Instruct --out run/train-01 --sha ed6c42e05ed43dc983530c934537144c805bc2cb14efe24308e50d6bdd35aab1

# 本地取回 run/train-01 到 outputs/raw/budget/natural_v1/run/train-01 后，按以下顺序执行
python -m experiments.ch4.natural_policy lock
python -m experiments.ch4.natural_score --shards 1
python -m experiments.ch4.natural_policy score
python -m experiments.ch4.natural_plot
```

**首批判分前记录**　分批题数为 21、19、20、21、19。100 份 JSON 和 100 份 NPZ 联合摘要为 `ceaaa1e85ca8a72af280b9e3be8170b9019aec1dde07f3fe4becc4d87fee9654`。四档等额分配与半量或全页回退的选档内容摘要为 `2d61302995dfe49b8744e87db54db0bd03047442c7d9d708bd4a7e9bd561c0c4`。

**判分后的补充诊断**　首批报告的 `post_hoc_table_first_line` 只将 TabMWP 数值题改为取首个非空行匹配，所有截断仍判错。仅检查完整回答评分对追加解释的敏感性。后文可能与首行矛盾，正式得分、预测器选档和主比较仍用整答结果。[查看分来源结果](../../outputs/ch4_probe/natural_train_01.json) · [资源约束下的策略回放](../../outputs/ch4_probe/natural_policy_01.json)

## 同图等成本分配和高预算回退

2026-12-17 的跟进实验使用 7B 的同一环境和问题后缀，保留原有 30 题和 270 题结果。事先设定以下检验。

- 原 135 图只作探索性诊断。在每张图上恰好分配一个低档和一个高档，预算与峰值完全相等，交换两题选档时图长固定。题干长度取字符数。多项抄写规则仅使用数量、复数、顺序与分隔符等英文提示，具体正则见 `pair_audit.py`。不使用人工题型、来源或答案。
- 重新用旧 300 题拟合各档逻辑回归头，C=0.2，每块语义和目录特征各取训练集 PCA 6 维，保持原 11 个目录描述量的定义。主实验 20%、50%、全页回填的参数内容摘要为 `41a9343cf553d922c967ee67cae7b5e321af9fbd47249aead2462c02c07d3e43`。用两档预测正确概率之差选出更值得升档的题，差值打平时各计一半。高档不保证比低档好。
- 新 40 图均为另取的 TabMWP 训练表。5 种格式各 8 张，每种格式将单字段题是否排第一、字符和词数是否比多字段题多两项交叉，每格 2 张。合计 80 题。20% 和 50% 一图各用一次是主资源点。浅层逻辑回归和随机、明确多项抄写规则分别比较，以图为单位双侧符号翻转检验，两个 p 做 Holm 校正。仅当相对双方都为正且校正后都小于 0.05，才认为有额外收益。按格式分层，图像配对 bootstrap 5,000 次。单项和多项为派生模板问题，结论不推广到自然语言全场景。
- 同时比较 50% 与全页回填、20% 与全页回填。75% 无旧训练标签，仅按固定档报告。Full 常驻不参与回填分配。在旧数据分析后、新题判分前另增 8.3% 和 30% 补充对照，用于检验低预算下优先单字段的方向是否成立。此项为次要验证，不替换主检验。明确抄写提示词对应高档的方向和反方向同时保留。

**复算顺序**　复用下节的 Python 环境及原始 300 份 JSON、NPZ 和 7B 汇总。数据在本机 `outputs/raw/budget/pairs/` 下。封存时只读预测输入、实测几何和完整性字段。GPU 无需参考答案或模型训练标签。预先固定的补充两档参数摘要为 `b7fbf3a7b3360d0c5e81e13b1a6f1abed9927a0d9da7d4ccab3556982cefa8c0`。备份原始 JSON 和 NPZ 字节，脚本与上游输入签名变化会触发校验错误。

```bash
# 本地，准备输入并锁定原300题上拟合的权重
python -m experiments.ch4.pair_tables
python -m experiments.ch4.pair_fit train

# GPU 复用 7B 环境，仅传新盲包及采集脚本。文件夹与旧批次分离。
export PYTHONPATH=src PYTORCH_ALLOC_CONF=expandable_segments:True
SHA=fc71989bc39b784927499feb898b7f9cdce192ad702453d665be0bb76941b6fd
python -u -m experiments.ch4.pair_probe --pack pairs/inputs.zip --model ./Qwen2.5-VL-7B-Instruct --out pairs/run --sha "$SHA"
python -u -m experiments.ch4.pair_low --pack pairs/inputs.zip --model ./Qwen2.5-VL-7B-Instruct --base pairs/run --out pairs/low --sha "$SHA"

# 本地，取回 pairs/run 和 pairs/low。先封存选档，最后加入参考答案并制图。
python -m experiments.ch4.pair_fit lock
python -m experiments.ch4.pair_fit score
```

**判分前的封存记录**　代码 `561cbf2`，40 张新表的四组同图选档、模型输出及输入的内容摘要为 `fe84f30176d4a430ad66a4ad69b7acb42dff37a7a79aa90b3909db70fa138e68`。在 8.3% / 30%、20% / 50%、50% / 全页回填和 20% / 全页回填四个资源点下，浅层逻辑回归把高档分给多项抄写题的次数分别为 0、33、40、40。每组 40 对，尚未关联参考答案。这些次数只表示选择倾向。

## 7B 独立留图验证

2026-12-17 在后 270 题判分前固定以下协议。主问题是相同的深层非锚点总页数与单题页数上限下，浅层图文语义能否比固定档和等额调整后的题干规则多答对题。用下节前 30 题的四列得分训练，000–029 只作开发，030–299 只评估。按原盲包连续分 9 批，每批 15 图 30 题，ChartQA、VQA v2、TabMWP 派生题各 5 图。使用公开训练集的留出图片，题型模板可复用，不占用 CharXiv Test 800。

1. 7B 六路沿用下节设置。主模型为浅层问题位置均值、逐行 L2 归一、开发集 PCA 6 维和四个独立逻辑回归头（C=0.2）。输入对照为仅图长、仅题干、仅首组目录、题干加目录、浅层加目录。三种模型和五个种子沿用先导设置，所有投影和预测头只在开发集上拟合。另报完全不读输入的开发集各档正确率先验。题型和来源不作为模型输入。
2. 以固定 20% 为主，30% 复核。每批以对应固定档的实际总页数和最大单题页数为约束。题干规则按最小档位绝对偏移调至相同成本，原规则另列。各法用同一种子打乱批内顺序解开并列。随机取全部等额可行解的均匀期望。仅事后上界可读取留出得分，分严格等额与允许少用两种。再对每个来源单独锁定批内总量，保持同一个批峰值，另测同图交换选档。
3. 判分前封存各题概率和策略选档。主指标为严格整答匹配，截断计错。保留完整得分向量。报告每来源、任务、成本、截断、误降档和配对差异。五个种子先逐题平均，按整批配对 bootstrap 5,000 次，并枚举 512 种批次符号翻转。另给按来源分层的图像配对区间。9 批推断能力有限，固定 20% 和等额题干规则两个主对照采用 Holm 校正，其他比较只作诊断。
4. 若主模型对两个主对照均为正、两项校正后双侧 p 均小于 0.05，且限制来源内调配后相对固定 20% 仍为正，再推进更大规模训练与在线验证。否则保留探索结果，先分析误差来源。不得按本轮最高分重新指定主模型。仅实测六档物理路径。离线策略的重放延迟不含在线分配开销，不能证明加速。

补充曲线采用每批固定 50% 的单题最大 K 作为共同峰值，以四档总额及相邻两档的中点组成七个横坐标。曲线中的 20% 和 30% 允许比主比较更高的单题峰值，分开解读。另算 8.3%→30%、20%→50% 的收益排序和同图两题的一致率。每题首次回答是否为 No、表格连续抄写的整答匹配单列诊断。符号翻转的条件推断依赖批次独立、零假设下批差符号可交换。种子间共享生成记录，逻辑回归概率相同，重排主要影响并列解。

```bash
# GPU 上继承下节的环境和同一份 inputs.zip。保留旧断点，两步均可重启。
python -u -m experiments.ch4.instruct_probe --pack inputs.zip --model ./Qwen2.5-VL-7B-Instruct --out instruct7b --start 30 --stop 300
python -u -m experiments.ch4.instruct_features --pack inputs.zip --model ./Qwen2.5-VL-7B-Instruct --out instruct7b --start 30 --stop 300

# 本地。train 只读取前 30 题和已提交的开发结果，后两步在所有文件取回后执行。
python -m experiments.ch4.instruct_lock train
python -m experiments.ch4.instruct_lock lock
python -m experiments.ch4.instruct_lock score
```

本机按下文 Python 3.10 的分析环境复算。开发参数内容摘要为 `80a0ea38bb13c88bfd32fd18d76c55fcd7264b75d484083802b0d14801a81c59`。本地 `expansion/development7b.npz` 保存投影、回归和 MLP 参数、树的数值状态指纹。每次重建模型都核对一致性。`decisions7b.npz` 保存标签合并前的预测概率、选档和输入摘要。若存在不同内容则停止，版本和线性代数库变化可能导致字节差异。生成文件中仅图长、题干向量、首组目录统计与浅层向量可进入预测，实际 K 作为约束。来源由图片文件映射，评分时才关联留出参考答案。CPU 计时取单线程 50 次单请求投影与预测的中位数和 95 分位数，不含主干、特征构造、传输和求解。

2026-12-17 在提交 `b3554f2` 上完成全部双档回放，在调用 `score` 前封存 030–299 的预测与决策。内容摘要为 `25d8d59d0804b26a251ffb6f9eadbced8d7a9039f162d0054512b275bc4a854b`，含九批、等额及来源内对照与七点曲线的决策。各批 20% 总额依次为 468、502、562、562、536、564、520、488、546 页，30% 总额依次为 700、752、840、834、802、844、776、734、808 页。

**判分后的补充测速**　按单题独立地最大化 p − λK。价格和峰值只用前 30 题校准。线上主路径在深层首次路由前从问题位置状态预测，控制路径直接预置同一档。每批前六题，共 54 对，随机平衡先后。两条路径都实测，原六路同档记录用于校验。另用 270 题的冻结数据离线回放这一单请求策略，实际页数另列。单请求不保证整批等额。

```bash
# 本地，核验原始封存并合并线性参数，导出 online7b.npz
python -m experiments.ch4.instruct_online_fit
# GPU 使用同一份盲包和 7B 环境，参数包不含题目或参考答案
python -u -m experiments.ch4.instruct_online --pack inputs.zip --model ./Qwen2.5-VL-7B-Instruct --out online7b --head online7b.npz
# 将 online7b/ 取回本机 expansion/ 下，追加到原有 270 题报告
python -m experiments.ch4.instruct_online_report
```

## 第三章 7B 模型的短答复核

Thinking 扩样在 000–014 完成后暂停，300 份特征保留。7B 另取下文新题包的前 30 题，15 张图、三个来源各 5 张。两条路径的主干、生成、特征和标签不同，不合并准确率。只读复用第三章提交 `721b651` 的会话引擎、空间分页与标准档配置。本次 NVIDIA L4 用 PyTorch 2.14.1+cu130、Transformers 5.27.1、Qwen/Qwen2.5-VL-7B-Instruct 版本 `cc594898137f460bfe9f0759e9844b3ce807cfb5`。

```bash
# GPU 端，inputs.zip 是 expansion/inputs.zip。每题的两步结果分别原子写入 json 和 npz。
export PYTHONPATH=src PYTORCH_ALLOC_CONF=expandable_segments:True
python -u -m experiments.ch4.instruct_probe --pack inputs.zip --model ./Qwen2.5-VL-7B-Instruct --out instruct7b
python -u -m experiments.ch4.instruct_features --pack inputs.zip --model ./Qwen2.5-VL-7B-Instruct --out instruct7b
# 把整个 instruct7b 目录取回本机 outputs/raw/budget/expansion/ 下。
python -m experiments.ch4.instruct_report
```

- 每题六次独立会话，按种子 42 加题号打乱次序。首轮带图、只生成一个词元，所有货架方法都用标准档。第二轮开始再切换容量，真实卸载和回填，贪心短答上限 64 词元。图像处理范围为 128–1024 个 28 × 28 像素单位。每头 K 按第三章原生四舍五入与锚点校正规则，从实际路由状态读取并复核。F 全量常驻，all_pages 用同一货架路径回填全页。两者均不进入学习标签。
- 四个预算的首词由第二轮路由后的预填充产生。另做首词回放，取完整浅层之后第 3 层输入归一化的问题位置均值，以及首组 4 个 KV 头完整评分的 11 个分布统计。要求 8.3% 和 50% 的输入逐元素相同，并各自复现对应首词。后续层组已受选页影响，排除在预测输入外。纯文本仍需额外前向。三种预测器的超参同下文。按图五折，每个留出折仅 6 题、每个来源各一张图，五次重复。
- TTFT 取第二轮 prefill_ms，TPOT 取解码耗时之和除以总生成词元数减题数，含 EOS。端到端从第二轮开始至关轮完成。视觉 KV 占用按有效张量含目录计算，回填量依据实际拼装的 KV 张量字节。两项分别不同于整卡峰值和硬件总线计数。固定档是单次运行，学习分配只离线复用这些观测，未包含在线预测和调度开销。

## 监督预算预测的第一阶段

先固定以下协议，再查看学习器结果。复用下节 64 题的五档判分，四个独立二元目标依次是 R083、R20、R30、R50，允许高档变错。F 仅作参考。所有拆分和分配均按预先核验的图片对操作。禁用题号、数据来源、人工题型、生成结果和答案作为特征。

- 种子 42、123、2026、777、31415 各做四折，每折留出 4 张 ChartQA、2 张 VQA v2、2 张 TabMWP。每块特征只在训练折拟合标准化与前 6 个主成分，图像长度仅取 log 并标准化。问题单独编码和带图预填充的问题位置均值分开报告。每种输入均训练 L2 逻辑回归 C=0.2、24 棵深度 1 的提升树及 8 隐元 tanh 两层 MLP，MLP 用四个 sigmoid 和 L2 正则 α=2。无超参搜索。
- 小样本主分析用逻辑回归和可直接复用的带图问题向量。纯文本为独立对照。分别检验语义相对仅图长、语义加目录相对同一语义的提升。主资源点为固定 20% 和 30%，另报固定两端及题干规则资源点。用同一留出折内的实际总页数做等式约束，峰值上限取相应基线在全批的最大 K。背包最大化预计正确数，随机基线取全部可行方案的均匀期望，事后上界分别给出等额及不超额最优值。线上单请求尚需单独校准。
- 配对差先在同一题上跨种子平均，再按来源分层、以图为单位做 5000 次 bootstrap。扩到约 300 道新题的先导条件为主模型在一个主资源点平均比对应固定档及图长各多答对至少 2 题、两项均至少 4/5 种子胜出，另一点相对固定档平均少答对不超过 1 题。融合还须在该点相对带图语义至少 4/5 种子胜出且平均多对至少 1 题，才把目录作为新增输入。该门槛只决定下一轮采样，并非显著性判据。多个种子只覆盖拆分及拟合，未重复生成答案。

**复算方式**　GPU 复用下节模型和目录评分的环境。模型权重版本为 `1de27d8c51f12e819435303b9e84c4e25ba8401e`。本机离线分析使用 Python 3.10、NumPy 1.26.4、SciPy 1.15.3、scikit-learn 1.7.2、Pillow 11.3.0、Matplotlib 3.10.7、threadpoolctl 3.6.0。按顺序运行下列命令。

```bash
# GPU 只提取题干，不解码。重跑时自动恢复有效检查点。
export PYTHONPATH=src PYTORCH_ALLOC_CONF=expandable_segments:True
python -u -m experiments.ch4.semantic_probe --pack inputs.zip --model ./Qwen3-VL-4B-Thinking --out semantic.npz
# 把 semantic.npz 放回本地 outputs/raw/budget/。该处还要有原 inputs.zip、signals.npz、grouped 和 l4_grouped。
python -m unittest discover -s experiments/ch4 -p 'test_*.py'
python -m experiments.ch4.budget_evaluate
```

- 纯文本单独做一次前向。带图版在原第二轮前向中截取题干对应的末层归一化隐藏状态，按词元取 FP32 均值。含图像及首轮历史，不含解码答案。边界词元允许合并相邻空白。逐题校验输入、历史和目录评分指纹。目录按头记录原质量、归一化熵、峰均比、前三页质量、四档累计质量及相对均值的三个分位数，再组内平均。加六对层组同头 R20 的 Jaccard，共 50 维。向量逐行 L2 归一，目录按列标准化。投影后按列标准化。逻辑回归和树按档独立训练，树每档 24 棵。MLP 共享隐藏层。
- 每折 18 个模型的留出概率原子写入 `outputs/raw/budget/learn_folds/`。代码、输入指纹、分折或依赖版本变化时校验并重训相应折。Git 只收录汇总与曲线。R20、R30 是主比较，question_label 是已有英文题干规则，rule_label 是需要显式人工题型的诊断。固定、规则的资源点均独立定义。另在共同峰值 65 下沿四档可行范围画曲线。中间点取每对题各用一个相邻档后的总额，限峰时用最大可行档替代 50%。
- 报告中 `correct` 是各次 64 题答对数的平均，`by_task`、`by_source` 和 `accuracy` 是比例。`mean.missed` 是所选档错误且其上至少一档答对的题占全部题的比例，只看四档。`peak` 取跨重复最大值，随机策略为支持集上界。视觉 KV 以每层每词元 4096 字节估计。轮内每个新增组头页按 16 KiB 计，不含初始化。均未测物理显存和总线。CPU 计时仅含已提取特征的变换、投影及预测头，首折预热 5 次后计时 50 次。
- 四档概率报 Brier 分数。以 R30 相对 R083 的预测概率差识别错转对，报告 AUC、含负收益的均方误差和同图两题收益不同的排序命中数，预测并列各计半分。同图交换检查把两题的已选档位互换。置信区间基于已得到的折外分配，不重训或重新分配，不能覆盖采样和拟合的全部不确定性。

**补充诊断**　看完主结果后另做三项检查，不参与预设门槛。把题干推荐投影到同预算，最小化总档距。保持折外概率不变，限制每折各数据来源分别守住固定 20% 的总 K。最后整来源留出重训，目标来源整体作为一个分配批次，种子只打乱同分顺序。核对跨卡与歧义子集时不重分配，另需下节的两份本地原始清单。

## 300 道独立新题的验证

基于第一阶段低预算语义模型的表现，固定原 64 题作训练，新增 150 图、300 题只作独立复核。三种数据来源各 50 图，各图保留两题。每连续 6 题包含三个来源各一张图。固定每 30 题分配，均含每来源 5 图，完整批次才计入阶段性结果。一次训练使用全体先导题，正则、维数及分类头同上，MLP 种子 42。主比较维持 20% 与 30%，各批分别锁定总 K 和峰值上限，另作禁止来源之间调剂页数的对照。新题不参与拟合、选参或改动评分方式。新题表现单列，不能并入第一阶段交叉验证。

```bash
# 本机，样本下载另需 requests。依赖第一阶段的已核验清单、图片和 inputs.zip。
python -m experiments.ch4.sample_chart
python -m experiments.ch4.sample_table
python -m experiments.ch4.sample_vqa
python -m experiments.ch4.budget_expansion
# GPU，以新的 expansion/inputs.zip 作为 inputs.zip。禁止上传参考答案和抽样清单。
python -u -m experiments.ch4.expansion_probe --pack inputs.zip --model ./Qwen3-VL-4B-Thinking --out run
# 取回 run 下 300 份 npz 特征，放在本机 outputs/raw/budget/expansion/run/。先冻结预测。
python -m experiments.ch4.expansion_report --lock-heads
# 再取回 run 下相同题号的 json，每凑齐一个连续 30 题批次即可复算。
python -m experiments.ch4.expansion_report
```

新任务分别保存逐题特征与五档回答，重启同一命令先验证已完成文件，缺失项从头补该题。用 `--start` 和 `--stop` 指定半开区间。原 64 题脚本仍只接受固定的先导包。VQA v2 取至少 8/10 标注一致的题，保留十个原始参考。TabMWP 从训练表格派生单项与多项抄写，保留符号。原五档严格整答匹配仍作为主评分。图表题在模型执行前按原图核验，不同图的题面可使用相同句式。

本机 `outputs/raw/budget/expansion/semantic_heads.npz` 保存纯文本和带图问题两个版本的线性投影、逻辑回归与两层 MLP 权重，以及三种分类器在全部新题上的四档概率。行向量先除以 L2 范数，再右乘 projection 并加 offset。逻辑回归用 sigmoid，MLP 隐层 tanh、输出层 sigmoid。重跑锁定命令只复核，不替换现有参数。初次运行未读取新题回答。之后的每次计分都复核六组概率，目录、融合、图长消融按原 64 题、相同参数重新拟合。汇总默认保存在本地同目录的 `evaluation.json`。

## 同图双问的五档视觉预算

独立于 CharXiv，样本全部来自公开训练图。固定 ChartQA 人工题 16 图、VQA v2 一致标注题 8 图和 TabMWP 派生题 8 图，每图两题。后者根据表格构造单字段与多字段转录题。样本有意配对，不能估计整体任务分布。清单、参考答案、图片、问答明细和本地预览页在 `outputs/raw/budget/`，不随 Git 发布。需有本地两份已核对清单及对应图片才能复算。清单路径、校验值和图表操作类型见 [budget_pilot.py](budget_pilot.py)。

**本机准备**　从仓库根目录运行 `python -m experiments.ch4.budget_pilot prepare`。只传 `inputs.zip` 作为模型输入，保留 `references.json` 在本机。包内含 32 张图以及题号、题面和图像哈希。推理代码只向模型提供图片和题面。GPU 端用与仓库匹配的源代码、冻结配置，另备下文同版本 Qwen3-VL-4B-Thinking。

```bash
export PYTHONPATH=src PYTORCH_ALLOC_CONF=expandable_segments:True
python -u -m experiments.ch4.budget_pilot run --pack inputs.zip --model ./Qwen3-VL-4B-Thinking --out short --short --limit 96 --stop 2 --calibrate
python -u -m experiments.ch4.budget_pilot run --pack inputs.zip --model ./Qwen3-VL-4B-Thinking --out grouped --limit 8192 --calibrate --grouped-sdpa
```

**对照**　校准用首题的自然提示比对前 45 步常规执行与 CUDA Graph，另做两题短答检查。主实验逐题写入 000 至 063 分片，重复同一命令校验后跳过已完成题。种子 42 加题号。首轮只确认图片是否存在，第二轮要求最后给出短答案，允许模型自然推理。首词元由完整预填充生成，后续五路共享采样分位数、各自生成。每头每组取 `min(P, ceil(ρN/4))` 页，N 为视觉词元数，P 为非锚点页数。四档 8.3%、20%、30%、50% 均沿用下文 Focus3 和 EMA8。Full 全页可见。掩码实验只比较答题和逻辑选页，未测真实卸载、传输或加速。

**执行方式**　自然推理的 `--grouped-sdpa` 把同一 KV 头下的查询头排列为独立的查询行，使用同一可见性掩码。仅用于位置编码后的单词元非因果注意力。它与显式展开 KV 的数学表达相同，浮点舍入和后续独立采样可有差异。两种执行方式和不同硬件的分片分别保存。另在 L4 上用同一命令分四次复核，每次加 `--start i --stop j`，左闭右开区间为 0–4、16–20、32–36、48–52。同一题号沿用同一种子。此项检查硬件与软件组合变化，未增加独立样本量。

**本地评分**　取回 4090 的 `grouped/` 和 L4 的 `grouped/` 到下列原始目录，后者在本机命名为 `l4_grouped/`。检查传输校验值。原始目录只放题目分片。可省略 `--replica` 单独复算主结果。短答在独立目录操作，两个命令均加 `--count 2`，不与主实验混算。

```bash
R=outputs/raw/budget
python -m experiments.ch4.budget_pilot join --raw "$R/grouped" --out "$R/main_joined"
python -m experiments.ch4.budget_report --raw "$R/main_joined" --replica "$R/l4_grouped" --out "$R/report.json"
```

人工规则将普通场景、趋势比较、单字段读取和复杂计算或抄写依次映射至上述四档。另测只看英文题干的正则规则，规则参考了本批题面，未查看模型输出。逐图交换两题档位，保持总页数、峰值和各图的两档组合相同。交换不保证生成长度或换入量相等。分别报告所有图和档位不同的题对。对照均离线复用独立生成结果。事后最优分配使用了答题得分，只表示当前样本的上界。

严格整答计分，数值允许十进制等值且要求百分号一致，抄写按顺序整串匹配，截断计错。VQA 十参考另报本地共识分。按图配对重采样 5,000 次，未做多重比较校正。主结果保留全部原标注。事先人工审图标记 001、012、019、031 的趋势定义、数值单位、均值取数范围和年份疑点，另列删四题的描述统计及删四整图的配对敏感性分析。

### 看题前后目录分数能否指导预算

本实验在已经看过五档问答结果后设计，属于探索性复算。沿用上一节公开训练图和封存的五路回答。冻结分析口径后才读取新采集的目录分数。脚本不训练任何预测器。先在第二轮完整预填充的末位查询取四个入口的页上界评分。每组每个 KV 头将非锚点页分数除以其页和，计算熵并除以页数的自然对数，再对 4 组 × 8 头等权取均值 H。保留原始页和用于诊断。零质量头排除并计数。备选指标是 8.3% 档 Top-K 之外的评分占比。这些是目录上界，不代表模型实际关注了这些页。在同一图、同一历史下另用通用图片描述提示测量不含具体问题的 H。

- **同图分配主对照**　8.3%、20%、30%、50% 中任选两档，六种组合等权。每图两题一高一低，比较题干等级、H、尾部占比、题干与 H 联合排序。高分拿高档，平手对两种顺序取平均。联合分为题干档序号（0–3）除以 3 加 H 在其他 31 图上的百分位。以同图随机分配的期望和只用题干为参照，另列每图保留题干规则原有两档的对照。每个比较都在同图同两档下进行，逐图汇总后按来源分层重采样 5,000 次，种子 42。每组合平均正确数允许小数，不能把六次分配当成独立样本。
- **单题模拟**　只读英文题干给出原档位。将 H 与排除该图后的其余 62 个问题比较，低于第 25 百分位降一级，高于第 75 百分位升一级，读取或复杂类最低 30%，最高 50%。仅用 H 时按四等分选档。另以通用提示 H 替换具体问题 H，估计用图像本身能取得的结果。阈值不用参考答案。比较准确率、截断、总 K、峰值 K、逻辑换入和生成长度，单题模拟未强制对齐资源。
- **加档收益诊断**　目标事件为 8.3% 错且 30% 对，另报反向变化。计算分数区分正例与其余题的 ROC AUC 和同图配对的一致率。跨设备的旧回答和这次预填充可能有浮点差异。核验同题历史、页数和回放前 12 个生成词元。保留 8,192 词元的缓存形状，回放前缀只用来核对，不参与分档。

**复算**　沿用同一模型修订和冻结配置。GPU 端使用上节的盲包。每 8 题保存一次进度快照。回放只生成前 12 个词元并保存指纹。控制提示只做预填充。运行前保留旧归档，避免覆盖。

```bash
export PYTHONPATH=src PYTORCH_ALLOC_CONF=expandable_segments:True
python -u -m experiments.ch4.directory_probe --pack inputs.zip --model ./Qwen3-VL-4B-Thinking --out signals.npz
```

下载后核对脚本打印的 SHA-256，把 `signals.npz` 放入本机的 `outputs/raw/budget/`。保留原有 `inputs.zip`、`grouped/`、`main_joined/` 和 `l4_grouped/`。运行 `python -m experiments.ch4.directory_report --out outputs/raw/budget/directory_report.json`。审计脚本按 SHA-256 绑定本批输入、配置、旧生成分片和原得分，独立重新生成的问答分片需要另行建档。原始目录张量和生成分片不随仓库发布。[分析结果](../../outputs/ch4_probe/README.md#目录评分能否预测加档收益) · [脱敏统计](../../outputs/ch4_probe/directory.json)

## 层组分时刷新与分组边界

固定 CharXiv Dev 索引 128–159，模型与数据版本见下文。L4 上用 PyTorch 2.14.1+cu130、Transformers 5.27.1、NumPy 2.4.6、PyArrow 23.0.1。种子为 42 加图索引，同图各路共享首轮历史和第二轮采样分位数。第一步从预填充产生。F 用完整缓存，其余五路以掩码独立生成。测速另跑真实卸载。以下脚本从仓库根目录执行，使用未占用的原始目录。

```bash
export PYTHONPATH=src PYTORCH_ALLOC_CONF=expandable_segments:True
R=outputs/raw/phase_check
O="$R/summary"
mkdir -p "$O"
python -u -m experiments.ch4.paired_decode --start 128 --count 32 --limit 4096 --labels F P20 EMA8 Even Focus3 Focus4 --out "$R/panswers" --phase-dir "$R/players"
python -m experiments.ch4.phase_report --answers "$R/panswers" --layers "$R/players" --out "$O"
python -m experiments.ch4.plot_diagnostics --phase "$O" --out "$O"
python -u -m experiments.ch4.system_decode --full-replay --start 128 --images 1 --batches 4 --methods A20 EMA8 Even Focus3 Focus4 --steps 240 --warmup 1 --repeats 5 --out "$R/phys.jsonl"
python -m experiments.ch4.system_report "$R/phys.jsonl" --images 1 --batches 4 --methods A20 EMA8 Even Focus3 Focus4 --out "$O/system.json"
```

可分两段生成，每段 16 图，起点分别为 128 和 144。分段需用不同的空目录，汇总前按原文件名合并同类分片，禁止覆盖。报告要求两个目录都恰有 128 至 159 的 JSON，核对与旧时序组的论文 ID、图像、行号和轨迹指纹是否重叠，并检查各路在首次选页分歧前是否同词。原始回答只在本地留存。每图只保留全层轨迹的摘要和哈希。如需用已有回答重建，运行下列命令，将输出的 `records` 与逐图摘要对照。该文件含全部候选的诊断值，仅供本地核验。

```bash
python -m experiments.ch4.groups --phase --every 1 --max-tokens 512 --start 128 --count 32 --raw "$R/panswers" --output "$R/rebuilt.json"
```

**调度规则**　固定 4 组，每组 8 层，入口是从 0 计的第 4、12、20、28 层。所有组用入口的初始 Top-K。P20 每 20 步用当前评分。其余压缩策略每 5 步观测四组，按头归一化，以 0.8 衰减更新 EMA。EMA8 每 20 步同步重选，另三种策略每 10 步更新两组。下表用 1 起始组号，每 40 步重复。完整周期各有 8 次组决策，不完整尾段按实际次数计入。

| 方案 | 第 10 步 | 第 20 步 | 第 30 步 | 第 40 步 |
|---|---|---|---|---|
| Even | 1、3 | 2、4 | 1、3 | 2、4 |
| Focus3 | 1、3 | 3、4 | 2、3 | 3、4 |
| Focus4 | 1、4 | 3、4 | 2、4 | 3、4 |

**主检验**　回放 F 的前 512 个解码输入或全部可用输入，取较短者。每层每步算选中页占全部非锚点视觉注意力的比例，跳过分母不超过 1e−9 的项，先图内平均，再图间等权。以 `Focus3_minus_Even_matched.coverage_pct` 为主对照。每次将相同组优先配对，其他组按序配对，各头取两边正收益交换数的较小值。配平依赖对照方，只能离线使用。独立运行、自由回答和真实回填都不使用此限制。按论文配对重采样 5,000 次，区间未经多重比较校正。答题按本地规则，双侧精确 McNemar 检验仅用得分不一致的题。自由生成的逻辑换页率按总换入数除以总解码输入数计算。

**边界消融**　每组可取 6、8 或 10 层，总深度 32。仅以 128–143 的 Even 平均覆盖率从 19 个连续分组中选择，平局优先均分。在 144–159 上比较均分或所选分组与 Even 或 Focus3 的四种组合。每个新增头组页按 2,048 字节乘以实际组深度核算，未计归档、索引和等待。变更边界只做全层轨迹回放。

## 时序选页与未来窗口预测

用已有 Dev 0–31 的密集 Full 轨迹发现问题并拟合模型。新组在选算法和拟合时保留，仍属于开发集。训练和评估会校验图像、论文、行号及轨迹哈希的隔离。以下路径指向新的输出目录，使用仓库根目录、与下文相同的 CUDA 环境。仅使用归档系数时，可省去训练两条命令，直接把 `FIT` 指向 `outputs/ch4_probe/temporal`。

```bash
export PYTHONPATH=src PYTORCH_ALLOC_CONF=expandable_segments:True
R=outputs/raw/recheck
O="$R/summary"
FIT="$R/fit"
OLD=outputs/raw/layers32_a/dense32
mkdir -p "$O" "$FIT"
python -m experiments.ch4.temporal_replay "$OLD" --count 32 --out "$O/discovery.json"
python -m experiments.ch4.window_predictor fit "$OLD" --out "$FIT/window_fit.json"
python -m experiments.ch4.window_predictor fit-controls "$OLD" --out "$FIT/control_fit.json"

# 同批六路配对生成，另用 Full 输出重算四个层组入口的逐步轨迹。
python -u -m experiments.ch4.paired_decode --start 64 --count 32 --limit 4096 --labels F P20 H5 Mean5 EMA8 Window --fit "$FIT/window_fit.json" --out "$R/tpairs" --trace-dir "$R/tdense"
python -m experiments.ch4.quality_report "$R/tpairs" --count 32 --labels F P20 H5 Mean5 EMA8 Window --output "$O/quality.json"
python -m experiments.ch4.temporal_replay "$R/tdense" --start 64 --count 32 --out "$O/replay.json"
python -m experiments.ch4.window_predictor evaluate "$R/tdense" --fit "$FIT/window_fit.json" --start 64 --count 32 --out "$O/window.json"
python -m experiments.ch4.window_predictor evaluate-controls "$R/tdense" --fit "$FIT/control_fit.json" --start 64 --count 32 --out "$O/controls.json"
python -m experiments.ch4.plot_diagnostics --temporal "$O" --out "$O"
```

若已有原始回答，只缺密集轨迹，用 `python -m experiments.ch4.groups --raw "$R/tpairs" --start 64 --count 32 --max-tokens 512 --every 1 --trace-dir "$R/tdense" --output "$R/groups.json"` 单独重建，再核对评估结果中的逐图 `trace_sha256`。两个模型文件记录训练指纹。系数可能因线性代数库版本而有末位差异，复核归档结果时优先使用原始系数。

**方法。** P20 在每个第 20 步取当前 Top-K。其余时序方法只在第 5、10、15、20 步及后续各周期的对应时刻观测，按每组每头所有可召回页的分数和归一化。Mean5 取四次均值，H5 取均值再加最新一次，EMA8 以 0.8 衰减连续累积且不在刷新时清零。预填充统一只使用当前评分。稀疏采样的间隔与换页周期独立。配对生成使用固定形状 CUDA 图，每步会计算评分但只在观测步纳入状态，不能用它推算时延。

**监督。** Window 用 4 组 × 8 个头各自的岭回归，12 个特征涵盖局部时序、排名、峰值和同页其他头的信号。训练仅用完整的 20 步窗口，目标为页在组内非锚点视觉注意力份额从 t 至 t+19 的平均值，即本次刷新生效至下次刷新之前。评分只使用截至 t 的目录信号。Current 只监督 t，FutureOnly 只监督 t+1 至 t+19，NoPeers 去除 3 个跨头特征并重新拟合。PRR 为水平和趋势机制迁移，不含原作网格校准与修复。每个匹配对照在同一组、头和时刻取双方可正向交换数的较小值，只用于离线诊断。实际执行的独立限额为每头每次至多 max(1,⌊K/4⌋) 页。

### 单独测物理卸载

单图、批量 4、256 步固定 Full 回放，按重复轮换顺序。对照 H5、Mean5、EMA8、Window 真实支付每 5 步一次的目录评分开销，每 20 步才搬运新增页。A20 对应 P20 的异步物理实现。首批性能复核使用 Dev 0–3，后两组均用 Dev 64–67，不跨组做配对。

```bash
python -m experiments.ch4.system_decode --full-replay --images 1 --batches 4 --methods A20 H5 Mean5 EMA8 E --steps 256 --warmup 1 --repeats 5 --out "$R/pilot.jsonl"
python -m experiments.ch4.system_report "$R/pilot.jsonl" --images 1 --batches 4 --methods A20 H5 Mean5 EMA8 E --out "$O/system_pilot.json"
for name in normal capped; do
  opt=""
  if [ "$name" = capped ]; then opt=--cap-quarter; fi
  python -m experiments.ch4.system_decode --full-replay --start 64 --images 1 --batches 4 --methods A20 H5 EMA8 Window Bonus --steps 256 --warmup 1 --repeats 5 --fit "$FIT/window_fit.json" $opt --out "$R/win_$name.jsonl"
  python -m experiments.ch4.system_report "$R/win_$name.jsonl" --images 1 --batches 4 --methods A20 H5 EMA8 Window Bonus --out "$O/$name.json"
done
```

## 从原始分片复算表 4.2

单图回放 1024 步，四图回放 256 步。两种负载各测批量 1、4、8、16，每个批量内 5 种策略各跑 5 次。12 月 15 日在单图批量 1 的最后一次 D20 后人工暂停，12 月 16 日换用相同软件版本的 L4 续跑单图批量 8、16。所有配对均在同一实例、同一批量、同一次重复内进行。跨批量时同时改变了输入与并行度，单图还存在实例差异。

下列命令在本机复算，使用[原始包](../../outputs/ch4_probe/README.md)解压出的文件。每个批量的所有方法和重复必须在同一文件，不能混排或跨文件拼凑。程序检查 Dev 行号顺序、轮换次序、吞吐公式、传输字节与轨迹哈希，在 JSON 的 `sources` 中记录原始文件 SHA-256、行数和批量。只有 Git 汇总时可以直接用最后一条命令绘图，把输入目录换成 `outputs/ch4_probe`。

```bash
R=outputs/raw
mkdir -p "$R/recomputed"
python -m experiments.ch4.system_report "$R/long_l4/long1.jsonl" --additional "$R/pause_l4/wide1.jsonl" "$R/resume16/remaining1.jsonl" --images 1 --out "$R/recomputed/long1.json"
python -m experiments.ch4.system_report "$R/long_l4/long4.jsonl" --additional "$R/pause_l4/wide4.jsonl" --images 4 --out "$R/recomputed/long4.json"
python -m experiments.ch4.plot_diagnostics --long-one "$R/recomputed/long1.json" --long-four "$R/recomputed/long4.json" --out "$R/recomputed/figures"
```

### 单图批量 4 的换页核验

在 GPU 计时结束后单独执行。回放相同的 Full 贪心序列，物理 A20 在预填充和每次刷新后逐层比较 CPU 归档与实际驻留的 K、V。对照一从显存直接按 A20 的物理槽位顺序取页。对照二固定 A20 的页号，在完整 KV 上用掩码控制可见范围。对照三使用相同掩码路径，独立计算刷新页号。两个掩码对照在首步和每次刷新时读回实际掩码，逐头核对页内位置、锚点和文本。

```bash
PYTHONPATH=src PYTORCH_ALLOC_CONF=expandable_segments:True python -u -m experiments.ch4.mask_replay --steps 1024 --out /content/mask_replay.json
```

哈希包含预填充，预测一致率只计解码步。页集合比较忽略槽位顺序，排除预填充。固定页号是控制条件，独立路由才用于估计选页差异。这里的掩码使用动态前缀长度，和双轮问答的固定容量 CUDA 图、采样及提示均有区别。

## 运行环境和初始批次

在仓库根目录使用 Linux、CUDA、BF16 和项目依赖，实测 Transformers 5.27.1。脚本默认读取 `/content/Qwen3-VL-4B-Thinking` 和 `/content/val.parquet`，可用 `--model`、`--data` 改路径。模型取自 Qwen/Qwen3-VL-4B-Thinking 的 `1de27d8c51f12e819435303b9e84c4e25ba8401e`，数据取自 princeton-nlp/CharXiv 的 `f441eb632fc62f6f777830a0f47619e6e86459b0`。原始生成目录使用新路径。每种硬件和执行方式独立汇总。

```bash
export PYTHONPATH=src PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p outputs/raw outputs/ch4_probe
python -B -m unittest discover -s tests -p 'test_ch4*.py'
python -m experiments.ch4.check_mask
python -m experiments.ch4.probe --model /content/Qwen3-VL-4B-Thinking --data /content/val.parquet --out outputs/raw/dev8 --count 8 --limit 2048
python -m experiments.ch4.analyze_probe outputs/raw/dev8 --count 8 --output dev8.json
```

## 两轮配对与五轮对话

在同一台 L4 上先复现短上限，再延长。扩展时仅复用全部策略都已遇到 EOS 的图，其余整图重跑，核对相同历史和每条 token 前缀。若验证失败，不能把两轮差异仅归因于长度。

```bash
R=outputs/raw
O=outputs/ch4_probe
python -m experiments.ch4.probe --out "$R/l4_4096" --count 8 --limit 4096
python -m experiments.ch4.probe --out "$R/l4_8192" --count 8 --limit 8192 --extend-from "$R/l4_4096"
python -m experiments.ch4.quality_report "$R/l4_4096" --count 8 --baseline "$R/dev8" --output "$O/quality_l4_4096.json"
python -m experiments.ch4.quality_report "$R/l4_8192" --count 8 --baseline "$R/l4_4096" --output "$O/quality_l4_8192.json"
python -m experiments.ch4.analyze_probe "$R/l4_4096" --count 8 --output "$O/dev8_4096.json"
```

在 A100 上使用相同模型、不同执行路径。分片必须具有相同方法、设备、上限和采样协议。11 路版本使用预分配 KV 和 CUDA 图，加 `--eager` 可对照同一实现的普通前向。六路和十一路的批宽及注意力计算形状不同，不能把它们当同一条采样路径。扩展到多个基础种子时各批都用 `--seed-mode hashed`，保持图像和问题索引固定。

```bash
python -m experiments.ch4.probe --out "$R/limit4" --count 8 --limit 4096
python -m experiments.ch4.quality_report "$R/limit4" --count 8 --output "$O/quality_a100_4096.json"
python -m experiments.ch4.paired_decode --out "$R/paired8" --count 8 --limit 4096
python -m experiments.ch4.paired_decode --out "$R/paired24" --start 8 --count 24 --limit 4096
python -m experiments.ch4.quality_report "$R/paired8" "$R/paired24" --count 32 --output "$O/quality_dev32.json"
python -m experiments.ch4.paired_decode --out "$R/paired32long" --count 32 --limit 8192 --extend-from "$R/paired8" "$R/paired24"
python -m experiments.ch4.quality_report "$R/paired32long" --count 32 --baseline "$R/paired8" "$R/paired24" --output "$O/quality_dev32_8192.json"
python -m experiments.ch4.quality_report --sensitivity "$O/quality_dev32_8192.json"
python -m experiments.ch4.dialogue --out "$R/dialogue" --count 8 --limit 4096 --short-limit 32 --seed 42
```

`--sensitivity` 可单独从已提交的脱敏汇总复算，输出到终端。对每篇论文一张图、每图一个种子的完整样本，按严格和格式归一两种规则分别统计 P20 对 T、E、F 的胜负与双侧精确 McNemar 检验。另报四者均可解析的子集，不在筛选后的子集上做显著性检验。归档 `scorer_sha256` 计入整个评分脚本，增加复算入口后源码哈希会改变。

十一路延长只接受原批次。先用旧批宽和容量重算并检查 4096 处的历史、token、EOS 和累计新增页，再删除已完成的行，为其余行扩充缓存并延续同一随机数流。已经全部完成的图直接复用。扩展后批宽随图变化，尾段不保证和从头使用 8192 固定批宽相同。复用耗时不能计入性能对比。

Fixed 每头最多交换半数页，Shared 在各自当前状态下汇集同等可行交换数并按分差分配，Bonus 给驻留页加 0.0001。三者均每 20 步更新。Snap 按提示末 16 个查询的平均注意力做宽度 5 的池化并取约 27.59% 视觉 token。ReKV 将视觉段分四块，按均值余弦相似度取一块。两者均为机制迁移，只在解码时按层施加掩码，未复现官方系统。

五轮使用各自历史，第二轮才允许长思考，其余轮限制为 32 token。第五轮不可答提示明示缺图，可答问题可以利用历史。输出的 `summary.json` 只衡量该派生协议下的表现。逐条预测和历史哈希保存在各图 JSON。

## 轨迹、层组与传输

8 图校准取 A100 六路 Full，32 图配图取十一路 Full，各取前至多 512 个解码步。图 P2 每 32 步分箱，表 4.3 按所有记录步评分，图 4.5 在深层逐层比较。传输微基准用 L4 的原始 2048 轮，跨机只需传页号包。到达时间消融以每图平均首层等待拟合，在密集轨迹上选页，另外回放两套页号验证。计时任务独占 GPU。

```bash
python -m experiments.ch4.groups --raw "$R/limit4" --count 8 --max-tokens 512 --every 1 --trace-dir "$R/dense" --output "$O/groups.json"
python -m experiments.ch4.budget_replay "$R/dense" --sample-every 1 --intervals 1 5 10 20 40 80 --output "$O/dense.json"
python -m experiments.ch4.budget_replay "$R/dev8" --output "$O/budget_replay.json"
python -m experiments.ch4.transport --source "$R/dev8" --pack "$R/pages.npz"
python -m experiments.ch4.transport --source "$R/pages.npz" --out "$O/transport.json" --steps 0 --repeats 5 --batch 8
python -m experiments.ch4.arrival --source "$R/dev8" --dense "$R/dense" --transport "$O/transport.json" --pack-dir "$R/arrival_pages" --output "$O/arrival.json"
for run in no_deadline deadline_020; do
  python -m experiments.ch4.transport --source "$R/arrival_pages/$run.npz" --out "$R/$run.json" --steps 0 --batch 0 --repeats 5
done
python -m experiments.ch4.arrival --source "$R/dev8" --dense "$R/dense" --transport "$O/transport.json" --measured "$R/no_deadline.json" "$R/deadline_020.json" --output "$O/arrival.json"
# 汇集两个同协议原始分片，每个编号只出现一次
mkdir "$R/base32"
cp "$R/paired8/"*.json "$R/paired24/"*.json "$R/base32/"
python -m experiments.ch4.groups --raw "$R/base32" --count 32 --max-tokens 512 --every 1 --trace-dir "$R/dense32" --output "$O/groups32.json"
python -m experiments.ch4.budget_replay "$R/dense32" --count 32 --sample-every 1 --intervals 1 5 10 20 40 80 --output "$O/dense32.json"
python -m experiments.ch4.evidence_curve "$R/dense32" --count 32 --out "$O/figures/fig_p2"
python -m experiments.ch4.plot_diagnostics --dense "$O/dense32.json" --groups "$O/groups32.json" --transport "$O/transport.json" --out "$O/figures"
```

## 真实批处理与显存

下列命令用于从头复现系统实验。只复算已保存的计时结果时使用文首命令。

保留入口层查询、目录打分、CPU 归档、索引回传、锁页拼装及 GPU 回填。D20 同步，A20 与 E 使用双缓冲。每个请求各用独立图片，图片按比例缩放后居中填充到 512 × 512。TTFT 不计 CPU 图像预处理。短测循环题干，首个重复预热两步。长测在计时外用完整缓存生成固定步数的贪心序列，遇 EOS 继续，各次重复预热 20 步。自由生成另用关闭长思考的简答提示，结束行填充，吞吐仅计有效输出。

```bash
python -m experiments.ch4.system_decode --images 1 4 --batches 1 4 8 16 --methods F T E D20 A20 --steps 40 --warmup 1 --repeats 5 --out "$R/sys40.jsonl"
python -m experiments.ch4.system_report "$R/sys40.jsonl" --out "$O/system.json"
for n in 1 4; do
  steps=1024
  if [ "$n" = 4 ]; then steps=256; fi
  python -m experiments.ch4.system_decode --full-replay --images "$n" --batches 4 --methods F T E D20 A20 --steps "$steps" --warmup 1 --repeats 5 --out "$R/long$n.jsonl"
  python -m experiments.ch4.system_decode --full-replay --images "$n" --batches 1 8 16 --methods F T E D20 A20 --steps "$steps" --warmup 1 --repeats 5 --out "$R/wide$n.jsonl"
  python -m experiments.ch4.system_report "$R/long$n.jsonl" --additional "$R/wide$n.jsonl" --images "$n" --out "$O/long$n.json"
done
python -m experiments.ch4.free_decode --images 1 --batch 4 --limit 256 --repeats 5 --out "$R/free.jsonl"
python -m experiments.ch4.free_decode --summarize "$R/free.jsonl" --out "$O/free.json"
```

系统报告只对成功重复计算中位数，同一次的比值先配对后取中位数。P95 在 5 个重复上仅作描述。核算字节含预填充归档、刷新 KV 和路由索引，未用硬件计数器测量整机总线。结束时进程 RSS 与 PyTorch 峰值分配分列。长回放核对每个层组物理槽位的哈希、输出哈希、首个预测及最终缓存。

## 任务和评分

- 自建两轮协议。第一轮问单图还是多个子图，Full 在 Single 和 Multiple 两个词中选概率较高者。第二轮用原 reasoning_q。方法共享完整预填充和相同首个输出 token，从第一个解码前向开始干预。此处 T 是只在轮首选页的机制对照，未重跑第三章全部流程。
- 温度 0.6，top-k 20，top-p 0.95。第 i 图从 0 编号，种子 42+i。每步同一个均匀随机数按各自概率分布采样。已结束的行仍参与批计算，忽略其后续输出。
- F 全量，T 仅轮首，E 每步，P10、P20、P40 分别每 10、20、40 步刷新。浅层完整，深层组入口用当前查询按 G1 目录打分。每头 K 按 ceil(0.083 × 视觉长度 / 4) 计算。轮首取提示最后一个查询。锚点、文本、位置保留。
- 只对正常停止且有思考结束标签的最终段评分。取最后一个 Final Answer 标记之后的内容，缺标记时取整个最终段。归一化大小写、空白和简单格式，纯数字按十进制相等比较。截断或未解析记 0。严格匹配可能漏掉语义等价答案，不能替代正式 CharXiv 裁判。
- 原始 JSON 含输入历史、图像哈希、完整输出和停止状态。NPZ 的 changes 按发生顺序记录新增页数、步号和策略序号，每次依层组顺序四行。trace 记录 Full 在 0、20、40 等步的目录分数与实际全上下文注意力质量。原始记录留在本地，Git 仅提交代码和汇总。

## 解释诊断量

1. 在同一条 Full 轨迹上重建每 20 步的 Top-K 集合。每个检查点和层组内按头计算新增页数，记录头间极差和存在差异的比例。coverage 依次是轮首集合、刷新前集合、刷新后集合覆盖的非锚点视觉注意力质量占比。
2. 每头按分数从高到低排列新进页，从低到高排列退出页，逐一配对。delta_r 为每张图中估计分差与 Full 实际注意力质量差的 Pearson 相关。positive 是实际增益为正的比例。相邻步骤与各头不独立，不按交换次数做显著性检验。
3. 每头最多换 max(1, floor(K/2)) 页作为固定配额。共享策略在组内按分差排序，使用与固定策略相同的实际交换数。固定和共享的 gain 是每头平均新增注意力质量。每次都从相同的上一检查点集合出发，只做单步反事实比较。相同页成本是假设，未模拟后续生成反馈或真实调度。
4. 质量脚本的所有 KV 常驻 GPU，深层用掩码控制可见页。added 为轮内新增的每头每组页数之和，不含初始化。它不能证明节省显存、PCIe 字节或延迟。check_mask 比较随机张量上的掩码与物理取页，未验证完整模型逐层 logits。
