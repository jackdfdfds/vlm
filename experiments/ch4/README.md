# 第四章 · 轮内刷新实验

在 CharXiv 验证集上用 Qwen3-VL-4B-Thinking 做配对实验。沿用 G1 按论文 ID 划分的 Dev 200 图和 Test 800 图，划分种子 42。开发实验取固定顺序的前 8 或 32 图。第三章的模型适配器、分页和冻结配置只读复用。结果和使用限制见[实验汇总](../../outputs/ch4_probe/README.md)。

## 续跑断点 · 2026-12-15

L4 长回放 150/200 次已落盘。四图 256 步的批量 1、4、8、16 和单图 1024 步的批量 1、4 均已各测 5 种策略 × 5 次。单图在批量 1 最后一项 D20、rep=4 后暂停，批量 8 和 16 尚无计时结果。暂停产生的退出码 143 是人工终止。保留原始分片，不把未跑项按失败或零吞吐计入。A100 已完成，当前不需要重启。

下一次在独占 L4 上准备同一模型、数据和软件版本。保留 `long1.json` 所列 GPU、Torch、Transformers 和计时配置，记录新实例，跨实例只分批量报告。新实例上只运行第一条命令。取回 `remaining1.jsonl` 到本机 `outputs/raw/` 后执行其余命令，先输出新文件供核验。复用的 JSONL 仅在本机保存。

```bash
PYTHONPATH=src PYTORCH_ALLOC_CONF=expandable_segments:True python -u -m experiments.ch4.system_decode --full-replay --images 1 --batches 8 16 --methods F T E D20 A20 --steps 1024 --warmup 1 --repeats 5 --out /content/remaining1.jsonl

python -m experiments.ch4.system_report outputs/raw/long_l4/long1.jsonl --additional outputs/raw/pause_l4/wide1.jsonl outputs/raw/remaining1.jsonl --images 1 --batches 1 4 8 16 --out outputs/raw/long1_complete.json
python -m experiments.ch4.plot_diagnostics --long-one outputs/raw/long1_complete.json --long-four outputs/ch4_probe/long4.json --out outputs/raw/figures_complete
```

仅复核断点时省去新增分片，用 `--images 1 --batches 1 4`。四图分片是 `outputs/raw/long_l4/long4.jsonl` 和 `outputs/raw/pause_l4/wide4.jsonl`。门槛和剩余工作的说明见[结果汇总](../../outputs/ch4_probe/README.md)。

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
python -m experiments.ch4.dialogue --out "$R/dialogue" --count 8 --limit 4096 --short-limit 32 --seed 42
```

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

下列命令用于从头复现完整计划。接续本次实验只需执行文首的断点命令。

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
