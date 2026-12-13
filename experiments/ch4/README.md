# 第四章轮内刷新筛查

在 CharXiv 验证集上用 Qwen3-VL-4B-Thinking 做小规模配对试验。沿用 G1 的论文 ID 划分，种子 42，Dev 200，按既有顺序取前 8 图。仅在独立的第四章入口做生成，第三章的模型适配器、分页和冻结配置只读复用。

## 复现

在仓库根目录使用 CUDA、BF16 和项目依赖。模型目录名须包含 Qwen3。数据为 Hugging Face 的 princeton-nlp/CharXiv 中的 val.parquet。输出目录须为新目录。

```bash
export PYTHONPATH=src
python -m experiments.ch4.check_mask
python -m experiments.ch4.probe --model /content/Qwen3-VL-4B-Thinking --data /content/val.parquet --out outputs/raw/dev8 --count 8 --limit 2048
python -m experiments.ch4.analyze_probe outputs/raw/dev8 --count 8 --output dev8.json
python -m unittest discover -s tests -p test_ch4_probe.py
```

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
4. 所有 KV 常驻 GPU，深层用掩码控制可见页。added 为轮内新增的每头每组页数之和，不含初始化。它不能证明节省显存、PCIe 字节或延迟。check_mask 比较随机张量上的掩码与物理取页，未验证完整模型逐层 logits。
