# 面向多轮交互视觉语言模型的 2D 空间分页可逆记忆与异步召回（VLM-Shelf）

本仓库为硕士学位论文《面向多轮交互视觉语言模型的 2D 空间分页可逆记忆与异步召回方法研究》的官方研究与实验代码库，完整对齐定稿《硕士学位论文开题报告》与《实验具体安排与执行手册》。

## 核心架构 (`src/vlm_shelf/`)

- **2D 空间均匀锚点与等容量 KD-Morton 零补位分页** (`spatial_paging.py`)：在中深层（$l \ge L_0$）常驻 $\rho_a$ 比例的二维均匀空间锚点，微调锚点数使非锚点视觉 Token 严格为页容量 $P \in \{4, 16, 64\}$ 的整数倍，并沿长轴递归按 $P \cdot \lfloor N_{\text{pages}}/2 \rfloor$ 等容量二分后做页内 Morton 排序，消除边界补位与跨象限跳跃；同步统计两轴质心残差分布（`mean / p95 / max`）与小图（$<P$）占比。
- **页中心逆向 M-RoPE 打分与单因子消融族** (`mrope.py`, `config.py`)：在 $G_L=4$ 个层组入口保存超薄 Pre-RoPE 边界目录 $[m_p, M_p]$ 与 3D 页质心 $(\bar{\cos}_p, \bar{\sin}_p)$，支持 `ours_inv_mrope`、页内相对旋转精确上界 `rel_pos_exact_bounds`（$\mathbf{R}_{\mathbf{p}_j-\bar{\mathbf{p}}_p}\mathbf{k}_j$）、`pre_rope_no_rot` 与 `post_rope_bbox`，完美兼容 Qwen2.5-VL（contiguous M-RoPE）与 Qwen3-VL（interleaved M-RoPE + QK-Norm + DeepStack $L_0=4$）。
- **GQA 每 KV 头聚合路由、零阻塞事件计时与零拼接解码工作区** (`routing/gqa_router.py`, `shelf_cache.py`, `env_utils.py`, `profiling.py`)：主实验冻结 `gqa_per_kv_head`（`configs/ch3_default.yaml`），采用 2-slot Ping-Pong 锁页中转区 (`PinnedStagingBuffer`) 与预分配连续解码工作区 (`LayerDecodeWorkspace`，消除解码期逐层 `torch.cat`)；层循环内部零 `cuda.synchronize()` 与零 `.tolist()`，子项时延统一经非阻塞 `DeferredCudaEventLog` 在轮次结束后结算，Oracle 召回诊断严格移至计时区间之外。
- **全套正式发表顶会纯 PyTorch 基线与严格分层诊断** (`baselines/`, `metrics/diagnostics.py`)：
  - **KV 缓存压缩与异构召回主赛道（表 3.1 / 3.2 / 3.3 / 4.1）**：`Full Cache`、`SnapKV`（NeurIPS'24 + GQA 组聚合修复）、`VL-Cache`（ICLR'25 小 $\tau$ 稀疏度层自适应分配）、`SnapKV + MixKV`（ICLR'26 $O(ND)$ 头冗余度与余弦多样性混合）、`Quest-Visual`（ICML'24 卸载适配，标注原版 `106.25%` 口径）、`ArkVale-Visual`（NeurIPS'24 `cuboid-mean` 边界摘要 + 逐步驻留复用与精确缺页计数）、`ReKV`（ICLR'25）、`R-KV`（NeurIPS'25）；
  - **动机实验与机制对照**：`FastV`、`PyramidDrop`、`ET-Prune`、`LOOK-M`、`PersistRoute`、严格等 16% 预算 M-RoPE 定位探针（`MRoPEDriftControlPolicy`）与多图建档全历史可见性对照（`ours_full_archive_vis`）；
  - **分层记忆诊断（表 3.2）**：全量测 `WTR / Future Drop / 归档完整率 / 实际关键证据召回率`，`Diag-80` 子集测块级遮挡 $\Delta\text{NLL}$ 与真重推理 7 点 `Restoration AUC`。

## 环境配置与单元测试

```bash
bash scripts/setup_env.sh
python scripts/check_env.py
PYTHONPATH=src:. pytest -v tests/
```

## 第三章实验复现（GPU 有卡模式）

1. **准备全部 6 个第三章验证集（支持 `MT-GQA` / `MT-VQA-v2` 1,000 会话及严格图像 ID 隔离的 `Dev-200`）**：
```bash
python scripts/prepare_ch3_datasets.py --data-dir /root/vlm_data/datasets --mt-gqa-sessions 1000 --mt-vqav2-sessions 1000
```

2. **执行双门槛验证（Gate 1 全量召回 100% 逐词一致 + Gate 2 图 P1 等预算探针 & Dev-200）**：
```bash
PYTHONPATH=. python experiments/ch3/run_dual_gate_check.py \
  --model-q25 /root/vlm/Qwen2.5-VL-7B-Instruct --data-dir /root/vlm_data/datasets --out-dir outputs/ch3_gpu_v2
```

3. **一键运行第三章全量实验（图 P1、表 3.1 紧/标两档、表 3.2 Diag-80、表 3.4 严格单变量消融、图 3.5 热力图、表 3.3 MMDU 含 85 组动态追加子集与因果对照）**：
```bash
MODEL_PATH=/root/vlm/Qwen2.5-VL-7B-Instruct DATA_DIR=/root/vlm_data/datasets OUT_DIR=outputs/ch3_gpu_v2 bash scripts/run_ch3_gpu_full.sh
```
