# 远程 GPU 服务器（Google Colab L4）使用与运维指南

> 适用环境：宿主机 Windows（PowerShell 5.1）+ `colab.exe` CLI + OpenSSH（`colab-vlm`）+ 远端 Google Colab NVIDIA L4 实例。  
> 本文档整理自第三章全套实验（连续稳定运行 11+ 小时、双大模型完整跑通）的实际运维经验，可直接作为后续章节实验的标准化操作手册。

---

## 一、环境架构与目录规划

### 1. 宿主机（Windows 本机）
- **项目仓库目录**：`D:\桌面\vlm`
- **实验产物落盘目录**：`D:\桌面\vlm\outputs\ch3_gpu_v2`
- **Colab CLI 可执行文件**：`C:\Users\lenovo\.local\bin\colab.exe`（默认会话名：`vlm`）
- **OpenSSH 免密别名**：`colab-vlm`（配置位于 `C:\Users\lenovo\.ssh\config`，通过 `ProxyCommand` 桥接 Colab WebSocket）

### 2. 远端服务器（Google Colab NVIDIA L4）
- **硬件规格**：`NVIDIA L4`（`22.03 GiB` 显存）、12 逻辑核 CPU、`52 GiB` 内存、`~235 GiB` 本地高速 NVMe SSD、`/usr/bin/python3`（预装 CUDA 版 PyTorch）
- **推荐目录分工**：
  - `/root/vlm`：项目源码目录（本地高速 SSD，读写最快）
  - `/root/vlm_data/datasets`：解压后的评测数据集目录（本地高速 SSD，避免 Google Drive FUSE 挂载海量小图 I/O 卡顿）
  - `/content/ch3_gpu_v2`（或 `/content/drive/MyDrive/vlm_data/outputs`）：实验实时输出与日志目录
  - 标准模型软链路径（对齐 [`configs/ch3_default.yaml`](../configs/ch3_default.yaml) 与 [`experiments/ch3/run_ch3_gpu_suite.py`](../experiments/ch3/run_ch3_gpu_suite.py)）：
    - `/root/vlm/Qwen2.5-VL-7B-Instruct`
    - `/model/ModelScope/Qwen/Qwen3-VL-8B-Instruct`
    - `/model/ModelScope/Qwen/Qwen3-VL-8B-Thinking`
    - `/model/ModelScope/Qwen/Qwen3-VL-4B-Thinking`
    - `/model/HuggingFace/Qwen/Qwen2.5-VL-3B-Instruct`

---

## 二、实例生命周期与计费管理

在本地 PowerShell 中执行（若 `colab` 不在 `PATH` 中，将 `colab` 替换为 `& "C:\Users\lenovo\.local\bin\colab.exe"`）：

```powershell
# 1. 创建并启动一台新的 L4 GPU 实例（会话命名为 vlm）
colab new -s vlm --gpu L4

# 2. 查看当前活跃实例列表（同时会自动刷新本地缓存的代理 Token 与 URL）
colab sessions

# 3. 查看实例详细状态 / 账户剩余计算单元（Compute Units）与消耗速率
colab status -s vlm
colab usage

# 4. 打印可在浏览器打开的 Notebook 链接（用于查看或手动完成 OAuth 授权）
colab url -s vlm

# 5. 【重要】实验结束且数据已确认同步回本地后，关停实例停止计费
colab stop -s vlm
# 若需一键关停全部活跃实例：
colab stop --all
```

---

## 三、远程执行与文件传输的 3 种通道选型

| 使用场景 | 推荐命令 | 优点与适用说明 |
| :--- | :--- | :--- |
| **执行 Python 脚本 / 保活心跳** | `colab exec -s vlm --timeout 60 -f script.py` | 走 Jupyter 内核通道，**不占 SSH 并发连接数**，且**重置 Colab 空闲回收计时器**；长任务可设 `--timeout 0` |
| **执行 Linux Shell 命令** | `colab ssh -s vlm -- "nvidia-smi"` 或 `ssh colab-vlm "nvidia-smi"` | 适合 `pytest`、目录排查、进程查看等轻量运维命令 |
| **单文件 / 压缩包收发** | `colab upload -s vlm 本地路径 远端路径`<br>`colab download -s vlm 远端路径 本地路径` | 稳定高速，适合同步单个改动文件或拉回打包产物 |

### 整仓代码增量同步（跳过论文 PDF、PPT 与大产物）
避免直接 `scp -r *`，推荐使用流式 `tar` 仅同步核心代码与配置：

```powershell
tar -cf - -C "d:\桌面\vlm" src experiments scripts configs tests pyproject.toml requirements.txt | ssh colab-vlm "mkdir -p /root/vlm && tar -xf - -C /root/vlm"
```

---

## 四、模型与数据集准备的两种模式

每次新开 `colab new -s vlm --gpu L4` 均为干净容器，请按场景二选一：

### 模式 A：Google Drive 云盘持久化模式（适合已有私有/预下载权重）
```powershell
# 1. 挂载云盘（新实例首次挂载会在终端给出浏览器链接，需点击一次 Google OAuth 授权）
colab drivemount -s vlm

# 2. 一键恢复 5 个预下载模型的全部软链接
colab ssh -s vlm -- "bash /content/drive/MyDrive/vlm_data/link_models.sh"
```

### 模式 B：纯本地 NVMe 高速盘模式（适合无人值守、免 OAuth 阻塞）
Colab 机房直连 HuggingFace 下载极快（7B/8B 权重约 **40 秒**落盘），且本地 NVMe 读取速度可达 `~3.8 GB/s`（模型加载仅需约 `0.2s`）：

```powershell
# 下载并物化第三章全部 6 套官方验证数据集到本地高速盘
colab ssh -s vlm -- "cd /root/vlm && PYTHONPATH=/root/vlm/src:/root/vlm python3 scripts/prepare_ch3_datasets.py --data-dir /root/vlm_data/datasets"
```

详见数据集物化脚本 [`scripts/prepare_ch3_datasets.py`](../scripts/prepare_ch3_datasets.py)。

---

## 五、长时 / 通宵实验防掉线与防丢数据的“黄金四法则”

### 法则 1：防 45 分钟“内核空闲回收”（最核心）
- **原因**：如果仅通过 `ssh` 后台挂 `nohup` 跑实验，而 Jupyter 内核长时间无 `execute_request` 活动，Colab 会在 **45–50 分钟**左右判定实例空闲并直接回收整台 VM。
- **解法**：后台独立会话跑实验的同时，宿主机每隔 **10–15 分钟**通过 `colab exec -s vlm --timeout 60 -f heartbeat.py` 执行一次轻量巡检脚本（检查 PID、`nvidia-smi`、磁盘余量与日志尾部），兼顾进度监控与内核续命。

### 法则 2：防 3.5 小时代理令牌轮换断连（`RuntimeError: Connection was lost.`）
- **原因**：实例持续运行约 3.5 小时后，Colab 代理 Token 会发生轮换，直接调用 `colab exec` 可能报错断开。
- **解法**：每次执行 `colab exec` 或 `colab download` 前，先串行调用一次 `colab sessions` 强制刷新本地缓存的代理 `token` 与 `url`：
  ```powershell
  colab sessions; if ($LASTEXITCODE -eq 0) { colab exec -s vlm --timeout 60 -f heartbeat.py }
  ```

### 法则 3：开启 `--resume` 断点续跑 + 增量实时回传 Windows
- Colab 单次实例寿命上限通常约为 **12 小时**。启动实验套件时务必带上 `--resume`（自动跳过已生成 `.csv` 的已完成阶段）。
- 在定期心跳脚本中将已完成的小体积产物（`*.csv`、`*.md`、`*.png`、`*.pdf`、汇总 `.json` 与 `.log`）增量打包成 `/content/ch3_gpu_v2_sync.tar.gz`，再通过 `colab download` 同步回 `D:\桌面\vlm\outputs\`，确保即便实例到期也零数据丢失。

### 法则 4：`22 GiB` L4 多模型切换的显存隔离
- `Qwen2.5-VL-7B`（约 `15.2 GiB`）与 `Qwen3-VL-8B`（约 `16.3 GiB`）单模型运行均有 `5 GiB+` 显存余量，但在**同一个 Python 进程**中依次加载两个模型容易因残余引用或 CUDA 内存碎片触发 OOM。
- **解法**：切换不同骨干大模型时务必使用**独立子进程**（[`experiments/ch3/run_ch3_gpu_suite.py`](../experiments/ch3/run_ch3_gpu_suite.py) 已内置 Phase 2 子进程隔离及 `--skip-qwen25` 参数），并在环境变量中开启：
  ```bash
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  ```

---

## 六、常见故障与 Windows PowerShell 5.1 避坑速查

1. **遇到 `HTTP 429`（SSH 并发连接数上限）**
   - 不要同时并发发起多条 `ssh` / `colab` 命令；若残留僵尸 SSH 会话触发 `429`，执行强制清理：
     ```powershell
     colab ssh -s vlm --force -- "true"
     ```
2. **PowerShell 5.1 语法与引号避坑**
   - PowerShell 5.1 **不支持** `&&` 和 `||` 链式连接符，请统一使用 `; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE };`。
   - 避免在 `colab ssh -s vlm -- "..."` 中写多层转义双引号（`\"` 易被 PowerShell 5.1 吞掉）；复杂 Python 代码建议写成独立 `.py` 文件后用 `colab exec -s vlm -f script.py` 执行，或使用 `sys.argv` 传参消除内层引号。
3. **Jupyter 内核异常但需保留本地盘文件**
   - 执行 `colab restart-kernel -s vlm` 仅重启内核，`/root` 与 `/content` 下已下载的模型、数据集和实验产物不会丢失。

---

## 七、本仓库常用实验启动模板

```powershell
# 1. 远端代码编译检查与 25 项单元测试回归（约 10 秒）
colab ssh -s vlm -- "cd /root/vlm && PYTHONPATH=/root/vlm/src:/root/vlm pytest -q"

# 2. 真机权重等价性门禁快速自检（约 30 秒，验证 Full Cache == 100% SpatialShelf）
colab ssh -s vlm -- "cd /root/vlm && PYTHONPATH=/root/vlm/src:/root/vlm python3 -m experiments.ch3.run_ch3_gpu_suite --sanity-only --out-dir /content/ch3_gpu_v2"

# 3. 后台独立会话断点续跑完整第三章实验套件（支持 --resume / --skip-qwen25 / --skip-qwen3）
colab ssh -s vlm -- "cd /root/vlm && PYTHONPATH=/root/vlm/src:/root/vlm PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup python3 -u -m experiments.ch3.run_ch3_gpu_suite --resume --out-dir /content/ch3_gpu_v2 --data-dir /root/vlm_data/datasets >> /content/ch3_gpu_v2/overnight_master.log 2>&1 &"
```
