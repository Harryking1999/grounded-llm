# 开发机使用手册

本页维护连接、存储、环境和迁移方法。**机器空闲不等于有使用权限。** 启动作业前核对最新人工交接、允许的任务与卡位，以及实际节点分配。研究进度、临时资源安排和观察时间见[项目状态页](docs/PROJECT_STATUS_AND_TODO.md)。

## 连接与认证

| 机器 | 连接入口 | 硬件或用途 |
|---|---|---|
| 人工智能平台 | `root@172.16.78.10`，已登记端口 40645、35016、40048、40621、43848 | 端口与 GPU 随开发环境变化，连接前在[平台开发环境](https://172.16.78.10:32206/index.html?#/developEnv)查看 SSH 入口 |
| login02 | `zhangyue@172.16.78.36:10022` | 登录与文件中转。028 从内网访问 `192.168.181.253:10022` |
| 028 | `root@nv-h100-028`，经 login02 | 8 张 H100 80 GB |
| 4090 | `gongruochen@10.28.0.80`，经 login02 | 5 张扩容至 48 GB 的 4090 |
| login01 | `wengyixuan@172.16.78.35:10024` | 登录与文件中转。028 到 login01 的内网入口为 `192.168.180.240:22` |
| 022、029、018 | 经 login01，以 `wengyixuan` 登录 `nv-h100-022`、`nv-h100-029` 或 `nv-h100-018` | 计算节点。022、029 各有 8 张 H100 80 GB，作业使用范围以人工交接及 Slurm 分配为准 |

本地使用 PowerShell，远端使用 Bash。SSH 别名 `grounded-login02`、`grounded-028` 和 `grounded-4090` 已配置跳板。`grounded-dev` 对应平台登记端口 35016。login01 上可用以下命令查本账号分配，再进入获分配的节点。登录节点仅承担登录和文件中转。

```bash
/soft/slurm/bin/squeue -u "$USER" -w nv-h100-022 -t RUNNING
ssh wengyixuan@nv-h100-022
```

- 本机 SSH 配置、`known_hosts` 和项目密钥 `id_ed25519_grounded_dev` 位于 `%USERPROFILE%\.ssh\`。核验主机公钥，内外网入口须与已登记身份一致。节点认证失败时先查分配，主机密钥不符时先核实主机身份。
- 跳板和 4090 的凭据通过 Windows DPAPI 保存于 `%USERPROFILE%\.codex\credentials\grounded-machines.json`。login01 对应 `grounded-weng35`。同目录的 `grounded-ssh.py` 使用本项目 Python，经 stdin 接收命令或传输请求，只在进程内解密。项目内辅助脚本位于 Git 外的 `runs/remote_status/tools/`。
- 登录计算节点后用 `hostname`、`nvidia-smi` 核对机器及占用。029 的项目账号在实验室共享盘上使用自己的可写子目录，需要管理员权限的操作由管理员处理。

<a id="3-目录与产物"></a>

## 存储与环境

| 机器 | 项目或中转根目录 | 使用方法 |
|---|---|---|
| 本地 | `D:\Grounded_llm` | `.venv\Scripts\python.exe`。选定地图的本地副本在各任务 `Qmap/checkpoints/`，来源见同目录 `selection.json` |
| 平台 | `/zhanghanyue/experiment/flamingo_map_reader` | 项目 `.venv/bin/python`。`/zhanghanyue` 可跨平台开发环境复用 |
| 028 | `/ssdwork/zhanghanyue/grounded_llm` | 项目 `.venv/bin/python`。节点本地 SSD 上的运行目录为 `runs/`，同排序 60,000 条实验及部分历史产物在 `/home/zhanghanyue/grounded_llm/` |
| 4090 | `/home/gongruochen/grounded_llm` | 项目 `.venv/bin/python`。账号有硬配额，迁移前查 `quota -s`。部分推理权重仅为缓存 |
| login02 | `/home/zhangyue/transfer/grounded_llm` | 028、4090、平台间中转。这几台机器之间没有已确认的共享目录 |
| 018、022、029 | `/storage/zhangyueLab/wengyixuan/fzz` | login01 可访问的共享项目根。022 的节点本地数据在 `/ssdwork/wengyixuan/fzz/data`。029 的 `/tmp` 属节点临时存储 |

028 的公共基座在 `/ssdwork/fuzhizhang/model_base/`，其中有 `Qwen2.5-1.5B-Instruct` 和 `Qwen3-32B`。平台与 4090 的项目基座在项目根 `models/`。4090 另有 `/opt/models`。模型只读复用，依赖安装在项目独立环境中。

022 的项目解释器配合共享根的 `overlay/` 使用。复现实验时进入该批固定源码目录，核对环境和数据清单。029 使用共享根 `code/current/` 指向的固定源码，解释器按对应部署记录核实。

```bash
project=/storage/zhangyueLab/wengyixuan/fzz
export PYTHONPATH="$project/overlay${PYTHONPATH:+:$PYTHONPATH}"
"$project/runtime/bin/python3" -c 'import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())'
```

## 文件迁移与恢复

- 源码走 Git 或已提交版本的归档。各机按 `code/`、`models/`、`maps/`、`data/`、`runs/` 和 `logs/` 定位产物。迁移推理模型需带上基座身份、接口权重、配置及匹配地图。续训另需最新完整训练状态、原数据顺序与并行设置。
- 028 与 4090 经 login02 中转，平台向 login02 传输用 SSH 10022 端口。大文件可用 `rsync -a --partial --info=progress2` 续传。批量小文件先打包，软链接连同目标迁移并核对接收端可见性。
- 028 向 022 传输经 login01 内网入口，先写共享盘，再在 022 解包到本地 SSD。login01 看不到 022 本地副本。共享盘 `df` 显示整盘余量，另查用户配额和目标盘空间。
- 平台共享盘阻塞时可用节点 `/tmp/` 暂存活动运行，及时将完整断点和阶段结果回存持久目录。共享目录未更新时先核对活动进程，避免重复启动。接收端验证完整后才发布评测就绪标记或清理源副本。恢复以最后完整回存点为准。
- 4090 上的地图 SFT 缓存按实验的保留策略管理，完整存档回到该批来源机。大权重、原始答卷与传输日志留在 Git 外。[缓存与传输策略](experiments/map_sft_baselines/configs/bridge_retention.json)

<a id="9-2026-11-12-工作区归档"></a>

## 历史产物恢复入口

| 需要恢复的材料 | 入口 |
|---|---|
| 旧 Qmap 运行 | `D:\Grounded_llm_archive\qmap\` 中的归档 README。平台持久归档 `/zhanghanyue/experiment/grounded_llm_puzzle_qmaps_archive/20261016_cleanup/` |
| 旧 worktree 的独有材料与源码 | `D:\Grounded_llm_archive\worktrees\` 保留各工作树的运行产物。对应源码引用在 `refs/archive/2026-10-17/`。全部原引用另存于 `D:\Grounded_llm_archive\git\grounded-llm-before-cleanup-20261017.bundle` |
| 11 月工作区历史 | `D:\Grounded_llm_archive\workspace_cleanup_20261112\cleanup_manifest.json` 给出原路径、工作区压缩包、差异、历史报告与退役配置的位置 |
| 旧部署与 022 三阶段数据迁移 | 既有实验按当批 `SOURCE_MANIFEST.json` 与 `TRANSFER_VALIDATION.json` 定位。原手册可由 `78b1b34:DEVELOPMENT_MACHINES.md` 和交接归档中的工作区差异（本地 `runs/handoff_20261204/core_docs_before.patch`）还原 |
| 12 月本地散件归档 | `runs/workspace_cleanup_20261218/manifest.json` 列出原相对路径。归档中按原目录保留 `tmp/` 与 `runs/` 顶层散件，恢复前核对原位置和脚本依赖 |
| 各批模型、评测与断点 | [12 月 17 日路径表](docs/EXPERIMENT_HANDOFF_20261217.md#paths)列出共享盘、028 双根和 4090。历史批次查[实验索引](experiments/README.md)和本地 `runs/handoff_20261204/交接核查.md` |

恢复时从归档引用导出相应版本，并将历史绝对路径映射到实际存储位置。
