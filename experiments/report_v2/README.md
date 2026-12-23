# 拾方课程报告补充实验（V2）

本目录归档《面向人机协作的桌面具身智能操作系统设计与实验研究》第二版报告补做的实验脚本、训练权重、原始逐轮日志和结果表。所有仿真基于历史代码提交 [`bf7e307`](https://github.com/huhu389/Embodied_Intelligence/tree/bf7e3071630a5542c03a901fdfe70d767ebbda69)。仓库随后进行过目录重构，复现实验应使用该历史提交。

## 文件索引

| 实验 | 脚本与记录 | 内容 |
|---|---|---|
| A 多种子 | [`train_seeds.py`](train_seeds.py)、[`models/`](models/)、[`logs/A.jsonl`](logs/A.jsonl) | 15个接触网络、5个推障网络；1800轮固定工位及600轮新横移任务 |
| B/C 基线、消融与配对检验 | [`run_experiments.py`](run_experiments.py)、[`logs/BC.jsonl`](logs/BC.jsonl) | 1258个作业键，包含夹持基线、54轮消融、全候选随机推移及120个新布局的四策略交付对照 |
| D 参数敏感性 | [`logs/D.jsonl`](logs/D.jsonl) | 1200轮固定/横移试验和54轮含历史信念的权重试验 |
| E 双臂轨迹迁移 | [`dual_transfer.py`](dual_transfer.py)、[`dual_alignment_check.py`](dual_alignment_check.py)、[`logs/dual_demonstrations.json`](logs/dual_demonstrations.json)、[`logs/dual_transfer.json`](logs/dual_transfer.json)、[`logs/dual_raw_aligned.json`](logs/dual_raw_aligned.json) | 5条脚本化示范，24布局×4策略及额外24轮绝对重放对齐核查；拟合系数见`models/dual_transfer.npz` |
| F 失败分析 | [`instrument_failure.py`](instrument_failure.py)、[`logs/F.jsonl`](logs/F.jsonl)、[`logs/failure_frames/`](logs/failure_frames/) | 144轮失败场景原始逐帧接触力、切向相对速度、姿态及复跑一致性 |
| 数据处理 | [`analyze_results.py`](analyze_results.py)、[`export_result_tables.py`](export_result_tables.py)、[`results.json`](results.json)、[`episode_results.csv`](episode_results.csv)、[`result_tables/`](result_tables/) | 逐轮结果、各随机种子统计、置信区间、McNemar 检验、Holm 校正、敏感性和失败归因汇总 |
| 前期补充及功能验证 | [`prior/`](prior/) | 第一版报告所用80轮学习推障补测、144轮失败复跑及代表性仿真验证的原脚本与日志 |

[`manifest.json`](manifest.json) 是实验完成时的原始清单，保留当时的代码版本、训练/仿真环境、模型及数据 SHA-256、完整性检查结果，同时保留当时生成报告所用部分本地文件的哈希以供追溯。[`release_sha256.json`](release_sha256.json) 是本次归档内所有文件的 SHA-256 清单（自身除外）。本目录的实验脚本、模型、逐轮数据和汇总表均按原文件归档。

## 核验已归档的数据

在当前仓库根目录执行：

```powershell
python experiments/report_v2/verify_archive.py
```

该命令无需安装 MuJoCo 或 PyTorch，检查归档文件哈希、全部作业数量、权重与评测日志的一致性及原失败回合复跑结果。

## 复现实验

原始脚本按当时的工作区结构定位仓库和输出目录。为使脚本与归档版本完全一致，请建立独立工作区并将历史源码检出为 `Embodied_Intelligence`，将本目录复制为 `report_work/v2`。

以下是 Windows PowerShell 示例。`$workspace` 应为新目录，且具备 Python 及相应依赖。Linux/macOS 下可按相同相对路径布置目录并执行等效 Python 命令。

```powershell
# 在已检出此归档的仓库根目录执行
$repo = (Get-Location).Path
$archive = Join-Path $repo 'experiments/report_v2'
$workspace = Join-Path (Split-Path $repo -Parent) 'shifang-report-reproduction'
New-Item -ItemType Directory -Force (Join-Path $workspace 'report_work') | Out-Null
git worktree add --detach (Join-Path $workspace 'Embodied_Intelligence') bf7e3071630a5542c03a901fdfe70d767ebbda69
Copy-Item -LiteralPath $archive -Destination (Join-Path $workspace 'report_work/v2') -Recurse
Copy-Item (Join-Path $archive 'prior/validation.json') (Join-Path $workspace 'report_work/validation.json')
Set-Location $workspace

# 先从已归档的逐轮日志和权重复算统计，不运行训练或物理仿真
python report_work/v2/analyze_results.py
python report_work/v2/export_result_tables.py
```

仿真依赖为 Python 3.13.5、MuJoCo 3.3.7、NumPy 2.2.6；接触网络复训使用 Python 3.11、PyTorch 2.6.0+cu124（CUDA GPU），具体训练与验证指标保存在每个模型的 `metrics.json` 或 `push.json` 中。训练种子为 `17, 23, 42, 73, 101`。

若需要从头重新生成权重和逐轮数据，请再建一个独立工作区，将归档中的九个原始 Python 实验脚本复制到其 `report_work/v2`（不复制已完成的 `models/` 和 `logs/`），创建空的 `models/`、`logs/` 和 `figures/` 目录。按上述方法检出历史源码，并执行下列命令；如使用两个解释器，可分别设置 `$sim` 和 `$train`。

```powershell
$sim = 'python'
$train = 'python'
& $train -u report_work/v2/train_seeds.py --kind contact
& $sim -u report_work/v2/train_seeds.py --kind push
& $sim -u report_work/v2/run_experiments.py BC --workers 12
& $sim -u report_work/v2/run_experiments.py A --workers 12
& $sim -u report_work/v2/run_experiments.py D --workers 8
& $sim -u report_work/v2/dual_transfer.py
& $sim -u report_work/v2/dual_alignment_check.py
& $sim -u report_work/v2/run_experiments.py F --workers 4
& $sim report_work/v2/analyze_results.py
& $sim report_work/v2/export_result_tables.py
```

运行器支持从已有成功作业继续。复训可能因硬件、CUDA/PyTorch 版本及浮点实现产生差异，请以重新生成的真实日志为准。原 `verify_experiments.py` 是生成本次实验清单的内部核验脚本，依赖原报告 Markdown 文件；本归档使用独立的 `verify_archive.py` 完整性检查，无须报告源文件。使用 `make_figures.py` 生成统计图时，先将前期验证日志复制到工作区的 `report_work/validation.json`，安装 matplotlib、Pillow 并准备中文字体。

`prior/supplementary_eval.py` 及 `prior/supplementary_20261221.jsonl` 原始对应 `report_work/revision/`，`prior/verify_cases.py` 与 `prior/validation.json` 原始对应 `report_work/`。复跑前期实验时将它们复制到相应位置，使用同一个历史版本仓库，保留归档日志。

## 统计及边界

固定工位场景种子为9800000–9800059；原横移15000000–15000039；新增横移15000100–15000219；双臂测试620000–620023。随机选档和随机推移分别使用独立的场景种子加190000000、230000000的随机数流。所有学习策略的五种子结果报告样本标准差，横移交付率使用Wilson 95%置信区间，按同一布局做配对精确McNemar检验及Holm校正。

原始仿真、原发布权重和原数据集均保留在历史提交。新增结果中120个新横移布局的原策略、几何规则、学习推障与随机可行推移分别完成100、111、109和109次交付。几何规则与学习推障的配对差异未达显著性（校正p=0.500）。双臂示范来自脚本化轨迹，接触诊断使用仿真真值，实验范围限于仿真任务；不包含真人受试者或实体机械臂实验。
