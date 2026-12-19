# 开发与复现指南

[项目首页](../README.md) · [双臂操作](dual.md) · [单臂实验](single-arm.md)

## 从哪里改

[app.py](../app.py) 处理桌面启动、端口和数据目录。[web.py](../shifang/web.py) 注册页面和命令接口，每个服务实例按需初始化实验会话。在仓库根目录用 `python app.py --open` 启动。普通首页进入双臂，旧的 `/?model=local` 和 `/?push=local` 链接仍进入单臂盲测。使用 `--layout` 导入单臂桌面快照时，启动器会打开 `/probe`。

| 想调整的内容 | 文件 |
| --- | --- |
| 中文指令、输入提示与鼠标交互 | [指令解析](../static/dual/intent.js)、[页面控制](../static/dual/dual.js)、[共享渲染](../static/shared/rig.js) |
| 双臂参数检查、示范保存和模型版本 | [请求配置](../shifang/dual/config.py)、[会话](../shifang/dual/lab.py) |
| 轨迹拟合、夹爪方向和补充推障 | [模仿学习](../shifang/dual/policy.py)、[动作规划](../shifang/dual/planning.py) |
| 试提、交付和被干扰后的动作切换 | [任务控制](../shifang/dual/task.py) |
| 机器人结构、接触与传感器 | [机构模型](../shifang/physics/arm.xml)、[共享物理模块](../shifang/physics/)、[双臂场景](../shifang/dual/world.py) |
| 权重和资源路径 | [项目路径](../shifang/paths.py)、[载荷训练子进程](../shifang/training/jobs.py) |

## 训练哪一个模型

双臂主任务先用本机成功示范拟合的轨迹模型清障。复扫仍受阻时，补充推移使用仓库发布的动作价值网络。推障偏好页训练的本机网络供单臂盲测使用。载荷模型可在双臂和单臂实验设置中选择。网页会话和命令行离线实验分别保存结果，命令行输出不会自动替换网页权重。

在仓库根目录，使用安装了相应依赖的 Python 解释器。旧的根目录脚本已改为模块命令。

| 功能 | 运行命令 | 说明 |
| --- | --- | --- |
| 双臂轨迹训练与迁移检查 | `python -m unittest tests.test_dual.DualTest.test_physics_training_and_transfer` | [自动化轨迹](../datasets/dual-smoke.json)，不写入学生档案 |
| 采集与训练载荷 | `python -m shifang.training.collect_contact --help`、`python -m shifang.training.train_contact --help` | [载荷训练和闭环评测](contact.md)，训练需 PyTorch |
| 推障反馈 | `python -m shifang.training.train_push` | [推障数据与训练](push-training.md) |
| 碰撞分类 | `python -m shifang.training.train_clearance` | [碰撞数据与训练](clutter.md) |
| 载荷和推障评测 | `python -m benchmarks.contact`、`python -m benchmarks.push` | 默认评测发布模型 |
| 单臂基线 | `python -m benchmarks.probe`、`python -m benchmarks.clutter` | [试提协议](protocol.md) |
| 早期实验 | `python -m benchmarks.assistant`、`python -m benchmarks.learning` | [桌面助手](assistant.md)、[方块学习](learning.md)、[方块课堂实验](experiment.md) |

## 数据边界与检查

`datasets/` 和 `models/` 是受版本控制的复现材料。采集、训练及评测默认输出到 `data/`，同名离线输出可能被后续运行覆盖。保留多次训练时为每次指定独立的输出目录。网页的 `--data` 选项只改变网页会话根目录，双臂数据在其中的 `dual/`，推障偏好在 `push/`，接触训练在 `training/`。测试使用临时目录。

```powershell
python -m unittest discover -v
node --test tests/intent.test.mjs tests/api.test.mjs
```

第二条命令用于验证中文指令和断线处理，建议使用 Node.js 24。运行网页不依赖 Node.js。自主执行中单次推进请求断线时，页面会读取同一场景的最新状态，避免重复发送上一个动作。改动静态资源后，启动新服务，在双臂页依次验证“拿跟笔过来”和“拿笔记本过来”，再用容器任务检查干扰后的复测。
