# 拾方 · 双臂具身智能实验室

在 MuJoCo 仿真中，用鼠标教两只机械臂清理桌面。机器人随后通过试提辨识载荷，选择符合要求的物品并送到交付区。实验者可以在执行中挪动物品，观察机器人如何重新定位、复测和调整落点。

![右臂搬运食品盒，交付中心被占用后转向备用落点](docs/images/dual-delivery.png)

## 启动

Windows 安装 Python 3.12 后，双击 **[启动实验室.bat](启动实验室.bat)**。首次运行需要联网安装依赖。使用支持 WebGL 2 的浏览器，每个数据目录只开一个实验标签页。默认进入 [双臂实验](http://127.0.0.1:5178/dual)，端口占用时以启动器打开的地址为准。

也可以在仓库根目录执行以下命令。macOS 和 Linux 将 `.venv\Scripts\python.exe` 换成 `.venv/bin/python`。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py --open
```

## 三维警务台

从顶部导航进入[三维警务台](http://127.0.0.1:5178/duty)。选择物证流转、出警装备配发、失物招领或自建现场。在物证流转中输入“把存有监控录像的那件送检，再把拭子筒交给我”，点击「理解并执行」。语义调度使用本机 Ollama 对话模型，未安装时可展开「手动调度」。见[场景编辑、模型设置与实测记录](docs/duty.md)。

![三维警务台](docs/images/duty.png)

## 完成一次双臂实验

1. **示范清障**。选择布局 0 和镜像联动，降至 28 mm。用鼠标按住左夹爪，缓慢向左拖到 X 约 −260 mm。确认两个障碍物都离开圆圈后升回 140 mm，填写成员代号并保存。滚轮调节高度，Q / E 旋转夹爪。
2. **训练与对照**。点击「训练双臂模型」，再点「换一组」和「自主清障」。用「6 组迁移对照」比较原轨迹重放与模型在陌生布局、不同摩擦条件下的表现。
3. **执行完整任务**。输入“我饿了，找最重的食品盒”或“我渴了，至少 200 克水”，按回车。观察清障、试提、载荷估计和交付。没有本机模型时，系统明确标注使用[自动化测试轨迹](datasets/dual-smoke.json)拟合的清障模型。
4. **主动干扰**。抓取前拖走样本，或在搬运时把便签拖到 OUT 中心，再松开鼠标。查看决策记录和重规划次数，结束后导出实验记录。夹持中的物体暂时锁定。

**点名取物**可输入“拿跟笔过来”或“拿笔记本过来”。该模式按关键词匹配八件桌面物品之一，使用仿真位姿与几何尺寸直接抓取，跳过清障和估重。做训练效果对照时请使用上面的容器任务。

## 双臂主动探索

双臂容器任务默认使用不确定性估重与离线强化学习。点「实验设置」→「载入临界重量示例」，可查看机器人复测、估计误差和选择交付时的动作价值。184 个配对仿真场景中，新策略正确处理 180 个，双臂优化窗口规则正确处理 165 个，均含 40 次正确拒交。参见[训练方法、压力测试与逐轮记录](docs/dual-exploration.md)。

## 滑移估重对照

固定工位低摩擦测试中，新策略在 120 个新场景中完成 120 次正确交付，原规则 68 次，复测力公式 112 次。常规摩擦下三者持平。在「模型训练」页的「滑移估重与规则对照」表下可用相同场景试跑。参见[训练、逐轮评测与门槛附近的误差](docs/slip.md)。

## 实验与代码

| 实验 | 页面 | 说明与复现 | 实现 |
| --- | --- | --- | --- |
| 双臂轨迹学习与交付 | `/dual` | [操作、模型和迁移对照](docs/dual.md) | [双臂控制](shifang/dual/) |
| 载荷模型训练 | `/training` | [训练数据、摩擦与误差](docs/contact.md) | [训练](shifang/training/) · [推理](shifang/contact/) |
| 推障偏好训练 | `/push` | [人工反馈与动作评测](docs/push-training.md) | [推障规划](shifang/push/) |
| 单臂对照 | `/probe` | [单臂实验](docs/single-arm.md) · [干扰实验](docs/clutter.md) · [试验协议](docs/protocol.md) | [单臂控制](shifang/probe/) |

双臂轨迹拟合、推障训练和已发布模型推理只需基础依赖。重新训练载荷网络时，另执行 `.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt`。模型使用范围、命令行入口和评测方法见[开发与复现指南](docs/development.md)。

## 数据与版本

- `main` 为当前开发入口。[datasets/](datasets/) 保存发布数据，[models/](models/) 保存发布权重和评测记录。
- [课程报告 V2 补充实验归档](experiments/report_v2/) 保存多种子模型、基线与消融、配对统计、参数敏感性、双臂迁移、接触失败归因的原始记录及复现脚本；实验采用历史提交 `bf7e307`。
- 本机示范、训练和回放写入 `data/`，由 Git 忽略。备份时复制整个目录。运行 `python app.py --data data/group-02 --open` 可为另一组实验建立独立档案。
- 早期原型保留在 [shifang/legacy/](shifang/legacy/)，可单独访问 [桌面助手](docs/assistant.md)（`/assistant`）和 [方块示范学习](docs/learning.md)（`/learning`）。两者的训练记录与双臂分开。

仿真使用 [MuJoCo](https://github.com/google-deepmind/mujoco)，前端随仓库提供 Three.js 及其 [MIT 许可](static/vendor/three.LICENSE)。
