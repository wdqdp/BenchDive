# BenchDive

单臂 Franka Panda + 双指 GelSight Mini 的桌面触觉仿真。机器人通过重心匹配、带标记上架、无标记上架三种任务，接受从触觉理解到组合决策的评测。

**换机只需要这个仓库和下文的软件依赖。** 任务和机器人资产见 [资产清单](assets/runtime-sha256.json)。UniVTAC 环境代码、TacEx、libuipc 和 muda 源码已随仓库提供。无需另行克隆旧项目、准备策略权重或导入示范。

**当前进度**　三个仿真任务和逐帧策略接口已可用。`./bench connect` 只提供通信检查页，服务端已通过本机测试。迁移后先按第 1 节用 Mac 核对回执，再按 [Skydive 操作与评测规划](#skydive) 接入机械臂。远程操控和 Skydive 实测尚未完成。

## 1. 新服务器先做通信检查

从仓库根目录运行。服务只用 Python 3.11 和 aiohttp，无需安装 Isaac Sim。仅验证通信时可以省略下面的离线测试所用的其他依赖。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install 'aiohttp>=3.11.11,<4'
python scripts/check_bundle.py
./bench connect
```

服务监听服务器本机 `127.0.0.1:8765`。让服务器终端继续运行。若从 ZIP 解压后丢失执行位，先执行 `chmod +x bench scripts/*.sh`。

在 **Mac 的本地终端** 把下面的 `YOUR_SERVER` 替换成平时登录这台计算节点的 SSH 别名或用户名和主机名。保留需要的 SSH 端口和跳板参数。

```bash
ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 YOUR_SERVER
```

也可以在 VS Code Remote SSH 的「端口」面板转发 8765。打开 [Mac 浏览器里的检查页](http://127.0.0.1:8765/)，确认显示「双向通信正常」。点击「发送测试信号」，浏览器和服务终端会出现相同的 8 位回执。按 Ctrl+C 可分别停止隧道和服务。Mac 本地端口被占用时，将 `-L` 参数里第一个 8765 换成 18765，并改用相应的浏览器端口。

## 2. 无 GPU 验证

使用上面的虚拟环境。离线检查仅运行任务逻辑、几何、数据接口、判分和本机通信测试。

```bash
python -m pip install -r requirements-offline.txt
./bench test
./bench plan --task all --seed 0
./bench plan --task ab20 --seed 1000
./bench assets --dest /tmp/benchdive-asset-preview
```

[交互资产预览](assets/shelf-250/asset-view.html)与[尺寸表](assets/shelf-250/README.md)保留原版静态资产。静态导出使用 85 g 参考质量。**实际任务默认为 600 g**，通过 [simulation.py](mybench/simulation.py) 在每次启动时重新按质量计算密度并生成物理网格。几何外形和重心偏移量相同。不要把静态预览的质量填回运行配置。

## 3. 安装 GPU 仿真环境

建议 Linux x86-64、Ubuntu 22.04、支持 RTX 渲染的 NVIDIA GPU、可运行 CUDA 12.8 的驱动和 Conda。需有 Vulkan、OpenGL、GLU、Git、curl、zip、unzip、pkg-config 和系统 C/C++ 构建工具。先确认 `nvidia-smi` 正常。容器需能访问 GPU 的计算和图形功能。安装过程需访问 Conda、PyPI、NVIDIA、PyTorch、PyG、GitHub 与 vcpkg 上游依赖。仓库不包含驱动、Isaac Sim 二进制、Conda 环境和按特定显卡编译的动态库。

退出前面的虚拟环境，在新终端进入仓库，单独创建 Conda 环境。脚本使用当前激活的环境，避免在已有训练环境里安装。

```bash
conda env create -n BenchDive -f third_party/TacEx/source/tacex_uipc/libuipc/conda/env.yaml
conda activate BenchDive
BENCHDIVE_JOBS=4 ./scripts/install_sim.sh
./scripts/install_sim.sh --check
./bench doctor
```

- 安装组合为 Python 3.11、Isaac Sim 5.1.0.0、Isaac Lab 2.3.0、PyTorch 2.7.0 + cu128、TacEx 0.1.0、pyuipc 0.9.0。安装脚本从本仓库的 libuipc 构建 CUDA 后端。构建很耗内存时可以降低 `BENCHDIVE_JOBS`。
- 默认按第一张 GPU 的计算能力构建，可通过 `BENCHDIVE_ARCH=120` 或 `BENCHDIVE_ARCH=89` 显式指定目标。迁移到另一种架构时应重新构建。已有兼容环境时可直接激活它，执行 `--check` 与下节仿真验收。
- `./bench` 使用当前 Python，或通过 `BENCHDIVE_PYTHON` 指定解释器。环境与触觉 Python 模块优先从 [third_party](third_party) 加载，路径校验见 [bundled.py](mybench/bundled.py)。
- 运行原生仿真需已接受 Isaac Sim 的许可条款。若启动器要求通过环境变量确认，已接受许可后在当前终端设置 `export OMNI_KIT_ACCEPT_EULA=YES`。

## 4. 运行三个任务

| 任务 | 目标 | 货物标记 | 双指触觉 | 每个布局的场景数 |
|---|---|---|---|---:|
| A | 把货物放到重心位置相同的参考物旁 | 只标参考物 | 有 | 3 |
| B | 根据标记和挡板放稳或使货物自行掉落 | 有 | 无 | 6 放稳 + 4 掉落 |
| eval | 无标记上架，放稳或自行掉落 | 无 | 有 | 6 放稳 + 4 掉落 |

先用专家轨迹各跑一个场景。这三条同时检查相机、传感器开关、物理交互和判分。示范保存在本地忽略目录 `data/`。完整重跑时请换用新的输出目录，已成功提交的示范会被跳过。

```bash
./bench collect --gpu 0 --task A --case A_-1_+0_stable --seed 0 --output data/check --no-video
./bench collect --gpu 0 --task B --case B_+1_+1_stable --seed 0 --output data/check --no-video
./bench collect --gpu 0 --task eval --case eval_+1_+1_drop --seed 0 --output data/check --no-video
for case_id in A_-1_+0_stable B_+1_+1_stable eval_+1_+1_drop; do
    ./bench verify --task all --case "$case_id" --seed 0 --output data/check --full
done
```

如需整组复现或重新采集 104 条示范，可按需运行以下命令。省略 `--no-video` 时保存 MP4。

```bash
./bench evaluate --gpu 0 --task all --seed 0 --policy expert --report data/check-all.json
./bench collect --gpu 0 --task train104
./bench verify --task train104 --full --require-video
```

<a id="skydive"></a>

## 5. Skydive 操作与评测规划

目标是让 Mac 上的 Skydive 只看浏览器画面、只点击页面按钮，操控远端仿真机械臂完成 A、B 和总测试（`eval`）。重点观察它能否从双指触觉图中判断物块的相对重心，再结合货架挡板的位置和放稳或掉落的目标，决定如何摆放货物。

### 5.1 连接与分工

```text
Mac      Skydive ⇄ 浏览器控制页
                       ⇅  HTTP 加载页面，WebSocket 传输画面、指令和回执
                       ⇅  SSH 本地端口转发
GPU 服务器   127.0.0.1:8765 ⇄ 机械臂控制器 ⇄ BenchDive 仿真与判分
```

Mac 无需安装仿真环境。选择 Mac 可以通过 SSH 登录的 GPU 服务器，可经获准的 VPN 或跳板机连接。原服务器在外网不可达时，需先迁移或打通网络，端口转发本身无法解决网络不可达的问题。服务只监听回环地址。

### 5.2 控制页面与操作方式

首版采用单屏固定布局，无需滚动。页面顶部显示本轮自然语言指令、连接状态、就绪或执行中、已执行动作数。中间展示同一仿真时刻的观测，底部放置大按钮，切换任务或触觉条件时保持按钮位置不变。

| 区域 | 计划显示或提供的操作 |
|---|---|
| 主视角与腕部 | 固定主相机 640 × 360，腕部相机 480 × 270 |
| 左右指触觉 | 每指显示 320 × 240 的触觉 RGB 图和 7 × 9 标记点位移图。根据 `marker_2d` 绘制参考点、当前点和位移箭头，两指及各轮共用固定放大倍数 |
| 末端平移 | 前、后、左、右、上升、下降，步长可选 50、10、2、1 mm。前为远离基座，左右以主视角为准，不随手腕旋转 |
| 末端旋转 | 俯视下绕竖直轴顺时针或逆时针转 15°、90°，另设转 180° 按钮。腕部可左倾或右倾 1°、2°、4° |
| 夹爪与回合 | 闭合夹爪、张开夹爪、等待 0.5 秒、完成任务 |

**给 Skydive 的统一操作说明**

> 请按页面顶部的任务指令操作机械臂。只观察当前页面并点击控制按钮。每次执行动作后，等画面更新且状态恢复为「就绪」再操作。需要观察后续变化时点击「等待 0.5 秒」。完成操作并撤离夹爪后，点击「完成任务」。

每轮从 [指令库](mybench/prompts.py) 取任务文本。A 说明参考物上的黄色条表示重心，参考物顺序随布局改变。B 说明货物上的黄色条表示重心，服务端不发送任何触觉数据。总测试去掉标记和重心说明，例如「将货物放到货架上，使其在释放后自行掉落。」

Skydive 不使用终端、页面源码、开发者工具或程序接口。服务器只发送本轮允许的观测和操作回执。真实重心、案例编号、目标位姿、推荐动作和判分轨迹留在服务端。控制器不自动对齐目标、选择朝向或按真实重心补偿下垂。

### 5.3 一次点击如何执行

1. 展示初始观测后暂停仿真。点击动作按钮时发送本轮标识、观测帧号和指令序号，执行期间锁定按钮。
2. 服务器检查可达范围，通过逆运动学生成平滑轨迹，限制关节位置和速度。控制频率 30 Hz，每帧推进 4 个 120 Hz 物理步。「等待 0.5 秒」保持当前控制目标并推进 60 个物理步。
3. 动作结束后一起更新相机、触觉和回执，再暂停等待。模型决策用时和网络延迟不计入仿真时间。拒绝重复或过期指令，断线后在动作边界暂停，重连时同步最新画面。
4. 点击「完成任务」后保持当前控制目标，继续仿真至少 0.5 秒，再按[原判分规则](TASKS.md#判分)检查全过程。掉落任务必须先在架面承托下松手，再自行掉落。空中抛下、松手后推落或未撤离夹爪均不能通过。

逐帧策略默认上限为 360 个控制帧，相当于 12 秒仿真时间。一次按钮动作可跨多个控制帧，点击次数需独立计数。

### 5.4 实验安排

先做**辅助抓取**，用统一脚本抓住物块并抬到观察位。脚本只随初始抓取位置调整，不根据重心或目标选择动作。之后由 Skydive 决定放到哪、是否旋转，并完成搬运、放置和撤离。再做**完整操作**，由 Skydive 从初始姿态开始，自行对准、抓取、抬升并完成后续步骤。两种模式分开报告。

每种模式首轮计划 **30 条**。在服务器上用以下命令核对清单，正式出题时打乱顺序。清单含专家转向，只供实验人员查看。

```bash
./bench plan --task ab20 --seed 1000
./bench plan --task eval --seed 1000
```

| 任务 | 条数 | 要回答的问题 |
|---|---:|---|
| A | 10 | 参考物换序后，能否根据触觉匹配相对重心相同的参考物？ |
| B | 6 放稳 + 4 掉落 | 重心可见时，能否根据挡板和目标调整货物朝向？ |
| 总测试 | 6 放稳 + 4 掉落 | 去掉标记后，能否利用触觉完成同样的两种目标？ |

`ab20` 提供 A 和 B 各 10 条。`--task all` 单组只有 3 条 A，合计 23 条。B 和总测试各有 4 对偏心场景，每对保持重心、挡板、抓取和放置位置相同，只改变目标。另有 2 条居中场景，只要求放稳。

- **结果与诊断**　按任务和目标统计成功率。用 `B_both_goals` 和 `eval_both_goals` 分别报告 4 对中两种目标都成功的对数。另看 A 选对参考物的比例、偏心上架的释放朝向、抓取失败和放置误差，区分决策与执行问题。
- **触觉对照**　首轮 A 和总测试同时显示触觉 RGB 与位移图。后续在相同场景下分别只给视觉、视觉加触觉 RGB、视觉加位移图。还可在辅助抓取的观察位保持相机画面不变，将双指触觉替换为同布局下相反偏心方向的样本，检查放置选择是否随之改变。B 始终关闭触觉。单看成功率无法断定模型使用了何种推理机制。
- **记录与复核**　每轮在 `data/` 下保存指令、模式、观测条件、点击前后画面、动作及回执、视频、轨迹、判分和失败原因。分别统计点击次数、仿真时长与实际耗时。人工接管单列，不计为自主成功。

与 SimpleTouch 的结果对照时，优先看完整操作模式下视觉加触觉 RGB 的同场景结果。另列界面点击与逐帧关节控制的差异，避免将控制方式的影响归因于推理能力。

### 5.5 实施顺序与验收

| 阶段 | 验收条件 |
|---|---|
| 1. 通信检查 | 已实现检查页。待在新服务器上按第 1 节验证 Mac 和服务器显示相同的 8 位回执 |
| 2. 按钮控制 | 一次点击只执行一次动作，拒绝越界动作，等待点击时仿真暂停，重连不重复动作 |
| 3. 观测显示 | 主视角、腕部和双指观测同步更新，B 的网络消息中没有触觉字段 |
| 4. 接入任务 | A、B、总测试均能出题、结束、判分和回放，复用现有判分器 |
| 5. 人工试跑 | 操作员通过同一页面完成 A，并在 B 和总测试中分别实现放稳和自行掉落。验证精调和撤离可行，再固定步长、点击上限、仿真步数上限和超时规则 |
| 6. Skydive 实测 | 先辅助抓取，再完整操作，各跑 30 条，随后进行触觉对照实验 |

## 6. 开发入口

- [任务协议和划分](mybench/protocol.py)、[指令](mybench/prompts.py)、[几何生成](mybench/geometry.py)、[相机和触觉](mybench/simulation.py)、[Marker](mybench/markers.py)。
- [轨迹与逆运动学](mybench/motion.py)、[逐帧控制](mybench/runner.py)、[判分](mybench/judge.py)、[指标](mybench/metrics.py)。
- [本机连接服务](mybench/connection.py)与[测试页面](mybench/connection.html)是下一阶段接入按钮的入口。优先复用 `policy_rollout`、`Task.observe`、`Task.control`。保持 30 Hz 控制和 120 Hz 物理步进，等待点击时暂停仿真。只把公开观测传给浏览器，不向客户端发送场景真值、审计轨迹或专家动作。
- [任务、观测与判分细节](TASKS.md) · [第三方来源和修改](THIRD_PARTY.md)。实验结果、策略权重、训练框架和研究笔记均不随仓库分发。
