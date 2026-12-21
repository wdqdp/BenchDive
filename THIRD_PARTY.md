# 第三方代码与资产

本目录面向 Franka Panda、GelSight Mini 和 Taxim 的单臂任务。上游文件保留原有版权声明，各组件分别适用其原有条款。仓库未打包 NVIDIA 驱动、Isaac Sim 安装包或训练权重。对外分享前请核对各组件及资产的适用授权。

- [UniVTAC](https://github.com/univtac/UniVTAC/tree/d541e5568227ca3b66104d294f63c80acad7c52c) 的环境子集来自 `d541e5568227ca3b66104d294f63c80acad7c52c`。包含 [原许可](third_party/UniVTAC/LICENSE)、任务基类、传感器、机器人、工具、桌面、灯光和 Panda URDF。对应 URDF 网格来自同版 TacEx 的 Franka/GelSight_Mini/Gripper/meshes，放在 URDF 期待的相对位置。BenchDive 增加包入口，在 robot.py 中移除 cuRobo 初始化与重置，使用已有的解析逆运动学及逐关节控制。未使用的通用 plan_arm 接口会明确报错。
- [TacEx 版本来源](third_party/TacEx/UNIVTAC_BASELINE.md)记录了该 UniVTAC 版本所用的上游提交。这里提供其修改后的触觉源码、机器人和传感器 USD、标定文件及原生物理构建所需代码。GelSight Mini 采用 Taxim 和 FEM，未携带 Pix2Pix 模型、其他传感器资源或上游任务数据。运行所需 `dataPack.npz`、`gelmap.npy` 等属于传感器标定。TacEx 的 setup.py 中 torch-scatter 版本和 libuipc 环境 YAML 中 CUDA 工具链均调整到本项目使用的 CUDA 12.8。
- 包含 [GPU Taxim](third_party/TacEx/source/tacex/tacex/simulation_approaches/gpu_taxim/sim/LICENSE)、[Pix2Pix 源码](third_party/TacEx/source/tacex/tacex/simulation_approaches/pix2pix/pytorch_cyclegan_and_pix2pix/LICENSE)、[libuipc](third_party/TacEx/source/tacex_uipc/libuipc/LICENSE)、[Python 绑定](third_party/TacEx/source/tacex_uipc/libuipc/python/LICENSE)、[muda](third_party/TacEx/source/tacex_uipc/libuipc/external/muda/LICENSE) 与 [graph coloring](third_party/TacEx/source/tacex_uipc/libuipc/src/geometry/graph_coloring/LICENSE.md) 的许可文件。libuipc 的 external/CMakeLists.txt 使用已展开的 muda，跳过 Git 子模块初始化。另在 AffineBodyExternalWrench 的 Python 绑定中补充共用的 JSON 类型转换头文件，避免导入时函数签名解析失败。CUDA 后端在恢复场景后的第一个物理步重新检测接触，再记录摩擦接触对，防止沿用上一题的接触数据。保留构建所需源码，省略上游示例、开发测试与文档媒体。上游 README 中的完整包描述或可选功能不代表这里也有这些文件。

原始 USD 保持不变。桌面、机械臂与传感器通过各自的默认 prim 加载。上游文件中的独立演示背景和隐藏玻璃材质保留原始引用，在独立 USD 查看器打开完整文件时可能出现资源解析提示。当前任务使用本地桌面和标定，渲染器内置的 MDL 由 Isaac Sim 提供。
