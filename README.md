[简体中文](README.md) | [English](README_EN.md)

# 广生医疗科技

### AI 染色体核型分析系统

> 从显微镜视野到单条染色体、标准核型图与辅助筛查报告的智能分析工作台

**Author / 作者：** ZENG, Zhenhua · Guangdong Medical University

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![PyQt5](https://img.shields.io/badge/UI-PyQt5-41CD52?logo=qt&logoColor=white)
![PyTorch](https://img.shields.io/badge/AI-PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/GPU-CUDA%2011.1-76B900?logo=nvidia&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%20via%20WSL2%20%7C%20Linux-FCC624?logo=linux&logoColor=black)

广生医疗科技是一套面向染色体核型分析的医工交叉项目。系统以 **PyQt5 桌面工作台**为交互入口，整合图像筛选、质量增强、背景去除、染色体检测与分割、逐条分类、配对计数、异常筛查、标准核型图生成和病例报告等功能。

项目重点处理染色体的弯曲、交叉、粘连与成簇等常见难点，将原本分散的图像处理模型串联为可视化流程，并保留人工标注、纠错与病例复核入口。

项目支持两种主机运行方式：在 **Linux 中原生运行**，或在 **Windows 中通过 WSL2 运行**。在 Windows 上不需要、也不建议另建原生 Windows Python 环境；Windows 路径、Linux 依赖与 GPU 环境统一放入 WSL2 管理。

## 模型权重

本项目的部分模型权重已上传至 Hugging Face：[AI_ChromosomeKaryotypeAnalysisGDMU](https://huggingface.co/CarmeloAnthony/AI_ChromosomeKaryotypeAnalysisGDMU/tree/main)。

> [!IMPORTANT]
> 本项目用于科研、教学和技术验证，不替代细胞遗传学专家或临床医师的诊断。任何实际医疗应用都必须经过独立验证、专业人员复核，并满足适用的数据安全、隐私保护和医疗器械法规。

## 演示

[![点击播放产品演示视频](./img/demo-poster.jpg)](./img/demo.mp4)

[▶ 观看或下载产品演示视频（约 64 秒，1080p）](./img/demo.mp4)

演示视频展示了项目从病例图像导入、智能处理、单条染色体分析到标准核型图和报告输出的完整产品形态。

## 核心能力

| 能力 | 说明 |
| --- | --- |
| 病例图像初筛 | 从批量视野中筛选图像质量更适合后续分析的样本，并支持批量处理模式。 |
| 图像质量增强 | 通过对比度调节、去模糊和细节增强，使染色体带纹更清晰。 |
| 去背景与去杂质 | 分割背景、细胞核及杂质区域，突出染色体前景。 |
| 目标检测与实例分割 | 定位不同方向的染色体，处理交叉、粘连、重叠及成簇目标。 |
| 单条染色体分离 | 输出可继续用于计数、质控和分类的单条染色体图像。 |
| 自动分类与配对 | 结合 ResNet、DenseNet 等模型完成染色体类别判断与核型图排列。 |
| 数量与异常辅助筛查 | 根据分割与分类结果提示染色体数量或异常候选，供人工复核。 |
| 标准核型图 | 按染色体类别排列并生成标准核型分析图。 |
| 病例与报告 | 提供病例总览、历史记录、报告字段编辑、保存与导出入口。 |
| 人工标注与修正 | 集成标注界面，对复杂场景进行标签补充、分割修正和结果复核。 |

## 分析流程

```mermaid
flowchart LR
    A[原始显微图像] --> B[病例初筛]
    B --> C[对比度增强 / 去模糊]
    C --> D[去背景与语义分割]
    D --> E[旋转目标检测]
    E --> F[实例分割与轮廓重建]
    F --> G[单条染色体分类 / 配对]
    G --> H[数量与异常辅助筛查]
    H --> I[标准核型图与病例报告]
    G -. 人工复核 .-> I
    F -. 标注修正 .-> F
```

### 典型处理样例

下表图片来自仓库内的代表性样例，用于展示各阶段输出形态；不同图片不保证来自同一病例。

| 原始显微视野 | 质量增强 | 分割掩码 | 单条染色体 | 标准核型图 |
| :---: | :---: | :---: | :---: | :---: |
| <img src="./img/workflow/sample-plate.jpg" width="180" alt="原始显微视野"> | <img src="./img/workflow/enhanced.jpg" width="180" alt="质量增强"> | <img src="./img/workflow/segmentation-mask.jpg" width="180" alt="分割掩码"> | <img src="./img/workflow/segmented-result.jpg" width="130" alt="单条染色体"> | <img src="./img/workflow/karyotype.jpg" width="180" alt="标准核型图"> |

## 界面展示

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./img/screenshots/dashboard.png" alt="主工作台" width="100%">
      <br><b>主工作台</b><br>
      病例导入、初筛、图像增强、计数、核型图与批量处理
    </td>
    <td width="50%" align="center">
      <img src="./img/screenshots/report-editor.png" alt="病例报告编辑" width="100%">
      <br><b>病例与报告编辑</b><br>
      检查信息、核型图选择和报告字段编辑
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="./img/screenshots/annotation.png" alt="人工标注与复核" width="78%">
      <br><b>人工标注与复核</b><br>
      面向复杂染色体场景的标签、边界与结果修正
    </td>
  </tr>
</table>

## 技术架构

| 层次 | 主要技术 | 仓库位置 |
| --- | --- | --- |
| 桌面交互层 | PyQt5、QGraphicsView、图像浏览与病例管理 | `Chrome_UI_ZZH/UIproject/mainproject_fullscreen.py`、`UIFunction.py` |
| 深度学习基础 | PyTorch、torchvision、CUDA 11.1、NumPy、OpenCV、scikit-image、Pillow | `Chrome_UI_ZZH`、`Chrome_Lib_ZZH` |
| 初筛与图像恢复 | 预筛选模型、MPRNet、对比度增强与去模糊流程 | `UIFunction.py`、`Chrome_Lib_ZZH/MPRNet` |
| 语义分割 | U-Net、ResNeXt50-UNet+、SegFormer / MMSegmentation | `6_backbone`、`MPRnSeg`、`Chrome_Lib_ZZH/mmseg_zzh` |
| 旋转目标检测 | Oriented R-CNN、MMDetection / OBBDetection | `OBBDetection`、`Chrome_Lib_ZZH/OBBDetectionTZB*` |
| 分类与异常检测 | ResNet、DenseNet 及候选异常检测模型 | `Predict.py`、`Model`、`abnormaldetection` |
| 核型图与报告 | 分类结果排列、病例字段、标准核型图输出 | `report_main.py`、`Overview0fCases.py`、`1_VHseg0728.py` |

系统将多个计算机视觉任务串联为一条可交互流水线。各子模型可以独立训练和替换，桌面端负责组织目录、触发推理、展示中间结果，并最终汇总为标准核型图或病例报告。

## 项目结构

```text
DemoTZB/
├── Chrome_UI_ZZH/              # PyQt5 桌面端、流程控制、样例图像与模型
│   └── UIproject/
│       ├── mainproject_fullscreen.py
│       ├── UIFunction.py
│       ├── Predict.py
│       ├── report_main.py
│       ├── OBBDetection/       # 旋转目标检测
│       ├── MPRnSeg/            # 染色体分割
│       ├── abnormaldetection/  # 异常候选检测
│       └── Processed_1/        # 各阶段样例输出
├── Chrome_Lib_ZZH/             # 图像恢复、分割、检测等基础模块与权重
├── img/                        # README 使用的视频、截图、流程样例和奖状
├── README.md                   # 中文说明
└── README_EN.md                # English documentation
```

## 跨平台环境与 WSL 运行说明

### 支持的运行方式

| 主机系统 | 运行方式 | 图形界面 | 说明 |
| --- | --- | --- | --- |
| Linux | 在原生 Ubuntu 22.04 环境中直接运行 | Linux 桌面或兼容的 X11/Wayland 会话 | 推荐用于服务器、长期实验和模型开发。 |
| Windows 10/11 | 在 WSL2 Ubuntu 22.04 中运行 | Windows 11 使用 WSLg；Windows 10 通常需 X Server | 支持在 Windows 主机上使用项目，但实际代码和模型仍运行于 WSL2 Linux 环境。 |
| 原生 Windows | 当前不作为正式运行路径 | - | 不提供可直接替代 WSL 的原生 Windows Python/CUDA 运行说明。 |

### 为什么使用 WSL

项目既可以在 **原生 Linux** 上运行，也可以在 **Windows Subsystem for Linux（WSL2）中的 Ubuntu 22.04** 上运行。WSL 在 Windows 上提供 Linux 内核和命令行环境，因此 Windows 用户无需重新搭建原生 Windows 版依赖，就可以直接使用项目中的 Linux 路径、Python/CUDA 扩展，以及基于 PyTorch、MMCV、MMDetection 和 MMSegmentation 的模型。

当前代码不是复制后即可在任意 Windows Python 环境直接启动的安装包，主要表现为：

- 部分训练和推理脚本依赖 Linux/WSL 路径及目录结构。
- `MMCV-Full`、`MMDetection`、`OBBDetection` 等组件可能包含与 PyTorch/CUDA 版本绑定的编译扩展。
- 部分历史脚本仍引用 `/media/hdd/segmentation/...` 等原始开发机路径。
- PyQt5 窗口需要图形显示环境；Windows 11 的 WSLg 已原生支持，Windows 10 通常需要额外配置 X Server。
- 原始工作目录放在 Windows 的 E 盘，在 WSL 中映射为 `/mnt/e/...`。路径区分大小写，请以实际仓库目录为准。

### 已验证的原运行环境

仓库中的环境记录显示，原始运行环境包含以下关键组件：

| 组件 | 记录版本 |
| --- | --- |
| 操作系统 | WSL2 + Ubuntu 22.04 |
| Conda 环境 | `zzh3` |
| PyTorch | `1.10.0+cu111` |
| torchvision | `0.11.0+cu111` |
| MMCV-Full | `1.4.2` |
| MMDetection | `2.2.0` |
| MMSegmentation | `0.27.0` |
| PyQt5 | `5.15.9` |
| OpenCV | `4.9.0.80` |
| NumPy | `1.21.6` |

上述版本用于复现历史环境，不应视为所有新系统上的强制定版。若当前 GPU 驱动、CUDA 或 Python 版本不同，需要同步重建 `MMCV-Full`、目标检测和分割扩展。

### 在 WSL 中启动桌面端

如果项目位于 Windows 的 `E:\DemoTZB`，WSL 中通常对应：

```bash
/mnt/e/DemoTZB
```

示例启动命令：

```bash
cd /mnt/e/DemoTZB
conda activate zzh3

cd Chrome_UI_ZZH/UIproject
python mainproject_fullscreen.py
```

如果仓库位于其他目录，只需替换 `/mnt/e/DemoTZB`。原始环境也曾在仓库根目录运行：

```bash
conda activate zzh3
python /mnt/e/DemoTZB/Chrome_UI_ZZH/UIproject/mainproject_fullscreen.py
```

### 在原生 Linux 中启动

在 Linux 中无需 WSL，将仓库克隆或复制到任意目录并准备 Conda/CUDA 环境即可。例如：

```bash
cd ~/projects/DemoTZB
conda activate zzh3

cd Chrome_UI_ZZH/UIproject
python mainproject_fullscreen.py
```

### 运行前必须检查

1. **先备份工作目录。** 当前桌面端启动逻辑会清理或重建部分处理缓存目录，例如 `Processed_1`、`out`、`out_1` 和 `temp_image`；不要把唯一一份数据直接放在这些临时位置。
2. **检查绝对路径。** `运行介绍.txt` 中的部分历史流程仍使用 `/media/hdd/segmentation/...`。迁移到新机器后，应先在对应配置或脚本中替换为真实数据目录。
3. **检查模型权重。** 各子任务需要与代码结构匹配的 `.pth`、`.pth.tar` 或预训练文件；仅启动界面与完成全流程推理所需的条件不同。
4. **检查 GPU 与算力。** 原始 PyTorch 包采用 CUDA 11.1 构建。请确保 Windows NVIDIA 驱动、WSL GPU 透传、CUDA 兼容性和 PyTorch 版本一致，不要只在 WSL 内重复安装 Windows 显示驱动。
5. **检查图形显示。** 如果报 Qt `xcb` 或无法创建窗口，优先确认 WSLg 是否可用；Windows 10 可改用 VcXsrv，或直接在原生 Ubuntu 桌面环境运行。
6. **检查扩展兼容性。** 若出现 MMCV/CUDA 算子加载失败，应使用与当前 PyTorch、CUDA 和 Python 完全匹配的版本重新安装或编译 `MMCV-Full` 及目标检测扩展。

### 常见问题

| 现象 | 建议检查 |
| --- | --- |
| `/media/hdd/...` 不存在 | 历史流程仍使用开发机绝对路径，请映射或修改为当前数据目录。 |
| `No module named ...` | 确认已激活 `zzh3`，并检查 MMCV、MMDetection、MMSegmentation 等是否安装完整。 |
| Qt 窗口无法显示 | 检查 WSLg/X Server、`DISPLAY` 与 Qt 平台插件。 |
| CUDA 不可用或算子报错 | 检查 NVIDIA 驱动透传、`torch.cuda.is_available()` 与扩展编译版本。 |
| 处理结果为空 | 检查输入目录、模型权重、各阶段中间目录及脚本中的路径设置。 |
| Windows 盘读写较慢 | 可将仓库复制到 WSL 的 Linux 文件系统（例如用户主目录）后再测试，但需同步调整文档中的示例路径。 |

## 项目成果

项目围绕 AI 染色体核型分析完成了软件原型、演示视频、研究报告和创新竞赛展示，并获得以下奖项。点击预览可查看奖状图像，原始 PDF 保留在 [`img/awards/pdf`](./img/awards/pdf)。

<table>
  <tr>
    <td width="50%" align="center">
      <a href="./img/awards/pdf/2025-bme-national-second.pdf">
        <img src="./img/awards/2025-bme-national-second.jpg" width="88%" alt="全国生物医学工程创新设计竞赛二等奖">
      </a>
      <br><b>2025 年第十届全国大学生生物医学工程创新设计竞赛</b><br>
      二等奖
    </td>
    <td width="50%" align="center">
      <a href="./img/awards/pdf/2024-challenge-provincial-silver.pdf">
        <img src="./img/awards/2024-challenge-provincial-silver.png" width="88%" alt="挑战杯广东省赛银奖">
      </a>
      <br><b>第十四届“挑战杯”广东大学生创业计划竞赛</b><br>
      省级银奖
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="./img/awards/pdf/2024-challenge-school-silver.pdf">
        <img src="./img/awards/2024-challenge-school-silver.jpg" width="88%" alt="挑战杯校赛银奖">
      </a>
      <br><b>广东医科大学 2024 年“挑战杯”大学生创业大赛</b><br>
      校级银奖
    </td>
    <td width="50%" align="center">
      <a href="./img/awards/pdf/2024-software-design-first.pdf">
        <img src="./img/awards/2024-software-design-first.jpg" width="88%" alt="软件设计大赛一等奖">
      </a>
      <br><b>广东医科大学生物医学工程学院第八届软件设计大赛</b><br>
      一等奖
    </td>
  </tr>
</table>

## 说明与限制

- 本项目输出的是用于教学、科研和人工复核的辅助结果，不能作为独立临床诊断依据。
- 真实病例、显微镜图像和报告均可能包含敏感信息。上传到公共 GitHub 仓库前，应完成脱敏、授权确认和隐私审查。
- 仓库整合了 OpenMMLab、MPRNet、OBBDetection 等第三方开源模块，各模块继续遵循其目录中的原始许可证和引用要求。
- 历史项目材料中的性能数字没有在本 README 中作为统一基准复述；复现实验时应固定数据划分、权重版本、硬件环境和评价指标。

## 素材与来源

README 中使用的视频、截图、流程样例、奖状预览及 PDF 均集中整理在 [`img/`](./img)。具体来源与对应关系见 [`img/README.md`](./img/README.md)。

---

**Author / 作者：** ZENG, Zhenhua · Guangdong Medical University
