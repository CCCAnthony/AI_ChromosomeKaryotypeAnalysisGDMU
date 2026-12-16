[简体中文](README.md) | [English](README_EN.md)

# Guangsheng Medical Technology

### AI-Assisted Chromosome Karyotype Analysis System

> An interactive workstation from microscope fields to isolated chromosomes, standard karyotypes, and reviewable reports

**Author:** ZENG, Zhenhua · Guangdong Medical University

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![PyQt5](https://img.shields.io/badge/UI-PyQt5-41CD52?logo=qt&logoColor=white)
![PyTorch](https://img.shields.io/badge/AI-PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/GPU-CUDA%2011.1-76B900?logo=nvidia&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%20via%20WSL2%20%7C%20Linux-FCC624?logo=linux&logoColor=black)

Guangsheng Medical Technology is an interdisciplinary biomedical engineering project for chromosome karyotype analysis. It combines a **PyQt5 desktop workstation** with a multi-stage vision pipeline covering image screening, enhancement, background removal, chromosome detection and segmentation, classification, pairing, candidate abnormality screening, karyotype generation, and case reporting.

The project specifically targets common difficulties in chromosome imaging, including bending, overlap, adhesion, and clustering. Individual models are organized into a visual workflow while keeping annotation and manual review available for difficult cases.

The project supports two host setups: **native Linux** and **Windows through WSL2**. On Windows, a separate native Windows Python environment is neither required nor recommended. Windows paths, Linux dependencies, and the GPU environment are managed together inside WSL2.

## Model Weights

Some of this project's model weights have been uploaded to Hugging Face: [AI_ChromosomeKaryotypeAnalysisGDMU](https://huggingface.co/CarmeloAnthony/AI_ChromosomeKaryotypeAnalysisGDMU/tree/main).

> [!IMPORTANT]
> This project is intended for research, education, and technical validation. It does not replace cytogenetic specialists or clinical diagnosis. Any real-world medical use requires independent validation, expert review, privacy protection, and compliance with applicable medical-device regulations.

## Demo

[![Play the product demonstration](./img/demo-poster.jpg)](./img/demo.mp4)

[▶ Watch or download the product demonstration (about 64 seconds, 1080p)](./img/demo.mp4)

The video demonstrates the product workflow from case-image import and intelligent processing to isolated chromosome analysis, standard karyotype generation, and report output.

## Key Capabilities

| Capability | Description |
| --- | --- |
| Case-image screening | Select more suitable microscope fields from a batch and support batch processing. |
| Image enhancement | Improve contrast, blur, and banding visibility before downstream analysis. |
| Background removal | Suppress background, nuclei, and impurities while retaining chromosome foreground. |
| Detection and segmentation | Locate chromosomes in different orientations and handle crossing, overlap, adhesion, and clusters. |
| Single-chromosome extraction | Produce isolated chromosome images for counting, quality control, and classification. |
| Classification and pairing | Use ResNet, DenseNet, and related models to classify chromosomes and arrange the karyotype. |
| Candidate abnormality screening | Surface chromosome-count or abnormality candidates from segmentation and classification results for manual confirmation. |
| Standard karyotype | Arrange classified chromosomes into a standard karyotype figure. |
| Case and report workspace | Provide case overview, history, report-field editing, and export entry points. |
| Annotation and review | Support labels and manual corrections for difficult images and segmentation results. |

## Analysis Pipeline

```mermaid
flowchart LR
    A[Microscope image] --> B[Case screening]
    B --> C[Contrast enhancement / deblurring]
    C --> D[Background removal and semantic segmentation]
    D --> E[Oriented object detection]
    E --> F[Instance segmentation and contour reconstruction]
    F --> G[Chromosome classification / pairing]
    G --> H[Candidate count and abnormality screening]
    H --> I[Karyotype and case report]
    G -. manual review .-> I
    F -. annotation correction .-> F
```

### Representative Processing Samples

The images below come from representative samples in the repository. They show the form of each processing stage and are not guaranteed to describe the same case.

| Microscope Field | Enhanced Image | Segmentation Mask | Isolated Chromosome | Standard Karyotype |
| :---: | :---: | :---: | :---: | :---: |
| <img src="./img/workflow/sample-plate.jpg" width="180" alt="Microscope field"> | <img src="./img/workflow/enhanced.jpg" width="180" alt="Enhanced image"> | <img src="./img/workflow/segmentation-mask.jpg" width="180" alt="Segmentation mask"> | <img src="./img/workflow/segmented-result.jpg" width="130" alt="Isolated chromosome"> | <img src="./img/workflow/karyotype.jpg" width="180" alt="Standard karyotype"> |

## Interface

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./img/screenshots/dashboard.png" alt="Main workstation" width="100%">
      <br><b>Main Workstation</b><br>
      Case import, screening, image enhancement, counting, karyotype, and batch mode
    </td>
    <td width="50%" align="center">
      <img src="./img/screenshots/report-editor.png" alt="Case report editor" width="100%">
      <br><b>Case and Report Editor</b><br>
      Examination fields, karyotype selection, and report editing
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="./img/screenshots/annotation.png" alt="Manual annotation and review" width="78%">
      <br><b>Manual Annotation and Review</b><br>
      Labels, boundaries, and result corrections for difficult chromosome scenes
    </td>
  </tr>
</table>

## Technical Architecture

| Layer | Main Components | Repository Location |
| --- | --- | --- |
| Desktop interaction | PyQt5, QGraphicsView, image browsing, and case management | `Chrome_UI_ZZH/UIproject/mainproject_fullscreen.py`, `UIFunction.py` |
| Deep-learning runtime | PyTorch, torchvision, CUDA 11.1, NumPy, OpenCV, scikit-image, Pillow | `Chrome_UI_ZZH`, `Chrome_Lib_ZZH` |
| Screening and restoration | Preliminary screening, MPRNet, contrast enhancement, and deblurring | `UIFunction.py`, `Chrome_Lib_ZZH/MPRNet` |
| Semantic segmentation | U-Net, ResNeXt50-UNet+, SegFormer / MMSegmentation | `6_backbone`, `MPRnSeg`, `Chrome_Lib_ZZH/mmseg_zzh` |
| Oriented detection | Oriented R-CNN, MMDetection / OBBDetection | `OBBDetection`, `Chrome_Lib_ZZH/OBBDetectionTZB*` |
| Classification and abnormality detection | ResNet, DenseNet, and candidate abnormality models | `Predict.py`, `Model`, `abnormaldetection` |
| Karyotype and reporting | Classification arrangement, case fields, and karyotype output | `report_main.py`, `Overview0fCases.py`, `1_VHseg0728.py` |

The system links several computer-vision tasks into an interactive pipeline. Individual models can be trained and replaced independently, while the desktop application organizes data directories, launches inference, presents intermediate results, and generates the final karyotype or report.

## Repository Layout

```text
DemoTZB/
├── Chrome_UI_ZZH/              # PyQt5 application, workflow control, samples, and models
│   └── UIproject/
│       ├── mainproject_fullscreen.py
│       ├── UIFunction.py
│       ├── Predict.py
│       ├── report_main.py
│       ├── OBBDetection/       # Oriented object detection
│       ├── MPRnSeg/            # Chromosome segmentation
│       ├── abnormaldetection/  # Candidate abnormality detection
│       └── Processed_1/        # Representative intermediate outputs
├── Chrome_Lib_ZZH/             # Restoration, segmentation, detection modules, and weights
├── img/                        # Demo, screenshots, workflow samples, and award evidence
├── README.md                   # Chinese documentation
└── README_EN.md                # English documentation
```

## Cross-Platform Setup and WSL Run Instructions

### Supported Host Configurations

| Host System | Run Mode | GUI | Notes |
| --- | --- | --- | --- |
| Linux | Run directly on native Ubuntu 22.04 | Linux desktop or compatible X11/Wayland session | Recommended for servers, long-running experiments, and model development. |
| Windows 10/11 | Run Ubuntu 22.04 inside WSL2 | WSLg on Windows 11; an X Server is usually required on Windows 10 | Windows is supported as the host, while code and models run in the WSL2 Linux environment. |
| Native Windows | Not a currently documented run path | - | No separate native Windows Python/CUDA setup is provided as a replacement for WSL. |

### Why WSL Matters

The project can run either on **native Linux** or on **Ubuntu 22.04 under Windows Subsystem for Linux 2 (WSL2)**. WSL provides a Linux kernel and command-line environment on Windows, so Windows users do not need to rebuild the dependencies as a native Windows application. They can use the Linux paths, Python/CUDA extensions, and PyTorch, MMCV, MMDetection, and MMSegmentation components directly inside WSL2.

This repository is not currently a zero-configuration Windows application. In particular:

- Some training and inference scripts expect Linux/WSL paths and a specific directory layout.
- `MMCV-Full`, `MMDetection`, and `OBBDetection` may include compiled extensions tied to particular PyTorch and CUDA versions.
- Historical scripts still reference the original development path `/media/hdd/segmentation/...`.
- PyQt5 requires a graphical display. Windows 11 WSLg supports this natively; Windows 10 usually requires an additional X Server.
- In the original setup, Windows drive E: was mounted under `/mnt/e/...` in WSL. Paths are case-sensitive in Linux, so always verify the actual repository location.

### Recorded Environment

The repository records the following key versions from the original setup:

| Component | Recorded Version |
| --- | --- |
| Operating environment | WSL2 + Ubuntu 22.04 |
| Conda environment | `zzh3` |
| PyTorch | `1.10.0+cu111` |
| torchvision | `0.11.0+cu111` |
| MMCV-Full | `1.4.2` |
| MMDetection | `2.2.0` |
| MMSegmentation | `0.27.0` |
| PyQt5 | `5.15.9` |
| OpenCV | `4.9.0.80` |
| NumPy | `1.21.6` |

These versions describe the historical environment rather than a mandatory lock for every new machine. If the GPU driver, CUDA runtime, or Python version changes, rebuild or reinstall `MMCV-Full` and the detection/segmentation extensions to match.

### Start the Desktop Application from WSL

If the repository is at `E:\DemoTZB` on Windows, it is normally available at:

```bash
/mnt/e/DemoTZB
```

Example startup:

```bash
cd /mnt/e/DemoTZB
conda activate zzh3

cd Chrome_UI_ZZH/UIproject
python mainproject_fullscreen.py
```

Replace `/mnt/e/DemoTZB` if the repository is stored elsewhere. The original setup also allowed launching from the repository root:

```bash
conda activate zzh3
python /mnt/e/DemoTZB/Chrome_UI_ZZH/UIproject/mainproject_fullscreen.py
```

### Start on Native Linux

WSL is not required on Linux. Place the repository in any suitable directory and prepare the Conda/CUDA environment. For example:

```bash
cd ~/projects/DemoTZB
conda activate zzh3

cd Chrome_UI_ZZH/UIproject
python mainproject_fullscreen.py
```

### Required Checks Before Running

1. **Back up working directories first.** The current desktop startup flow clears or rebuilds processing caches such as `Processed_1`, `out`, `out_1`, and `temp_image`. Do not store the only copy of important data in those working locations.
2. **Check absolute paths.** Some historical commands in `运行介绍.txt` still use `/media/hdd/segmentation/...`. Update the corresponding configuration or script paths for the new machine before running those stages.
3. **Check model weights.** Different tasks require matching `.pth`, `.pth.tar`, or pretrained files. Starting the UI and completing the full inference pipeline have different requirements.
4. **Check GPU/CUDA compatibility.** The recorded PyTorch package was built for CUDA 11.1. Verify Windows NVIDIA driver support, WSL GPU passthrough, CUDA compatibility, and the installed PyTorch build together. Do not install a separate Linux display driver inside WSL when the Windows driver already provides support.
5. **Check GUI support.** If Qt reports `xcb` or cannot create a window, verify WSLg first. On Windows 10, consider VcXsrv or run the application from a native Ubuntu desktop.
6. **Check compiled extensions.** If MMCV/CUDA operators fail to load, reinstall or rebuild `MMCV-Full` and detection extensions for the exact Python, PyTorch, and CUDA combination in use.

### Troubleshooting

| Symptom | Check |
| --- | --- |
| `/media/hdd/...` does not exist | Historical scripts still use development-machine absolute paths. Map or replace them with local data paths. |
| `No module named ...` | Activate `zzh3` and verify MMCV, MMDetection, MMSegmentation, and other dependencies. |
| No Qt window appears | Check WSLg/X Server, `DISPLAY`, and the Qt platform plugin. |
| CUDA unavailable or operator errors | Check NVIDIA passthrough, `torch.cuda.is_available()`, and extension build versions. |
| Empty processing output | Check the input folder, model weights, intermediate folders, and pipeline paths. |
| Slow access to Windows files | Optionally copy the repository into the WSL Linux filesystem, then adjust the example commands accordingly. |

## Project Outcomes

The project has produced a software prototype, demonstration video, research materials, and innovation-competition presentations. It has received the following awards. Click a preview to open the original PDF in [`img/awards/pdf`](./img/awards/pdf).

<table>
  <tr>
    <td width="50%" align="center">
      <a href="./img/awards/pdf/2025-bme-national-second.pdf">
        <img src="./img/awards/2025-bme-national-second.jpg" width="88%" alt="National Biomedical Engineering Competition Second Prize">
      </a>
      <br><b>10th National College Student Biomedical Engineering Innovation Design Competition, 2025</b><br>
      Second Prize
    </td>
    <td width="50%" align="center">
      <a href="./img/awards/pdf/2024-challenge-provincial-silver.pdf">
        <img src="./img/awards/2024-challenge-provincial-silver.png" width="88%" alt="Challenge Cup Guangdong Provincial Silver Award">
      </a>
      <br><b>14th “Challenge Cup” Guangdong College Student Entrepreneurship Plan Competition</b><br>
      Provincial Silver Award
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="./img/awards/pdf/2024-challenge-school-silver.pdf">
        <img src="./img/awards/2024-challenge-school-silver.jpg" width="88%" alt="Challenge Cup School Silver Award">
      </a>
      <br><b>Guangdong Medical University “Challenge Cup” Entrepreneurship Competition, 2024</b><br>
      University-Level Silver Award
    </td>
    <td width="50%" align="center">
      <a href="./img/awards/pdf/2024-software-design-first.pdf">
        <img src="./img/awards/2024-software-design-first.jpg" width="88%" alt="Software Design Competition First Prize">
      </a>
      <br><b>8th Software Design Competition, School of Biomedical Engineering, Guangdong Medical University</b><br>
      First Prize
    </td>
  </tr>
</table>

## Scope and Limitations

- Outputs are intended for education, research, and manual review and must not be used as the sole basis for clinical diagnosis.
- Real cases, microscope images, and reports may contain sensitive information. Complete de-identification, authorization checks, and privacy review before publishing data to GitHub.
- The repository integrates third-party open-source components such as OpenMMLab, MPRNet, and OBBDetection. Their original licenses and citation requirements still apply.
- Performance figures found in historical project materials are not restated here as unified benchmark results. Reproducible evaluation should fix the dataset split, model weights, hardware, and metrics.

## Media and Sources

All README videos, screenshots, workflow samples, award previews, and PDFs are collected under [`img/`](./img). See [`img/README.md`](./img/README.md) for the source mapping.

---

**Author:** ZENG, Zhenhua · Guangdong Medical University
