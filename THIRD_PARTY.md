# 第三方来源与数据说明

## 附带的示例

`examples/office.png` 是 TUM RGB-D 的 `freiburg3_long_office_household/rgb/1341847980.822978.png`，像素保持原样。作者为 Jürgen Sturm、Nikolas Engelhard、Felix Endres、Wolfram Burgard 和 Daniel Cremers。数据采用 CC BY 4.0。 [TUM RGB-D 数据集及许可](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## 模型、数据与依赖

- Depth Anything V2 上游代码采用 Apache-2.0。项目使用 CodeChefJeff 发布的固定版本 Metric Indoor Small ONNX 导出，支持等比例 RGB 输入。该导出的模型卡标注 Apache-2.0，文件的 SHA-256 记录在 `weights.sha256`。 [官方模型说明](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth) · [等比例 ONNX 来源](https://huggingface.co/CodeChefJeff/depth2depth-vits-hypersim/tree/c7f42ff8331a5eb77521a234858cdd93252badc3) · [Apache-2.0 许可](licenses/depth-anything-v2-Apache-2.0.txt)
- MoGe-2 Small 作者发布的动态 ONNX 导出。原始权重的模型卡标注 MIT，DINOv2 源代码采用 Apache-2.0。 [原权重](https://huggingface.co/Ruicheng/moge-2-vits-normal) · [固定 ONNX 版本](https://huggingface.co/Ruicheng/moge-2-vits-normal-onnx/tree/e50ffda41565591092adea54c6ac83d6212e1e23) · [MoGe 许可](licenses/moge-MIT.txt)
- 项目支持 OpenCV Zoo 发布的 512 × 512 LaMa ONNX 权重用于纹理补全，发布页将其列为 Apache 许可。 [LaMa 源项目](https://github.com/advimman/lama) · [固定 ONNX 版本](https://huggingface.co/opencv/inpainting_lama/tree/aee6d22f0a13e5e35af1c9a1c3afd62841fc6f3f) · [LaMa 导出许可](licenses/lama-Apache-2.0.txt)
- 可选的 SceneGen 前景推理使用 MIT 许可的官方代码，固定在 `605d1a0b51d2dab950c8131d584d875862c8a17f`。官方代码、权重和 3D-FUTURE 参考网格从上游获取。 [SceneGen 源码与许可](https://github.com/Mengmouxu/SceneGen/tree/605d1a0b51d2dab950c8131d584d875862c8a17f) · [官方预训练权重](https://huggingface.co/haoningwu/SceneGen)
- INT8 模型由同一 ONNX 权重动态量化获得。固定权重的矩阵乘法采用逐通道 INT8 量化，重建时仍使用分层纹理网格。 [ONNX Runtime 量化说明](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
- NYU Depth V2 由 Nathan Silberman、Pushmeet Kohli、Derek Hoiem 和 Rob Fergus 发布。实验通过脚本获取原始标注数据的固定版本 Parquet 转制，源帧 ID 使用官方 `splits.mat` 核对。 [数据集发布页](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) · [Parquet 版本](https://huggingface.co/datasets/dronefreak/NYUv2/tree/2b4471db5a52a26f2b6e36d1b980dd270b0f97cf/data)
- GLB 及离线查看器依赖 Trimesh。查看器内部嵌入 Trimesh 提供的 Three.js r115 模板，以及两者的 MIT 许可证。 [Trimesh 许可](licenses/trimesh-MIT.txt) · [Three.js r115 许可](licenses/three-r115-MIT.txt)
- 场景查看器使用 Scene Gallery Sans，取自 Noto Sans SC 的页面字形子集。 [字体来源](https://github.com/google/fonts/tree/4662aa00aa3cbe69de11428b65ead922c2ab9683/ofl/notosanssc) · [SIL OFL 1.1](licenses/noto-sans-sc-OFL.txt)

## 方法参考

- Yang et al. Depth Anything V2. NeurIPS 2024. [项目仓库](https://github.com/DepthAnything/Depth-Anything-V2)
- Shih et al. 3D Photography Using Context-aware Layered Depth Inpainting. CVPR 2020. [论文](https://openaccess.thecvf.com/content_CVPR_2020/html/Shih_3D_Photography_Using_Context-Aware_Layered_Depth_Inpainting_CVPR_2020_paper.html)
- Jampani et al. SLIDE: Single Image 3D Photography With Soft Layering and Depth-Aware Inpainting. ICCV 2021. [作者项目页](https://varunjampani.github.io/slide/)
- Sturm et al. A Benchmark for the Evaluation of RGB-D SLAM Systems. IROS 2012. [数据和引用信息](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)
- Silberman et al. Indoor Segmentation and Support Inference from RGBD Images. ECCV 2012. [数据和引用信息](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)
