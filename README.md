# 单图室内三维场景重建

3DV 课程项目。从一张室内照片估计深度和相机参数，生成分层纹理网格，结合物体布局与背景补全，输出可交互查看的 GLB 场景。

数据、模型与第三方代码来源见 [THIRD_PARTY.md](THIRD_PARTY.md)。

## 项目目录

- `scene3d/` 存放深度估计、几何重建、物体融合和场景导出的实现。
- `model/` 存放模型来源、版本和校验值。模型权重按需下载。
- `data/` 存放样例输入与帧号，`results/` 存放对应的三维结果。

## NYU Depth V2 样例

| 编号 | 场景 | 单张 RGB 输入 | 三维布局 |
| --- | --- | --- | --- |
| nyu0130 | 教室 | [照片](data/nyu0130/input.jpg) | [GLB](results/nyu0130/scene.glb) |
| nyu0173 | 游戏室 | [照片](data/nyu0173/input.jpg) | [GLB](results/nyu0173/scene.glb) |

布局结果使用单图深度线索、人工布置的物体轮廓和程序化几何。测试集行号、原始帧号及物体数量见 [样例清单](data/samples.json)。
