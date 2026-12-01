# Third-party notices

本项目参考或使用下列公开项目与第三方组件。源码来源、方法参考和可选工具分开列出.

## 方法与源码来源

| 来源 | 用途 |
| --- | --- |
| [https://github.com/konpatp/diffae](https://github.com/konpatp/diffae) | 保留条件 U-Net、自编码器骨干及基础模块；参考 DDIM 采样实现 |
| [https://github.com/Harxis/G2Face](https://github.com/Harxis/G2Face) | ArcFace 参考代码来源；虚拟身份 MLP、信息隐藏与恢复机制参考 |
| [https://github.com/deepinsight/insightface](https://github.com/deepinsight/insightface) | 经 G2Face 参考版本保留的 iresnet/ArcFace 身份网络上游 |
| [https://github.com/hojonathanho/diffusion](https://github.com/hojonathanho/diffusion) | DiffAE 注意力模块注明的上游移植来源 |
| [https://github.com/openai/CLIP](https://github.com/openai/CLIP) | 随 DiffAE 保留的注意力池化代码来源；不表示使用 CLIP 图文模型 |
| [https://github.com/songquanpeng/L2M-GAN](https://github.com/songquanpeng/L2M-GAN) | 潜空间语义操控、属性域变换与低耦合约束的方法参考；不直接分发该仓库源码 |

## 框架与评测工具

| 来源 | 用途 |
| --- | --- |
| [https://github.com/pytorch/pytorch](https://github.com/pytorch/pytorch) | 模型计算、自动微分、优化器、分布式训练与检查点 |
| [https://github.com/pytorch/vision](https://github.com/pytorch/vision) | ResNet18 属性编码器、VGG16 感知网络及预训练模型接口 |
| [https://github.com/timesler/facenet-pytorch](https://github.com/timesler/facenet-pytorch) | 可选 FaceNet 身份评测和 MTCNN 人脸检测 |
| [https://github.com/richzhang/PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity) | 可选 LPIPS 感知距离评测 |
| [https://github.com/mseitzer/pytorch-fid](https://github.com/mseitzer/pytorch-fid) | 可选 FID 特征提取与分布距离评测 |
| [https://github.com/davisking/dlib](https://github.com/davisking/dlib) | 可选人脸检测、68 点关键点与几何指标评测 |

## 数据来源

| 来源 | 用途 |
| --- | --- |
| [https://github.com/NVlabs/ffhq-dataset](https://github.com/NVlabs/ffhq-dataset) | FFHQ 身份保护任务的训练数据来源 |
| [https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) | 原版 CelebA、40 属性标注及属性预训练数据来源 |
| [https://github.com/switchablenorms/CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ) | CelebA-HQ 图像、属性标注及原版 CelebA 映射 |

本仓库不重新分发上述数据集、预训练模型权重或其他受限资产
