# MOSS Anatomy · 打乱第 22 层，红杯还在吗？

**我们想用这组小实验抛砖引玉。** 打乱一层之后，衣料和发束看起来更清晰。这是这两张图的巧合、MOSS 25D 的特点，还是在其他扩散模型上也会出现的现象？

目前只测了 **一条提示词、两个种子、六种条件，共 12 张图**。时间和算力有限，我们把原图、代码和逐步记录放在这里，方便大家从自己最感兴趣的地方接着试。一组反例、一个更合适的指标，或者一篇我们漏看的论文，都欢迎写进 Issue。

*One prompt, two seeds, six conditions. Paired images and positive-branch traces for a zero-based block 22 intervention in a community INT8 MOSS-Image 25D checkpoint. No model weights included.*

| 基准 · 20261214 | 打乱 A · 20261214 | 跳过 23 · 20261214 |
|---|---|---|
| ![基准](data/normal_20261214.png) | ![打乱 A](data/random_20261214.png) | ![跳过 23](data/skip23_20261214.png) |
| **基准 · 7359** | **打乱 A · 7359** | **跳过 23 · 7359** |
| ![基准](data/normal_7359.png) | ![打乱 A](data/random_7359.png) | ![跳过 23](data/skip23_7359.png) |

[全部原图与记录](data/) · [交互对照页，下载后用浏览器打开](compare.html) · [提示词](encode.py) · [权重文件校验值](model-hashes.txt)

## 我们看到了什么

图里的角色叫小岚。我们偏爱排列 A 下的部分刺绣、发束与杯身细节，也看到了手指形状和杯子大小的变化。种子 7359 跳过 23 后，捧杯姿势和桌面构图明显变化。这些都是看过分组标签后的观察，没有做盲评。

| 干预（从 0 编号） | 文件前缀 | 20261214 局部对比度变化 | 7359 局部对比度变化 |
|---|---|---:|---:|
| 基准，无跳层 | normal | 0 | 0 |
| 跳过 21 | skip21 | +1.5% | +2.4% |
| 跳过 22 | skip | +7.7% | +6.2% |
| 跳过 23 | skip23 | +5.1% | +14.2% |
| 打乱 22，排列 A | random | +5.8% | +12.6% |
| 打乱 22，排列 B | random2 | +1.6% | +3.9% |

以 8 位 RGB 计算灰度，系数为 0.2126、0.7152、0.0722。切成 1,280 个互不重叠的 16×16 小块，求每块总体标准差再取均值。百分比为相对同种子基准的变化。位置移动、边缘、噪点也会提高指标。这个数不能衡量审美偏好。[逐图原始数值](data/contrast.csv)

## 第 23 层为什么值得继续看？

对正向条件分支，每步记录模块输入 x 和输出 y，计算图像部分的 ‖y − x‖₂ / ‖x‖₂。只比较基准和打乱 A。先平均 20 步，再平均两个种子。

| 模块 | 基准 | 打乱 A |
|---|---:|---:|
| 20 | 14.9% | 15.0% |
| 21 | 16.1% | 16.2% |
| 22 | 26.0% | 28.9% |
| 23 | 23.4% | 47.0% |
| 24 | 32.8% | 43.0% |

第 23 层的相对更新幅度约为原来的两倍。分子和分母都可能变化，两条去噪轨迹也已分叉。要检验“补偿”猜想，可以固定同一时刻、同一输入，测量两条路径之间的偏差在经过 23 层后是缩小还是放大。

[按种子汇总](data/updates.csv) · 每份 probe JSON 用模块编号做键，包含 20 行 [图像相对更新量, 文本相对更新量]，存储单位为比值。没有参考图，前 1280 个 token 对应 32×40 图像网格。20 个去噪步属于同一次生成，不能当作 20 个独立样本。

## 实验边界

- 使用社区 MOSS-Image 25D INT8，基准即该检查点按原样运行，没有外加 LoRA。所有样本使用相同的中文正向提示词和英文负向提示词、512×640、Euler、normal 调度、20 步、CFG 3、denoise 1。配对实验共享初始噪声。
- 跳过时整块输出等于输入。打乱时在 ConvRot 的 INT8 存储坐标中，依次对 qkv、o、ffn_up_gate、ffn_down 四组矩阵的每一行独立置换。保留每行的数值集合、量化尺度和归一化参数。A/B 分别用 NumPy default_rng(2201/2202)，均从原始权重副本开始。排列在所有采样步及正负分支上固定。改变存储坐标下的排序不能直接等同于对原始浮点矩阵洗牌。
- 官方 [MOSS 指南](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md) 和 [SFT 推理代码](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT/blob/main/transformer/pipeline_moss_image.py) 推荐的双路方案只在负向分支跳过 22。这一条件没有包含在本次六组实验中。
- 这组结果不能证明某层专管材质、打乱普遍改善质量，或其他模型也应调整同一编号。实验样图由 MOSS-Image 25D 生成，实验代码、分析和文字有 ChatGPT 协助。

## 不用 GPU，先复算数据

在仓库根目录运行以下命令。只依赖 NumPy 和 Pillow，脚本会重建 data 下的两张 CSV。

```sh
python -m pip install -r requirements.txt
python measure.py
```

## 重新出图

使用配置好 MOSS 的 ComfyUI Python 环境。在这份实验环境中使用 Windows、RTX 4060 Laptop 8 GB、Python 3.13、ComfyUI 0.43.0、PyTorch 2.13.0+cu130、comfy-kitchen 0.2.40、Transformers 4.57.1、safetensors 0.8.0。公开脚本依赖 ComfyUI 的内部接口，其他版本可能要适配。

1. 根据 [SHA-256 清单](model-hashes.txt) 核对本地文件。依次放在 ComfyUI/models 下的 diffusion_models、text_encoders、vae 目录。清单末项对应 comfy/ldm/moss_image/model.py。没有重新分发权重，也没有核实该社区版本的公开下载地址。使用其他版本请标注。
2. 在仓库根目录运行以下四条命令。把 COMFYUI_DIR 替换成包含 nodes.py 的目录，run01 必须是尚不存在的新目录。每个阶段是独立进程。只使用自己生成的中间文件。
3. sample.py 生成基准、跳过 22 和两种打乱。probe.py 生成跳过 21/23，并复跑基准与 A，打印与前次 latent 的最大绝对差。measure.py 输出复算表。发布整理版修改了路径、输入校验与加载方式，未验证其他机器的逐像素一致性。

```sh
python encode.py COMFYUI_DIR run01
python sample.py COMFYUI_DIR run01
python probe.py COMFYUI_DIR run01
python measure.py run01
```

## 想接着试？任选一个问题就好

- **没有显卡也能参与。** 看看原图里衣料和发丝的变化。怎样区分纹理真的更丰富、轮廓移动和明暗反差增加？欢迎指出对照设计的问题，或推荐相关研究。
- **只跑一组图。** 换一个场景，例如玻璃杯或雨夜街道，固定种子和其他参数，比较基准与打乱 A。没有变化、变差、主体走样，都值得记录。
- **想验证机制。** 先补一组官方只在负向分支跳过 22 的对照，再比较双分支跳过和打乱。跨模型测试时，请说明选层依据和量化方式，避免把相同编号当作功能对应。

有图可以先贴一对同种子的前后图，注明模型版本、提示词和改动的层。方便时再补采样设置、出图与置换种子、干预分支和时段。只有观察或文献线索也欢迎直接开 Issue。请勿上传权重、账号信息或含私人路径的工作流。

## 参考阅读

- [Stable Flow · 逐层跳过与感知差异](https://arxiv.org/abs/2411.14430)
- [PAG · 扰动注意力引导](https://arxiv.org/abs/2403.17377)
- [Fine-Grained Perturbation Guidance · 同一层内不同注意力头的差异](https://arxiv.org/abs/2506.10978)
- [CosPert · 受约束的权重扰动](https://arxiv.org/abs/2611.22318)

