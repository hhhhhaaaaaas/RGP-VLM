# RGP-VLM: Courtroom Behavior Benchmark

庭审人员图像的 **8 项独立二分类任务**。本仓库包含论文及从训练服务器核对下载的实验项目，包含实际实验数据、训练与评测代码、训练配置、日志、逐图预测及错误明细。**按作者要求，不包含基座模型、LoRA 或分类器权重**。仓库地址：https://github.com/hhhhhaaaaaas/RGP-VLM 。

结果入口：[八模型对比报告](results/comparison/对比报告.md)、[综合对比表](results/comparison/综合对比.csv)、[全部错误图片](results/comparison/全部错误图片.csv)。综合表每行一个模型，合并总体准确率、八项行为准确率、P/R 和二分类 Macro-F1。姿态基线详见 [ResNet-50姿态＋MLP说明](docs/ResNet50_Pose_MLP.md) 和 [RTMPose＋MLP说明](docs/RTMPose_MLP.md)。

## 完整推理服务

新增连续帧上传页与API，串联 **YOLO庭审画面检测→人物检测与裁剪→VLM/LoRA八项行为判断→同人连续K帧确认→原图标注和结果下载**。使用服务器已有权重，支持基座及LoRA；每次请求的人物关联独立。安装、配置、启动与调用见 [完整流程说明](docs/PIPELINE.md)，测试范围见 [测试记录](docs/PIPELINE_TESTING.md)。

```bash
python scripts/serve_pipeline.py --config configs/pipeline.local.yaml
# 浏览器访问 http://127.0.0.1:8010/
```

## 数据与任务

| ID | 检测任务 |
|---|---|
| B1 | 玩手机 |
| B2 | 打电话 |
| B3 | 吸烟 |
| B4 | 起身离席 |
| B5 | 坐姿不端正 |
| B6 | 喝水 |
| B7 | 疑似瞌睡 |
| B8 | 激烈行为 |

每条记录只询问一个任务，`有违规=1`、`无违规=0`，以该任务的可见行为定义为准；其他行为不决定本任务标签。这里的行为标签不等同于结合人员身份、许可和庭审阶段作出的实际违规认定。

| 划分 | 任务记录 | 被引用的不同图片 | 目标记录 | 普通非目标记录 | 困难非目标记录 |
|---|---:|---:|---:|---:|---:|
| train | 4,920 | 3,117 | 2,400 | 2,400 | 120 |
| val | 1,040 | 690 | 400 | 400 | 240 |
| test | 1,157 | 807 | 400 | 400 | 357 |

数据位于 `datasets/courtroom_v1/`。仓库仅收录当前标签实际引用的 4,614 张图片；未使用图片和其他分辨率副本未收录。共享的普通非目标图片会被多个任务引用，因此记录数大于图片数。困难非目标只用于其原有任务，**不能自动扩展成八个“无违规”标签**。也不能将本任务改成九分类 softmax。

图片为人工合成的庭审背景人物图，每边 180–384 像素、长宽比不超过 2。当前划分之间不存在内容 SHA-256 相同的图片；该检查不能排除语义或生成风格相近，也不等同于真实庭审、人员身份或生成来源组的独立性。数据没有时间戳序列，不能用于报告时序确认结果。

原始 `train.json / val.json / test.json` 与服务器逐字节一致。`annotations.jsonl / annotations.csv` 是方便普通分类器使用的等价平铺标注。`dataset_card.json` 提供逐任务数量，`image_checksums.csv` 提供图片校验值。`prompts.json` 保留原始提示词及使用范围；喝水存在两个历史提示词版本，本次没有为了比较而重写已有标签或指令。

## 目录

```text
src/courtroom_bench/           四个基线的数据、训练、评测、姿态提取、指标代码
scripts/train_baselines.py     训练全部基线，图像模型按验证集选取两种学习率配置
scripts/evaluate_vlm.py        已记录 VLM 评测器的可移植入口
scripts/vlm/                  原实验训练入口、评测器（适配相对路径）
configs/                      两个 VLM 的训练配置、DeepSpeed 配置
datasets/courtroom_v1/         实际使用的数据、标签和任务说明
results/baselines/             最终四个基线的日志、指标、预测、错误清单
results/vlm/                  四组 VLM 的逐条预测及评分
results/comparison/           八个模型的总表、逐任务表和中文报告
results/supplementary/        已移出主对比的 ConvNeXt-Tiny 原始实验记录
provenance/weights_manifest.json  预训练权重来源与哈希，仅供服务器复现
third_party/LLaMA-Factory/     训练服务器的源码快照，保留原许可证
paper/main.tex                当前论文主文件、最终配图、参考文献和实验表
scripts/verify_dataset.py      无需下载模型的数据完整性校验
provenance/                   下载校验、原始配置、训练和选模依据
```

## 复现四个基线

建议使用 Linux、Python 3.10、CUDA 12.4。原实验 PyTorch 2.6.0、TorchVision 0.21.0，单卡训练；随机种子为 42。先建立独立环境：

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -e '.[baselines]'
python scripts/download_pretrained.py
```

以上下载命令仅在实际运行训练的服务器上执行。论文开源包不分发权重；本地整理目录已经清理权重文件。

按 GPU **UUID** 选择已经确认空闲的设备，然后运行：

```bash
export CUDA_VISIBLE_DEVICES=GPU-你的空闲显卡UUID
python scripts/train_baselines.py
```

也可指定 `--models resnet50`、`--models resnet50_pose_mlp`、`--models clip_linear` 或 `--models rtmpose_mlp`。`--data`、`--output`、`--cache` 可以指定路径。不同数据版本应使用不同缓存目录。原始训练在空闲设备上执行；公开入口顺序执行，避免自动占用其他设备。

- **ResNet-50（RGB分类）**：ImageNet-1K V2 初始化，全模型微调，最后一层输出八个 logit。
- **SimpleBaseline（ResNet-50）＋MLP**：使用 COCO 预训练的 ResNet-50 主干及姿态热图头，整体冻结，输入为256×192。按官方配置使用翻转测试、热图位移与 MSRA 四分之一像素解码，得到17个关键点；同样的51维关键点表示输入 `51→128→64→8` MLP，只训练MLP的15,432个参数。正式实现已校验预训练权重严格加载、冻结状态、官方坐标变换和解码一致性。详见 `provenance/resnet_pose/`。
- **CLIP＋线性头**：OpenAI CLIP ViT-B/32 图像编码器冻结；L2 归一化的 512 维图像特征输入八个线性 logit。无文本相似度打分、无编码器微调。
- **RTMPose＋MLP**：冻结 RTMPose-m Body7（17 个 COCO 关节，256×192），对已经以人物为中心的图片使用整图框做 top-down 姿态估计。输入 MLP 的仅为归一化 `(x,y,置信度)` 共 51 维，结构为 `51→128→64→8`，ReLU、两层 dropout=0.3。低置信度坐标置零、置信度保留；无可用关节的样本仍计入评测。没有另加人员检测器，也没有输入 RGB 特征。多人图的全图单人姿态可能不稳定。

RGB ResNet-50 使用 224×224 等比例缩放和黑边，保留完整图像；训练时水平翻转和轻微颜色扰动，不随机裁掉小物体。CLIP 使用同样的整图保留策略及 CLIP 归一化。两个姿态方法都对整图人物框提取关键点，框外扩1.25倍，并按各自预训练模型的输入规范处理。八个任务共享编码器、拥有不同输出单元；BCE 只对当前记录已标注任务计算，未标注任务没有损失。

所有分类器阈值固定为 0.5。每轮验证，用**八项任务二分类 macro-F1 的均值**选择 checkpoint，相同分数时选验证 BCE 更小者。RGB 模型最多 30 轮、耐心 8；比较统一学习率 `3e-4` 与主干 `1e-5 / 新头 1e-3` 两种配置，仅依据验证集选取。CLIP 最多 100 轮、耐心 15；MLP 最多 200 轮、耐心 25。特征分类器学习率 `1e-3`。优化器 AdamW，weight decay=0.01、余弦衰减、batch size 分别为 64 和 256。实际完成轮数及选中轮数见各模型 `manifest.json`。

SimpleBaseline（ResNet-50）＋MLP实际训练103轮，验证集选中第78轮，测试总体准确率75.71%。两个姿态基线使用相同的 MLP 结构、初始化种子和训练设置；姿态模型的构造及特征缓存不会改变MLP初始化随机状态。当前没有关键点真值，不报告本数据上的关键点AP/PCK。

按作者调整，ConvNeXt-Tiny已移出主对比，其原始65.43%结果及配置保留在 `results/supplementary/convnext_tiny/`，旧对比表保留在 `provenance/comparison_before_resnet_pose/`。主表替换发生在最初基线实验完成之后；新方法的数值来自独立完成的训练和测试。

这是单种子比较，不是对各架构进行大规模超参数搜索。VLM 使用的 checkpoint 规则以保留召回为先，与分类器的验证均值 macro-F1 规则不同；比较报告同时说明这一差异。测试集未用于调整阈值、选择配置或选择 checkpoint。

## VLM 复现

基础模型通过官方 ID 下载，不打包数十 GB 的基座参数：

- `Qwen/Qwen3-VL-8B-Instruct`
- `Qwen/Qwen3-VL-30B-A3B-Instruct`（实际比较的是 30B-A3B MoE，不是 32B 稠密模型）

```bash
pip install -e '.[vlm]'
pip install -e third_party/LLaMA-Factory
torchrun --nproc_per_node=2 scripts/vlm/training_entry.py configs/vlm_8b.yaml
# 30B-A3B 采用 ZeRO-3：
torchrun --nproc_per_node=2 scripts/vlm/training_entry.py configs/vlm_30b_a3b.yaml
```

两个配置均为 1 epoch、615 更新、每 123 步验证和保存。原 30B 训练时仅计算普通验证样本的 loss，之后在扩充后的全部 1,040 条验证记录上重新生成选模；当前可移植配置使用全部验证记录计算 loss，且不按该 loss 自动选模。两个最终适配器分别是 8B step-615、30B-A3B step-492，权重只保留在训练服务器。原始选模规则和验证预测保留在 provenance 下。

在足够空闲的显卡上同时复评一个基座及其适配器：

```bash
python scripts/evaluate_vlm.py \
  --base-model Qwen/Qwen3-VL-8B-Instruct \
  --adapter /服务器上的适配器/checkpoint-615 \
  --gpu-uuids GPU-你的空闲显卡UUID \
  --output outputs/vlm8b_test
```

30B-A3B 可传两个 GPU UUID。保留原始中文提示词、非 thinking 模板、bf16、SDPA、greedy、max_new_tokens=64 和 unmerged PEFT；关闭 Transformers 默认采样配置回填。结果中的非法 JSON 计错，不作为“无违规”。

## 指标与发布范围

每任务 accuracy 同时统计该任务的目标与非目标。总体 accuracy 按全部 1,157 条记录汇总；另报八任务 accuracy 的算术均值。P/R 为 pooled 目标类 precision/recall；macro-F1 为汇总后二分类正、负类 F1 的均值，不能与八任务平均 F1 混用。详细结果包含每条图像、任务、标签、预测和错误。

本地代码已配置 MIT；第三方源码继续采用其原许可证。**数据集的对外分发许可证尚待所有者确定**，见 `DATASET_LICENSE.md`。图片已配置 Git LFS 规则；直接提交 Git 前应安装 Git LFS，数据也可单独上传到数据集平台。该目录不包含模型权重、服务器密码、API 密钥或 SSH 管理脚本。


## 克隆与日常维护

图片使用 Git LFS。先安装 Git 和 Git LFS，然后执行：

```bash
git lfs install
git clone https://github.com/hhhhhaaaaaas/RGP-VLM.git
cd RGP-VLM
git lfs pull
python scripts/verify_dataset.py
python scripts/yolo/verify_dataset.py
```

此后代码、数据标注和论文统一在本仓库修改。论文入口为
`paper/main.tex`，图像在 `paper/figures/`；可用带 Inkscape 的
TeX Live/Overleaf 环境编译 SVG。代码入口、复现配置和结果路径见上文。
正常维护可新建分支，提交后推送到 GitHub。公开访问允许别人查看和克隆；
仓库写入权限仅属于仓库所有者及其明确授权的协作者。

原始 `train.json`、`val.json`、`test.json` 保持服务器字节和 SHA-256 不变。
本仓库没有复制绝对路径辅助标签、历史尺寸处理清单、未引用图片及旧版论文配图。
原始日志中的历史服务器路径仅用于追溯，复现入口均从仓库相对路径加载数据。
行为识别的合成图片集与YOLO区域检测图片集分开维护。此次YOLO数据公开
不包含论文空间消融中另外配对的完整画面，也不包含连续帧实验的源视频。

代码继续采用 MIT，第三方组件保留其许可证；论文和图片不自动适用代码的
MIT 许可，数据条款见 `DATASET_LICENSE.md`。


## YOLO区域检测

服务器原始训练、验证及裁剪测试源码与`exp33`日志已收录。新的可移植入口为
`scripts/yolo/train.py`、`scripts/yolo/evaluate.py`及`scripts/yolo/predict.py`。
安装与运行步骤见 [YOLO训练与测试](docs/YOLO.md)。区域检测图片与标签位于
`datasets/camera_tiles_v1/`：**454张训练图、40张验证图及494份检测标签**，
检测框分别为2,564和228个。图片按原分辨率保留，公开文件名采用中性编号；
图片和标签内容未改动。现有40张是验证集，没有另建或重命名为独立测试集。

可直接使用 `configs/yolo_camera_tiles.yaml` 训练和验证；
`configs/yolo_camera_tiles.example.yaml` 用于配置其他数据。YOLO源码、数据和
八行为分类代码分别维护。模型权重及YOLO生成缓存没有上传。
