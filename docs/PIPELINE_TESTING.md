# 完整流程测试记录（2026-12-04）

## 自动化回归

本地执行：

```bash
python -m pytest -q --basetemp outputs/pytest_pipeline_final_20261204 \
  --junitxml outputs/pipeline_tests_20261204.xml
```

结果：**60 passed，0 failed**。本机Starlette测试客户端有1条关于httpx的
弃用提示，不影响测试结果。测试不导入Torch或下载模型，检测器和识别器
使用显式测试替身；这部分验证程序逻辑，不能当作模型识别率。

覆盖范围：

- K=1/3/5首次确认、每段连续阳性只生成一个告警、证据帧和时间戳。
- 人物和任务分别计数；检测顺序变化、人物漏检、多人交叠歧义时的关联。
- 区域缺失/歧义、布局/分辨率变化、超时跳帧、推理异常、非法JSON的中断。
- 上传参数、损坏图像、图片数量/字节/像素限制与并发繁忙响应。
- 原图标注、人物裁剪、ZIP和JSON可读取；请求之间不共享跟踪状态。
- 原训练提示词版本与哈希、缺失权重时停止、CPU YOLO不改变VLM的GPU选择。

另已检查Python编译、网页JavaScript语法、两个CLI的帮助入口；构建wheel
成功且包含上传页静态资源。完整源码运行方式仍为仓库根目录的editable安装，
数据、提示词、第三方源码和服务器上的权重目录按使用说明配置。

## 真实检查点链路测试

在服务器独立目录中使用已有检查点，未下载或上传权重，未训练模型：

| 项目 | 实际设置/结果 |
|---|---|
| 区域模型 | 原实验exp33的YOLO11x best.pt |
| 人物模型 | 已有COCO预训练yolo11x.pt |
| VLM | Qwen3-VL-8B-Instruct + LoRA checkpoint-615 |
| VLM硬件 | 一张空闲RTX 6000 Ada，按UUID确认和选择 |
| 输入 | 公开区域验证图val_0002.jpg重复3次，时间戳0/500/1000ms |
| 目标区域 | 类别1，锚点约[0.83388, 0.16725] |
| 任务/K | B1–B8，K=3 |
| 人物/调用 | 每帧2人，48次VLM调用 |
| 输出 | 48次均为合法二分类JSON，3张标注图、6张人物图、JSON及ZIP可读 |
| 推理耗时 | 约79.4秒，不含模型加载 |

结构化记录见
[`provenance/pipeline_testing_20261204/real_model_smoke.json`](../provenance/pipeline_testing_20261204/real_model_smoke.json)，
包含代码哈希、配置和实际输出数量。

这是**重复静态图片的功能测试**，没有真实连续视频的行为真值。它验证两级
检测、裁剪、VLM、计数、标注及下载链路，不证明告警正确性，也不用于论文
的准确率、误报率、召回率或时序性能。任何阳性输出仍需要人工核对。
30B-A3B可通过配置加载对应模型，但本次真实模型测试使用的是8B LoRA。

测试过程中修复了Ultralytics CPU设备选择会将 `CUDA_VISIBLE_DEVICES`
改为 `-1` 的问题。现将显式 `torch.device` 传入YOLO并保留调用前后的
可见设备设置，防止VLM意外落到CPU；对无GPU或模型被卸载到CPU/磁盘的
情况直接停止启动。该问题的回归测试已包含在上述60项中。

另以真实配置从FastAPI应用工厂启动Uvicorn服务，并通过
`scripts/analyze_frames.py` 实际发送HTTP上传和下载：健康检查、单帧B3识别、
两个人物的模型判断及ZIP下载均成功。该测试未注入模型替身，完成后已关闭
服务并释放显存。记录见
[`http_smoke.json`](../provenance/pipeline_testing_20261204/http_smoke.json)。

可用已有权重启动服务后重复检查上传与结果：

```bash
python scripts/analyze_frames.py \
  datasets/camera_tiles_v1/images/val/val_0002.jpg \
  datasets/camera_tiles_v1/images/val/val_0002.jpg \
  datasets/camera_tiles_v1/images/val/val_0002.jpg \
  --tasks B1,B2,B3,B4,B5,B6,B7,B8 --k 3 --interval-ms 500 \
  --output outputs/repeated_still_smoke
```

正式使用应替换为同一视频的实际有序帧及源时间戳；通过真实序列和人工标注
另行评价人物关联、漏检、误报和确认延迟。
