# 连续帧上传与完整推理流程

服务提供浏览器上传页和 HTTP 接口，执行：

```text
有序帧及时间戳 → YOLO庭审画面定位 → YOLO人物检测 → 人物裁剪
             → Qwen3-VL（可加载LoRA）→ 同人同任务连续K帧确认
             → 原图标注、人物裁剪、JSON与ZIP下载
```

八个检测任务沿用 `datasets/courtroom_v1/prompts.json` 的原始指令和二分类
输出。每个人、每帧、每个任务分别调用VLM，不把其他任务的阴性结果扩展到
当前任务。返回的“有违规/无违规”是数据集的任务标签；实际规则判断仍需
结合人员角色、庭审阶段和许可由审核人员确定。

## 安装与配置

推荐在已有模型的Linux GPU服务器使用，与原实验一致的Python环境即可。
仓库不附带权重，接口也不会自动下载缺失权重。部署前准备：

- 五类庭审画面检测器，例如原实验 `exp33/weights/best.pt`。
- COCO人物检测器，例如已有的 `yolo11x.pt`，类别0为person。
- 本地Qwen3-VL-8B或30B-A3B模型目录；可选LoRA适配器目录。

```bash
pip install -e '.[pipeline,vlm]'
pip install -e third_party/LLaMA-Factory
cp configs/pipeline.example.yaml configs/pipeline.local.yaml
```

在 `configs/pipeline.local.yaml` 填写已有模型的绝对路径。设
`adapter_path: null` 可运行基座，填写目录则加载未合并的LoRA。30B-A3B使用
对应基座和适配器，不能与8B混配。提示词默认选每类第0个版本；B6喝水有
两个历史版本，配置 `prompt_variants: {B6: 0}` 明确使用原训练版本。结果
保留提示词版本和哈希，不输出虚构的VLM置信度。

根据上传画面的布局设置：

```yaml
pipeline:
  camera_class: 1
  camera_anchor: [0.75, 0.25]
  max_gap_ms: 1500
```

`camera_class` 为0 other、1 judge_clerk、2 suspect之一，屏幕和无信号类别
不能作为人物视角。`camera_anchor` 是目标单路画面内部一点的归一化坐标
`[x/整图宽,y/整图高]`，上例选右上区域。**一次请求分析选定的一路画面内的
全部检测人物**，并不自动把不同摄像机中的人物合并。不同单路画面应分别
配置运行；当前版本不做人脸识别或跨镜头身份跟踪。若锚点落入零个或多个
匹配区域，返回 `camera_missing/camera_ambiguous` 并中断连续计数。

确认空闲GPU后按UUID指定可见设备。YOLO默认在CPU，VLM在可见GPU加载；
多张可见GPU时由LLaMA-Factory/Transformers自动分配模型。
VLM要求可见CUDA设备，显存不足而发生CPU/磁盘卸载时会报错停止启动，
避免无意中以极慢的CPU推理提供服务。YOLO的 `device: 0` 表示可见设备中的
第0张卡，不是 `nvidia-smi` 的物理编号。

```bash
export CUDA_VISIBLE_DEVICES=GPU-你的已确认空闲显卡UUID
python scripts/serve_pipeline.py --config configs/pipeline.local.yaml
```

默认监听 `127.0.0.1:8010`，访问 `http://127.0.0.1:8010/`。在本机浏览器
访问远程服务器可使用SSH端口转发：

```bash
ssh -L 8010:127.0.0.1:8010 你的用户名@你的服务器
```

服务启动时加载模型一次，加载失败则不启动。只用一个worker，不启用reload。
同时只接受一次推理，忙时返回HTTP429，避免重复占用模型显存。按服务器
资源控制任务数和人数：默认最多30帧、8个人/帧、512次VLM调用/请求；超出
VLM预算的任务返回证据不足，不继续确认。

## 浏览器使用

1. 选择同一段视频中的JPEG、PNG或WebP图片。
2. 按实际拍摄顺序排列；界面默认按文件名自然排序，支持箭头调整。
3. 设置采样间隔、K及需要检测的任务，点击“开始分析”。
4. 查看每帧标注，下载包含全部结果的ZIP。

界面按固定间隔构造时间戳。图片文件和文件名不能证明真实连续性；不等间隔
采样请用下面的接口提交实际时间戳。切换场景、镜头或视频必须另发请求。

红框表示当前帧已有目标行为达到连续确认；橙框表示未达到K或证据不足；
绿框表示当前所选任务未识别到目标行为。框旁使用P编号和B1–B8任务编号，
避免服务器中文字库依赖；中文任务名及逐项结论在返回的JSON中。YOLO分数
只表示检测器框置信度，不是行为模型置信度。

## HTTP接口与命令行

- `GET /`：上传页。
- `GET /health`：就绪状态、任务映射与上传帧数上限。
- `POST /api/analyze`：multipart上传分析。
- `GET /api/results/{request_id}/{asset}`：下载标注、裁剪、JSON或ZIP。

POST字段：

| 字段 | 内容 |
|---|---|
| `files` | 多个图片文件，发送顺序就是分析顺序 |
| `timestamps_ms` | JSON数组，数量等于图片数；有限、非负且严格递增 |
| `tasks` | 不重复的任务ID，以逗号分隔，如 `B1,B3,B6` |
| `k` | 连续确认阈值，整数1–30，默认3 |

```bash
curl http://127.0.0.1:8010/api/analyze \
  -F 'files=@/data/frame_001.jpg' \
  -F 'files=@/data/frame_002.jpg' \
  -F 'files=@/data/frame_003.jpg' \
  -F 'timestamps_ms=[0,500,1000]' -F 'tasks=B1,B3,B6' -F 'k=3'
```

也可以用客户端保存返回JSON及ZIP，参数中图片保持给出的顺序：

```bash
python scripts/analyze_frames.py \
  /data/frame_001.jpg /data/frame_002.jpg /data/frame_003.jpg \
  --tasks B1,B3,B6 --k 3 --interval-ms 500 --output outputs/my_result
# 非等间隔：用 --timestamps /data/timestamps.json 替代 --interval-ms
```

## 返回结构和连续确认规则

每次请求生成独立目录 `outputs/pipeline/<request_id>/`：

```text
annotated/frame_0000.jpg                  每帧完整画面的检测标注
crops/frame_0000_person_0001.jpg          外扩并限制在所选画面内的人物裁剪
result.json                             时间戳、坐标、原始输出、逐项状态和告警证据
bundle.zip                              上述全部文件
```

JSON中的 `frames[].persons[].behaviors.B3` 例如：

```json
{
  "name": "吸烟",
  "status": "present",
  "label": "有违规",
  "reason": null,
  "raw_response": "{\"是否违规\":\"有违规\"}",
  "run_length": 3,
  "required_frames": 3,
  "confirmed": true
}
```

状态为 `present/absent/unassessable`。模型必须返回只含“是否违规”字段的
合法JSON；非法输出、推理异常、人物裁剪过小或调用预算不足都记为
`unassessable`，且清零该人物该任务计数。不能将证据不足记为“无违规”。

人物关联使用相邻分析帧中人物框的唯一双向IoU匹配，编号只在本次请求有效。
多人位置重叠导致匹配有歧义、人物漏检、区域漏检、检测异常、图像尺寸变化、
区域布局明显变化或时间间隔超过 `max_gap_ms` 时重置。它适用于相对稳定的
庭审固定机位，不能保证交叉移动或换座后的身份一致性。

同一个人物的同一任务只有连续K次 `present` 才确认。每段连续阳性只在
首次达到K时新增一次 `alerts`，后续阳性帧保持 `confirmed=true`；阴性或
证据不足打断后，后续连续阳性可产生新告警。每条告警包含人物编号、任务、
首次阳性与确认时间、K张证据图片及其时间戳。K=1是单帧模式。间隔Δt时
理论确认等待为至少(K−1)Δt，另加实际检测和VLM耗时；本实现按上传批次
返回全部结果，不是实时视频流接口。

## 部署和结果保存

可通过环境变量 `RGP_API_KEY` 启用接口密钥；上传和结果下载均需
`X-API-Key` 请求头，网页提供对应输入框，命令行客户端从同名环境变量读取。
密钥不要写进仓库。向其他机器提供服务时再通过受控反向代理配置HTTPS和
上传大小/超时；默认本机监听即可用于上述SSH转发。

默认限制单文件12MiB、总文件64MiB、单图2000万像素。所有结果保存在
`outputs/`且不进入Git，服务不会自动清理；使用者按数据保留要求管理目录。
配置文件 `configs/pipeline.local*.yaml` 已忽略，不提交本机路径和密钥。

## 测试

不加载模型的回归测试覆盖上传接口、标注与ZIP、任务隔离、人物关联、连续
确认、异常中断、输出解析和参数校验。使用测试替身验证逻辑，不能据此报告
真实模型准确率或时序性能。

```bash
pip install -e '.[pipeline,test]'
mkdir -p outputs
python -m pytest -q --basetemp outputs/pytest_pipeline
```

真实检查点集成测试及其限制见 [测试记录](PIPELINE_TESTING.md)。
