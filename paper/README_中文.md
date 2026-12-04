# Neurocomputing 庭审行为理解论文结构草稿

## 2026-11-27 主实验更新

`main.tex`已写入8B与30B-A3B微调前后的四组真实测试结果，包含八个行为任务各自的准确率、总体准确率、八任务平均准确率、Precision、Recall、汇总二分类Macro-F1与困难负样本误报率。中文说明见`主实验_中文.md`，可追溯统计位于`experiments/`。准确率包含普通和困难样本；总体按1157条测试记录计算，不能用违规召回率替代。

本轮数据为训练4920条、验证1040条、测试1157条，分别引用3117、690、807张不同图片。主表采用8B checkpoint-615和30B-A3B checkpoint-492，均按扩展验证集选择。额外分类/姿态基线及区域、时序消融尚待完成，原示意数值已替换为TBD。下文早期结构说明及`第三章_中文.md`尚未全面同步，以当前`main.tex`为准。

此项目是正在补充实验的英文研究论文稿，尚非完成全部评测的投稿定稿。暂定目标期刊为 Neurocomputing，使用 Elsevier 官方 elsarticle 类的单栏 preprint 样式。当前不能直接核实期刊最新作者指南，最终提交前应按当时指南复核格式、声明和附件。

## 使用方式

- 主文件为 `main.tex`，编译器选择 pdfLaTeX。
- 将项目 ZIP 上传到 Overleaf，或把源码文件上传到已有项目。
- 已有项目若含其他文章，请先保留其副本，并确认需要替换的文件。把本稿的 `main.tex` 设置为主文档后编译。
- 本地 Codex 可直接打开本目录，在源代码编辑器旁预览编译结果。
- `references.bib` 管理文献；`elsarticle.cls` 和 `elsarticle-num.bst` 为官方模板依赖；`TEMPLATE_LICENSE.txt` 说明来源与许可证。

2026-11-27版在临时副本中使用Tectonic编译生成27页预览，并检查了新增主表、逐任务准确率表及更新后的数据统计表。临时编译使用已有PNG图像替代SVG引用，正式稿保留原SVG；日志没有未定义引用、文字溢出或欠满行警告。桌面内置编译器当前无法启动，因此此核验不代表原SVG在该内置编译器中已成功编译。本次没有修改Overleaf在线项目。本地排版验证不等于已通过期刊的投稿格式审查。

## 作者信息

作者署名依次为 Dong Zailin、Deng Jiaxin、Liu Junyu、Muhammad Ayub Sabir。Dong Zailin 和 Deng Jiaxin 为共同第一作者。Dong Zailin 仍为通讯作者，单位为久其软件，英文单位署名为 Beijing Join-Cheer Software Co., Ltd.。

Deng Jiaxin、Liu Junyu 和 Muhammad Ayub Sabir 的单位均为北京工业大学（Beijing University of Technology）。

Dong Zailin 和 Muhammad Ayub Sabir 的邮箱沿用原稿。Deng Jiaxin 的邮箱为 `623101967@qq.com`，Liu Junyu 的邮箱为 `liujunyufate@163.com`。登录账户与论文作者邮箱用途不同；项目源码不保存登录凭据。

## 论文主线

论文围绕三个暂定贡献组织：庭审细粒度行为视觉语言数据集、区域引导的人物中心识别框架、独立场景评测及应用验证。所有贡献应根据最终完成的工作重写，不能将计划写成成果。

1. **Introduction 引言**：研究背景、困难、已有方法不足、研究问题与贡献。聚焦庭审人员行为，不把区域检测、人数统计、脱敏、语音、流程核查等平台功能全部放入同一篇文章。
2. **Related Work 相关研究**：行为识别与人物中心方法、视觉语言模型、领域数据集和庭审研究。现有文献仅含一条已核验的 LAVAD 种子引用，需要后续查新扩充。
3. **Problem Definition and Task Scope 任务定义**：输入和输出、预测单位、行为类别、模糊与无法判断情形、不同测试设置。
4. **Courtroom Behavior Dataset and Benchmark 数据集与基准**：采集、样本构造、标注、质量控制、划分、统计与访问方案。等待作者提供真实采集和标注流程后扩写。
5. **Region-Guided Person-Centered Recognition Framework 方法**：区域检测、人体裁剪、VLM 输入组织、领域训练、结构化输出与计算开销。局部和上下文联合输入只是候选设计，不代表已经实现新模块。
6. **Experiments 实验**：设置、指标、对比、消融、跨庭室泛化、鲁棒性、推理开销与失败案例。
7. **Discussion and Limitations 讨论与局限**：分别回答研究问题，解释提升来源、应用条件与限制。
8. **Conclusion 结论**：在实验完成后概括真实贡献与测量结果。

文末预留数据、代码、资助、利益冲突、CRediT、研究授权、AI 使用说明，以及标注规范、提示词、训练配置和补充实验附录。声明仅为待确认条目，不代表已经获得审批、确定开放数据或满足全部投稿要求。

## 实验组织

主表采用“输入方式 × 是否领域微调”的比较矩阵：整图、单人裁剪、最终框架分别比较微调前后效果。这样可以区分数据和微调带来的提升，与输入组织和框架设计带来的提升。

比较应固定 VLM checkpoint，明确训练样本、图像/视频采样、提示词、分辨率、视觉 token 和调用预算，并补充任务匹配的专用识别方法及可复现的近期方法。若计算预算不能严格匹配，应同时报告精度和成本。

当前已报告四组VLM的总体及逐任务准确率，并补充Precision、Recall、Macro-F1和困难误报率。若使用多标签、时间事件或拒答，应分别加入相应指标。区域检测mAP不能直接作为人员行为识别效果。

按庭审场次分组划分，处理相邻帧、重叠片段、重复视频和同步多机位，防止泄漏。跨庭室评测需要独立留出庭室，不能只做随机图片划分。

## 待补信息

- 作者英文姓名排列、公司官方英文署名、Muhammad Ayub Sabir 的独立邮箱、完整作者分工。
- 采集来源、场次数、庭室数、总时长、分屏布局、研究使用授权和访问安排。
- 行为类别、静态/时序任务范围、标注字段、标注人员、复核及一致性计算方案。
- 实际使用的模型版本、微调方法、超参数、硬件、提示词和训练记录。
- 现有实现与拟新增方法的边界，特别是局部/上下文输入和时序处理。
- 独立测试、基线、消融、泛化、效率与失败案例的真实结果。

文中的蓝色 Drafting note 是英文写作提示，源码中的中文注释对应章节任务。提交前应逐项解决提示并删除草稿说明；TBD 不得用推测值替换。

## 来源

- 期刊主页：https://www.sciencedirect.com/journal/neurocomputing
- 作者指南：https://www.sciencedirect.com/journal/neurocomputing/publish/guide-for-authors
- 官方模板仓库：https://github.com/STM-Document-Engineering/elsarticle
- LAVAD 文献：https://openaccess.thecvf.com/content/CVPR2024/html/Zanella_Harnessing_Large_Language_Models_for_Training-free_Video_Anomaly_Detection_CVPR_2024_paper.html
