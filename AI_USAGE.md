# AI 使用声明 / AI Usage Statement

本文件说明本仓库与对应论文中人工智能工具的使用范围。

This file describes how AI tools were used in this repository and in the associated paper.

---

## 一、核心创新的来源

本文的研究问题、方法框架与技术路线，均源于作者在学位论文开题报告中提出的研究方案。开题报告确立了
以 token-pair 交叉注意力重分配干预对象—属性绑定、并对其副作用加以约束这一总体思路。本文是该思路的
延伸与完成。

下列内容由作者本人提出并主导：

1. **问题定位**：把免训练推理期干预的附带损伤分解为"对象之间的空间串扰"与"去噪阶段之间的时间串扰"
   两类，这一分解方式及其诊断思路由作者提出。
2. **方法框架**：以对象锚点为中心、向支撑域边界衰减的半径渐变门控，与按归一化去噪进度开窗的时间门控，
   两者相乘作用于既有替换算子的组合方式，由作者设计。
3. **评价协议**：逐提示词配对差、提示词级 bootstrap 区间、零分率与代价/增益比构成的副作用诊断协议，
   以及四点时间谱的实验设计，由作者确定。
4. **结论判断**：两类串扰可被分别切断、门控对计数代价的抑制互补等结论，由作者依据实验数据作出。

## 二、人工智能辅助的范围

本工作在下列环节使用了对话式大语言模型，用途限于工程实现与文档整理，不涉及研究思路的提出与学术判断：

- **模型迁移**：协助完成代码从既有实现向 PixArt-α / PixArt-XL-2-512 主干的适配，包括配置项梳理、
  接口对齐与报错排查。
- **实验复现**：协助编写批量生成与评测驱动脚本、参数扫描脚本与数据汇总脚本，保障同一协议下多次运行
  的可重复性。
- **数据处理**：协助完成逐提示词结果的配对统计与区间估计的代码实现。
- **文档整理**：协助整理实验记录、修订论文文字表述、统一体例格式、校对图表与参考文献。

## 三、作者的责任

1. 论文中提出的方法、实验设计与学术结论，作者本人承担全部责任。
2. 仓库中 `docs/results/` 下的实验数据，均由作者在本人可控的实验环境中实际运行得到；人工智能工具未参与
   生成任何实验数值，未用于编造、推测或补全数据。
3. 人工智能工具生成的文字与代码，均经作者逐段、逐行核验后使用。
4. 本仓库与论文中不存在由人工智能工具直接生成且未经核验的内容。

## 四、英文摘要 / Summary

The research problem, method framework, and technical route of this work originate from the author's
thesis proposal, which established the idea of intervening on object–attribute binding through
token-pair cross-attention reallocation while constraining its side effects. This work extends and
completes that idea.

AI tools (conversational large language models) were used only for engineering and editorial support:
adapting the implementation to the PixArt-α / PixArt-XL-2-512 backbone, writing batch generation and
evaluation driver scripts, implementing paired statistical tests, and organizing experiment records
and manuscript formatting. All experimental numbers were produced by the author in a controlled
environment; AI tools did not generate, invent, or impute any result. The author is responsible for
all claims in the paper.

---

论文题目 / Paper: T5 扩散 Transformer 中属性绑定的作用域解耦与时空门控
作者 / Authors: 向长幸, 黄天云
日期 / Date: 2026-10-01
