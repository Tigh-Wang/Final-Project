# 默认图库与独立参考

[返回项目说明](../README.md) · [候选记录](cases.json) · [图片目录](images/) · [参考值](reference.npz)

候选下标依次为 G0 艺术收藏、G1 冰淇淋、G2 历史肖像、G3 服装店、G4 鸟群、G5 创业者、G6 汽车、G7 熊猫、G8 素描展、G9 画作修复。以 cases.json 的 gallery 顺序为准。每条记录由 article_id 关联图片和 caption、headline。网页从 /gallery 读取相同顺序，排名从 1 开始。

默认测试用 G0–G4 的完整文本找图，G5–G9 的图片找说明。reference.npz 是课程提供的独立 FP32 参考，不能用本项目生成的向量覆盖。图片的原文来源与地址见 cases.json。

在仓库根目录运行 `python test.py --check`，再运行 `python report_check.py --export results` 复核两个检索方向的唯一最高分结果、切块顺序、故障对照与热力图数据。直接克隆即可使用，无需恢复数据。缺少已跟踪的样例文件时可从 Git 历史中取回对应文件。

[rebuild.py](rebuild.py) 是保留的课程恢复工具，需要另外提供本目录下的十条记录版 data.csv，以及与仓库并列的 openclip_teacher/runs/current/demo_reference.npz。仓库根目录的 20,000 条记录版 data.csv 用途不同。
