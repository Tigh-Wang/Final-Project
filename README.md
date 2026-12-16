# OpenCLIP 图文双向检索

用 NumPy 实现 ViT-B-32 双塔推理。默认图库含 10 组新闻图片和配对说明。网页和命令行共用同一套模型与稳定排序，每次只返回余弦相似度最高的一条记录。网页还可查看图像切块对照。

## 安装与启动

实测 Windows 11、Python 3.14.6。先安装 Git LFS，确认 `git lfs version` 可用。以下命令在 PowerShell 中执行。

```powershell
git lfs install
git clone https://github.com/Tigh-Wang/Final-Project.git
cd Final-Project
git lfs pull
python -m pip install -r requirements.txt
python test.py --check
python web_demo.py
```

终端提示就绪后打开 [本地网页](http://127.0.0.1:8765/)。端口占用时执行 `python web_demo.py --port 8766` 并访问对应端口。按 Ctrl+C 退出。不要直接双击 HTML，网页需要本地 Python 服务。

- [openclip.npz](openclip.npz) 含已微调参数与 BPE 合并表，应有 **613,030,292 字节**。若文件只有几行指针文本，请在 Git 克隆目录执行 `git lfs pull`。SHA-256 为 `462e438871d75a33e1d98ad7c02101d1e6b31476214167fc79747f4030a964bd`。
- [demo_data](demo_data/README.md) 内含独立参考、10 张照片和对应记录，开箱即可运行。G0 至 G9 按 [cases.json](demo_data/cases.json) 的 gallery 顺序编号，和文件名排序无关。
- [data.csv](data.csv) 为 20,000 条新闻源记录。课程可选的 `--full-gallery` 仍需上级目录的 `datasets/sources.csv`、对应图片及 `openclip_teacher/runs/current/gallery.npz`，本仓库不含这些外部资源。

## 网页演示

| 操作 | 可复查结果 |
| --- | --- |
| 打开首页或点击“使用冰淇淋示例” | 自动检索以 At Island Pops 开头的短句。返回 G1 冰淇淋照片和原文，余弦相似度 0.79281 |
| 切换到“图片找说明”，使用画作修复示例或点击图库 G9 | 返回 G9 画作修复的新闻标题和原始说明，余弦相似度 0.77515 |
| 点击切块网格或用方向键选择 | 同步查看正确切块和直接展平的同一位置。中心块为 Patch 24，加入 CLS 后为 Token 25 |

每次查询都对 10 个候选按余弦相似度降序排列，同分保持原顺序。只展示排在首位的匹配项。分数不代表正确概率，库外查询如 `a person riding a bicycle` 也会返回一个最相似的候选。

文字找图时切块图取自匹配照片，图片找说明时取自查询图。上传支持 JPEG、PNG 和 WebP，最多 8 MiB、2,000 万像素，长短边比不超过 40。图片只在本机内存中处理。可视化沿用模型的缩放裁剪和切块顺序，在 RGB 值上演示位置变化。错误分支仅供对照，不影响检索结果。

## 命令行和验证

```powershell
python test.py --text "ice cream" --output results
$img = (Get-Item .\demo_data\images\n24_03abf0c4*.jpg).FullName
python test.py --image "$img" --output results
python test.py --interactive
python report_check.py --export results
```

- `python test.py` 也可进入交互模式，输入文字或图片路径，输入 `q` 退出。导出结果位于 `results/text/` 或 `results/image/`。
- `python test.py --check` 逐项核对 770 个词元 ID、图文向量、损失和指定的双向各 5 例。预期为 `Passed 10/10 curated examples`。这些是精选用例，不代表全库准确率。
- `python report_check.py` 还会验证全部行列的首位、特征误差、双向损失、短语查询、切块与掩码对照、49 块像素顺序和本地 HTTP 接口。脚本另算最高分与次高分的差距供离线分析，该差值不随网页检索结果返回。无需手动启动网页服务。验证脚本会自行开放并关闭临时回环端口。
- 加入 `--export results` 后输出 `similarity.csv`、`similarity.tex`（10×10 热力图数据）、`patch-correct.png` 和 `patch-wrong.png`。矩阵行为图片、列为完整说明与标题。示例短句的得分与完整文本列的得分可能不同。

### 同一张冰淇淋图片为何有不同得分

三条文字都匹配 G1。输入 `ice cream` 时得分为 0.70426，输入 `a cup of ice cream` 时为 0.75594，网页内置的 Island Pops 短句为 0.79281。热力图使用带标题的完整文本，G1 对角线得分为 0.79378。每次检索只展示一条匹配，以上分数来自不同输入。

`python report_check.py` 还会复算首层图块 17 的注意力和两次残差，并分别检验省略切块换轴、关闭文本掩码、开启图像掩码的影响。各对照只改变一项计算，不修改模型文件。G1、G9 省略换轴后都匹配 G4。关闭文本掩码后，`ice cream` 匹配 G4。单独开启图像掩码后，10 张图的 CLS 表示相同，都匹配 G8。

## 代码索引

| 文件 | 入口和职责 |
| --- | --- |
| [preprocess_image.py](preprocess_image.py) · [preprocess_text.py](preprocess_text.py) | 课程提供的图片缩放、裁剪、归一化与文本清洗、BPE 和 77 位编码 |
| [image_encoder.py](image_encoder.py) | TODO 01–06，切块、分头注意力、残差、视觉嵌入和编码。图文编码复用 Transformer 类 |
| [text_encoder.py](text_encoder.py) | TODO 07，因果注意力及首个 EOT 池化、投影 |
| [clip.py](clip.py) | TODO 08–09，余弦矩阵与对称损失。权重读取和稳定排序由框架提供 |
| [test.py](test.py#L45-L63) | [候选库初始化](test.py#L16-L43)、两种检索和结果映射（默认 top_k=1）、[自检](test.py#L104-L125) 与[命令行入口](test.py#L128-L159) |
| [web_demo.py](web_demo.py#L61-L98) | 两个检索接口均使用默认的 top_k=1。[search_payload](web_demo.py#L18-L30) 返回单条记录的下标、图片地址、标题、说明、分数及切块对照图 |
| [web/index.html](web/index.html) · [web/style.css](web/style.css) · [web/app.js](web/app.js) | 页面布局、[最佳匹配](web/app.js#L90-L107)、[网格和放大视图](web/app.js#L110-L155)、[检索请求](web/app.js#L158-L186) |
| [patch_view.py](patch_view.py#L10-L37) | 保留 RGB 颜色，以 [ImageEncoder.patchify](image_encoder.py#L171-L180) 产生切块并重建两种像素排列 |
| [report_check.py](report_check.py) | [指标与故障对照](report_check.py#L47-L133)、[图表导出](report_check.py#L134-L148)、[接口验证](report_check.py#L150-L211)、[编码器逐项复算](report_check.py#L213-L296) |

课程原始三份待补全文件共有 45 处练习（34 + 4 + 7）。预处理与 test.py 沿用课程逻辑，仅更新函数说明。演示层和补充验证独立于模型前向计算。

## 后续优化

可评估增加按需查看前三名（Top 3）的功能，帮助比较含义模糊的查询。保留当前单条最高分结果作为默认输出。
