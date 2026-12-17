# NumPy OpenCLIP ViT-B-32 图文双向检索

在课程提供的微调权重上运行图像、文本两套 Transformer。输入一句话返回本地图库中得分最高的图片，输入图片返回候选文本中排名第一的 caption 和 headline。所有查询共用一套模型，图片说明来自图库记录。推理和损失用基础 NumPy 及 Python 标准库实现。

![Streamlit 图文索引首页](evidence/streamlit.png)

## 获取代码与权重

安装 Git LFS 后克隆仓库。模型权重由 Git LFS 管理，直接下载网页 ZIP 可能只得到指针文件。已经克隆的用户可在仓库根目录执行 `git lfs pull`。

```powershell
git lfs install
git clone https://github.com/keyu888888/dingkeyu-python-final_project.git
cd dingkeyu-python-final_project
git lfs pull
```

## 运行交互网页

在仓库根目录执行以下命令。网页依赖清单包含原有推理依赖和 Streamlit 1.68.0。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

打开终端显示的本地网址（默认 http://localhost:8501 ），运行期间保持终端开启。首次查询会加载权重并计算图库特征，可能需要几十秒。按 Ctrl+C 停止服务。

- **文字找图片**　输入 `a giant panda relaxing in Chengdu` 并回车，首位应显示大熊猫。
- **图片找文字**　点击图库中的老爷车可查看 1948 Tucker 48 的说明。也可上传 JPG、PNG 或 WebP（最多 10 MB、1600 万像素），确认预览后点击“查找匹配文字”。
- **查看排名**　右上角可选前 1–10 条，默认 3 条。展开标题可对照图片和原文。条形表示余弦相似度，分数越高越接近，不能当作概率。切换条数会复用本次查询的分数。

网页在本机运行时，上传图片由本机处理。结果来自随项目提供的 10 条新闻记录。即使上传图库之外的图片，页面也只会返回候选中最接近的已有标题与说明。

## 命令行复现

本机实测 Windows、Python 3.14.0、NumPy 2.5.0、Pillow 12.2.0。绘制额外分析图时使用 Matplotlib 3.11.2。以下命令在包含 test.py 的目录执行。中文终端建议使用 UTF-8。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python test.py --check
python test.py --text "a giant panda relaxing in Chengdu" --output evidence/results
python test.py --image "demo_data/images/n24_013f8125-c120-525a-89c1-e12d6ae07bc6.jpg" --output evidence/results
python test.py --interactive
```

交互模式可连续输入文本、图片路径、带 text: 或 image: 前缀的查询，输入 q 退出。单条命令返回 Top-1，导出时分别写入 text、image 子目录。基础检查的实测终端截图见 [check.png](evidence/check.png) 和 [retrieval.png](evidence/retrieval.png)。示例的文本查询命中熊猫，图片查询命中 1948 Tucker 48 汽车的说明，详见 [文本查图](evidence/results/text/results.json) 和 [图查文本](evidence/results/image/results.json)。JSON 内路径是生成时的本机路径，换机器可按上面命令重新导出。

## 文件与数据来源

| 路径 | 职责 |
| --- | --- |
| app.py、web.css、.streamlit/config.toml | 网页入口、布局和主题。复用 test.py 的 Test 类执行双向检索 |
| requirements-web.txt | 网页安装清单，引用命令行的 requirements.txt |
| preprocess_image.py、preprocess_text.py | 原有预处理。图像短边缩放、居中裁剪、标准化，文本使用模型自带 BPE，固定长度 77 |
| image_encoder.py | 练习 01–06。图像切块、共享注意力和 Transformer、图像嵌入与归一化 |
| text_encoder.py | 练习 07。因果注意力、首个 EOT 池化、投影 |
| clip.py | 练习 08–09。余弦分数及对称交叉熵。保留原加载与排序流程 |
| test.py | 课程原入口。参考验证、命令行与交互检索 |
| experiments/verify.py、experiments/figures.py | 独立的数值复核、对照实验及画图脚本 |
| evidence/ | 运行截图、原始输出、检索结果、逐条排名与统计图 |

仓库含课程权重、演示图文、独立教师参考和原始数据表。若 Git LFS 下载受限，也可从课程发放的 Python_Final_Project.zip 提取 openclip.npz，放在 test.py 同级。模型有 151,277,313 个 FP32 参数，文件大小 613,030,292 字节，含完整 BPE 合并表。用 PowerShell 的 Get-FileHash 核对 SHA-256：

- openclip.npz：`462e438871d75a33e1d98ad7c02101d1e6b31476214167fc79747f4030a964bd`
- demo_data/reference.npz：`96fe4daada4de3a24260721dc905be6ce62786c47c01af715251f80cd85d99f0`

根目录 data.csv 保存 20,000 条新闻元数据。已核对 10 张演示图片与对应记录的 SHA-256。默认验收使用本地 10 对样本。原入口的 --full-gallery 还依赖上级目录 datasets/sources.csv、原图及 openclip_teacher/runs/current/gallery.npz，本次压缩包未提供这些全库资产。原 demo_data/rebuild.py 同样依赖额外的 demo_data/data.csv 和教师文件，恢复演示数据请直接从课程压缩包取原件。

## 实现与检查

六个原文件保留原有函数签名。三个模型文件中的 45 处 `raise NotImplementedError(...)` 均在原位置注释掉，下方填写对应计算。保留课程给出的预处理、因果遮罩、GELU、测试脚本及参考数据。原始入口未完成时停在练习 01 第一步；补齐后用原入口验收。

- 图像从 [B,3,224,224] 按行列拆出 49 块，每块展开 3072 维。投影后在开头加 CLS，50 个位置经过 12 层、每层 12 头的视觉编码，取 CLS。
- 文本使用 12 层、每层 8 头，每头与图像分支一样为 64 维。后续位置对当前词不可见。首次出现 49407 时取出该位置的向量，避免同一行多次出现 EOT 时选择错误。
- 线性层权重存储顺序为 [输出, 输入]，乘法用转置。两塔最后的投影已按 [输入, 输出] 存放。长度下限为 1e-12，输出统一为 512 维。
- 分数矩阵的行对应图片，列对应文字。检索按余弦值排序。损失将分数乘以模型学习的温度倒数 100，在每个方向逐行减最大值，分别计算正确配对的负对数概率，再平均两个方向。

## 附加实验

```powershell
python -W error -m experiments.verify
python -m pip install -r requirements-figures.txt
python -m experiments.figures
```

画图需系统安装微软雅黑、Noto Sans CJK SC、苹方或黑体之一。验收脚本与绘图脚本独立运行。样本编号均从 0 开始，顺序见 [cases.json](demo_data/cases.json)。

1. **数值校验**。原检查要求 token 完全相等、特征 rtol=5e-4、atol=5e-5，10 个指定方向案例（每方向 5 个）全部通过。图像和文本相对教师向量的最大绝对误差分别约 4.13e-7、2.76e-7。独立脚本比较单张与批量图像编码、空文本、截断、重复 EOT、非法输入、零长度输出、并列排序、单对及同分损失。完整数据见 [metrics.json](evidence/metrics.json)。
2. **配对对照**。保持向量不变，将文本循环左移一行，仍把主对角线当正确答案。对称损失由约 0.00001292 增至 23.01336。独立的 Python 双精度逐项点积和对数概率计算也得到相近结果。这个对照能检查正确配对是否对损失有影响。
3. **文本内容对照**。固定 10 张图，各方向各查 10 次。只用标题时文搜图首位命中 6 次，图搜文 8 次。只用 caption 或拼接 caption 与标题时均为 10 次。[逐条排名](evidence/fields.csv) 中编号 4 的新闻标题谈环保与 Airbnb，缺少图片中鸟群和水面的描述，单用标题时目标图排第三。这个例子能解释为何标题可能不足以定位图片。小样本里两种含 caption 的输入都已全部命中，无法据此断定拼接优于单用 caption。
4. **查询改写**。同一图库中四条英文短句首位命中 4 次，四条对应中文命中 3 次。“几勺冰淇淋”首位为鸟群，目标排第五。改成“一张冰淇淋的照片”后排第六，补入英文关键词 ice cream 后排第一。三条改写是观察到错误后的复查，单独记在 [queries.csv](evidence/queries.csv) 的 retry 行。margin 是第一与第二名的余弦分差，不能当作分类概率。
5. **结果范围**。原 10 个案例来自筛选过的成功样本。额外实验重复使用同一批候选。上述结果只能解释本图库中的实现与行为，全库召回率需要独立样本及完整候选库。

![十对图文的余弦分数](evidence/similarity.png)

![固定候选库，比较标题、图片说明及拼接文本](evidence/fields.png)

[原始矩阵](evidence/scores.csv) · [独立验证记录](evidence/verification.txt) · [交互输出](evidence/interactive.txt)
