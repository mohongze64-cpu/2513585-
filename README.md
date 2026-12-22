# 真实世界图像超分辨率课程实验

《人工智能导论》探究报告的实验附件。用双三次插值作为基线，比较 ESRGAN、BSRGAN 和 Real-ESRGAN 的 4 倍超分辨率结果。SeeSR 在报告中作为论文拓展阅读。

## 文件说明

| 文件 | 内容 |
| --- | --- |
| sr_experiment.py / records/metrics.csv | 基础对照和真实低清案例。CSV 包含 24 条有参考指标 |
| sr_blur_sweep.py / records/blur_sweep/ | 模糊强度实验，144 条指标记录 |
| sr_noise_order.py / records/noise_order/ | 加噪顺序与强度匹配实验，120 条指标记录 |
| records/environment.json | 运行环境和模型权重来源 |
| figures/ | 结果对照图和模糊实验趋势图 |

records 里的实验子目录保存输入、模型输出及适用时的高清真值。加噪顺序实验还保留了 JPEG 压缩前的噪声数组。真实低清样例来自 [Real-ESRGAN 作者仓库](https://github.com/xinntao/Real-ESRGAN/tree/master/inputs)。部分有参考图来自 [scikit-image 示例数据](https://scikit-image.org/docs/stable/api/skimage.data.html)，其余由实验脚本生成。具体来源、裁剪和参数见相应的 protocol.json。第三方图片和模型的使用条件以各自来源为准。

| sr_independent.py / records/independent/ | 八幅新增参考图，两种退化及四种方法，64 条指标记录和 96 张输入、参考与输出图像 |
| plot_detailed.py / plot_independent.py | 分内容模糊曲线、小字局部图、八图配对曲线及输出对照图 |

## 复跑实验

采用 Python 3.12，并参考 records/environment.json 安装所列依赖。按其中的来源下载三个超分权重，保留原文件名，存放到仓库根目录下的 weights 文件夹。LPIPS 的 AlexNet 权重由依赖库加载，首次运行可能需要联网。脚本有 CUDA 时使用 GPU。基础实验的文本样例使用本机 Arial 字体。

从仓库根目录运行以下命令。新结果保存在 runs 中，提交所用的原始记录仍保存在 records 内。

```powershell
python sr_experiment.py --weights weights --real-inputs records/real_sources --output runs/baseline
python sr_blur_sweep.py --weights weights --original-records records --output runs/blur
python sr_noise_order.py --weights weights --records records --output runs/noise
python sr_independent.py --weights weights --output runs/independent
python plot_detailed.py
python plot_independent.py
```

四组实验均使用公开预训练权重，指标用于比较这些测试设置下的推理结果。

新增参考图采用 scikit-image 的 brick、grass、gravel、rocket、camera、coins、moon、hubble_deep_field，固定 256×256 中央裁剪，灰度图转换为 RGB。复合退化与基础实验使用相同参数，随机种子为 9201–9208。具体坐标、权重校验值和指标口径见 records/independent/protocol.json。图表脚本直接读取已保存记录。

