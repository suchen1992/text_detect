# text_detect

基于**笔画宽度变换（Stroke Width Transform, SWT）**的图片文字区域检测与 OCR 预处理工具。

项目面向截图、表情包以及“黑客图”（黑底白字）等场景：先用图像预处理和连通域分析粗略定位文字轮廓，再通过笔画宽度聚类把属于同一段文字的轮廓合并成文本行 ROI，最后输出适合 Tesseract 等 OCR 引擎识别的二值图。

## 功能特性

- 图像预处理：中值滤波、二值化、Otsu 自适应阈值、黑白像素自动翻转
- 笔画宽度计算：Canny 边缘检测、八方向梯度判断、沿梯度方向搜索对称边缘点
- 文字区域检测：连通域/轮廓提取、尺寸过滤、按笔画宽度相似度与间距合并轮廓
- 矩形框处理：重叠框融合、按二维坐标排序，便于按阅读顺序输出 ROI
- 为 OCR 准备图片：把预处理后的 ROI 写入固定路径，供外部识别程序读取

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `imageProcessing.py` | 基础图像处理工具：二值化、颜色翻转、重叠框判断与融合、框排序 |
| `SWTCode.py` | 笔画宽度变换核心实现：方向角计算、对称点搜索、单字符笔画宽度估算 |
| `swt_new.py` | 完整的 SWT 文字检测流程（参数配置、连通域过滤、文本行聚合、结果可视化） |
| `hackerImageOCR.py` | 面向黑底白字图片的 OCR 预处理与文字区域检测示例 |
| `file.py` | 批量对指定目录图片做颜色翻转预处理的脚本示例 |

## 环境依赖

- Python 2.7（代码中使用了 `reload`、`sys.setdefaultencoding`，并依赖旧版 `cv2.findContours` 的返回值形式）
- OpenCV（`opencv-python`）
- NumPy、SciPy、Matplotlib

```bash
pip install opencv-python numpy scipy matplotlib
```

## 使用方式

1. 按实际环境修改脚本中硬编码的路径，例如 `hackerImageOCR.py` 里的 `roiTempPath`、`file.py` 里的 `imgPath` 与 `output`。
2. 运行示例脚本：

```bash
python hackerImageOCR.py
```

3. 检测结果会以绿色矩形框形式显示在原图上，预处理后的图像可从 `roiTempPath` 指定的位置获取，用于后续 OCR 识别。

## 说明

- 检测参数（面积比、宽高比、紧凑度、笔画宽度方差等）集中在 `swt_new.py` 顶部，可按实际图片风格调整。
- 代码为早期实验性实现，路径与参数需要按需修改后再运行。
