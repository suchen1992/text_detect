# text_detect

基于**笔画宽度变换（Stroke Width Transform, SWT）**的图片文字区域检测与 OCR 预处理工具集，主要用于从截图、表情包或"黑客图"（黑底白字）中定位文字区域，并输出适合 OCR 识别的二值图。

## 功能概览

- 图像二值化、黑白像素翻转等预处理
- 基于笔画宽度聚类与轮廓融合的文字/文本行区域检测
- 基于连通域与轮廓的 ROI 框合并、按二维坐标排序
- 为 Tesseract 等 OCR 工具生成预处理后的临时图片

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `imageProcessing.py` | 基础图像预处理：二值化、颜色翻转、矩形框重叠判断与融合、二维排序 |
| `SWTCode.py` | 笔画宽度计算：边缘检测、方向角判断、对称点搜索，估算字符笔画宽度 |
| `swt_new.py` | 完整的 SWT 文字检测流程（连通域分析、笔画宽度过滤、文本行聚合，含可视化） |
| `hackerImageOCR.py` | 面向"黑客图"的 OCR 预处理与文字区域检测示例 |
| `file.py` | 批量对目录内图片做颜色翻转预处理的示例脚本 |

## 运行环境

- Python 2.7（`swt_new.py` 使用了 `reload` 与 `sys.setdefaultencoding`，且代码使用旧版 `cv2.findContours` 返回值）
- OpenCV（`opencv-python`）
- NumPy、SciPy、Matplotlib

安装依赖：

```bash
pip install opencv-python numpy scipy matplotlib
```

## 使用方式

1. 修改脚本中硬编码的图片输入/输出路径，例如 `hackerImageOCR.py` 中的 `roiTempPath` 及 `__main__` 里的示例图片路径、`file.py` 中的 `imgPath` 与 `output`。
2. 运行示例：

```bash
python hackerImageOCR.py
python swt_new.py
```

3. OCR 结果图片会写入脚本中配置的临时路径，可交给 Tesseract 等 OCR 引擎继续识别（相关调用在代码中默认注释，可按需开启）。

> 注意：仓库中的路径多为作者本机路径，运行前请替换为自己环境下的实际路径。
