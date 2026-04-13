# {{TASK_NAME}} Workspace

圖像分類任務工作區。

## 資料集格式

```text
# 自動分割（放同一層，由程式自動切 train/val）
data/<class_name>/*.jpg

# 手動分割（自己分好 train/valid）
data/train/<class_name>/*.jpg
data/valid/<class_name>/*.jpg
```

## 使用方式

所有指令從**專案根目錄**執行：

```bash
# 訓練
uv run python workspaces/{{TASK_NAME}}/train.py

# 推論（攝影機）
uv run python workspaces/{{TASK_NAME}}/infer.py --source camera

# 推論（單張圖片）
uv run python workspaces/{{TASK_NAME}}/infer.py --source path/to/image.jpg
```

## 預設設定

- classes: `{{CLASS_NAMES_TEXT}}`
- image size: `{{IMG_SIZE}}`
- model: `tiny_cnn`

## 自訂模型

在 `models.py` 中新增你的網路架構：

```python
class MyNet(nn.Module):
    def __init__(self, num_classes, ...):
        ...

MODEL_REGISTRY["my_net"] = MyNet
```

然後訓練時指定：

```bash
uv run python workspaces/{{TASK_NAME}}/train.py --model-name my_net
```
