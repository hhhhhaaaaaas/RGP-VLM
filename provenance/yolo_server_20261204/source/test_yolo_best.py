import os
from pathlib import Path
import cv2
from ultralytics import YOLO
import torch

# -------------------- 配置 --------------------
MODEL_PATH = "/home/autogpt/yolo/my_yolo11x_train/exp226/weights/best.pt"
IMG_DIR = Path("/home/autogpt/yolo/8画面")
OUTPUT_DIR = Path("/home/autogpt/yolo/test-8画面")          # 全部标注图
JUDGE_CLERK_DIR = Path("/home/autogpt/yolo/judge_clerk_crop") # 单独裁剪 judge_clerk 框
DEVICE = torch.device(2)  # 修改为你的 GPU

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(JUDGE_CLERK_DIR, exist_ok=True)

# -------------------- 加载模型 --------------------
model = YOLO(MODEL_PATH)

# -------------------- 遍历图像 --------------------
for img_file in IMG_DIR.glob("*.*"):
    img = cv2.imread(str(img_file))
    if img is None:
        print(f"⚠️ 无法读取图像: {img_file}")
        continue

    # -------------------- 推理 --------------------
    results = model(img, device=DEVICE)
    result = results[0]

    # -------------------- 保存整图标注 --------------------
    annotated_img = result.plot()
    save_path = OUTPUT_DIR / img_file.name
    cv2.imwrite(str(save_path), annotated_img)
    print(f"✅ 保存标注图: {save_path}")

    # -------------------- 裁剪 judge_clerk 框 --------------------
    for i, (box, cls_id) in enumerate(zip(result.boxes.xyxy, result.boxes.cls)):
        # 假设模型类别索引对应 judge_clerk 的 ID，例如 1
        if cls_id.item() == 1:
            x1, y1, x2, y2 = map(int, box)
            crop_img = img[y1:y2, x1:x2]

            # 文件名加上编号，防止多个框覆盖
            crop_name = f"{img_file.stem}_jc{i}{img_file.suffix}"
            crop_save_path = JUDGE_CLERK_DIR / crop_name
            cv2.imwrite(str(crop_save_path), crop_img)
            print(f"✅ 保存裁剪 judge_clerk 框: {crop_save_path}")

print("🎉 所有图像处理完成！")
