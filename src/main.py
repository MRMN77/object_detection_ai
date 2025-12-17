from ultralytics import YOLO
import cv2
import os

# مسیرها
IMAGE_PATH = "../images/input.jpg"
OUTPUT_PATH = "../output/result.jpg"

# ساخت پوشه output اگر وجود نداشت
os.makedirs("../output", exist_ok=True)

# بارگذاری مدل YOLO
model = YOLO("yolov5s.pt")

# خواندن تصویر
image = cv2.imread(IMAGE_PATH)

# انجام تشخیص اشیا
results = model(image)

# رسم نتایج روی تصویر
annotated_image = results[0].plot()

# ذخیره تصویر خروجی
cv2.imwrite(OUTPUT_PATH, annotated_image)

print("✅ Object detection completed!")
print("📸 Result saved in output/result.jpg")
