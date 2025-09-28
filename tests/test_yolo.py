from ultralytics import YOLO

# Load pretrained YOLOv8 model (nano version = smallest & fastest)
model = YOLO("yolov8n.pt")

# Run detection on an image
results = model("https://ultralytics.com/images/bus.jpg")

# results is a list, so we loop over it
for r in results:
    r.show()   # this will open the image with bounding boxes

print("✅ YOLO test completed. Check the image window.")
