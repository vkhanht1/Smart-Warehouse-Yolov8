# Smart Warehouse Management System (YOLOv8 + Streamlit)

A real-time warehouse object detection and inventory operation simulator built with **YOLOv8** (`ultralytics`) and **Streamlit**. The application detects warehouse boxes and workers from video streams and pairs detection with a **Virtual Raspberry Pi Controller** to simulate and log storage and retrieval actions.

## Key Features
- **Custom YOLOv8 Object Detection:** Fine-tuned on warehouse frames to detect `box` and `people` classes with a live **Confidence Threshold** slider.
- **Virtual Raspberry Pi Storage Controller:** Simulates `Store Box` and `Retrieve Box` commands by Slot ID with an **Operation Log** tracking recent actions.
- **CPU-Friendly Video Processing:** Uses model caching (`@st.cache_resource`), frame skipping, and resolution resizing to keep inference smooth on CPU hardware.

## Project Structure
```text
Smart-Warehouse-Yolov8/
├── app.py                  # Streamlit web UI, video inference loop & Virtual Raspberry Pi controller
├── train_warehouse.py      # Custom YOLOv8 training script
├── extract_frames.py       # Frame extraction script for dataset preparation
├── models/                 # Trained custom YOLOv8 weights (best.pt)
├── warehouse_dataset/      # Dataset configuration (data.yaml) and training data
├── requirements.txt        # Python dependencies
└── yolov8n.pt              # Base YOLOv8 nano weights

```

## Installation & Usage

1. **Clone the repository:**
```bash
git clone [https://github.com/vkhanht1/Smart-Warehouse-Yolov8.git](https://github.com/vkhanht1/Smart-Warehouse-Yolov8.git)
cd Smart-Warehouse-Yolov8

```


2. **Install dependencies:**
```bash
pip install -r requirements.txt

```


3. **Run the Streamlit app:**
```bash
streamlit run app.py

```

4. **Training a custom model (optional):**
```bash
python train_warehouse.py
