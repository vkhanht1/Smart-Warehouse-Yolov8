import tempfile
import time
import cv2
import streamlit as st
from ultralytics import YOLO

st.set_page_config(
    page_title="Smart Warehouse Management System",
    layout="wide",
)

DEFAULT_FRAME_SKIP = 5
DEFAULT_WIDTH = 640
DEFAULT_WEIGHTS = "models/best.pt"

@st.cache_resource
def load_yolo_model(weights_path: str):
  return YOLO(weights_path)


st.title("Smart Warehouse Management System")
st.caption(
    "YOLOv8 object detection with Virtual Raspberry Pi storage controller"
)

st.sidebar.header("Settings")
model_path = st.sidebar.text_input("Model Weights Path", value=DEFAULT_WEIGHTS)
conf_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.15,
    max_value=0.85,
    value=0.35,
    step=0.05,
)

st.sidebar.markdown("---")
st.sidebar.subheader("Virtual Raspberry Pi Controller")

slot_id = st.sidebar.number_input("Slot ID", min_value=1, max_value=50, value=1)
action = st.sidebar.radio(
    "Action", ["Store Box", "Retrieve Box"], horizontal=True
)

if "action_history" not in st.session_state:
  st.session_state.action_history = []

if st.sidebar.button("Execute Pi Command", use_container_width=True):
  timestamp = time.strftime("%H:%M:%S")
  if action == "Store Box":
    msg = f"[{timestamp}] STORE — Box placed into Slot #{slot_id}"
    st.sidebar.success(msg)
  else:
    msg = f"[{timestamp}] RETRIEVE — Box taken from Slot #{slot_id}"
    st.sidebar.warning(msg)
  st.session_state.action_history.insert(0, msg)

if st.session_state.action_history:
  st.subheader("Operation Log")
  for log_item in st.session_state.action_history[:5]:
    st.text(log_item)

uploaded_file = st.file_uploader(
    "Upload Warehouse Video (MP4 / AVI / MOV)", type=["mp4", "avi", "mov"]
)

if uploaded_file is not None:
  tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
  tfile.write(uploaded_file.read())
  tfile.close()

  cap = cv2.VideoCapture(tfile.name)
  warehouse_model = load_yolo_model(model_path)

  st_frame = st.empty()
  frame_idx = 0

  while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
      break

    frame_idx += 1
    if frame_idx % DEFAULT_FRAME_SKIP != 0:
      continue

    h, w = frame.shape[:2]
    if w > DEFAULT_WIDTH:
      scale = DEFAULT_WIDTH / w
      frame = cv2.resize(
          frame, (DEFAULT_WIDTH, int(h * scale)), interpolation=cv2.INTER_AREA
      )

    results = warehouse_model(frame, conf=conf_threshold, verbose=False)
    processed_frame = (
        results[0].plot() if results and len(results) > 0 else frame
    )

    processed_frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
    st_frame.image(
        processed_frame_rgb, channels="RGB", use_container_width=True
    )

  cap.release()
  st.success("Stream processing complete.")