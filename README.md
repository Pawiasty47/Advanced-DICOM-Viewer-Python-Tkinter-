# 📦 StreamVision – Real-Time Computer Vision Toolkit

## 📖 Description
StreamVision is an advanced Python desktop application for real-time image processing and video stream analysis. It supports multiple data sources (images, video, camera, DICOM) and integrates various processing and detection algorithms, including YOLO.

The application features a graphical user interface (GUI) built with Tkinter and is designed for both offline analysis and live streaming.

---

## ✨ Features

### 📂 Data Sources
- 📁 Image folders
- 🎥 Video files
- 📷 Live camera stream
- 🧠 Medical DICOM files

---

### ⚙️ Image Processing
- Convolution filters:
  - Average
  - Sobel (X, Y)
  - Laplacian
  - Gaussian
- FFT-based convolution (efficient implementation)

---

### 🔍 Detection & Analysis
- 🔑 Keypoint detection and matching:
  - SIFT
  - SURF
  - FAST
  - BRISK
- 🧠 Template matching (with visualization)
- 📊 Keypoint metadata inspection

---

### 🤖 YOLO (AI Detection)
- Object detection using YOLOv8
- Load custom `.pt` models
- Adjustable confidence threshold
- Train YOLO models directly from the GUI

---

### 🏷️ Annotation (Dataset Creation)
- Draw bounding boxes
- Export datasets in YOLO format:
  - `images/train`
  - `labels/train`
- Support for multiple object classes

---

### 🎬 Playback & Buffering
- Play / Pause / Step controls
- Adjustable FPS
- Frame buffer (ring buffer)
- Loop mode

---

### 💾 Recording
- Save frames to disk
- Supports JPEG / PIL / OpenCV saving

---

## 🖥️ UI
- Split view:
  - Source image
  - Processed image
- Interactive canvas
- Control panel
- Metadata display

---

## 🛠️ Requirements

```bash
pip install numpy pillow opencv-python pydicom ultralytics
