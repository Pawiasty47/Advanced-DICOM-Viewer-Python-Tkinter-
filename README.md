🖼️ Advanced DICOM Viewer (Python + Tkinter)

An interactive DICOM image viewer written in Python using Tkinter, pydicom, Pillow, and NumPy.
The application supports both single-frame and multi-frame DICOM files, entire study folders, pixel inspection, windowing, and dynamic image navigation.

Designed for medical imaging analysis, education, and research.

🚀 Features
🔍 Image Display

Support for single-frame and multi-frame DICOM files

Loading entire study folders with automatic series sorting

Proper HU conversion for CT images

Smooth zooming and panning

🧬 Pixel Analysis

Live pixel value preview under the mouse cursor

High-zoom pixel grid overlay showing values (≥ 15× zoom)

Support for grayscale and RGB images

📑 DICOM Metadata Viewer

Tree view listing all metadata except large PixelData

Highlights key tags such as PatientName, Modality, PixelSpacing, WindowCenter, WindowWidth, etc.

Clean and readable format

🎛️ Windowing & Normalization

Uses DICOM WindowCenter and WindowWidth if available

Fallback to dynamic min-max normalization

Correct handling of CT windowing and raw pixel data

🖱️ Controls
Action	Key / Mouse
Next frame	↓
Previous frame	↑
Zoom in	Mouse wheel up / M
Zoom out	Mouse wheel down
Pan image	Left mouse button + drag
Toggle pixel overlay	P
📦 Installation
1. Install dependencies
pip install numpy pillow pydicom

2. Run the application
python dicom_viewer.py

📁 Supported Formats

.dcm files

Folders containing DICOM series

Multi-frame DICOM (e.g., US, dynamic X-ray, tomosynthesis)

🧠 Project Structure

Key components:

DicomViewer — main application window

Rendering engine supporting:

zooming

panning

8-bit preview conversion

windowing

Pixel processing:

RescaleSlope / RescaleIntercept (CT → HU)

RGB or grayscale handling

min-max scaling
