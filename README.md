# Retrolens - Hand Tracking Filter & Portal

An interactive real-time webcam filter application powered by computer vision and hand gesture tracking using **MediaPipe** and **OpenCV**. Create a dynamic virtual "portal" between your fingers to apply 11 distinct visual effects inside the framed area.

---

## 📋 Features

* **Precision Hand Tracking:** Powered by MediaPipe Hand Landmarker for smooth, multi-joint 21-point hand tracking.
* **Interactive Portal Window:** Filters are applied dynamically only within the virtual 4-point bounding box formed between your hands.
* **11 Visual Filters:** Mono, Dual-Tone, Pixelate, Invert, Sepia, Blur, Thermal, Sketch, Glitch, Neon, and Galaxy (AI background segmentation).
* **Touchless Gesture Controls:** Switch filters and trigger effects without touching your keyboard or mouse.

---

## ⚙️ Prerequisites

* **Python:** Version 3.7 or higher
* **Hardware:** Functional webcam
* **Operating System:** Windows, macOS, or Linux

---

## 📁 Project Structure

Ensure your project directory is structured as follows before launching the application:

```text
python-handtrack/
├── main.py                   # Main application script
├── requirements.txt          # Python dependencies
├── hand_landmarker.task      # Pre-trained MediaPipe hand landmark model
├── selfie_segmenter.tflite   # Background segmentation model (Galaxy filter)
└── README.md

🚀 Installation & Setup
1. Clone the Repository
Clone the repository to your local machine and navigate into the project directory:

git clone [https://github.com/neagsom229-lang/HandTrack.git](https://github.com/neagsom229-lang/HandTrack.git)
cd HandTrack

2. Create a Virtual Environment (Recommended)
Isolate project dependencies to prevent version conflicts with your global Python environment:

python -m venv venv
venv\Scripts\activate
/python3 -m venv venv
source venv/bin/activate

3. Install Dependencies
Install all required libraries using requirements.txt:
pip install -r requirements.txt

