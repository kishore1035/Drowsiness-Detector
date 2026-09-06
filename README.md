# 🚗 Driver Drowsiness & Fatigue Detection System

[![Python Version](https://img.shields.io/badge/Python-3.8%20%7C%203.9%20%7C%203.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green.svg)](https://opencv.org/)
[![Dlib](https://img.shields.io/badge/Dlib-68--Landmark%20Predictor-orange.svg)](http://dlib.net/)
[![Pygame](https://img.shields.io/badge/Pygame-Audio%20Mixer-red.svg)](https://www.pygame.org/)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

An intelligent, real-time computer vision and facial telemetry system that detects driver fatigue, microsleeps, and yawning using live webcam feeds. Built with **OpenCV**, **Dlib's 68-Point Facial Landmark Predictor**, **SciPy**, and **Pygame Audio Mixer**, this project proactively monitors driver alertness and triggers real-time visual and auditory warnings before catastrophic accidents happen.

---

## 📌 Motivation & Overview

Driver fatigue and microsleeps account for over 20% of commercial and personal vehicle collisions globally. Even a 2-second lapse in attention at 60 mph means travelling over 175 feet completely blind. 

To solve this critical safety problem, I designed and developed this autonomous driver monitoring system. Instead of relying on expensive specialized hardware or intrusive wearable sensors, this solution runs purely on standard video streams (such as a dashboard camera or built-in laptop webcam). It uses real-time geometric facial feature analysis to track ocular states and yawning behavior simultaneously, ensuring immediate alerts when fatigue is detected.

---

## ✨ Key Features

- **⚡ Real-Time 68-Point Facial Landmark Tracking**: Utilizes Dlib's pre-trained facial landmark model to accurately pinpoint eye contours and mouth geometry at high frame rates.
- **👁️ Dual-Metric Fatigue Analysis**:
  - **Eye Aspect Ratio (EAR)**: Accurately detects prolonged eye closure, heavy blinking, and microsleep episodes.
  - **Mouth Aspect Ratio (MAR)**: Monitors mouth opening dynamics to identify yawning—an early warning sign of tiredness.
- **🛡️ Temporal Debounce Filtering**: Employs a consecutive frame buffer (`frame_limit = 20`) to filter out natural involuntary blinks, eliminating false alarms while catching genuine drowsiness episodes.
- **🔊 Immediate Audio Alert System**: Integrates `pygame.mixer` to stream a continuous, high-priority audio alarm (`alarm.wav`) until the driver regains full alertness.
- **📊 Real-Time Heads-Up Display (HUD)**: Overlays live EAR and MAR telemetry metrics directly onto the video feed alongside bright flashing warning banners during critical fatigue events.
- **📝 Industrial-Grade Rotating File Logging**: Configured with a `RotatingFileHandler` (1MB threshold with 3 backup rotations) in `drowsiness.log` for audit trails, incident timestamps, and diagnostic debugging.
- **🔒 Robust Resource Management**: Includes graceful shutdown handlers (`try-except-finally`) to ensure cameras, GUI windows, and audio processes are released cleanly on termination.

---

## 🔬 Mathematical Methodology & Logic

### 1. Eye Aspect Ratio (EAR)

The eye aspect ratio is an elegant geometric metric proposed by Tereza Soukupová and Jan Čech. For each eye, 6 specific facial landmark coordinates are extracted:

```
          P2     P3
          •------•
    P1 •            • P4
          •------•
          P6     P5
```

The EAR is computed as the ratio of the vertical distances between eye landmarks to the horizontal distance:

$$\text{EAR} = \frac{||\mathbf{p}_2 - \mathbf{p}_6|| + ||\mathbf{p}_3 - \mathbf{p}_5||}{2 \times ||\mathbf{p}_1 - \mathbf{p}_4||}$$

Where:
- $\mathbf{p}_1, \mathbf{p}_4$ represent the horizontal outer and inner eye corners.
- $\mathbf{p}_2, \mathbf{p}_3, \mathbf{p}_5, \mathbf{p}_6$ represent the top and bottom eyelid points.
- $||\mathbf{a} - \mathbf{b}||$ represents the Euclidean distance between two landmark points.

**Behavior:**
- When the eye is open, the EAR remains steady around `0.28 - 0.35`.
- When the eye closes, the vertical distances rapidly approach zero, causing the EAR to drop below our calibrated threshold of `eye_thresh = 0.25`.
- The system computes both $\text{EAR}_{\text{left}}$ and $\text{EAR}_{\text{right}}$ and evaluates the mean $\text{EAR} = \frac{\text{EAR}_{\text{left}} + \text{EAR}_{\text{right}}}{2}$.

---

### 2. Mouth Aspect Ratio (MAR)

To detect yawning, I implemented the Mouth Aspect Ratio (MAR) using the 12 inner and outer mouth landmarks:

```
                 P3(51)  P2(52)  P4(50)
                   •       •       •
       P0(48) •                         • P6(54)
                   •       •       •
                 P9(57)  P10(58) P8(56)
```

The MAR measures the ratio between multiple vertical mouth spans and the total horizontal mouth width:

$$\text{MAR} = \frac{||\mathbf{p}_3 - \mathbf{p}_9|| + ||\mathbf{p}_2 - \mathbf{p}_{10}|| + ||\mathbf{p}_4 - \mathbf{p}_8||}{3 \times ||\mathbf{p}_0 - \mathbf{p}_6||}$$

**Behavior:**
- During normal talking or closed mouth, MAR remains between `0.20 - 0.40`.
- During a yawn, the mouth opens widely, driving the MAR above the threshold of `mouth_thresh = 0.65`.

---

### 3. Temporal State Machine (Debounce Logic)

To prevent false alarms from natural blinking (which lasts 100–400 milliseconds), a consecutive frame threshold filter is implemented:

```mermaid
flowchart TD
    A[Capture Frame from Camera] --> B[Convert to Grayscale]
    B --> C[Dlib Face Detection]
    C -->|Face Detected| D[Extract 68 Facial Landmarks]
    C -->|No Face| A
    D --> E[Compute EAR & MAR]
    E --> F{EAR < 0.25 OR MAR > 0.65?}
    F -->|Yes| G[Increment Counter: counter += 1]
    F -->|No| H[Reset Counter: counter = 0]
    H --> I[Stop Audio Alarm]
    G --> J{counter >= 20 frames?}
    J -->|Yes| K[TRIGGER ALARM: Continuous alarm.wav]
    K --> L[Render 'DROWSINESS ALERT!!!' Overlay]
    J -->|No| M[Display Real-Time Telemetry on HUD]
    I --> M
    L --> M
    M --> N{User Pressed ESC?}
    N -->|No| A
    N -->|Yes| O[Graceful Exit & Release Camera]
```

---

## 📁 Repository Structure

```
Drowsiness-detector/
│
├── main.py                                  # Core detection application & pipeline logic
├── download_model.py                        # Automated downloader & extractor for dlib landmark model
├── alarm.wav                                # PCM audio alert sound triggered on fatigue
├── requirements.txt                         # Python package dependencies with versions
├── shape_predictor_68_face_landmarks.dat    # Dlib facial landmark model weights (Download needed)
├── drowsiness.log                           # Auto-generated rotating log file for runtime diagnostics
├── .gitignore                               # Git ignore patterns for models, cache, and logs
└── README.md                                # Comprehensive documentation
```

---

## 🚀 Getting Started

Follow these steps to set up and run the drowsiness detector on your local machine.

### 1. Clone the Repository

```bash
git clone https://github.com/kishore1035/Drowsiness-detector.git
cd Drowsiness-detector
```

### 2. Create and Activate a Virtual Environment

It is highly recommended to use a virtual environment (Python 3.8 to 3.11 recommended):

**On Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**On macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

Install all required Python libraries:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note for Dlib installation on Windows:**
> If you encounter compilation issues when installing `dlib`, ensure you have CMake and Visual Studio C++ Build Tools installed:
> ```powershell
> pip install cmake
> ```
> Alternatively, you can install a pre-compiled wheel for your specific Python version:
> ```powershell
> pip install dlib-bin
> ```

---

### 4. Download Dlib's Pre-Trained Landmark Predictor

The 68-point facial landmark detector weights (`shape_predictor_68_face_landmarks.dat`, ~99 MB uncompressed) are trained and hosted by Davis King in the official [davisking/dlib-models](https://github.com/davisking/dlib-models) repository. The model file must be placed in the project root directory alongside `main.py`.

You can download it using any of the following methods:

**Option A — Automated 1-Click Script (Recommended):**
Run the included python downloader which automatically fetches, extracts, and verifies the model without requiring any third-party archive tools:
```bash
python download_model.py
```

**Option B — Manual Browser Download:**
- Download directly from [davisking/dlib-models](https://github.com/davisking/dlib-models) or [dlib.net](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2):
  - Model file: [`shape_predictor_68_face_landmarks.dat.bz2`](https://raw.githubusercontent.com/davisking/dlib-models/master/shape_predictor_68_face_landmarks.dat.bz2)
- Extract the `.bz2` archive using 7-Zip, WinRAR, or unar, and place `shape_predictor_68_face_landmarks.dat` in the project root folder.

**Option C — Command Line (curl & bzip2 / 7-Zip):**
```bash
# Download compressed archive from davisking/dlib-models
curl -L -O https://raw.githubusercontent.com/davisking/dlib-models/master/shape_predictor_68_face_landmarks.dat.bz2

# Extract on Linux / macOS:
bzip2 -d shape_predictor_68_face_landmarks.dat.bz2

# Extract on Windows (PowerShell with 7-Zip):
# 7z x shape_predictor_68_face_landmarks.dat.bz2
```

---

## 🎮 How to Run

Run the main application script:

```bash
python main.py
```

### Controls & Interface:
- **Webcam Feed**: Launches an interactive window displaying the live video feed.
- **HUD Telemetry**:
  - `EAR: 0.XX`: Displays your real-time Eye Aspect Ratio.
  - `MAR: 0.XX`: Displays your real-time Mouth Aspect Ratio.
- **Alarm Trigger**: If your eyes remain closed or you yawn continuously for ~20 frames (~0.66 seconds), a loud audio alarm plays in an infinite loop and a red warning banner appears:
  ```
  DROWSINESS ALERT!!!
  ```
- **Exit**: Press the `ESC` key at any time to safely shut down the camera and exit the application.

---

## ⚙️ Configuration & Parameter Tuning

Depending on your webcam's frame rate, camera distance, and ambient lighting, you can fine-tune the thresholds in `main.py`:

```python
# In main.py (Lines 57-59):
eye_thresh = 0.25     # Lower = less sensitive to eye closure; Higher = more sensitive
mouth_thresh = 0.65   # Lower = triggers yawn alarm earlier; Higher = requires wider mouth opening
frame_limit = 20      # Number of consecutive frames before triggering alarm (~20 frames = ~0.66s at 30 FPS)
```

| Parameter | Default Value | Recommended Range | Description |
| :--- | :---: | :---: | :--- |
| `eye_thresh` | `0.25` | `0.22 - 0.28` | Threshold for detecting closed/drooping eyes. |
| `mouth_thresh` | `0.65` | `0.60 - 0.72` | Threshold for detecting yawning mouth opening. |
| `frame_limit` | `20` | `15 - 30` | Consecutive frame counter to filter out regular blinks. |

---

## 🪵 Logging & Telemetry

The application includes enterprise-grade logging configured via Python's `logging.handlers.RotatingFileHandler`:
- **Log File**: `drowsiness.log`
- **Max File Size**: 1,000,000 bytes (~1 MB) with up to 3 automatic archive backups.
- **Sample Log Output**:
  ```
  2026-09-06 10:27:13,102 INFO: Loaded alarm.wav and initialized pygame mixer
  2026-09-06 10:27:13,250 INFO: Starting drowsiness detection loop
  2026-09-06 10:27:18,410 INFO: Drowsiness check: EAR=0.214, MAR=0.312, counter=1
  2026-09-06 10:27:18,443 INFO: Drowsiness check: EAR=0.208, MAR=0.315, counter=2
  ...
  2026-09-06 10:27:19,050 INFO: Drowsiness check: EAR=0.198, MAR=0.310, counter=20
  2026-09-06 10:27:25,120 INFO: ESC pressed — exiting
  2026-09-06 10:27:25,300 INFO: Shutdown complete
  ```

---

## 🔮 Roadmap & Future Enhancements

- [ ] **Head Pose Estimation**: Integrate 3D facial orientation (yaw, pitch, roll) to detect distraction (e.g., driver looking away from the road or down at a smartphone).
- [ ] **MediaPipe Integration**: Provide an alternative lightweight inference engine using Google MediaPipe Face Mesh for ultra-low latency on embedded systems.
- [ ] **Hardware Edge Deployment**: Package and optimize for Raspberry Pi 4 / NVIDIA Jetson Nano with nocturnal infrared camera support.
- [ ] **IoT & Fleet Telematics**: Add MQTT / REST API hooks to transmit fatigue incident alerts to centralized fleet safety dispatchers.

---

## 👨‍💻 Author

Developed by **kishore1035**
- GitHub: [@kishore1035](https://github.com/kishore1035)
- Email: [pkishore530@gmail.com](mailto:pkishore530@gmail.com)
- Project Repository: [Drowsiness-detector](https://github.com/kishore1035/Drowsiness-detector)

---

## 📜 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
