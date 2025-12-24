# InsightFace Face Detection & Recognition System

This project allows you to perform face identification and detection on video files using a custom dataset of images. It uses `insightface` for state-of-the-art face analysis.

## Prerequisites

- **OS**: Windows, Linux, or macOS
- **Python**: Version 3.8 or higher
- **Hardware**: CPU is supported (default configuration). NVIDIA GPU is recommended for faster processing (requires CUDA).

## Setup Instructions

Follow these steps to set up the project on any machine.

### 1. Clone/Copy the Project
Copy this entire folder to your desired location.

### 2. Create a Virtual Environment (Recommended)
Open your terminal (Command Prompt or PowerShell) in the project folder and run:

```bash
# Create virtual environment named 'myenv'
python -m venv myenv

# Activate the environment
# On Windows:
.\myenv\Scripts\activate
# On Linux/Mac:
source myenv/bin/activate
```

### 3. Install Dependencies
With the virtual environment activated, install the required packages:

```bash
pip install -r requirements.txt
```

*Note: If you encounter issues with `insightface` installation, ensure you have C++ build tools installed (Visual Studio Build Tools on Windows).*

## Data Setup

### Training Data
1.  Create a folder named `AI-TrainData` in the project root (if it doesn't exist).
2.  Inside `AI-TrainData`, create a subfolder for each person you want to recognize.
3.  The folder name should be the person's name (e.g., `John_Doe`).
4.  Add clear face images (JPG/PNG) of that person inside their folder.

Structure:
```
Project_Root/
├── AI-TrainData/
│   ├── John_Doe/
│   │   ├── image1.jpg
│   │   └── image2.jpg
│   ├── Jane_Smith/
│   │   └── photo.png
```

### Video File
Place the video file you want to analyze (e.g., `my_video.mp4`) in the project root directory.

## Usage

### 1. Generate Embeddings (Train)
Run this script to learn the faces from `AI-TrainData`. It creates a `face_embeddings.pkl` file.

```bash
python create_embeddings.py
```
*Note: This script supports incremental updates. If you add new people later, just run it again, and it will only process the new folders.*

### 2. Run Recognition
Run this script to process your video.

```bash
python recognize_video.py
```

**Configuration:**
- **Video Path**: Open `recognize_video.py` and edit the `video_file` variable to point to your video file.
  ```python
  video_file = r"your_video_name.mp4"
  ```
- **Threshold**: You can adjust the sensitivity by changing the `threshold` parameter (default 0.45). Lower it if faces aren't detected, raise it if there are false matches.
  ```python
  recognize_faces(video_file, embeddings, threshold=0.45)
  ```

**Output:**
- A window will open showing the live processing. Press `q` to quit.
- The processed video will be saved as `output.mp4`.

## Troubleshooting

- **ModuleNotFoundError**: Make sure you activated the virtual environment (`.\myenv\Scripts\activate`) before running scripts.
- **Slow Processing**: Running on CPU is slower than GPU. To use GPU, you need to install `onnxruntime-gpu` and configure the scripts to use `CUDAExecutionProvider`.
