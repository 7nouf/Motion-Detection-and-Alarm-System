# Motion Detection and Alarm System

Computer Vision project. The program watches a webcam or a video file and turns on an alarm (red banner and a beep) when a person moves in the scene.

## Setup

You need Python 3.9 or newer. Install the libraries:

```
python -m pip install opencv-python numpy matplotlib
```

## Dataset

We use `vtest.avi` from the OpenCV sample data. Put it in a folder called `data` next to the code:

```
mkdir data
Invoke-WebRequest `
-Uri "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi" `
-OutFile "data\vtest.avi"
```

`mkdir data` makes the folder and `curl` downloads the video into it. You can also open the link in a browser and save the file as `data/vtest.avi`.

## Reproduce the results

```
python evaluate.py
```

This builds the 4 labelled test videos in `data/test_videos`, tests the three versions of the system on them, and saves `results.csv` (precision, recall, F1, accuracy and false alarms) and `confusion_matrices.png`. It takes about 3 minutes.

## Run the alarm

| Command | What it does |
|---|---|
| `python motion_alarm.py` | Uses the webcam |
| `python motion_alarm.py --person-check` | Uses the webcam and only alarms for people (HOG) |
| `python motion_alarm.py --source data/vtest.avi` | Uses a video file instead of the webcam |
| `python motion_alarm.py --source data/test_videos/t4_dog.avi --person-check` | Dog test, the dog does not set off the alarm but the people do |
| add `--no-sound` | Turns the beep off |

Stay out of the camera view for the first second so the program can learn the empty scene. Press `q` to quit.
