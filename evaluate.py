import os
import csv
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from motion_alarm import MotionDetector, Alarm, PersonChecker

random = np.random.default_rng(42)
folder = "data/test_videos"
if not os.path.exists(folder):
    os.makedirs(folder)

video = cv2.VideoCapture("data/vtest.avi")
real = []
while True:
    ok, frame = video.read()
    if not ok:
        break
    real.append(frame)

# median of every 5th frame gives the scene with nobody in it
background = np.median(np.array(real[::5]), axis=0).astype("uint8")


def noisy(image, level=2, light=1.0):
    picture = image.astype("float") * light + random.normal(0, level, image.shape)
    return np.clip(picture, 0, 255).astype("uint8")


def draw_dog(image, x, y, step):
    picture = image.copy()
    leg = 7 if step % 4 < 2 else -7
    cv2.ellipse(picture, (x, y), (40, 17), 0, 0, 360, (40, 45, 50), -1)
    cv2.circle(picture, (x + 40, y - 15), 15, (40, 45, 50), -1)
    cv2.line(picture, (x - 25, y + 12), (x - 25 + leg, y + 32), (40, 45, 50), 7)
    cv2.line(picture, (x + 25, y + 12), (x + 25 - leg, y + 32), (40, 45, 50), 7)
    cv2.line(picture, (x - 40, y - 5), (x - 65, y - 20), (40, 45, 50), 7)
    return picture


def save(name, frames, labels):
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(folder + "/" + name + ".avi", cv2.VideoWriter_fourcc(*"MJPG"), 10, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()
    file = open(folder + "/" + name + "_labels.csv", "w", newline="")
    out = csv.writer(file)
    out.writerow(["frame", "label"])
    for i in range(len(labels)):
        out.writerow([i + 1, labels[i]])
    file.close()
    print(name, len(frames), "frames,", sum(labels), "with a person")


# label 1 = person in the scene, 0 = empty scene

# T1 empty, people walk in, empty again
frames, labels = [], []
for i in range(100):
    frames.append(noisy(background)); labels.append(0)
for i in range(0, 150):
    frames.append(noisy(real[i])); labels.append(1)
for i in range(100):
    frames.append(noisy(background)); labels.append(0)
save("t1_intrusion", frames, labels)

# T2 light goes 40% brighter, people walk in, light goes back to normal
frames, labels = [], []
for i in range(60):
    frames.append(noisy(background)); labels.append(0)
for i in range(100):
    frames.append(noisy(background, light=1.4)); labels.append(0)
for i in range(300, 400):
    frames.append(noisy(real[i], light=1.4)); labels.append(1)
for i in range(40):
    frames.append(noisy(background, light=1.4)); labels.append(0)
for i in range(60):
    frames.append(noisy(background)); labels.append(0)
save("t2_light_switch", frames, labels)

# T3 strong camera noise and flicker
frames, labels = [], []
for i in range(150):
    frames.append(noisy(background, 7, 1 + 0.04 * np.sin(i / 2))); labels.append(0)
for i in range(500, 600):
    frames.append(noisy(real[i], 7, 1 + 0.04 * np.sin(i / 2))); labels.append(1)
for i in range(50):
    frames.append(noisy(background, 7)); labels.append(0)
save("t3_noisy_camera", frames, labels)

# T4 a dog walks across the grass, then people come
frames, labels = [], []
for i in range(40):
    frames.append(noisy(background)); labels.append(0)
for i in range(150):
    frames.append(noisy(draw_dog(background, 80 + i * 4, 450 + int(10 * np.sin(i / 15)), i))); labels.append(0)
for i in range(200, 300):
    frames.append(noisy(real[i])); labels.append(1)
for i in range(50):
    frames.append(noisy(background)); labels.append(0)
save("t4_dog", frames, labels)


videos = ["t1_intrusion", "t2_light_switch", "t3_noisy_camera", "t4_dog"]

# name, light rule on, frames needed for alarm, HOG on
settings = [
    ["MOG2 only", False, 1, False],
    ["MOG2 + alarm rules", True, 3, False],
    ["MOG2 + alarm rules + HOG", True, 3, True],
]


def run(video_name, light_check, frames_needed, use_hog):
    detector = MotionDetector(light_check=light_check)
    alarm = Alarm(frames_needed=frames_needed, sound_on=False)
    checker = PersonChecker() if use_hog else None
    video = cv2.VideoCapture(folder + "/" + video_name + ".avi")
    answers = []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        small, mask, boxes, light_change = detector.detect(frame)
        motion_found = len(boxes) > 0
        if checker is not None and motion_found:
            motion_found, people = checker.person_moving(small, boxes)
        if alarm.update(motion_found):
            answers.append(1)
        else:
            answers.append(0)
    return answers


def read_labels(video_name):
    file = open(folder + "/" + video_name + "_labels.csv")
    rows = list(csv.reader(file))[1:]
    file.close()
    labels = []
    for row in rows:
        labels.append(int(row[1]))
    return labels


def count_false_alarms(labels, answers):
    # alarm switching on while nobody is there
    false_alarms = 0
    for i in range(1, len(answers)):
        if answers[i] == 1 and answers[i - 1] == 0 and labels[i] == 0:
            false_alarms = false_alarms + 1
    return false_alarms


summary = []
figure, axes = plt.subplots(1, 3, figsize=(13, 4))

for k in range(len(settings)):
    name, light_check, frames_needed, use_hog = settings[k]
    tp = fp = fn = tn = 0
    false_alarms = 0
    print("Testing:", name)
    for video_name in videos:
        labels = read_labels(video_name)
        answers = run(video_name, light_check, frames_needed, use_hog)
        for i in range(len(labels)):
            if labels[i] == 1 and answers[i] == 1:
                tp += 1
            elif labels[i] == 0 and answers[i] == 1:
                fp += 1
            elif labels[i] == 1 and answers[i] == 0:
                fn += 1
            else:
                tn += 1
        false_alarms += count_false_alarms(labels, answers)

    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    accuracy = (tp + tn) / (tp + fp + fn + tn)
    summary.append([name, tp, fp, fn, tn, round(precision, 3), round(recall, 3), round(f1, 3), round(accuracy, 3), false_alarms])
    print("   precision", round(precision, 3), "recall", round(recall, 3), "F1", round(f1, 3), "false alarms", false_alarms)

    matrix = np.array([[tn, fp], [fn, tp]])
    axes[k].imshow(matrix, cmap="Blues")
    for r in range(2):
        for c in range(2):
            colour = "white" if matrix[r, c] > matrix.max() / 2 else "black"
            axes[k].text(c, r, str(matrix[r, c]), ha="center", va="center", fontsize=14, color=colour)
    axes[k].set_xticks([0, 1])
    axes[k].set_xticklabels(["No alarm", "Alarm"])
    axes[k].set_yticks([0, 1])
    axes[k].set_yticklabels(["No person", "Person"])
    axes[k].set_xlabel("Predicted")
    axes[k].set_ylabel("Actual")
    axes[k].set_title(name, fontsize=11)

plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=200)

file = open("results.csv", "w", newline="")
out = csv.writer(file)
out.writerow(["setting", "TP", "FP", "FN", "TN", "precision", "recall", "f1", "accuracy", "false_alarms"])
for row in summary:
    out.writerow(row)
file.close()
print("Saved results.csv and confusion_matrices.png")
