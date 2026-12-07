import argparse
import cv2
import numpy as np


class MotionDetector:

    def __init__(self, min_area=150, light_check=True):
        self.min_area = min_area
        self.light_check = light_check
        self.light_limit = 0.35
        self.mog2 = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=True)
        self.first_frame = True

    def detect(self, frame):
        height = frame.shape[0]
        width = frame.shape[1]
        new_height = int(height * 500 / width)
        small = cv2.resize(frame, (500, new_height))

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        # first frame is only used to learn the background
        if self.first_frame:
            self.first_frame = False
            self.mog2.apply(gray, learningRate=1)
            return small, np.zeros(gray.shape, dtype="uint8"), [], False

        mask = self.mog2.apply(gray)
        ret, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)   # shadows are 127, so this removes them

        # if most of the picture changed at once, it is a light change and not a person
        changed = cv2.countNonZero(mask) / (mask.shape[0] * mask.shape[1])
        if self.light_check and changed > self.light_limit:
            self.mog2.apply(gray, learningRate=1)
            empty = np.zeros(mask.shape, dtype="uint8")
            return small, empty, [], True

        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.dilate(mask, None, iterations=2)

        contours, hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in contours:
            if cv2.contourArea(contour) < self.min_area:
                continue
            (x, y, w, h) = cv2.boundingRect(contour)
            boxes.append((x, y, w, h))

        return small, mask, boxes, False


def beep():
    try:
        import winsound
        winsound.PlaySound("SystemExclamation", winsound.SND_ALIAS | winsound.SND_ASYNC)
    except ImportError:
        print("\a", end="", flush=True)


class Alarm:

    def __init__(self, frames_needed=3, quiet_needed=5, sound_on=True):
        self.frames_needed = frames_needed
        self.quiet_needed = quiet_needed
        self.sound_on = sound_on
        self.motion_count = 0
        self.quiet_count = 0
        self.alarm_on = False

    def update(self, motion_found):
        if motion_found:
            self.motion_count = self.motion_count + 1
            self.quiet_count = 0
        else:
            self.motion_count = 0
            self.quiet_count = self.quiet_count + 1

        # alarm starts after 3 motion frames in a row
        if not self.alarm_on and self.motion_count >= self.frames_needed:
            self.alarm_on = True
            print("ALARM ON")
            if self.sound_on:
                beep()

        # and stops after 5 quiet frames
        if self.alarm_on and self.quiet_count >= self.quiet_needed:
            self.alarm_on = False
            print("Alarm off")

        return self.alarm_on


class PersonChecker:

    def __init__(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def find_people(self, frame):
        # HOG needs people around 128 px tall, so the frame is made 2x bigger
        big = cv2.resize(frame, None, fx=2, fy=2)
        (rects, weights) = self.hog.detectMultiScale(big, winStride=(8, 8), padding=(8, 8), scale=1.05)
        people = []
        for i in range(len(rects)):
            if float(weights[i]) < 0.3:
                continue
            (x, y, w, h) = rects[i]
            people.append((int(x / 2), int(y / 2), int(w / 2), int(h / 2)))
        return people

    def person_moving(self, frame, motion_boxes):
        people = self.find_people(frame)
        for (px, py, pw, ph) in people:
            for (mx, my, mw, mh) in motion_boxes:
                if px < mx + mw and mx < px + pw and py < my + mh and my < py + ph:
                    return True, people
        return False, people


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0")
    parser.add_argument("--person-check", action="store_true")
    parser.add_argument("--no-sound", action="store_true")
    args = parser.parse_args()

    if args.source.isdigit():
        video = cv2.VideoCapture(int(args.source))
    else:
        video = cv2.VideoCapture(args.source)

    detector = MotionDetector()
    alarm = Alarm(sound_on=not args.no_sound)
    checker = None
    if args.person_check:
        checker = PersonChecker()

    while True:
        ok, frame = video.read()
        if not ok:
            break

        small, mask, boxes, light_change = detector.detect(frame)
        motion_found = len(boxes) > 0

        people = []
        if checker is not None and motion_found:
            motion_found, people = checker.person_moving(small, boxes)

        alarm_on = alarm.update(motion_found)

        for (x, y, w, h) in boxes:
            cv2.rectangle(small, (x, y), (x + w, y + h), (0, 255, 0), 2)
        for (x, y, w, h) in people:
            cv2.rectangle(small, (x, y), (x + w, y + h), (255, 0, 0), 2)

        if alarm_on:
            cv2.rectangle(small, (0, 0), (small.shape[1], 30), (0, 0, 255), -1)
            cv2.putText(small, "ALARM: MOTION DETECTED", (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        else:
            cv2.rectangle(small, (0, 0), (small.shape[1], 30), (0, 120, 0), -1)
            cv2.putText(small, "Status: Normal", (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if light_change:
            cv2.putText(small, "Light change ignored", (10, small.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.imshow("Motion Alarm", small)
        cv2.imshow("Mask", mask)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

    video.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
