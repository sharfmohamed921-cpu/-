import cv2
import numpy as np
from hand_tracking import HandTracker
from database import SignLanguageDB
from video_player import play_video


class SignLanguageSystem:
    def __init__(self):
        self.db = SignLanguageDB()
        self.tracker = HandTracker()
        self.gesture_thresholds = {
            'قبضة': 0.05,
            'مفتوح': 0.15,
            'نقطة': 0.03
        }

    def recognize_gesture(self, landmarks: np.ndarray) -> str:
        if landmarks is None:
            return "غير معروف"

        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        distance = np.linalg.norm(thumb_tip - index_tip)

        for gesture, threshold in self.gesture_thresholds.items():
            if distance < threshold:
                return gesture

        return "غير معروف"

    def run(self):
        cap = cv2.VideoCapture(0)
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                landmarks = self.tracker.extract_landmarks(frame)
                gesture = self.recognize_gesture(landmarks)

                if landmarks is not None:
                    self.tracker._draw_analysis(frame, landmarks, gesture)

                cv2.putText(frame, f"الإشارة: {gesture}",
                            (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                video_path = self.db.get_video(gesture)
                if video_path:
                    play_video(video_path)

                cv2.imshow("نظام لغة الإشارة", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.tracker.release()