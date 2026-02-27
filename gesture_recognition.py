import cv2
import mediapipe as mp
import numpy as np
from database import SignLanguageDB
from video_player import play_video
from typing import Optional

class SignLanguageSystem:
    """نظام متكامل للتعرف على لغة الإشارة وتشغيل الفيديوهات"""

    def __init__(self):
        self.db = SignLanguageDB()
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
            max_num_hands=1
        )
        self.mp_drawing = mp.solutions.drawing_utils

    @staticmethod
    def calculate_distance(landmark1, landmark2) -> float:
        """حساب المسافة بين نقطتين"""
        return np.sqrt((landmark1.x - landmark2.x)**2 +
                       (landmark1.y - landmark2.y)**2)

    def recognize_and_play(self):
        """التعرف على الإشارة وتشغيل الفيديو المناسب"""
        cap = cv2.VideoCapture(0)

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.hands.process(rgb_frame)

                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        self.mp_drawing.draw_landmarks(
                            frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

                        thumb_tip = hand_landmarks.landmark[4]
                        index_tip = hand_landmarks.landmark[8]
                        distance = self.calculate_distance(thumb_tip, index_tip)

                        gesture = "قبضة" if distance < 0.05 else "مفتوح"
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
            self.hands.close()

if __name__ == "__main__":
    system = SignLanguageSystem()
    system.recognize_and_play()