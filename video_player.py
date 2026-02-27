import cv2
import os
import time
from typing import Optional

class VideoPlayer:
    """نظام متقدم لتشغيل الفيديوهات مع تحكم في السرعة"""

    def __init__(self):
        self.current_video = None
        self.is_playing = False
        self.playback_speed = 1.0

    def play(self, video_path: str, speed: float = 1.0) -> bool:
        if not self._validate_video(video_path):
            return False

        self.playback_speed = speed
        self.current_video = video_path
        self.is_playing = True

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"خطأ: لا يمكن فتح الفيديو: {video_path}")
            return False

        try:
            frame_delay = int(25 / self.playback_speed)

            while self.is_playing:
                ret, frame = cap.read()
                if not ret:
                    break

                # أضف النص قبل عرض الإطار
                cv2.putText(frame, f"السرعة: {self.playback_speed:.1f}x",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                cv2.imshow("لغة الإشارة - مشغل الفيديو", frame)

                if cv2.waitKey(frame_delay) & 0xFF == ord('q'):
                    break

            return True
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.is_playing = False

    def stop(self):
        """إيقاف التشغيل"""
        self.is_playing = False

    @staticmethod
    def _validate_video(video_path: str) -> bool:
        """فحص متقدم لملف الفيديو"""
        if not os.path.exists(video_path):
            print(f"خطأ: الملف غير موجود: {video_path}")
            return False

        if os.path.getsize(video_path) == 0:
            print(f"خطأ: الملف فارغ: {video_path}")
            return False

        # فحص إضافي باستخدام OpenCV
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"خطأ: ملف الفيديو تالف: {video_path}")
            cap.release()
            return False

        cap.release()
        return True

def play_video(video_path: str, speed: float = 1.0) -> bool:
    """واجهة سهلة لتشغيل الفيديو"""
    player = VideoPlayer()
    return player.play(video_path, speed)

if __name__ == "__main__":
    # مثال للاستخدام مع اختبار السرعة
    test_video = "videos/alef.mp4"
    if play_video(test_video, speed=1.5):
        print("تم التشغيل بنجاح")
    else:
        print("فشل التشغيل")