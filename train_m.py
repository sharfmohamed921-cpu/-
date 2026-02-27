import cv2
import numpy as np
import os  # استيراد مكتبة os للتعامل مع المجلدات
from hand_tracking import HandTracker

class SignTrainer:
    def __init__(self, word):
        self.word = word
        self.hand_tracker = HandTracker()
        self.samples = []

    def _record_sample(self, cap):
        """
        تسجيل عينة واحدة لمدة 5 ثوانٍ.
        """
        print(f"جارٍ تسجيل عينة لإشارة '{self.word}'... أظهر الإشارة لمدة 5 ثوانٍ.")
        start_time = cv2.getTickCount()
        while (cv2.getTickCount() - start_time) / cv2.getTickFrequency() < 5:
            ret, frame = cap.read()
            if not ret:
                print("خطأ: لا يمكن التقاط الصورة")
                break

            # تحويل الإطار إلى RGB للمعالجة بواسطة HandTracker
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # معالجة الإطار باستخدام HandTracker
            landmarks, results = self.hand_tracker.process_frame(rgb_frame)

            if results and results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]

                # حساب زوايا المفاصل
                angles = self.hand_tracker.calculate_joint_angles(hand_landmarks)

                # تحويل الإطار مرة أخرى إلى BGR للرسم والعرض
                frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)

                # رسم النقاط المميزة على الإطار
                self.hand_tracker.mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.hand_tracker.mp_hands.HAND_CONNECTIONS,
                    self.hand_tracker.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.hand_tracker.mp_drawing_styles.get_default_hand_connections_style()
                )

                # تخزين النقاط المميزة والزوايا
                self.samples.append({
                    'landmarks': landmarks,
                    'angles': angles
                })

                # عرض رسالة على الإطار
                cv2.putText(frame, f"Recording sign for '{self.word}'", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                # عرض رسالة إذا لم يتم اكتشاف يد
                frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
                cv2.putText(frame, "No hand detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            # عرض الإطار
            cv2.imshow("Training", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    def train(self, num_samples=5):
        """
        تدريب الإشارة عن طريق تسجيل عدد محدد من العينات.
        """
        # فتح الكاميرا
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("خطأ: لا يمكن فتح الكاميرا")
            return

        # تسجيل العينات
        for i in range(num_samples):
            print(f"العينة {i + 1}/{num_samples}")
            self._record_sample(cap)
            cv2.waitKey(1000)  # انتظر ثانية بين العينات

        # إغلاق الكاميرا
        cap.release()
        cv2.destroyAllWindows()

        # التحقق من وجود عينات
        if not self.samples:
            print("لم يتم تسجيل أي عينات!")
            return

        # حساب متوسط النقاط المميزة
        avg_landmarks = np.mean([sample['landmarks'] for sample in self.samples], axis=0)

        # حساب متوسط الزوايا لكل إصبع
        avg_angles = {}
        fingers = self.samples[0]['angles'].keys()
        for finger in fingers:
            avg_angles[finger] = []
            num_joints = len(self.samples[0]['angles'][finger])
            for joint_idx in range(num_joints):
                joint_angles = [sample['angles'][finger][joint_idx] for sample in self.samples]
                avg_angle = np.mean(joint_angles)
                avg_angles[finger].append(avg_angle)

        # حفظ النموذج
        model_data = {
            'landmarks': avg_landmarks,
            'angles': avg_angles
        }
        # التأكد من وجود مجلد models
        if not os.path.exists("models"):
            os.makedirs("models")
        np.save(f"models/{self.word}.npy", model_data)
        print(f"تم حفظ النموذج في models/{self.word}.npy")

if __name__ == "__main__":
    # تدريب إشارة حرف "م"
    word = "م"
    trainer = SignTrainer(word)
    trainer.train(num_samples=5)  # تسجيل 5 عينات