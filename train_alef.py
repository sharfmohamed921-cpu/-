import cv2
import mediapipe as mp
import numpy as np
import os
import time
from typing import Optional, Dict
from scipy.spatial.distance import cdist

# تهيئة MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

class AdvancedHandTrainer:
    """فئة متقدمة لتدريب نماذج إشارات اليد مع خاصية المقارنة"""

    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.2,  # تقليل الحد لتسهيل الاكتشاف
            min_tracking_confidence=0.2,  # تقليل الحد لتسهيل التتبع
            model_complexity=0  # استخدام نموذج أخف لتحسين الأداء
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp_drawing_styles

    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """معالجة الإطار لتحسين الاكتشاف في جميع ظروف الإضاءة"""
        # تحويل الإطار إلى فضاء ألوان HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)

        # حساب متوسط السطوع (قناة V)
        brightness = np.mean(v)
        print(f"متوسط السطوع: {brightness:.2f}")

        # معادلة الإضاءة على قناة القيمة (V)
        v_eq = cv2.equalizeHist(v)

        # دمج القنوات مرة أخرى
        hsv_eq = cv2.merge((h, s, v_eq))
        frame_eq = cv2.cvtColor(hsv_eq, cv2.COLOR_HSV2BGR)

        # تطبيع الإطار لتقليل التأثير الزائد للإضاءة العالية
        frame_normalized = cv2.normalize(frame_eq, None, 0, 255, cv2.NORM_MINMAX)

        return frame_normalized

    def record_samples(self, sign_name: str, num_samples: int = 3, duration: int = 3) -> Optional[np.ndarray]:
        """تسجيل عينات لإشارة معينة"""
        samples = []
        for i in range(num_samples):
            print(f"العينة {i + 1}/{num_samples} للإشارة '{sign_name}' - يرجى عرض الإشارة")
            sample = self._record_sample(duration, sign_name)
            if sample is not None:
                print(f"شكل العينة: {sample.shape}")  # سجل للتحقق من شكل البيانات
                samples.append(sample)
                print("✓ تم تسجيل العينة بنجاح")
            else:
                print("✗ فشل في تسجيل العينة")

        if samples:
            median_sample = np.median(samples, axis=0)
            print(f"شكل العينة النهائية (median): {median_sample.shape}")
            return median_sample
        return None

    def _record_sample(self, duration: int, sign_name: str) -> Optional[np.ndarray]:
        """تسجيل عينة واحدة للإشارة"""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("خطأ: لا يمكن فتح الكاميرا")
            return None

        collected = []
        start_time = time.time()

        while time.time() - start_time < duration:
            ret, frame = cap.read()
            if not ret:
                print("خطأ: لا يمكن التقاط الصورة")
                break

            # معالجة الإطار لتحسين الاكتشاف
            frame = self.preprocess_frame(frame)
            frame = cv2.flip(frame, 1)
            results = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                landmarks = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
                collected.append(landmarks)

                self.mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style()
                )

                cv2.putText(frame, f"التدريب على: {sign_name}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            else:
                cv2.putText(frame, "لم يتم اكتشاف اليد", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow("Sign Trainer", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

        if collected:
            median_sample = np.median(collected, axis=0)
            print(f"شكل العينة المجمعة: {median_sample.shape}")
            return median_sample
        return None

    def save_model(self, sign_name: str, model_data: np.ndarray, model_dir: str = "models") -> bool:
        """حفظ نموذج الإشارة"""
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, f"{sign_name}.npy")

        try:
            np.save(model_path, model_data)
            print(f"تم حفظ النموذج في: {model_path}")
            return True
        except Exception as e:
            print(f"خطأ في حفظ النموذج: {e}")
            return False

    def compare_signs(self, user_sign: np.ndarray, reference_sign: np.ndarray) -> Dict:
        """مقارنة إشارة المستخدم مع النموذج المدرب"""
        try:
            print(f"شكل user_sign: {user_sign.shape}, شكل reference_sign: {reference_sign.shape}")

            if user_sign is None or reference_sign is None:
                return self._create_error_response("Invalid input signs")

            if user_sign.shape != (21, 3) or reference_sign.shape != (21, 3):
                return self._create_error_response(f"Invalid sign dimensions: user_sign {user_sign.shape}, reference_sign {reference_sign.shape}")

            # تطبيع النقاط المميزة
            user_sign = user_sign - user_sign[0]
            reference_sign = reference_sign - reference_sign[0]

            # حساب المسافات
            distances = cdist(user_sign, reference_sign, 'euclidean')
            mean_distance = np.mean(distances.diagonal())
            print(f"متوسط المسافة: {mean_distance}")

            # حساب الدقة
            accuracy = max(0, 100 - (mean_distance * 50))  # تقليل العامل لجعل الدقة أكثر مرونة

            if accuracy > 85:
                message = "Excellent match! 👍"
            elif accuracy > 60:
                message = "Good, but needs improvement 😐"
            else:
                message = "Poor match, try again 👎"

            print(f"Comparison result: {message}, Accuracy: {accuracy:.2f}%")
            return {
                'accuracy': round(accuracy, 2),
                'message': message,
                'match': accuracy > 85,
                'error': None
            }
        except Exception as e:
            print(f"Comparison error: {str(e)}")
            return self._create_error_response(str(e))

    def _create_error_response(self, error_msg: str) -> Dict:
        """إنشاء استجابة خطأ"""
        return {
            'accuracy': 0,
            'message': "Analysis failed",
            'match': False,
            'error': error_msg
        }

    def test_sign(self, reference_sign: np.ndarray, sign_name: str):
        """اختبار الإشارة المدربة"""
        print(f"\nبدء اختبار الإشارة '{sign_name}' - اضغط 'q' للخروج")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("خطأ: لا يمكن فتح الكاميرا")
            return

        while True:
            ret, frame = cap.read()
            if not ret:
                print("خطأ: لا يمكن التقاط الصورة")
                break

            # معالجة الإطار
            frame = self.preprocess_frame(frame)
            frame = cv2.flip(frame, 1)
            results = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                landmarks = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])

                # رسم النقاط المميزة
                self.mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style()
                )

                # إجراء المقارنة
                comparison = self.compare_signs(landmarks, reference_sign)

                # عرض النتائج على الشاشة
                cv2.putText(frame, f"Testing: {sign_name}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(frame, f"Result: {comparison['message']}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(frame, f"Accuracy: {comparison['accuracy']:.2f}%", (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            else:
                cv2.putText(frame, "لم يتم اكتشاف اليد", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.imshow("Sign Tester", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    def release(self):
        """تحرير الموارد"""
        self.hands.close()

def train_and_test_sign(sign_name: str):
    """تدريب واختبار إشارة محددة"""
    trainer = AdvancedHandTrainer()

    try:
        # التدريب
        print(f"بدء تدريب الإشارة: {sign_name}")
        model_data = trainer.record_samples(sign_name)

        if model_data is not None:
            print(f"تم تسجيل البيانات بنجاح، شكل البيانات: {model_data.shape}")
            success = trainer.save_model(sign_name, model_data)
            if success:
                print(f"✓ تم تدريب الإشارة '{sign_name}' وحفظ النموذج بنجاح")

                # الاختبار
                print("\nالآن سنبدأ اختبار الإشارة...")
                trainer.test_sign(model_data, sign_name)
                return True
            else:
                print("✗ فشل في حفظ النموذج")
        else:
            print("✗ فشل في تسجيل العينات")

        return False
    finally:
        trainer.release()

if __name__ == "__main__":
    print("""
    --------------------------------------
    | نظام تدريب واختبار إشارات لغة الإشارة العربية |
    --------------------------------------
    """)

    if train_and_test_sign("ب"):
        print("\nتم الانتهاء من التدريب والاختبار بنجاح!")
    else:
        print("\nفشل العملية، يرجى المحاولة مرة أخرى")

    input("اضغط Enter للخروج...")