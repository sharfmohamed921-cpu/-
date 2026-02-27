import mediapipe as mp
import numpy as np
import math

class HandTracker:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def process_frame(self, frame):
        results = self.hands.process(frame)
        landmarks = []
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            for idx, landmark in enumerate(hand_landmarks.landmark):
                h, w, _ = frame.shape
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                landmarks.append((cx, cy))
        return landmarks, results

    def calculate_joint_angles(self, hand_landmarks):
        """
        حساب زوايا المفاصل لكل إصبع.
        يتم حساب زاوية المفصل باستخدام ثلاث نقاط: قبل المفصل، المفصل نفسه، وبعد المفصل.
        """
        def calculate_angle(p1, p2, p3):
            # تحويل النقاط إلى مصفوفات numpy
            p1 = np.array(p1)
            p2 = np.array(p2)
            p3 = np.array(p3)

            # حساب المتجهات
            v1 = p1 - p2  # المتجه من النقطة 2 إلى النقطة 1
            v2 = p3 - p2  # المتجه من النقطة 2 إلى النقطة 3

            # حساب الزاوية باستخدام الضرب القياسي وجذر الضرب القياسي للأطوال
            cosine_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            # التأكد من أن القيمة ضمن النطاق [-1, 1]
            cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
            angle = np.arccos(cosine_angle)  # الزاوية بالراديان
            return np.degrees(angle)  # تحويل إلى درجات

        angles = {}

        # تعريف النقاط لكل إصبع
        finger_joints = {
            'thumb': [(2, 3, 4)],  # مفصل الإبهام
            'index': [(5, 6, 7), (6, 7, 8)],  # مفصلي السبابة
            'middle': [(9, 10, 11), (10, 11, 12)],  # مفصلي الوسطى
            'ring': [(13, 14, 15), (14, 15, 16)],  # مفصلي البنصر
            'pinky': [(17, 18, 19), (18, 19, 20)],  # مفصلي الخنصر
        }

        # استخراج إحداثيات النقاط المميزة
        landmarks = []
        for idx, landmark in enumerate(hand_landmarks.landmark):
            landmarks.append((landmark.x, landmark.y))

        # حساب الزوايا لكل مفصل
        for finger, joints in finger_joints.items():
            finger_angles = []
            for joint in joints:
                p1 = landmarks[joint[0]]
                p2 = landmarks[joint[1]]
                p3 = landmarks[joint[2]]
                angle = calculate_angle(p1, p2, p3)
                finger_angles.append(angle)
            angles[finger] = finger_angles

        return angles

    def compare_signs(self, landmarks, trained_data, current_angles, trained_angles):
        """
        مقارنة الإشارة الحالية مع النموذج المدرب باستخدام النقاط المميزة والزوايا.
        """
        # مقارنة النقاط المميزة
        landmark_diff = 0
        for i in range(len(landmarks)):
            trained_x, trained_y = trained_data[i]
            current_x, current_y = landmarks[i]
            diff = np.sqrt((trained_x - current_x)**2 + (trained_y - current_y)**2)
            landmark_diff += diff

        avg_landmark_diff = landmark_diff / len(landmarks)

        # مقارنة الزوايا
        angle_diff = 0
        count = 0
        for finger in current_angles:
            for i in range(len(current_angles[finger])):
                current_angle = current_angles[finger][i]
                trained_angle = trained_angles[finger][i]
                diff = abs(current_angle - trained_angle)
                angle_diff += diff
                count += 1

        avg_angle_diff = angle_diff / count if count > 0 else 0

        # حساب الدقة الإجمالية بناءً على النقاط المميزة والزوايا
        # نستخدم وزنًا لكل منهما (يمكنك ضبط الأوزان حسب الحاجة)
        landmark_weight = 0.6
        angle_weight = 0.4

        # تحويل الفروقات إلى دقة (الفرق الأقل = دقة أعلى)
        max_landmark_diff = 100  # القيمة القصوى المتوقعة للفرق في النقاط
        max_angle_diff = 180     # أقصى فرق في الزوايا (180 درجة)

        landmark_accuracy = max(0, 100 - (avg_landmark_diff / max_landmark_diff * 100))
        angle_accuracy = max(0, 100 - (avg_angle_diff / max_angle_diff * 100))

        # الدقة الإجمالية
        total_accuracy = (landmark_weight * landmark_accuracy) + (angle_weight * angle_accuracy)

        # تحديد الرسالة بناءً على الدقة
        if total_accuracy > 90:
            message = "إشارة صحيحة جدًا!"
        elif total_accuracy > 70:
            message = "إشارة جيدة، لكن يمكن تحسينها."
        else:
            message = "إشارة غير صحيحة، حاول مرة أخرى."

        return {
            'message': message,
            'accuracy': total_accuracy
        }