import cv2
import mediapipe as mp
import numpy as np

# تهيئة MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# إعداد Hands مع إعدادات مرنة
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.2,  # تقليل الحد الأدنى للاكتشاف
    min_tracking_confidence=0.2   # تقليل الحد الأدنى للتتبع
)

# دالة لحساب المسافة بين نقطتين
def calculate_distance(landmark1, landmark2):
    return np.sqrt((landmark1.x - landmark2.x)**2 + (landmark1.y - landmark2.y)**2)

# التقاط الفيديو من الكاميرا
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("خطأ: لا يمكن فتح الكاميرا")
    exit()

print("جارٍ تشغيل الكاميرا... اضغط 'q' للخروج")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("خطأ: لا يمكن التقاط الصورة")
        break

    # تحسين السطوع والتباين لتحسين الاكتشاف
    frame = cv2.convertScaleAbs(frame, alpha=1.5, beta=50)
    frame = cv2.flip(frame, 1)  # قلب الصورة أفقيًا لتكون مرآة
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # معالجة الإطار باستخدام MediaPipe
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # رسم النقاط المميزة على اليد
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )

            # استخراج إحداثيات الإبهام (landmark 4) والسبابة (landmark 8)
            thumb_tip = hand_landmarks.landmark[4]
            index_tip = hand_landmarks.landmark[8]

            # حساب المسافة بين الإبهام والسبابة
            distance = calculate_distance(thumb_tip, index_tip)

            # عرض المسافة على الشاشة
            cv2.putText(frame, f"Distance: {distance:.3f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            print(f"تم اكتشاف اليد! المسافة بين الإبهام والسبابة: {distance:.3f}")
    else:
        # إذا لم يتم اكتشاف اليد، عرض رسالة
        cv2.putText(frame, "No Hand Detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        print("لم يتم اكتشاف اليد!")

    # عرض الإطار
    cv2.imshow("Finger Distance", frame)

    # الخروج عند الضغط على 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# تحرير الموارد
cap.release()
cv2.destroyAllWindows()
hands.close()
print("تم إغلاق الكاميرا")