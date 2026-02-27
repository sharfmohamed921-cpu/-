import tkinter as tk
import time
from tkinter import ttk, messagebox
import threading
import os
import numpy as np
import cv2
from PIL import Image, ImageTk
from database import SignLanguageDB
from video_player import play_video
from hand_tracking import HandTracker

class SignLanguageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("مترجم لغة الإشارة المتقدم")
        self.root.geometry("1200x900")

        # إعداد الخط العربي
        self.arabic_font = ('Tahoma', 12)

        # تهيئة المتغيرات الأساسية
        self.db = SignLanguageDB()
        try:
            self.hand_tracker = HandTracker()
        except Exception as e:
            messagebox.showerror("خطأ", f"فشل تحميل HandTracker: {str(e)}")
            self.root.destroy()
            return

        self.current_test_word = None
        self.is_testing = False
        self.cap = None
        self.video_label = None
        self.result_var = None
        self.accuracy_var = None

        # تحميل النماذج المدربة
        self.trained_models = self.load_trained_models()

        # إنشاء واجهة المستخدم
        self.create_widgets()

        # تحميل الكلمات عند البدء
        self.load_words()

    def create_widgets(self):
        """إنشاء جميع عناصر واجهة المستخدم"""
        # الإطار الرئيسي
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # إطار الإدخال
        self.create_input_frame()

        # إطار التحكم
        self.create_control_frame()

        # إطار البحث
        self.create_search_frame()

        # إطار عرض الكلمات
        self.create_words_frame()

        # شريط الحالة
        self.create_status_bar()

    def create_input_frame(self):
        """إنشاء قسم إدخال النص"""
        input_frame = ttk.LabelFrame(self.main_frame, text="إدخال النص", padding=10)
        input_frame.pack(fill=tk.X, pady=5)

        ttk.Label(input_frame, text="أدخل النص للترجمة:", font=self.arabic_font).pack()
        self.text_entry = ttk.Entry(input_frame, width=30, font=self.arabic_font)
        self.text_entry.pack(pady=5)

        self.speed_var = tk.DoubleVar(value=1.0)
        ttk.Label(input_frame, text="سرعة التشغيل:", font=self.arabic_font).pack()
        ttk.Scale(input_frame, from_=0.5, to=2.0, variable=self.speed_var,
                  orient=tk.HORIZONTAL).pack(fill=tk.X)

    def create_control_frame(self):
        """إنشاء أزرار التحكم"""
        control_frame = ttk.Frame(self.main_frame)
        control_frame.pack(fill=tk.X, pady=10)

        buttons = [
            ("ترجمة النص", self.start_translation),
            ("اختبار الكاميرا", self.open_camera_test),
            ("تدريب إشارة", self.open_train_dialog),
            ("تحديث القائمة", self.refresh_words),
            ("خروج", self.on_close)
        ]

        for text, command in buttons:
            btn = ttk.Button(control_frame, text=text, command=command)
            btn.pack(side=tk.LEFT, padx=5)

    def create_search_frame(self):
        """إنشاء قسم البحث"""
        search_frame = ttk.LabelFrame(self.main_frame, text="البحث", padding=10)
        search_frame.pack(fill=tk.X, pady=5)

        ttk.Label(search_frame, text="ابحث عن كلمة:", font=self.arabic_font).pack()
        self.search_var = tk.StringVar()
        search_entry = ttk.Entry(search_frame, textvariable=self.search_var,
                                 font=self.arabic_font)
        search_entry.pack(fill=tk.X)
        search_entry.bind('<KeyRelease>', lambda e: self.filter_words())

    def create_words_frame(self):
        """إنشاء عرض الكلمات مع شريط التمرير"""
        words_frame = ttk.LabelFrame(self.main_frame, text="كلمات لغة الإشارة", padding=10)
        words_frame.pack(fill=tk.BOTH, expand=True)

        # إنشاء شريط التمرير
        self.canvas = tk.Canvas(words_frame)
        scrollbar = ttk.Scrollbar(words_frame, orient="vertical", command=self.canvas.yview)
        self.scroll_frame = ttk.Frame(self.canvas)

        def configure_scrollregion(e):
            self.canvas.configure(scrollregion=self.canvas.bbox("all"))

        self.scroll_frame.bind("<Configure>", configure_scrollregion)

        self.canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def create_status_bar(self):
        """إنشاء شريط الحالة"""
        self.status_var = tk.StringVar()
        self.status_var.set("جاهز")
        status_bar = ttk.Label(self.root, textvariable=self.status_var,
                               relief=tk.SUNKEN, anchor=tk.W, font=self.arabic_font)
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    def load_trained_models(self):
        """تحميل نماذج الإشارات المدربة"""
        models = {}
        models_dir = "models"
        if not os.path.exists(models_dir):
            os.makedirs(models_dir)
            return models

        for file in os.listdir(models_dir):
            if file.endswith(".npy"):
                word = file.split(".")[0]
                try:
                    # افتراض أن النموذج يحتوي على النقاط المميزة والزوايا
                    data = np.load(os.path.join(models_dir, file), allow_pickle=True).item()
                    models[word] = data
                except Exception as e:
                    print(f"Error loading model {word}: {str(e)}")
                    continue
        return models

    def load_words(self):
        """تحميل الكلمات من قاعدة البيانات"""
        for widget in self.scroll_frame.winfo_children():
            widget.destroy()

        words = self.db.get_all_words()
        for word in words:
            btn_frame = ttk.Frame(self.scroll_frame)
            btn_frame.pack(fill=tk.X, pady=2)

            ttk.Button(btn_frame, text=word, width=20, command=lambda w=word: self.play_sign_video(w),
                       style='Arabic.TButton').pack(side=tk.LEFT)

            if word in self.trained_models:
                ttk.Button(btn_frame, text="اختبار", width=8, command=lambda w=word: self.test_sign(w),
                           style='Arabic.TButton').pack(side=tk.RIGHT)

    def filter_words(self):
        """تصفية الكلمات حسب البحث"""
        query = self.search_var.get().lower()
        for child in self.scroll_frame.winfo_children():
            word = child.winfo_children()[0].cget("text").lower()
            if query in word:
                child.pack(fill=tk.X, pady=2)
            else:
                child.pack_forget()

    def refresh_words(self):
        """تحديث قائمة الكلمات"""
        self.load_words()
        self.status_var.set("تم تحديث قائمة الكلمات")

    def start_translation(self):
        """بدء ترجمة النص"""
        text = self.text_entry.get().strip()
        if not text:
            messagebox.showwarning("تحذير", "الرجاء إدخال نص للترجمة")
            return

        threading.Thread(
            target=self.translate_text,
            args=(text,),
            daemon=True
        ).start()

    def translate_text(self, text):
        """ترجمة النص إلى إشارات"""
        words = text.split()
        speed = self.speed_var.get()

        for word in words:
            video_path = self.db.get_video(word)
            if video_path:
                play_video(video_path, speed)
                time.sleep(0.5 * speed)
            else:
                for char in word:
                    video_path = self.db.get_video(char)
                    if video_path:
                        play_video(video_path, speed)
                        time.sleep(0.3 * speed)

    def play_sign_video(self, word):
        """تشغيل فيديو الإشارة"""
        video_path = self.db.get_video(word)
        if video_path:
            threading.Thread(
                target=play_video,
                args=(video_path, self.speed_var.get()),
                daemon=True
            ).start()
        else:
            messagebox.showwarning("تحذير", f"لا يوجد فيديو للكلمة: {word}")

    def test_sign(self, word):
        """اختبار إشارة مع مقارنتها بالنموذج المدرب"""
        self.current_test_word = word
        self.is_testing = True

        test_window = tk.Toplevel(self.root)
        test_window.title(f"اختبار إشارة: {word}")
        test_window.geometry("800x600")

        # إطار عرض الكاميرا
        video_frame = ttk.Frame(test_window)
        video_frame.pack(fill=tk.BOTH, expand=True)

        self.video_label = ttk.Label(video_frame)
        self.video_label.pack(fill=tk.BOTH, expand=True)

        # إطار النتائج
        result_frame = ttk.Frame(test_window)
        result_frame.pack(fill=tk.X, pady=10)

        self.result_var = tk.StringVar()
        self.result_var.set("جاهز للاختبار...")
        ttk.Label(result_frame, textvariable=self.result_var, font=self.arabic_font).pack()

        self.accuracy_var = tk.StringVar()
        ttk.Label(result_frame, textvariable=self.accuracy_var, font=self.arabic_font).pack()

        # أزرار التحكم
        control_frame = ttk.Frame(test_window)
        control_frame.pack(fill=tk.X)

        ttk.Button(control_frame, text="بدء الاختبار", command=self.start_sign_test,
                   style='Arabic.TButton').pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="إغلاق", command=lambda: self.close_test(test_window),
                   style='Arabic.TButton').pack(side=tk.RIGHT, padx=5)

        # تهيئة الكاميرا
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("خطأ", "لا يمكن فتح الكاميرا")
            test_window.destroy()
            return

        self.update_test_camera(test_window)

    def close_test(self, window):
        """إغلاق نافذة الاختبار"""
        self.is_testing = False
        if self.cap is not None:
            self.cap.release()
        window.destroy()

    def start_sign_test(self):
        """بدء عملية اختبار الإشارة"""
        self.result_var.set("يتم التحليل...")
        self.status_var.set(f"جارٍ اختبار إشارة: {self.current_test_word}")

    def update_test_camera(self, window):
        if not self.is_testing:
            if self.cap is not None:
                self.cap.release()
            return

        ret, frame = self.cap.read()
        if not ret:
            print("Failed to capture frame")
            self.result_var.set("فشل في التقاط الصورة")
            window.after(10, lambda: self.update_test_camera(window))
            return

        # تحويل الإطار إلى RGB للمعالجة بواسطة HandTracker
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # معالجة الإطار باستخدام HandTracker
        landmarks, results = self.hand_tracker.process_frame(rgb_frame)

        # تحويل الإطار مرة أخرى إلى BGR للرسم والعرض
        frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)

        if results and results.multi_hand_landmarks:
            print("Hand detected!")
            hand_landmarks = results.multi_hand_landmarks[0]

            # رسم النقاط المميزة مباشرة على الإطار
            self.hand_tracker.mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                self.hand_tracker.mp_hands.HAND_CONNECTIONS,
                self.hand_tracker.mp_drawing_styles.get_default_hand_landmarks_style(),
                self.hand_tracker.mp_drawing_styles.get_default_hand_connections_style()
            )

            # عرض رسالة اكتشاف اليد على الإطار
            cv2.putText(frame, "Hand Detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            # إجراء المقارنة إذا كان هناك نموذج مدرب
            if self.current_test_word in self.trained_models:
                # حساب زوايا المفاصل للإطار الحالي
                current_angles = self.hand_tracker.calculate_joint_angles(hand_landmarks)

                # تمرير النقاط المميزة والزوايا للمقارنة
                comparison = self.hand_tracker.compare_signs(
                    landmarks=landmarks,
                    trained_data=self.trained_models[self.current_test_word]['landmarks'],
                    current_angles=current_angles,
                    trained_angles=self.trained_models[self.current_test_word]['angles']
                )
                self.result_var.set(comparison['message'])
                self.accuracy_var.set(f"الدقة: {comparison['accuracy']:.2f}%")

                # عرض الدقة على الإطار أيضًا
                cv2.putText(frame, f"Accuracy: {comparison['accuracy']:.2f}%", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                self.result_var.set("لم يتم العثور على نموذج مدرب لهذه الإشارة")
                self.accuracy_var.set("الدقة: غير متاحة")
                cv2.putText(frame, "No trained model found", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            print("No hand detected!")
            self.result_var.set("لم يتم اكتشاف اليد، حاول مرة أخرى")
            self.accuracy_var.set("الدقة: غير متاحة")
            cv2.putText(frame, "No Hand Detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # تحويل الإطار لعرضه في Tkinter
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        window.after(10, lambda: self.update_test_camera(window))

    def open_camera_test(self):
        """فتح نافذة اختبار الكاميرا المطورة"""
        test_window = tk.Toplevel(self.root)
        test_window.title("اختبار الكاميرا المتقدم")
        test_window.geometry("1000x700")

        video_frame = ttk.Frame(test_window)
        video_frame.pack(fill=tk.BOTH, expand=True)

        self.video_label = ttk.Label(video_frame)
        self.video_label.pack(fill=tk.BOTH, expand=True)

        control_frame = ttk.Frame(test_window)
        control_frame.pack(fill=tk.X, pady=10)

        self.test_result_var = tk.StringVar()
        self.test_result_var.set("جاهز للاختبار")
        ttk.Label(control_frame, textvariable=self.test_result_var, font=self.arabic_font).pack()

        ttk.Button(control_frame, text="إغلاق", command=test_window.destroy,
                   style='Arabic.TButton').pack(side=tk.RIGHT, padx=10)

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("خطأ", "لا يمكن فتح الكاميرا")
            test_window.destroy()
            return

        self.update_camera(test_window)

    def update_camera(self, window):
        """تحديث إطار الكاميرا"""
        ret, frame = self.cap.read()
        if ret:
            # تحويل الإطار إلى RGB للمعالجة
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            if hasattr(self.hand_tracker, 'hands'):
                results = self.hand_tracker.hands.process(rgb_frame)

                # تحويل الإطار مرة أخرى إلى BGR للرسم والعرض
                frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)

                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        if hasattr(self.hand_tracker, 'mp_drawing'):
                            self.hand_tracker.mp_drawing.draw_landmarks(
                                frame, hand_landmarks,
                                self.hand_tracker.mp_hands.HAND_CONNECTIONS,
                                self.hand_tracker.mp_drawing_styles.get_default_hand_landmarks_style(),
                                self.hand_tracker.mp_drawing_styles.get_default_hand_connections_style())

                    self.test_result_var.set("تم اكتشاف اليد!")
                else:
                    self.test_result_var.set("لم يتم اكتشاف اليد، حاول مرة أخرى")

            # تحويل الإطار لعرضه في Tkinter
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)

        window.after(10, lambda: self.update_camera(window))

    def open_train_dialog(self):
        """فتح نافذة تدريب إشارة جديدة"""
        train_window = tk.Toplevel(self.root)
        train_window.title("تدريب إشارة جديدة")
        train_window.geometry("400x300")

        ttk.Label(train_window, text="أدخل الكلمة الجديدة:", font=self.arabic_font).pack(pady=10)

        self.new_word_var = tk.StringVar()
        ttk.Entry(train_window, textvariable=self.new_word_var,
                  font=self.arabic_font).pack(pady=5)

        ttk.Button(train_window, text="بدء التدريب", command=self.start_training,
                   style='Arabic.TButton').pack(pady=20)

        self.train_status_var = tk.StringVar()
        ttk.Label(train_window, textvariable=self.train_status_var, font=self.arabic_font).pack()

    def start_training(self):
        """بدء عملية التدريب"""
        word = self.new_word_var.get().strip()
        if not word:
            messagebox.showwarning("تحذير", "الرجاء إدخال كلمة للتدريب")
            return

        threading.Thread(
            target=self.train_new_sign,
            args=(word,),
            daemon=True
        ).start()

    def train_new_sign(self, word):
        """تدريب إشارة جديدة"""
        self.train_status_var.set(f"جارٍ تدريب إشارة: {word}")
        # هنا يمكنك استدعاء دالة التدريب من ملف train_alef.py
        self.train_status_var.set(f"تم الانتهاء من تدريب إشارة: {word}")
        self.load_trained_models()
        self.refresh_words()

    def on_close(self):
        """إغلاق التطبيق بشكل آمن"""
        if hasattr(self, 'cap') and self.cap is not None:
            self.cap.release()
        self.root.destroy()

if __name__ == "__main__":
    try:
        root = tk.Tk()

        # إعداد نمط للأزرار العربية
        style = ttk.Style()
        style.configure('Arabic.TButton', font=('Tahoma', 12))

        app = SignLanguageApp(root)
        root.protocol("WM_DELETE_WINDOW", app.on_close)
        root.mainloop()
    except Exception as e:
        messagebox.showerror("خطأ غير متوقع", f"حدث خطأ: {str(e)}")