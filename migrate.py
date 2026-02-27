import sqlite3
from advanced_sign_db import AdvancedSignDatabase  # استدعاء كلاس النظام الجديد

def migrate_data(old_db_path, new_db_path):
    """
    دالة نقل البيانات من النظام القديم إلى الجديد
    :param old_db_path: مسار قاعدة البيانات القديمة
    :param new_db_path: مسار قاعدة البيانات الجديدة
    """
    # الاتصال بقاعدة البيانات القديمة
    old_conn = sqlite3.connect(old_db_path)
    old_cursor = old_conn.cursor()

    # تهيئة النظام الجديد
    new_db = AdvancedSignDatabase(new_db_path)

    # إنشاء مجلدات النظام الجديد إذا لم تكن موجودة
    os.makedirs("data/videos", exist_ok=True)

    # بدء عملية النقل
    try:
        # جلب جميع البيانات من النظام القديم
        old_cursor.execute("SELECT word, video_path FROM signs")
        all_signs = old_cursor.fetchall()

        total_count = len(all_signs)
        success_count = 0
        skipped_count = 0

        print(f"بدء نقل {total_count} إشارة...")

        for index, (word, video_path) in enumerate(all_signs, 1):
            try:
                # التحقق من وجود ملف الفيديو
                if not os.path.exists(video_path):
                    print(f"[{index}/{total_count}] ⚠️ تحذير: ملف الفيديو غير موجود لـ '{word}' - {video_path}")
                    skipped_count += 1
                    continue

                # نسخ الفيديو إلى موقع النظام الجديد
                new_video_path = f"data/videos/{word}_{os.path.basename(video_path)}"

                # تجنب الكتابة فوق الملفات الموجودة
                if os.path.exists(new_video_path):
                    new_video_path = f"data/videos/{word}_{index}_{os.path.basename(video_path)}"

                # نسخ الملف
                import shutil
                shutil.copy2(video_path, new_video_path)

                # تحديد الفئة تلقائياً
                category = "حروف" if len(word) == 1 else "كلمات"

                # إضافة الإشارة للنظام الجديد
                if new_db.add_sign(word, new_video_path, category=category):
                    print(f"[{index}/{total_count}] ✓ تم نقل '{word}' بنجاح")
                    success_count += 1
                else:
                    print(f"[{index}/{total_count}] ✗ فشل نقل '{word}'")
                    skipped_count += 1

            except Exception as e:
                print(f"[{index}/{total_count}] ❌ خطأ في '{word}': {str(e)}")
                skipped_count += 1

        # عرض ملخص النقل
        print("\n" + "="*50)
        print(f"تم نقل {success_count}/{total_count} إشارة بنجاح")
        print(f"تم تخطي {skipped_count} إشارة")
        print(f"نسبة النجاح: {(success_count/total_count)*100:.2f}%")

        # إنشاء نسخة احتياطية من النظام القديم
        backup_path = f"{old_db_path}.backup"
        shutil.copy2(old_db_path, backup_path)
        print(f"\nتم إنشاء نسخة احتياطية من القديم في: {backup_path}")

    finally:
        old_conn.close()
        print("تم اكتمال عملية النقل")

if __name__ == "__main__":
    # مثال للاستخدام
    migrate_data(
        old_db_path="sign_language.db",  # مسار قاعدة البيانات القديمة
        new_db_path="sign_language_v2.db" # مسار قاعدة البيانات الجديدة
    )