import sqlite3
import os
import hashlib
from typing import List, Dict, Optional, Tuple
from datetime import datetime


class SignLanguageDB:
    """فئة متطورة لإدارة قاعدة بيانات لغة الإشارة"""

    def __init__(self, db_path: str = "sign_language.db"):
        self.db_path = db_path
        self._initialize_db()
        self._default_videos = {
            "ع": "videos/aean.mp4",
            "نحلة": "videos/nahla.mp4",
            "ال": "videos/alef_lam.mp4",
            "ا": "videos/alef.mp4",
            "أ": "videos/alef_hamza.mp4",
            "ب": "videos/bahaa.mp4",
            "ض": "videos/dad.mp4",
            "د": "videos/dall.mp4",
            "ف": "videos/fahaa.mp4",
            "فيل": "videos/feel.mp4",
            "غزال": "videos/gazal.mp4",
            "ج": "videos/geam.mp4",
            "غ": "videos/gean.mp4",
            "ه": "videos/haa.mp4",
            "ح": "videos/hahaa.mp4",
            "ء": "videos/hamza_sater.mp4",
            "ؤ": "videos/hamza_waw.mp4",
            "ك": "videos/kaf.mp4",
            "خ": "videos/kahaa.mp4",
            "كلب": "videos/kalb.mp4",
            "ق": "videos/koof.mp4",
            "ل": "videos/lam.mp4",
            "لأ": "videos/lam_alef.mp4",
            "م": "videos/mem.mp4",
            "ن": "videos/non.mp4",
            "ر": "videos/rahaa.mp4",
            "ص": "videos/sad.mp4",
            "س": "videos/sean.mp4",
            "ش": "videos/shean.mp4",
            "ط": "videos/taaha.mp4",
            "ت": "videos/tahaa.mp4",
            "ة": "videos/tahaa_moanas.mp4",
            "ث": "videos/thahaa.mp4",
            "و": "videos/waw.mp4",
            "ي": "videos/yahaa.mp4",
            "ئ": "videos/yahaa_hamza.mp4",
            "ظ": "videos/zahaa.mp4",
            "ذ": "videos/zall.mp4",
            "ز": "videos/zeall.mp4"
        }

    def _initialize_db(self) -> None:
        """تهيئة قاعدة البيانات مع تحسينات"""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # إنشاء الجدول الأساسي
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS signs (
                word TEXT PRIMARY KEY,
                video_path TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # إضافة أي أعمدة مفقودة (للتحديثات)
            try:
                cursor.execute("ALTER TABLE signs ADD COLUMN file_hash TEXT NOT NULL DEFAULT ''")
            except sqlite3.OperationalError:
                pass  # العمود موجود بالفعل

            try:
                cursor.execute("ALTER TABLE signs ADD COLUMN file_size INTEGER NOT NULL DEFAULT 0")
            except sqlite3.OperationalError:
                pass  # العمود موجود بالفعل

            cursor.execute("CREATE INDEX IF NOT EXISTS idx_word ON signs(word)")
            conn.commit()

    def _get_connection(self) -> sqlite3.Connection:
        """إنشاء اتصال آمن مع تفعيل ميزات SQLite المتقدمة"""
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _calculate_file_hash(self, file_path: str) -> str:
        """حساب بصمة الملف للتأكد من سلامته"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"الملف غير موجود: {file_path}")

        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()

    def _validate_video_file(self, path: str) -> Tuple[str, int]:
        """التحقق من صحة ملف الفيديو وإرجاع الهاش والحجم"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"ملف الفيديو غير موجود: {path}")

        file_size = os.path.getsize(path)
        if file_size == 0:
            raise ValueError(f"ملف الفيديو فارغ: {path}")

        return self._calculate_file_hash(path), file_size

    def add_word(self, word: str, video_path: str) -> bool:
        """إضافة كلمة جديدة مع التحقق من الفيديو"""
        try:
            file_hash, file_size = self._validate_video_file(video_path)

            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                INSERT OR REPLACE INTO signs 
                (word, video_path, file_hash, file_size) 
                VALUES (?, ?, ?, ?)
                """, (word, video_path, file_hash, file_size))
                conn.commit()
                return True

        except Exception as e:
            print(f"خطأ في إضافة الكلمة '{word}': {str(e)}")
            return False

    def get_video(self, word: str) -> Optional[str]:
        """استرجاع مسار الفيديو مع التحقق من سلامة الملف"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT video_path, file_hash, file_size 
            FROM signs 
            WHERE word = ?
            """, (word,))

            result = cursor.fetchone()
            if not result:
                return None

            path, stored_hash, stored_size = result

            try:
                current_hash, current_size = self._validate_video_file(path)

                if current_size != stored_size:
                    print(f"تحذير: حجم الملف تغير - {path}")
                    return None

                if current_hash != stored_hash:
                    print(f"تحذير: محتوى الملف تغير - {path}")
                    return None

                return path
            except Exception as e:
                print(f"تحذير: {str(e)}")
                return None

    def get_all_words(self) -> List[str]:
        """استرجاع جميع الكلمات مرتبة أبجدياً"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT word FROM signs ORDER BY word")
            return [row[0] for row in cursor.fetchall()]

    def validate_videos(self) -> Dict[str, List[str]]:
        """فحص شامل لجميع ملفات الفيديو"""
        issues = {
            'missing': [],
            'size_mismatch': [],
            'hash_mismatch': [],
            'zero_size': []
        }

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT word, video_path, file_hash, file_size FROM signs")

            for word, path, stored_hash, stored_size in cursor.fetchall():
                if not os.path.exists(path):
                    issues['missing'].append(word)
                    continue

                try:
                    current_size = os.path.getsize(path)
                    if current_size == 0:
                        issues['zero_size'].append(word)
                        continue

                    if current_size != stored_size:
                        issues['size_mismatch'].append(word)
                        continue

                    current_hash = self._calculate_file_hash(path)
                    if current_hash != stored_hash:
                        issues['hash_mismatch'].append(word)
                except Exception as e:
                    print(f"خطأ في التحقق من ملف {word}: {str(e)}")
                    issues['missing'].append(word)

        return issues

    def backup_database(self, backup_path: str) -> bool:
        """إنشاء نسخة احتياطية من قاعدة البيانات"""
        try:
            with self._get_connection() as src:
                with sqlite3.connect(backup_path) as dst:
                    src.backup(dst)
            return True
        except Exception as e:
            print(f"خطأ في النسخ الاحتياطي: {e}")
            return False

    def initialize_default_data(self) -> Dict[str, int]:
        """تهيئة البيانات الافتراضية في قاعدة البيانات"""
        results = {
            'success': 0,
            'failed': 0,
            'errors': []
        }

        for word, path in self._default_videos.items():
            try:
                # تحويل المسارات المطلقة إلى نسبية إذا لزم الأمر
                if not os.path.exists(path):
                    rel_path = os.path.join("videos", os.path.basename(path))
                    if os.path.exists(rel_path):
                        path = rel_path
                    else:
                        raise FileNotFoundError(f"ملف الفيديو غير موجود: {path}")

                if self.add_word(word, path):
                    results['success'] += 1
                else:
                    results['failed'] += 1
                    results['errors'].append(f"{word}: فشل في إضافة الكلمة")
            except Exception as e:
                results['failed'] += 1
                results['errors'].append(f"{word}: {str(e)}")

        return results


if __name__ == "__main__":
    # حذف ملف قاعدة البيانات القديم إذا كان موجوداً
    if os.path.exists("sign_language.db"):
        os.remove("sign_language.db")

    db = SignLanguageDB()
    print("تم تهيئة قاعدة البيانات بنجاح")

    # تهيئة البيانات الافتراضية
    print("\nجاري إضافة الكلمات الأساسية...")
    init_results = db.initialize_default_data()

    print(f"\nالنتائج: نجحت {init_results['success']} من {init_results['success'] + init_results['failed']}")
    if init_results['errors']:
        print("\nالأخطاء التي حدثت:")
        for error in init_results['errors']:
            print(f"- {error}")

    # التحقق من سلامة الفيديوهات
    print("\nجاري التحقق من سلامة الفيديوهات...")
    issues = db.validate_videos()

    if any(issues.values()):
        print("\nتم اكتشاف بعض المشاكل:")
        for issue_type, words in issues.items():
            if words:
                print(f"- {len(words)} ملف به {issue_type}")
    else:
        print("\nجميع الفيديوهات سليمة")

    # إنشاء نسخة احتياطية
    backup_success = db.backup_database("sign_language_backup.db")
    print(f"\nالنسخة الاحتياطية: {'تمت بنجاح' if backup_success else 'فشلت'}")