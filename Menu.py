# ==============================================================
# Menu.py
# Chinese Language Learning Application
#
# DATABASE STRUCTURE:
# 1. bahasa_database.db (Legacy DB)
#    ├── grammar_tenses
#    ├── words (lama)
#    └── user_logs (lama)
#
# 2. bahasa_book1_2.db (Book 1 & 2 DB)
#    ├── books
#    ├── chapters
#    ├── words (Book 1 & 2)
#    ├── reading_materials
#    └── user_logs
#
# 3. mandarin-questions-bank-4800.db
#    ├── proficiency_levels
#    ├── questions
#    └── question_attempts
# ==============================================================

import sqlite3
import random
import time
import os
import sys
import subprocess
from pathlib import Path
from Brain import BahasaBrain

# Ensure project root directory is in sys.path
PROJECT_DIR = Path(__file__).resolve().parent
if PROJECT_DIR.name == ".vscode":
    PROJECT_DIR = PROJECT_DIR.parent

for p in [str(PROJECT_DIR), str(Path(__file__).resolve().parent)]:
    if p not in sys.path:
        sys.path.insert(0, p)

# Database path constants
DB_GRAMMAR_DEFAULT = str(PROJECT_DIR / "bahasa_database.db")
DB_BOOK1_2_DEFAULT = str(PROJECT_DIR / "bahasa_book1_2.db")
DB_LEGACY_DEFAULT = str(PROJECT_DIR / "bahasa_database.db")
DB_QUESTIONS_DEFAULT = str(PROJECT_DIR / "mandarin-questions-bank-4800.db")

# --------------------------------------------------------------
# IMPORT BRAIN
# --------------------------------------------------------------

try:
    from Brain import BahasaBrain
except ModuleNotFoundError as e:
    if e.name in ("Brain", "brain"):
        try:
            from Brain import BahasaBrain
        except ModuleNotFoundError:
            BahasaBrain = None
            print("WARNING: Brain.py tidak ditemukan.")
    else:
        BahasaBrain = None
        print(f"WARNING: Brain.py ditemukan, namun dependency '{e.name}' belum terinstall.")
        print(f"         Jalankan di terminal: pip install {e.name}")
except Exception as error:
    BahasaBrain = None
    print(f"WARNING: Gagal memuat Brain.py: {error}")


# --------------------------------------------------------------
# IMPORT GAME FROM MAIN
# --------------------------------------------------------------

try:
    from Main import MandarinQuestionPractice
except ModuleNotFoundError as e:
    if e.name in ("Main", "main"):
        try:
            from Main import MandarinQuestionPractice
        except ModuleNotFoundError:
            MandarinQuestionPractice = None
            print("WARNING: Question practice dari Main.py tidak ditemukan.")
    else:
        MandarinQuestionPractice = None
        print(f"WARNING: Main.py ditemukan, namun dependency '{e.name}' belum terinstall.")
        print(f"         Jalankan di terminal: pip install {e.name}")
except Exception as error:
    MandarinQuestionPractice = None
    print(f"WARNING: Gagal memuat Main.py: {error}")


# ==============================================================
# MAIN MENU CLASS
# ==============================================================

class BahasaLearningMenu:

    def __init__(
        self,
        grammar_db=None,
        vocab_db=None,
        user_id="user001"
    ):
        self.user_id = user_id
        self.question_db_path = DB_QUESTIONS_DEFAULT

        # 1. Grammar DB (bahasa_database.db -> grammar_tenses)
        if grammar_db is None:
            self.grammar_db_path = DB_GRAMMAR_DEFAULT
        else:
            self.grammar_db_path = grammar_db

        # 2. Vocabulary DB (bahasa_book1_2.db -> words Book 1 & 2)
        if vocab_db is None:
            if os.path.exists(DB_BOOK1_2_DEFAULT):
                self.vocab_db_path = DB_BOOK1_2_DEFAULT
            else:
                self.vocab_db_path = DB_LEGACY_DEFAULT
        else:
            self.vocab_db_path = vocab_db

        # Book filter: None (All Books), 1 (Book 1), 2 (Book 2)
        self.active_book = None

        # Connect Brain
        if BahasaBrain is not None:
            try:
                self.brain = BahasaBrain(
                    db_path=self.vocab_db_path,
                    grammar_db_path=self.grammar_db_path
                )
            except Exception as error:
                print("Brain connection error:", error)
                self.brain = None
        else:
            self.brain = None

    # ==========================================================
    # DATABASE CONNECTIONS
    # ==========================================================

    def get_vocab_connection(self):
        return sqlite3.connect(self.vocab_db_path)

    def get_grammar_connection(self):
        return sqlite3.connect(self.grammar_db_path)

    # ==========================================================
    # UTILITIES
    # ==========================================================

    def clear_screen(self):
        os.system("cls" if os.name == "nt" else "clear")

    def pause(self):
        input("\nTekan ENTER untuk kembali...")

    def read_option(self, number_of_options):
        while True:
            try:
                choice = int(input("\nJawaban Anda: "))
                if 1 <= choice <= number_of_options:
                    return choice
            except ValueError:
                pass
            print(f"Masukkan angka 1-{number_of_options}.")

    def get_vocab_db_name(self):
        name = os.path.basename(self.vocab_db_path)
        if "book1_2" in name.lower():
            return f"{name} (Book 1 & 2)"
        return f"{name} (Words Lama)"

    # ==========================================================
    # QUERY HELPERS
    # ==========================================================

    def get_available_books(self):
        """Mengambil daftar buku dari database jika tabel books ada."""
        try:
            conn = self.get_vocab_connection()
            cursor = conn.cursor()
            cursor.execute("""
                SELECT name FROM sqlite_master
                WHERE type = 'table' AND name = 'books'
            """)
            if cursor.fetchone():
                cursor.execute("SELECT book_id, book_name FROM books ORDER BY book_id")
                books = cursor.fetchall()
            else:
                cursor.execute("SELECT DISTINCT book FROM words WHERE book IS NOT NULL ORDER BY book")
                books = [(r[0], f"Book {r[0]}") for r in cursor.fetchall()]
            conn.close()
            return books
        except Exception:
            return []

    def get_available_chapters(self, book=None):
        """Mengambil daftar chapter yang tersedia."""
        try:
            conn = self.get_vocab_connection()
            cursor = conn.cursor()
            cursor.execute("""
                SELECT name FROM sqlite_master
                WHERE type = 'table' AND name = 'chapters'
            """)
            has_chapters_table = cursor.fetchone() is not None

            if has_chapters_table:
                if book is not None:
                    cursor.execute(
                        "SELECT chapter, display_name FROM chapters WHERE book = ? ORDER BY chapter",
                        (book,)
                    )
                else:
                    cursor.execute(
                        "SELECT chapter, display_name FROM chapters ORDER BY book, chapter"
                    )
                rows = cursor.fetchall()
            else:
                cursor.execute("PRAGMA table_info(words)")
                cols = [r[1] for r in cursor.fetchall()]
                if book is not None and "book" in cols:
                    cursor.execute(
                        "SELECT DISTINCT chapter FROM words WHERE chapter IS NOT NULL AND book = ? ORDER BY chapter",
                        (book,)
                    )
                else:
                    cursor.execute(
                        "SELECT DISTINCT chapter FROM words WHERE chapter IS NOT NULL ORDER BY chapter"
                    )
                rows = [(r[0], f"Chapter {r[0]}") for r in cursor.fetchall()]

            conn.close()
            return rows
        except Exception:
            return []

    def choose_chapter(self, book=None):
        chapters = self.get_available_chapters(book=book)
        if not chapters:
            print("Chapter tidak ditemukan.")
            return None

        print("\nDAFTAR CHAPTER")
        print("-" * 45)
        for idx, (ch, name) in enumerate(chapters, 1):
            print(f"{idx:2}. {name}")
        print(" 0. Semua Chapter")

        while True:
            try:
                choice = int(input("\nPilih nomor chapter: "))
                if choice == 0:
                    return None
                if 1 <= choice <= len(chapters):
                    return chapters[choice - 1][0]
            except ValueError:
                pass
            print("Pilihan tidak valid.")

    # ==========================================================
    # MAIN MENU
    # ==========================================================

    def run(self):
        while True:
            self.clear_screen()

            book_filter_label = (
                f"Book {self.active_book}"
                if self.active_book is not None
                else "Semua Buku"
            )

            print("=" * 68)
            print("         CHINESE LANGUAGE LEARNING APPLICATION")
            print("=" * 68)
            print(f" User        : {self.user_id}")
            print(f" Vocab DB    : {self.get_vocab_db_name()} [Filter: {book_filter_label}]")
            print(f" Grammar DB  : {os.path.basename(self.grammar_db_path)} (grammar_tenses)")
            if self.brain is not None:
                gemini_ready = getattr(
                    self.brain,
                    "gemini_api_ready",
                    False
                )
                gemini_model = getattr(
                    self.brain,
                    "gemini_model",
                    "Not configured"
                )

                if gemini_ready:
                    print(" Gemini AI   : ✅ ONLINE")
                    print(f" Gemini Model: {gemini_model}")
                else:
                    print(" Gemini AI   : ❌ OFFLINE")
                    print(f" Gemini Model: {gemini_model}")
            else:
                print(" Gemini AI   : ❌ Brain unavailable")
            print("=" * 68)
            print()
            print(" 1. Proficiency-Based Knowledge Questions")
            print(" 2. Membuat Kalimat Menggunakan Grammar (Grammar + Vocab)")
            print(" 3. Vocabulary Memory Quiz (Tebak Arti / Pinyin)")
            print(" 4. Belajar Berdasarkan Chapter (Vocab, Grammar, Cerita)")
            print(" 5. Adaptive Vocabulary Practice (AI Brain Spaced Repetition)")
            print(" 6. Reading Materials / Membaca Cerita (Book 1 & 2)")
            print(" 7. AI / ML Training Center")
            print(" 8. Pengaturan Database & Buku (Book 1, Book 2, atau DB Lama)")
            print(" 9. 🤖 Confucius AI Buddy / Gemini Tutor (Tanya Bebas, Mnemonic & Coaching)")
            print(" 0. Keluar")
            print("=" * 68)

            choice = input("\nPilih menu: ").strip()

            if choice == "1":
                self.knowledge_questions_mode()
            elif choice == "2":
                self.sentence_builder_mode()
            elif choice == "3":
                self.vocabulary_memory_mode()
            elif choice == "4":
                self.study_chapter_mode()
            elif choice == "5":
                self.adaptive_learning_mode()
            elif choice == "6":
                self.reading_materials_mode()
            elif choice == "7":
                self.train_brain()
            elif choice == "8":
                self.database_settings_mode()
            elif choice == "9":
                self.ai_buddy_mode()
            elif choice == "0":
                print("\nTerima kasih telah belajar! 再见 (Zàijiàn)!")
                break
            else:
                print("\nPilihan tidak valid.")
                time.sleep(1)

    # ==========================================================
    # MODE 1: PROFICIENCY-BASED KNOWLEDGE QUESTIONS
    # ==========================================================

    def knowledge_questions_mode(self):
        self.clear_screen()
        print("=" * 60)
        print("PROFICIENCY-BASED KNOWLEDGE QUESTIONS")
        print("=" * 60)

        if MandarinQuestionPractice is None:
            print("\nQuestion practice is unavailable. Check Main.py and its dependencies.")
            self.pause()
            return

        try:
            practice = MandarinQuestionPractice(
                user_id=self.user_id,
                db_path=self.question_db_path,
            )
            practice.play()
        except Exception as error:
            print(f"\nError running knowledge-question practice: {error}")

        self.pause()

    # ==========================================================
    # MODE 2: SENTENCE BUILDER (Grammar DB + Vocab DB)
    # ==========================================================

    def sentence_builder_mode(self):
        self.clear_screen()
        print("=" * 65)
        print("MEMBUAT KALIMAT MENGGUNAKAN GRAMMAR")
        print("=" * 65)

        chapter = self.choose_chapter(book=self.active_book)
        grammar = self.get_random_grammar(chapter=chapter)

        if grammar is None:
            print("\nGrammar tidak ditemukan.")
            self.pause()
            return

        print(f"\nGrammar: 【 {grammar['grammar']} 】")
        if grammar["notes"]:
            print(f"Penjelasan: {grammar['notes']}")

        words = self.get_words_for_builder(chapter=chapter, limit=20)
        if not words:
            print("\nVocabulary tidak ditemukan.")
            self.pause()
            return

        print("-" * 65)
        print("PILIHAN KOSA KATA TERSEDIA:")
        print("-" * 65)
        for idx, w in enumerate(words, 1):
            print(f"{idx:2}. {w['words']} ({w['pinyin']}) = {w['meaning']}")

        print("\nMasukkan urutan nomor kosa kata yang ingin dirangkai.")
        print("Contoh: 1 4 2")
        selected = input("\nNomor kosa kata: ").strip()

        try:
            indexes = [int(v) - 1 for v in selected.split()]
        except ValueError:
            print("\nInput tidak valid.")
            self.pause()
            return

        sentence = "".join([words[i]["words"] for i in indexes if 0 <= i < len(words)])
        if not sentence:
            print("\nTidak ada kata yang dipilih.")
            self.pause()
            return

        print("=" * 65)
        print(f"KALIMAT ANDA : {sentence}")
        print(f"TATA BAHASA  : 【 {grammar['grammar']} 】")
        print("=" * 65)

        if self.brain and hasattr(self.brain, "buddy_sentence_feedback"):
            ask = input("\nMinta evaluasi/koreksi dari Confucius Gemini AI? (y/n): ").strip().lower()
            if ask == "y":
                print("\n🤖 AI Buddy sedang mengevaluasi kalimat Anda...")
                feedback = self.brain.buddy_sentence_feedback(sentence, grammar["grammar"])
                print("\n" + "-" * 50)
                print("ULASAN AI BUDDY:")
                print("-" * 50)
                print(feedback)

        self.pause()

    def get_random_grammar(self, chapter=None):
        conn = self.get_grammar_connection()
        cursor = conn.cursor()
        if chapter is None:
            cursor.execute("""
                SELECT grammar, notes FROM grammar_tenses
                WHERE grammar IS NOT NULL AND notes IS NOT NULL AND notes != ''
                ORDER BY RANDOM() LIMIT 1
            """)
        else:
            cursor.execute("""
                SELECT grammar, notes FROM grammar_tenses
                WHERE grammar IS NOT NULL AND lesson = ?
                ORDER BY RANDOM() LIMIT 1
            """, (chapter,))
            row = cursor.fetchone()
            if row is None:
                cursor.execute("""
                    SELECT grammar, notes FROM grammar_tenses
                    WHERE grammar IS NOT NULL
                    ORDER BY RANDOM() LIMIT 1
                """)
        row = cursor.fetchone()
        conn.close()
        if row is None:
            return None
        return {"grammar": row[0], "notes": row[1]}

    def get_words_for_builder(self, chapter=None, limit=20):
        conn = self.get_vocab_connection()
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(words)")
        cols = [r[1] for r in cursor.fetchall()]

        where_parts = ["words IS NOT NULL", "meaning IS NOT NULL"]
        params = []
        if self.active_book is not None and "book" in cols:
            where_parts.append("book = ?")
            params.append(self.active_book)
        if chapter is not None and "chapter" in cols:
            where_parts.append("chapter = ?")
            params.append(chapter)

        where_sql = " AND ".join(where_parts)
        params.append(limit)

        cursor.execute(f"""
            SELECT rowid, words, meaning, pinyin
            FROM words
            WHERE {where_sql}
            ORDER BY RANDOM()
            LIMIT ?
        """, params)

        rows = cursor.fetchall()
        conn.close()
        return [{"word_id": r[0], "words": r[1], "meaning": r[2], "pinyin": r[3]} for r in rows]

    # ==========================================================
    # MODE 3: VOCABULARY MEMORY QUIZ
    # ==========================================================

    def vocabulary_memory_mode(self):
        self.clear_screen()
        print("=" * 60)
        print("VOCABULARY MEMORY QUIZ")
        print(f"Sumber: {self.get_vocab_db_name()}")
        print("=" * 60)
        print("\n1. Tebak Arti")
        print("2. Tebak Pinyin")
        print("3. Acak (Arti / Pinyin)")

        mode_choice = input("\nPilih mode [1-3]: ").strip()
        if mode_choice not in ["1", "2", "3"]:
            print("Pilihan tidak valid.")
            self.pause()
            return

        chapter = self.choose_chapter(book=self.active_book)

        try:
            total_q = int(input("\nJumlah soal [default 10]: ") or 10)
        except ValueError:
            total_q = 10

        score = 0
        for num in range(1, total_q + 1):
            self.clear_screen()
            current_mode = "meaning" if mode_choice == "1" else ("pinyin" if mode_choice == "2" else random.choice(["meaning", "pinyin"]))

            quiz = self.create_vocabulary_question(chapter=chapter, book=self.active_book, quiz_type=current_mode)
            if quiz is None:
                print("Tidak cukup data vocabulary untuk membuat soal.")
                break

            print("=" * 60)
            print(f"SOAL {num} / {total_q}  |  SKOR: {score}")
            print("=" * 60)
            print(f"\nKarakter Mandarin:\n\n         【 {quiz['word']} 】\n")
            target = "ARTI" if current_mode == "meaning" else "PINYIN"
            print(f"Pilih {target} yang benar:\n")

            for idx, opt in enumerate(quiz["options"], 1):
                print(f"  {idx}. {opt}")

            start_t = time.time()
            choice = self.read_option(len(quiz["options"]))
            elapsed = time.time() - start_t

            chosen_answer = quiz["options"][choice - 1]
            is_correct = (chosen_answer == quiz["correct_answer"])

            if is_correct:
                score += 1
                print("\n✅ BENAR (+1 Poin)")
            else:
                print(f"\n❌ SALAH! Jawaban yang benar: {quiz['correct_answer']}")

            print(f"Waktu respon: {elapsed:.2f} detik")
            self.log_to_brain(quiz["word_id"], is_correct, elapsed, quiz_type=current_mode)
            time.sleep(1.5)

        print("\n" + "=" * 60)
        print(f"QUIZ SELESAI! Skor Akhir: {score} / {total_q}")
        print("=" * 60)
        self.pause()

    def create_vocabulary_question(self, chapter=None, book=None, quiz_type="meaning"):
        conn = self.get_vocab_connection()
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(words)")
        cols = [r[1] for r in cursor.fetchall()]

        where_parts = ["words IS NOT NULL", "meaning IS NOT NULL", "pinyin IS NOT NULL"]
        params = []
        if book is not None and "book" in cols:
            where_parts.append("book = ?")
            params.append(book)
        if chapter is not None and "chapter" in cols:
            where_parts.append("chapter = ?")
            params.append(chapter)

        where_sql = " AND ".join(where_parts)

        cursor.execute(f"""
            SELECT rowid, words, meaning, pinyin
            FROM words
            WHERE {where_sql}
            ORDER BY RANDOM()
            LIMIT 1
        """, params)

        row = cursor.fetchone()
        if row is None:
            conn.close()
            return None

        word_id, word, meaning, pinyin = row
        column = "meaning" if quiz_type == "meaning" else "pinyin"
        correct_ans = meaning if quiz_type == "meaning" else pinyin

        cursor.execute(f"""
            SELECT DISTINCT {column}
            FROM words
            WHERE rowid != ? AND {column} IS NOT NULL AND {column} != ?
            ORDER BY RANDOM()
            LIMIT 3
        """, (word_id, correct_ans))

        wrongs = [r[0] for r in cursor.fetchall()]
        conn.close()

        if len(wrongs) < 3:
            return None

        options = wrongs + [correct_ans]
        random.shuffle(options)

        return {
            "word_id": word_id,
            "word": word,
            "meaning": meaning,
            "pinyin": pinyin,
            "correct_answer": correct_ans,
            "options": options
        }

    # ==========================================================
    # MODE 4: STUDY BY CHAPTER (Vocab, Grammar, Reading)
    # ==========================================================

    def study_chapter_mode(self):
        self.clear_screen()
        print("=" * 65)
        print("BELAJAR BERDASARKAN CHAPTER")
        print("=" * 65)

        chapter = self.choose_chapter(book=self.active_book)
        if chapter is None:
            print("Silakan pilih chapter tertentu.")
            self.pause()
            return

        print("\n1. Vocabulary")
        print("2. Grammar / Tata Bahasa")
        print("3. Reading Material / Cerita Bacaan")
        print("4. Tampilkan Semua (Vocab + Grammar + Cerita)")

        sub_choice = input("\nPilih: ").strip()
        self.clear_screen()

        print("=" * 65)
        print(f"MATERI BELAJAR CHAPTER {chapter}")
        print("=" * 65)

        if sub_choice in ["1", "4"]:
            self.show_chapter_vocabulary(chapter)
        if sub_choice in ["2", "4"]:
            self.show_chapter_grammar(chapter)
        if sub_choice in ["3", "4"]:
            self.show_chapter_reading(chapter)

        self.pause()

    def show_chapter_vocabulary(self, chapter):
        conn = self.get_vocab_connection()
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(words)")
        cols = [r[1] for r in cursor.fetchall()]

        where = "chapter = ?"
        params = [chapter]
        if self.active_book is not None and "book" in cols:
            where += " AND book = ?"
            params.append(self.active_book)

        cursor.execute(f"""
            SELECT words, pinyin, meaning
            FROM words
            WHERE {where}
            ORDER BY rowid
        """, params)

        rows = cursor.fetchall()
        conn.close()

        print("\n--- VOCABULARY ---")
        if not rows:
            print("Tidak ada vocabulary pada chapter ini.")
            return

        for idx, (w, py, m) in enumerate(rows, 1):
            print(f"{idx:3}. {w:<8} | {py:<20} | {m}")

    def show_chapter_grammar(self, chapter):
        conn = self.get_grammar_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT grammar, notes
            FROM grammar_tenses
            WHERE lesson = ? AND grammar IS NOT NULL
        """, (chapter,))
        rows = cursor.fetchall()
        conn.close()

        print("\n--- GRAMMAR (bahasa_database.db) ---")
        if not rows:
            print(f"Tidak ada grammar spesifik untuk Lesson/Chapter {chapter}.")
            return

        for idx, (g, notes) in enumerate(rows, 1):
            print(f"{idx}. 【 {g} 】")
            if notes:
                print(f"   Catatan: {notes}")

    def show_chapter_reading(self, chapter):
        conn = self.get_vocab_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT name FROM sqlite_master
            WHERE type = 'table' AND name = 'reading_materials'
        """)
        if not cursor.fetchone():
            conn.close()
            print("\n--- READING MATERIALS ---")
            print("Tabel reading_materials hanya tersedia di bahasa_book1_2.db.")
            return

        cursor.execute("""
            SELECT book, chapter, reading_material, pinyin_version
            FROM reading_materials
            WHERE chapter = ?
        """, (chapter,))
        rows = cursor.fetchall()
        conn.close()

        print("\n--- READING MATERIAL (CERITA BACAAN) ---")
        if not rows:
            print(f"Tidak ada reading material untuk Chapter {chapter}.")
            return

        for idx, (bk, ch, text, py) in enumerate(rows, 1):
            print(f"\n[ Bacaan {idx} - Book {bk} Chapter {ch} ]")
            print("-" * 50)
            print(text)
            if py:
                print("\n[ Versi Pinyin ]")
                print(py)

    # ==========================================================
    # MODE 5: ADAPTIVE LEARNING (AI Brain)
    # ==========================================================

    def adaptive_learning_mode(self):
        self.clear_screen()
        print("=" * 65)
        print("ADAPTIVE VOCABULARY PRACTICE (AI BRAIN)")
        print(f"Database: {self.get_vocab_db_name()}")
        print("=" * 65)

        if self.brain is None:
            print("\nBrain belum terhubung.")
            self.pause()
            return

        try:
            total_q = int(input("\nJumlah soal adaptive [default 10]: ") or 10)
        except ValueError:
            total_q = 10

        score = 0
        for num in range(1, total_q + 1):
            try:
                selected_word = self.brain.choose_next_word(self.user_id, book=self.active_book)
            except Exception as e:
                print(f"Brain selection error: {e}")
                break

            if selected_word is None:
                print("Tidak menemukan vocabulary yang sesuai.")
                break

            quiz = self.create_question_from_brain_word(selected_word)
            if quiz is None:
                continue

            self.clear_screen()
            print("=" * 60)
            print(f"ADAPTIVE QUESTION {num} / {total_q}  |  SKOR: {score}")
            print("=" * 60)
            print(f"\nWord:        【 {quiz['word']} 】")
            print(f"Pinyin hint: {quiz['pinyin']}\n")
            print("Pilih arti yang benar:\n")

            for idx, opt in enumerate(quiz["options"], 1):
                print(f"  {idx}. {opt}")

            start_t = time.time()
            choice = self.read_option(len(quiz["options"]))
            elapsed = time.time() - start_t

            chosen = quiz["options"][choice - 1]
            correct = (chosen == quiz["correct_answer"])

            if correct:
                score += 1
                print("\n✅ BENAR!")
            else:
                print(f"\n❌ SALAH! Jawaban: {quiz['correct_answer']}")

            self.log_to_brain(quiz["word_id"], correct, elapsed, quiz_type="adaptive")
            mastery = selected_word.get("mastery")
            prob = selected_word.get("success_probability")
            if mastery is not None:
                print(f"Mastery saat ini    : {mastery:.2f}")
            if prob is not None:
                print(f"Predicted accuracy : {prob:.2f}")
            time.sleep(1.8)

        print("\n" + "=" * 60)
        print(f"SESI ADAPTIVE SELESAI! Skor: {score} / {total_q}")
        print("=" * 60)
        self.pause()

    def create_question_from_brain_word(self, selected_word):
        word_id = selected_word["word_id"]
        correct_meaning = selected_word["meaning"]

        conn = self.get_vocab_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT DISTINCT meaning
            FROM words
            WHERE rowid != ? AND meaning IS NOT NULL AND meaning != ?
            ORDER BY RANDOM()
            LIMIT 3
        """, (word_id, correct_meaning))

        wrongs = [r[0] for r in cursor.fetchall()]
        conn.close()

        if len(wrongs) < 3:
            return None

        options = wrongs + [correct_meaning]
        random.shuffle(options)

        return {
            "word_id": word_id,
            "word": selected_word["word"],
            "pinyin": selected_word["pinyin"],
            "correct_answer": correct_meaning,
            "options": options
        }

    # ==========================================================
    # MODE 6: READING MATERIALS (Book 1 & 2)
    # ==========================================================

    def reading_materials_mode(self):
        self.clear_screen()
        print("=" * 65)
        print("MEMBACA CERITA / READING MATERIALS (Book 1 & 2)")
        print("=" * 65)

        conn = self.get_vocab_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT name FROM sqlite_master
            WHERE type = 'table' AND name = 'reading_materials'
        """)
        if not cursor.fetchone():
            conn.close()
            print("\nTabel reading_materials tidak ditemukan pada database aktif.")
            print(f"Database aktif: {self.vocab_db_path}")
            print("Gunakan menu 8 untuk beralih ke bahasa_book1_2.db.")
            self.pause()
            return

        cursor.execute("""
            SELECT reading_id, book, chapter
            FROM reading_materials
            ORDER BY book, chapter
        """)
        readings = cursor.fetchall()

        if not readings:
            conn.close()
            print("\nTidak ada cerita yang tersimpan.")
            self.pause()
            return

        print("\nDAFTAR CERITA TERSEDIA:")
        for idx, (rid, bk, ch) in enumerate(readings, 1):
            print(f" {idx}. Book {bk} - Chapter {ch}")

        while True:
            try:
                pick = int(input("\nPilih nomor cerita (0 untuk batal): "))
                if pick == 0:
                    conn.close()
                    return
                if 1 <= pick <= len(readings):
                    chosen_rid = readings[pick - 1][0]
                    break
            except ValueError:
                pass
            print("Pilihan tidak valid.")

        cursor.execute("""
            SELECT book, chapter, reading_material, pinyin_version
            FROM reading_materials
            WHERE reading_id = ?
        """, (chosen_rid,))
        row = cursor.fetchone()
        conn.close()

        if row:
            self.clear_screen()
            print("=" * 65)
            print(f"CERITA BACAAN: BOOK {row[0]} - CHAPTER {row[1]}")
            print("=" * 65)
            print(f"\n{row[2]}\n")
            if row[3]:
                print("-" * 50)
                print("VERSI PINYIN:")
                print("-" * 50)
                print(row[3])
        self.pause()

    # ==========================================================
    # MODE 7: TRAIN BRAIN (ML Model)
    # ==========================================================

    def train_brain(self):
        """Unified AI/ML Training Center.

        Basic mode keeps the original Brain.py trainer.
        Advanced modes run AI_Trainer.py as a separate process and then
        reload the champion model into the current Brain instance.
        """
        while True:
            self.clear_screen()
            print("=" * 68)
            print("                CONFUCIUS AI / ML TRAINING CENTER")
            print("=" * 68)
            print(f" User       : {self.user_id}")
            print(f" Database   : {self.vocab_db_path}")
            print(f" Model file : {PROJECT_DIR / 'confucius_model.joblib'}")
            print("-" * 68)
            print(" 1. Basic Training (Brain.py)")
            print(" 2. Advanced External Training (force)")
            print(" 3. Advanced Training + Gemini Analysis")
            print(" 4. Auto Training (after 20 new attempts)")
            print(" 5. List Users / Learning History")
            print(" 6. Import CSV/TXT + Train")
            print(" 7. Reload Latest Champion Model")
            print(" 0. Back")
            print("=" * 68)

            choice = input("\nChoose training mode: ").strip()

            if choice == "1":
                self._basic_brain_training()
                self.pause()

            elif choice == "2":
                self.run_external_trainer(
                    mode="force",
                    use_llm=False,
                )
                self.pause()

            elif choice == "3":
                self.run_external_trainer(
                    mode="force",
                    use_llm=True,
                )
                self.pause()

            elif choice == "4":
                self.run_external_trainer(
                    mode="auto",
                    use_llm=True,
                    min_new_attempts=20,
                )
                self.pause()

            elif choice == "5":
                self.run_external_trainer(
                    list_users=True,
                )
                self.pause()

            elif choice == "6":
                file_name = input(
                    "\nPath CSV/TXT training data: "
                ).strip()

                if not file_name:
                    print("No file selected.")
                    self.pause()
                    continue

                import_path = Path(file_name).expanduser()
                if not import_path.is_absolute():
                    import_path = PROJECT_DIR / import_path
                import_path = import_path.resolve()

                if not import_path.exists():
                    print(f"\n❌ File not found: {import_path}")
                    self.pause()
                    continue

                use_llm = input(
                    "Use Gemini analysis after training? (y/n): "
                ).strip().lower() == "y"

                self.run_external_trainer(
                    mode="force",
                    use_llm=use_llm,
                    import_file=str(import_path),
                )
                self.pause()

            elif choice == "7":
                self.reload_brain_model()
                self.pause()

            elif choice == "0":
                break

            else:
                print("Invalid choice.")
                time.sleep(1)

    def _basic_brain_training(self):
        if self.brain is None:
            print("\nBrain.py is not available.")
            return

        try:
            success = self.brain.train_model(self.user_id)

            if success:
                print("\n✅ Basic Confucius model trained successfully.")
            else:
                print("\nNot enough real learning data for basic training.")
                print("Complete Vocabulary / Adaptive practice first.")

        except Exception as error:
            print(f"\nTraining error: {type(error).__name__}: {error}")

    def reload_brain_model(self):
        if self.brain is None:
            print("\n❌ Brain.py is not active.")
            return False

        try:
            if hasattr(self.brain, "reload_confucius_model"):
                loaded = self.brain.reload_confucius_model(silent=False)
            else:
                loaded = self.brain.load_confucius_model(silent=False)

            if loaded:
                print("✅ Latest Confucius champion loaded into Brain.")
                return True

            print("⚠️ No compatible trained model was loaded.")
            return False

        except Exception as error:
            print(
                "❌ Could not reload Confucius model: "
                f"{type(error).__name__}: {error}"
            )
            return False

    def run_external_trainer(
        self,
        mode="force",
        use_llm=False,
        min_new_attempts=20,
        import_file=None,
        list_users=False,
    ):
        """Run AI_Trainer.py in a separate Python process.

        This keeps heavy model training isolated from the learning UI.
        """
        trainer_path = PROJECT_DIR / "AI_Trainer.py"

        if not trainer_path.exists():
            print(f"\n❌ AI_Trainer.py not found: {trainer_path}")
            return False

        command = [
            sys.executable,
            str(trainer_path),
            "--db",
            self.vocab_db_path,
            "--model-path",
            str(PROJECT_DIR / "confucius_model.joblib"),
            "--meta-path",
            str(PROJECT_DIR / "confucius_training_meta.json"),
            "--report-path",
            str(PROJECT_DIR / "confucius_llm_training_report.txt"),
            "--user",
            self.user_id,
        ]

        if list_users:
            command.append("--list-users")
        else:
            command.extend(["--mode", mode])

            if mode == "auto":
                command.extend([
                    "--min-new-attempts",
                    str(min_new_attempts),
                ])

            if import_file:
                command.extend([
                    "--import-file",
                    str(import_file),
                ])

            if use_llm:
                command.append("--llm-report")

        print("\n🤖 Starting external Confucius trainer...")
        print("-" * 68)

        try:
            result = subprocess.run(
                command,
                cwd=str(PROJECT_DIR),
                check=False,
            )

            print("-" * 68)

            if result.returncode != 0:
                print(
                    f"❌ AI_Trainer.py returned code {result.returncode}."
                )
                return False

            print("✅ External trainer finished successfully.")

            # List-users does not create a new model.
            if not list_users:
                self.reload_brain_model()

            return True

        except Exception as error:
            print(
                "❌ External trainer error: "
                f"{type(error).__name__}: {error}"
            )
            return False

    # ==========================================================
    # MODE 8: DATABASE & BOOK SETTINGS
    # ==========================================================

    def database_settings_mode(self):
        while True:
            self.clear_screen()
            print("=" * 65)
            print("PENGATURAN DATABASE & BUKU")
            print("=" * 65)
            print(f"1. Ganti Database Kosa Kata (Saat ini: {os.path.basename(self.vocab_db_path)})")
            book_str = f"Book {self.active_book}" if self.active_book is not None else "Semua Buku"
            print(f"2. Filter Buku Pembelajaran (Saat ini: {book_str})")
            print("3. Lihat Struktur & Status Kedua Database")
            print("0. Kembali ke Menu Utama")
            print("=" * 65)

            c = input("\nPilih: ").strip()
            if c == "1":
                self.switch_vocab_db()
            elif c == "2":
                self.switch_active_book()
            elif c == "3":
                self.show_db_summary()
            elif c == "0":
                break

    def switch_vocab_db(self):
        print("\nPILIH DATABASE KOSA KATA:")
        print(f" 1. bahasa_book1_2.db (Book 1 & 2 - Rekomendasi)")
        print(f" 2. bahasa_database.db (Words Lama)")
        c = input("\nPilih [1/2]: ").strip()

        if c == "1" and os.path.exists(DB_BOOK1_2_DEFAULT):
            self.vocab_db_path = DB_BOOK1_2_DEFAULT
            if self.brain is not None:
                self.brain.set_database(self.vocab_db_path)
            print("\n✅ Berhasil beralih ke bahasa_book1_2.db")
        elif c == "2" and os.path.exists(DB_LEGACY_DEFAULT):
            self.vocab_db_path = DB_LEGACY_DEFAULT
            self.active_book = None
            if self.brain is not None:
                self.brain.set_database(self.vocab_db_path)
            print("\n✅ Berhasil beralih ke bahasa_database.db (Lama)")
        else:
            print("\nFile database tidak ditemukan.")
        time.sleep(1.2)

    def switch_active_book(self):
        books = self.get_available_books()
        if not books:
            print("\nTidak ada data buku di database aktif.")
            time.sleep(1)
            return

        print("\nPILIH FILTER BUKU:")
        print(" 0. Semua Buku")
        for b_id, b_name in books:
            print(f" {b_id}. {b_name}")

        try:
            choice = int(input("\nPilih: "))
            if choice == 0:
                self.active_book = None
                print("\nFilter: Semua Buku diaktifkan.")
            elif choice in [b[0] for b in books]:
                self.active_book = choice
                print(f"\nFilter: Book {choice} diaktifkan.")
        except ValueError:
            pass
        time.sleep(1.2)

    def show_db_summary(self):
        self.clear_screen()
        print("=" * 65)
        print("RINGKASAN STRUKTUR DUA DATABASE")
        print("=" * 65)

        for name, path in [("bahasa_database.db", self.grammar_db_path), ("bahasa_book1_2.db", DB_BOOK1_2_DEFAULT)]:
            print(f"\n[ {name} ]")
            if not os.path.exists(path):
                print("  Status: File tidak ditemukan")
                continue

            conn = sqlite3.connect(path)
            c = conn.cursor()
            c.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")
            tables = [r[0] for r in c.fetchall()]
            for t in tables:
                c.execute(f"SELECT COUNT(*) FROM {t}")
                cnt = c.fetchone()[0]
                print(f"  ├── {t:<18} ({cnt} baris)")
            conn.close()

        self.pause()

    def log_to_brain(self, word_id, is_correct, response_time, quiz_type="vocab"):
        if self.brain is not None and hasattr(self.brain, "log_attempt"):
            try:
                self.brain.log_attempt(
                    user_id=self.user_id,
                    word_id=word_id,
                    is_correct=is_correct,
                    response_time_sec=response_time,
                    quiz_type=quiz_type
                )
            except Exception as e:
                print("Log warning:", e)


    # ==========================================================
    # MODE 9: CONFUCIUS AI BUDDY (Gemini Integration)
    # ==========================================================

    def _call_brain_method(self, method_name, *args):
        """Safely call a Brain.py method from the menu."""
        if self.brain is None:
            return "Brain belum aktif."

        method = getattr(self.brain, method_name, None)

        if not callable(method):
            return (
                f"Method '{method_name}' tidak ditemukan di Brain.py. "
                "Pastikan Anda menggunakan Brain_Gemini_Fixed.py sebagai Brain.py."
            )

        try:
            return method(*args)
        except Exception as error:
            return (
                f"Error saat menjalankan {method_name}:\n"
                f"{type(error).__name__}: {error}"
            )


    def ai_buddy_mode(self):
        while True:
            self.clear_screen()
            print("=" * 65)
            print("🤖 CONFUCIUS AI LEARNING BUDDY (Powered by Gemini)")
            print("=" * 65)
            if self.brain is not None:
                if getattr(self.brain, "gemini_api_ready", False):
                    print(
                        f" Status : ✅ ONLINE | "
                        f"{getattr(self.brain, 'gemini_model', 'Gemini')}"
                    )
                else:
                    print(" Status : ❌ OFFLINE (local Confucius fallback tetap tersedia)")
            else:
                print(" Status : ❌ Brain.py tidak aktif")
            print("-" * 65)
            print(" 1. Tanya Bebas (Grammar, Perbedaan Kata, Percakapan)")
            print(" 2. Minta Trik Mengingat Kosa Kata (Mnemonic)")
            print(" 3. Evaluasi Kalimat Mandarin Anda")
            print(" 4. Laporan Coaching & Tips Belajar Personal")
            print(" 0. Kembali ke Menu Utama")
            print("=" * 65)

            pilihan = input("\nPilih menu [0-4]: ").strip()
            if pilihan == "1":
                q = input("\nTuliskan pertanyaan Anda untuk AI Buddy: ").strip()
                if q:
                    print("\n🤖 AI Buddy sedang berpikir...")
                    print("-" * 50)
                    print(self._call_brain_method("buddy_chat", q))
                self.pause()
            elif pilihan == "2":
                w = input("\nMasukkan karakter Mandarin yang ingin dijelaskan: ").strip()
                if w:
                    print("\n🤖 AI Buddy sedang menyiapkan trik mengingat...")
                    print("-" * 50)
                    print(self._call_brain_method("buddy_explain_word", w))
                self.pause()
            elif pilihan == "3":
                s = input("\nMasukkan kalimat Mandarin Anda: ").strip()
                g = input("Target grammar/pola kalimat (opsional): ").strip()
                if s:
                    print("\n🤖 AI Buddy sedang mengevaluasi...")
                    print("-" * 50)
                    print(self._call_brain_method("buddy_sentence_feedback", s, g))
                self.pause()
            elif pilihan == "4":
                print("\n🤖 AI Buddy sedang menganalisis performa Anda...")
                print("-" * 50)
                print(self._call_brain_method("buddy_coaching_report", self.user_id))
                self.pause()
            elif pilihan == "0":
                break

# ==============================================================
# START APPLICATION
# ==============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("CHINESE LEARNING SYSTEM")
    print("=" * 60)

    username = input("\nMasukkan User ID [default user001]: ").strip()
    if username == "":
        username = "user001"

    menu = BahasaLearningMenu(
        grammar_db=DB_GRAMMAR_DEFAULT,
        vocab_db=DB_BOOK1_2_DEFAULT,
        user_id=username
    )
    menu.run()
