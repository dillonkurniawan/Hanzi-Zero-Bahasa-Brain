import sqlite3
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
import random
import time
import os
from pathlib import Path

# =============================================================
# DATABASE CONFIGURATION
# -------------------------------------------------------------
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
# =============================================================
PROJECT_DIR = Path(__file__).resolve().parent
DB_LEGACY = str(PROJECT_DIR / "bahasa_database.db")
DB_BOOK1_2 = str(PROJECT_DIR / "bahasa_book1_2.db")
DB_QUESTIONS = str(PROJECT_DIR / "mandarin-questions-bank-4800.db")

from Web_Server import (
    default_config,
    log_knowledge_attempt,
    make_knowledge_question,
    question_bank_levels,
)

def init_database(db_path=DB_LEGACY, word_csv="Bahasa_Word.csv", tense_csv="Bahasa_Tense.csv"):
    if os.path.exists(word_csv) and os.path.exists(tense_csv):
        # 1. Load both CSV files
        words_df = pd.read_csv(word_csv)
        tenses_df = pd.read_csv(tense_csv)

        # 2. Clean column names (lowercase and replace spaces with underscores)
        words_df.columns = words_df.columns.str.strip().str.lower().str.replace(" ", "_")
        tenses_df.columns = tenses_df.columns.str.strip().str.lower().str.replace(" ", "_")

        # Standardize non-English headers (e.g., '課' -> 'lesson', '文法' -> 'grammar')
        tenses_df = tenses_df.rename(columns={"課": "lesson", "文法": "grammar"})

        # 3. Connect to SQLite database (creates 'bahasa_database.db' automatically)
        conn = sqlite3.connect(db_path)

        # 4. Save each file into its own table
        words_df.to_sql("words", conn, if_exists="replace", index=False)
        tenses_df.to_sql("grammar_tenses", conn, if_exists="replace", index=False)

        print("Database built successfully with 2 tables!")

        cursor = conn.cursor()
        # Create table for logging user quiz attempts
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_logs (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT,
            word_id INTEGER,
            is_correct INTEGER,       -- 1 if user answered correctly, 0 if wrong
            response_time_sec REAL,   -- How fast the user answered
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(word_id) REFERENCES words(rowid)
        )
        ''')
        conn.commit()
        conn.close()
# 1. Feature Engineering: Extract features from your Bahasa words
def extract_word_features(db_path=None):
    if db_path is None:
        db_path = DB_BOOK1_2 if os.path.exists(DB_BOOK1_2) else DB_LEGACY
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT rowid as word_id, words, chapter, pinyin FROM words", conn)
    conn.close()
    
    # Feature 1: Word length
    df['word_length'] = df['words'].fillna('').apply(len)
    # Feature 2: Chapter level (higher chapter = harder word)
    df['chapter'] = df['chapter'].fillna(1.0)
    
    return df

# 2. Train the Machine Learning Model
def train_memory_model(training_logs_df):
    """
    training_logs_df columns:
    ['word_length', 'chapter', 'user_mastery', 'days_since_last_seen', 'is_correct']
    """
    X = training_logs_df[['word_length', 'chapter', 'user_mastery', 'days_since_last_seen']]
    y = training_logs_df['is_correct']
    
    model = LogisticRegression()
    model.fit(X, y)
    return model

print("ML Training pipeline ready.")

class BahasaQuizGame:
    def __init__(self, db_path=None):
        if db_path is None:
            self.db_path = DB_BOOK1_2 if os.path.exists(DB_BOOK1_2) else DB_LEGACY
        else:
            self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path)
        
    def get_random_quiz(self):
        cursor = self.conn.cursor()
        # Pick a word from your database
        cursor.execute("SELECT rowid, words, meaning, pinyin FROM words WHERE words IS NOT NULL ORDER BY RANDOM() LIMIT 1")
        word_id, word, meaning, pinyin = cursor.fetchone()
        
        # Pick 3 wrong options for multiple-choice quiz
        cursor.execute("SELECT meaning FROM words WHERE rowid != ? AND meaning IS NOT NULL ORDER BY RANDOM() LIMIT 3", (word_id,))
        wrong_options = [r[0] for r in cursor.fetchall()]
        
        options = wrong_options + [meaning]
        random.shuffle(options)
        
        return {
            "word_id": word_id,
            "word": word,
            "pinyin": pinyin,
            "correct_meaning": meaning,
            "options": options
        }

    def predict_computer_answer(self, word_difficulty, computer_level=0.8):
        """
        Simulates computer accuracy using ML probability logic:
        High computer_level + low difficulty = High success chance
        """
        success_probability = 1 / (1 + np.exp(word_difficulty - computer_level))
        return random.random() < success_probability


class BahasaTenseGame:
    def __init__(self, db_path="bahasa_database.db"):
        self.db_path = db_path
        self.user_score = 0
        self.computer_score = 0
        self.computer_skill = 0.75  # Tingkat akurasi komputer (75% jawaban benar)

    def get_connection(self):
        return sqlite3.connect(self.db_path)

    def fetch_quiz_questions(self, total_rounds=5):
        """Mengambil tata bahasa (grammar/tense) dan catatan/artinya dari database SQLite."""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Ambil grammar dan notes yang tidak kosong
        cursor.execute("""
            SELECT rowid, grammar, notes 
            FROM grammar_tenses 
            WHERE grammar IS NOT NULL AND notes IS NOT NULL AND notes != ''
            ORDER BY RANDOM()
        """)
        all_rows = cursor.fetchall()
        conn.close()

        if len(all_rows) < 4:
            print("Peringatan: Data tata bahasa di database kurang dari 4 opsi.")
            return []

        quizzes = []
        for row in all_rows[:total_rounds]:
            correct_id, grammar, correct_notes = row
            
            # Ambil 3 pilihan jawaban salah secara acak
            wrong_notes = [
                r[2] for r in all_rows 
                if r[0] != correct_id and r[2] != correct_notes
            ]
            selected_wrong = random.sample(wrong_notes, k=min(3, len(wrong_notes)))
            
            options = selected_wrong + [correct_notes]
            random.shuffle(options)
            
            quizzes.append({
                "grammar": grammar,
                "correct_answer": correct_notes,
                "options": options
            })
            
        return quizzes

    def play(self, total_rounds=5):
        """Menjalankan sesi pertandingan User vs Komputer."""
        quizzes = self.fetch_quiz_questions(total_rounds)
        if not quizzes:
            print("Gagal memuat pertanyaan dari database.")
            return

        print("=" * 60)
        print("🎮 PERTANDINGAN USER VS KOMPUTER: BAHASA TENSE QUIZ 🎮")
        print("=" * 60)
        print("Pilihlah arti/catatan tata bahasa yang tepat untuk tata bahasa Mandarin yang ditampilkan!\n")

        for round_num, q in enumerate(quizzes, 1):
            print(f"\n--- RONDE {round_num} / {total_rounds} ---")
            print(f"Tata Bahasa / Tense:  【 {q['grammar']} 】\n")
            
            # Tampilkan pilihan jawaban
            for idx, opt in enumerate(q['options'], 1):
                print(f"  {idx}. {opt}")

            # Input dari User
            user_choice = None
            while user_choice not in [1, 2, 3, 4]:
                try:
                    user_choice = int(input("\nJawaban Anda (1-4): "))
                except ValueError:
                    print("Harap masukkan angka 1 sampai 4.")

            user_answer = q['options'][user_choice - 1]
            user_correct = (user_answer == q['correct_answer'])

            # Simulasi Keputusan Komputer
            print("\n🤖 Komputer sedang berpikir...")
            time.sleep(1)
            
            # Komputer menjawab berdasarkan tingkat akurasi (computer_skill)
            if random.random() < self.computer_skill:
                computer_answer = q['correct_answer']
            else:
                wrong_options = [opt for opt in q['options'] if opt != q['correct_answer']]
                computer_answer = random.choice(wrong_options)

            computer_correct = (computer_answer == q['correct_answer'])

            # Evaluasi Hasil Ronde
            print("\n--- HASIL RONDE ---")
            print(f"Jawaban Benar : {q['correct_answer']}")
            
            if user_correct:
                print("👤 User     : ✅ BENAR (+1 Poin)")
                self.user_score += 1
            else:
                print(f"👤 User     : ❌ SALAH (Memilih: {user_answer})")

            if computer_correct:
                print("🤖 Komputer : ✅ BENAR (+1 Poin)")
                self.computer_score += 1
            else:
                print(f"🤖 Komputer : ❌ SALAH (Memilih: {computer_answer})")

            print(f"\nSkor Saat Ini -> User: {self.user_score} | Komputer: {self.computer_score}")
            time.sleep(1)

        # Pengumuman Pemenang
        print("\n" + "=" * 60)
        print("🏆 HASIL AKHIR PERTANDINGAN 🏆")
        print(f"Skor Akhir -> User: {self.user_score} | Komputer: {self.computer_score}")
        
        if self.user_score > self.computer_score:
            print("🎉 Selamat! Anda Memenangkan Pertandingan!")
        elif self.user_score < self.computer_score:
            print("🤖 Komputer Menang! Coba Lagi Untuk Mengalahkannya.")
        else:
            print("🤝 Pertandingan Berakhir Seri!")
        print("=" * 60)


class MandarinQuestionPractice:
    def __init__(self, user_id="user001", db_path=DB_QUESTIONS):
        self.user_id = user_id
        self.config = default_config()
        self.config["paths"]["question_db"] = str(Path(db_path).resolve())

    def play(self, total_rounds=10):
        bank = question_bank_levels(self.config)
        if not bank["levels"]:
            print("No proficiency levels are available in the question bank.")
            return

        print("\nProficiency levels:")
        for level in bank["levels"]:
            print(f" {level['level_id']}. {level['level_label']}")
        while True:
            try:
                level_id = int(input("\nChoose a level: ").strip())
                if any(level["level_id"] == level_id for level in bank["levels"]):
                    break
            except ValueError:
                pass
            print("Enter one of the listed level numbers.")

        print("\nQuestion sections:")
        print(" 0. All sections")
        for index, section in enumerate(bank["sections"], 1):
            print(f" {index}. {section}")
        while True:
            try:
                section_choice = int(input("Choose a section [0]: ").strip() or 0)
                if 0 <= section_choice <= len(bank["sections"]):
                    break
            except ValueError:
                pass
            print("Enter 0 or one of the listed section numbers.")
        section = (
            bank["sections"][section_choice - 1]
            if section_choice
            else None
        )

        try:
            total_rounds = int(input(f"Number of questions [{total_rounds}]: ") or total_rounds)
        except ValueError:
            print(f"Invalid number; using {total_rounds}.")
        total_rounds = max(1, total_rounds)

        score = 0
        for round_number in range(1, total_rounds + 1):
            question = make_knowledge_question(self.config, level_id, section)
            if question is None:
                print("No questions found for this level and section.")
                break

            print(f"\nQuestion {round_number}/{total_rounds}")
            print(f"Type: {question['question_type']}")
            print(f"{question['section']} · {question['source_chapter']}")
            print(question["question"])
            for option in question["options"]:
                print(f" {option['key']}. {option['text']}")

            choices = {str(index): chr(64 + index) for index in range(1, 5)}
            started_at = time.perf_counter()
            while True:
                choice = input("Your answer (1-4): ").strip()
                if choice in choices:
                    answer = choices[choice]
                    break
                print("Enter a number from 1 to 4.")
            response_time = time.perf_counter() - started_at
            result = log_knowledge_attempt(
                self.config,
                {
                    "user_id": self.user_id,
                    "question_id": question["question_id"],
                    "answer": answer,
                    "response_time_sec": response_time,
                },
            )
            correct_option = next(
                option
                for option in question["options"]
                if option["key"] == result["correct_answer"]
            )
            if result["is_correct"]:
                score += 1
                print("Correct!")
            else:
                print(f"Not quite. Correct answer: {result['correct_answer']}. {correct_option['text']}")
            print(result["explanation"])
            print(f"Feature: {result['target_feature']} · {response_time:.2f}s")

        print(f"\nPractice complete: {score}/{total_rounds} correct.")


if __name__ == "__main__":
    user_id = input("User ID [user001]: ").strip() or "user001"
    MandarinQuestionPractice(user_id=user_id).play()
