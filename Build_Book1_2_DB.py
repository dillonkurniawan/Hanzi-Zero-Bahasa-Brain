# Build_Book1_2_DB.py
# Build a SQLite database for Chinese Learning Book 1 and Book 2
#
# Source columns:
# Words, Meaning, Chapter, Part, Pinyin, Zhuyin,
# Reading Material, Pinyin Version, Book
#
# Compatible with Main.py / Brain.py / Menu.py queries that use:
# words, meaning, chapter, pinyin and rowid.

import sqlite3
import pandas as pd
import re
from pathlib import Path

SOURCE_FILE = "Bahasa_Word.csv"
DB_FILE = "bahasa_book1_2.db"


def clean_text(value):
    if pd.isna(value):
        return None

    value = str(value).strip()

    if value == "":
        return None

    return value


def load_source(source_file):
    print(f"Reading source: {source_file}")

    df = pd.read_csv(source_file)

    # Clean column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    required_columns = [
        "words",
        "meaning",
        "chapter",
        "part",
        "pinyin",
        "zhuyin",
        "reading_material",
        "pinyin_version",
        "book"
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(missing)
        )

    # Book number appears only at the beginning of each book block.
    # Forward-fill it so every row belongs explicitly to Book 1 or Book 2.
    df["book"] = pd.to_numeric(
        df["book"],
        errors="coerce"
    ).ffill()

    # Keep only Book 1 and Book 2.
    df = df[
        df["book"].isin([1, 2])
    ].copy()

    # Remove rows such as "Chapter 2" / "Chapter 6(book 2-2 chapter 1)".
    is_chapter_header = (
        df["words"]
        .fillna("")
        .astype(str)
        .str.match(r"(?i)^\s*chapter\b")
    )

    df = df[
        ~is_chapter_header
    ].copy()

    # Remove blank word rows.
    df = df[
        df["words"].notna()
    ].copy()

    # Convert numeric columns.
    df["book"] = (
        pd.to_numeric(df["book"], errors="coerce")
        .astype("Int64")
    )

    df["chapter"] = (
        pd.to_numeric(df["chapter"], errors="coerce")
        .astype("Int64")
    )

    df["part"] = (
        pd.to_numeric(df["part"], errors="coerce")
        .astype("Int64")
    )

    # Clean text fields.
    text_columns = [
        "words",
        "meaning",
        "pinyin",
        "zhuyin",
        "reading_material",
        "pinyin_version"
    ]

    for column in text_columns:
        df[column] = df[column].apply(clean_text)

    return df


def create_schema(conn):
    cursor = conn.cursor()

    cursor.execute("PRAGMA foreign_keys = ON")

    # ---------------------------------------------------------
    # BOOKS
    # ---------------------------------------------------------
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS books (
            book_id INTEGER PRIMARY KEY,
            book_name TEXT NOT NULL,
            description TEXT
        )
    """)

    # ---------------------------------------------------------
    # CHAPTERS
    # ---------------------------------------------------------
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chapters (
            chapter_id INTEGER PRIMARY KEY AUTOINCREMENT,
            book INTEGER NOT NULL,
            chapter INTEGER NOT NULL,
            display_name TEXT NOT NULL,

            UNIQUE(book, chapter),

            FOREIGN KEY(book)
                REFERENCES books(book_id)
                ON DELETE CASCADE
        )
    """)

    # ---------------------------------------------------------
    # WORDS
    #
    # Important:
    # word_id is INTEGER PRIMARY KEY and therefore aliases SQLite rowid.
    # Existing code using SELECT rowid FROM words can keep working.
    # ---------------------------------------------------------
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS words (
            word_id INTEGER PRIMARY KEY AUTOINCREMENT,

            words TEXT NOT NULL,
            meaning TEXT,

            book INTEGER NOT NULL,
            chapter INTEGER NOT NULL,
            part INTEGER,

            pinyin TEXT,
            zhuyin TEXT,

            reading_material TEXT,
            pinyin_version TEXT,

            FOREIGN KEY(book)
                REFERENCES books(book_id)
                ON DELETE CASCADE
        )
    """)

    # ---------------------------------------------------------
    # READING MATERIALS
    # ---------------------------------------------------------
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reading_materials (
            reading_id INTEGER PRIMARY KEY AUTOINCREMENT,

            book INTEGER NOT NULL,
            chapter INTEGER NOT NULL,

            source_word_id INTEGER,

            reading_material TEXT NOT NULL,
            pinyin_version TEXT,

            FOREIGN KEY(book)
                REFERENCES books(book_id)
                ON DELETE CASCADE,

            FOREIGN KEY(source_word_id)
                REFERENCES words(word_id)
                ON DELETE SET NULL
        )
    """)

    # ---------------------------------------------------------
    # USER LOGS
    #
    # Kept here so Brain.py can log Book 1 / Book 2 practice.
    # ---------------------------------------------------------
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS user_logs (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,

            user_id TEXT NOT NULL,
            word_id INTEGER NOT NULL,

            is_correct INTEGER NOT NULL
                CHECK(is_correct IN (0, 1)),

            response_time_sec REAL,

            quiz_type TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY(word_id)
                REFERENCES words(word_id)
                ON DELETE CASCADE
        )
    """)

    # ---------------------------------------------------------
    # INDEXES
    # ---------------------------------------------------------
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_words_book_chapter
        ON words(book, chapter)
    """)

    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_words_word
        ON words(words)
    """)

    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_logs_user_word
        ON user_logs(user_id, word_id)
    """)

    conn.commit()


def reset_content(conn):
    cursor = conn.cursor()

    # Delete child tables first because foreign keys are enabled.
    cursor.execute("DELETE FROM user_logs")
    cursor.execute("DELETE FROM reading_materials")
    cursor.execute("DELETE FROM words")
    cursor.execute("DELETE FROM chapters")
    cursor.execute("DELETE FROM books")

    # Reset AUTOINCREMENT counters when available.
    try:
        cursor.execute("""
            DELETE FROM sqlite_sequence
            WHERE name IN (
                'chapters',
                'words',
                'reading_materials',
                'user_logs'
            )
        """)
    except sqlite3.OperationalError:
        pass

    conn.commit()


def insert_books(conn):
    cursor = conn.cursor()

    books = [
        (
            1,
            "Book 1",
            "Chinese vocabulary data from Book 1."
        ),
        (
            2,
            "Book 2",
            "Chinese vocabulary data from Book 2."
        )
    ]

    cursor.executemany("""
        INSERT INTO books (
            book_id,
            book_name,
            description
        )
        VALUES (?, ?, ?)
    """, books)

    conn.commit()


def insert_chapters(conn, df):
    cursor = conn.cursor()

    chapters = (
        df[["book", "chapter"]]
        .dropna()
        .drop_duplicates()
        .sort_values(["book", "chapter"])
    )

    for _, row in chapters.iterrows():
        book = int(row["book"])
        chapter = int(row["chapter"])

        display_name = (
            f"Book {book} - Chapter {chapter}"
        )

        cursor.execute("""
            INSERT INTO chapters (
                book,
                chapter,
                display_name
            )
            VALUES (?, ?, ?)
        """, (
            book,
            chapter,
            display_name
        ))

    conn.commit()


def insert_words(conn, df):
    cursor = conn.cursor()

    word_id_map = {}

    for dataframe_index, row in df.iterrows():
        cursor.execute("""
            INSERT INTO words (
                words,
                meaning,
                book,
                chapter,
                part,
                pinyin,
                zhuyin,
                reading_material,
                pinyin_version
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            row["words"],
            row["meaning"],
            int(row["book"]),
            int(row["chapter"]),
            (
                int(row["part"])
                if pd.notna(row["part"])
                else None
            ),
            row["pinyin"],
            row["zhuyin"],
            row["reading_material"],
            row["pinyin_version"]
        ))

        word_id_map[dataframe_index] = cursor.lastrowid

    conn.commit()

    return word_id_map


def insert_reading_materials(conn, df, word_id_map):
    cursor = conn.cursor()

    reading_rows = df[
        df["reading_material"].notna()
    ]

    for dataframe_index, row in reading_rows.iterrows():
        cursor.execute("""
            INSERT INTO reading_materials (
                book,
                chapter,
                source_word_id,
                reading_material,
                pinyin_version
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            int(row["book"]),
            int(row["chapter"]),
            word_id_map[dataframe_index],
            row["reading_material"],
            row["pinyin_version"]
        ))

    conn.commit()


def show_summary(conn):
    cursor = conn.cursor()

    print("\n" + "=" * 65)
    print("DATABASE SUMMARY")
    print("=" * 65)

    cursor.execute("""
        SELECT
            book,
            COUNT(*) AS total_words,
            COUNT(DISTINCT chapter) AS total_chapters
        FROM words
        GROUP BY book
        ORDER BY book
    """)

    for book, total_words, total_chapters in cursor.fetchall():
        print(
            f"Book {book}: "
            f"{total_words} vocabulary rows, "
            f"{total_chapters} chapters"
        )

    cursor.execute("""
        SELECT COUNT(*)
        FROM reading_materials
    """)

    reading_count = cursor.fetchone()[0]

    print(
        f"Reading materials: {reading_count}"
    )

    print("\nTables:")

    cursor.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
          AND name NOT LIKE 'sqlite_%'
        ORDER BY name
    """)

    for row in cursor.fetchall():
        print(" -", row[0])

    print("\nSample Book 1 vocabulary:")

    cursor.execute("""
        SELECT
            word_id,
            words,
            meaning,
            chapter,
            part,
            pinyin
        FROM words
        WHERE book = 1
        ORDER BY word_id
        LIMIT 5
    """)

    for row in cursor.fetchall():
        print(row)

    print("\nSample Book 2 vocabulary:")

    cursor.execute("""
        SELECT
            word_id,
            words,
            meaning,
            chapter,
            part,
            pinyin
        FROM words
        WHERE book = 2
        ORDER BY word_id
        LIMIT 5
    """)

    for row in cursor.fetchall():
        print(row)


def build_database(
    source_file=SOURCE_FILE,
    db_file=DB_FILE
):
    df = load_source(source_file)

    print(
        f"Valid vocabulary rows found: {len(df)}"
    )

    conn = sqlite3.connect(db_file)

    try:
        create_schema(conn)
        reset_content(conn)
        insert_books(conn)
        insert_chapters(conn, df)

        word_id_map = insert_words(
            conn,
            df
        )

        insert_reading_materials(
            conn,
            df,
            word_id_map
        )

        show_summary(conn)

        print("\n" + "=" * 65)
        print("DATABASE BUILT SUCCESSFULLY")
        print("=" * 65)
        print(f"Database file: {db_file}")

    finally:
        conn.close()


if __name__ == "__main__":
    build_database()
