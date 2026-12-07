"""Initialize the Happiness Lens database.

Usage:  python init_db.py
"""
from config import DATABASE_PATH
from database.database import init_db

if __name__ == "__main__":
    init_db()
    print(f"Database ready: {DATABASE_PATH}")
