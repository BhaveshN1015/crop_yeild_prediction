import sys
sys.path.append("src")
import database as db

df = db.fetch_all_predictions()
print(df)