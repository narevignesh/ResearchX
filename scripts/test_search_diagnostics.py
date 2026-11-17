import sqlite3

conn = sqlite3.connect('dataset/researchx_papers.db')
c = conn.cursor()
c.execute("""
    SELECT id, title, category_code, published_date 
    FROM papers 
    WHERE title LIKE '%leukemia%' 
       OR title LIKE '%lymphoma%' 
       OR title LIKE '%blood cancer%' 
       OR abstract LIKE '%blood cancer%'
       OR abstract LIKE '%leukemia%'
    LIMIT 15
""")
rows = c.fetchall()
print(f"Total matching papers found: {len(rows)}")
for r in rows:
    print(f"[{r[0]}] {r[1]} ({r[2]}) - {r[3]}")
conn.close()

