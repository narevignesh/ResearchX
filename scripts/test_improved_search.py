import sqlite3
import re

DB_PATH = 'dataset/researchx_papers.db'

MEDICAL_EXPANSIONS = {
    "blood cancer": ["leukemia", "lymphoma", "myeloma", "hematologic", "hematological", "aml", "all", "cll", "cml", "blood cancer"],
    "brain tumor": ["glioma", "glioblastoma", "meningioma", "brain tumor", "brain neoplasm"],
    "heart disease": ["cardiovascular", "myocardial infarction", "cardiac", "heart failure", "coronary"],
    "lung cancer": ["non-small cell lung cancer", "nsclc", "pulmonary nodule", "lung adenocarcinoma", "lung cancer"],
    "skin cancer": ["melanoma", "basal cell carcinoma", "squamous cell", "skin lesion", "skin cancer"]
}

CONFLICTING_MODIFIERS = {
    "blood cancer": ["pancreatic", "pancreas", "breast", "prostate", "colorectal", "colon", "gastric", "speech", "acoustic"],
    "brain tumor": ["lung", "breast", "skin", "pancreatic", "cardiac"],
    "lung cancer": ["brain", "prostate", "breast", "pancreatic"]
}

def search_scientific(query, top_k=10):
    q_lower = query.lower().strip()
    q_clean = re.sub(r"^(what\s+is|what\s+are|how\s+to|show\s+me|find\s+papers\s+on|papers\s+about|research\s+on|overview\s+of)\s+", "", q_lower)
    tokens = [t for t in re.findall(r"\b[a-zA-Z0-9\-]{2,}\b", q_clean) if t not in {"for", "and", "the", "with", "using", "based", "from"}]
    
    # Check medical / domain expansions
    expansions = []
    conflicts = []
    for concept, ex_list in MEDICAL_EXPANSIONS.items():
        if concept in q_clean or all(t in q_clean for t in concept.split()):
            expansions.extend(ex_list)
            conflicts.extend(CONFLICTING_MODIFIERS.get(concept, []))
            
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    
    # Build candidate FTS5 query
    clause_parts = [f'"{q_clean}"']
    if len(tokens) >= 2:
        clause_parts.append("(" + " AND ".join([f'"{t}"*' for t in tokens]) + ")")
    for ex in expansions[:4]:
        clause_parts.append(f'"{ex}"*')
        
    fts_query = " OR ".join(clause_parts)
    
    sql = """
    SELECT p.id, p.title, p.category_code, p.published_date, p.abstract,
           bm25(papers_fts, 10.0, 3.0, 1.0) as bm_score
    FROM papers_fts f
    JOIN papers p ON f.id = p.id
    WHERE papers_fts MATCH ?
    ORDER BY bm_score ASC
    LIMIT 100
    """
    
    c.execute(sql, (fts_query,))
    rows = c.fetchall()
    conn.close()
    
    candidates = []
    for r in rows:
        title = r["title"].lower()
        abstract = r["abstract"].lower()
        score = -float(r["bm_score"])
        
        # Topic relevance verification
        has_conflict = any(re.search(r"\b" + re.escape(conf) + r"\b", title) for conf in conflicts)
        if has_conflict:
            continue
            
        exact_phrase_title = q_clean in title
        exact_phrase_abs = q_clean in abstract
        
        expansion_hits_title = sum(1 for ex in expansions if re.search(r"\b" + re.escape(ex) + r"\b", title))
        expansion_hits_abs = sum(1 for ex in expansions if re.search(r"\b" + re.escape(ex) + r"\b", abstract))
        
        all_tokens_title = all(re.search(r"\b" + re.escape(t), title) for t in tokens)
        all_tokens_abs = all(re.search(r"\b" + re.escape(t), abstract) for t in tokens)
        
        # Compute calibrated scientific relevance
        relevance = 0.0
        match_type = "Related"
        
        if exact_phrase_title:
            relevance = 0.98
            match_type = "Exact Title Match"
        elif expansion_hits_title > 0:
            relevance = 0.95
            match_type = f"Target Entity Title Match ({expansions[0].title()})"
        elif all_tokens_title:
            relevance = 0.92
            match_type = "All Query Terms in Title"
        elif exact_phrase_abs:
            relevance = 0.88
            match_type = "Exact Phrase in Abstract"
        elif expansion_hits_abs > 0 and any(t in title for t in tokens):
            relevance = 0.85
            match_type = "Target Disease & Concept Match"
        elif all_tokens_abs:
            relevance = 0.80
            match_type = "All Query Terms in Abstract"
        else:
            relevance = min(0.65, max(0.30, score / 40.0))
            match_type = "Partial Contextual Match"
            
        # Filter low relevance
        if relevance < 0.60:
            continue
            
        candidates.append({
            "id": r["id"],
            "title": r["title"].replace("\n", " "),
            "category": r["category_code"],
            "relevance": relevance,
            "match_type": match_type,
            "bm_score": score
        })
        
    candidates.sort(key=lambda x: (x["relevance"], x["bm_score"]), reverse=True)
    return candidates[:top_k]

if __name__ == "__main__":
    results = search_scientific("what is blood cancer", top_k=10)
    print(f"Results for 'what is blood cancer' ({len(results)} found):")
    for idx, r in enumerate(results, 1):
        print(f"{idx}. [{r['id']}] {r['title']} ({r['category']}) | Rel: {r['relevance']*100:.0f}% | {r['match_type']}")
