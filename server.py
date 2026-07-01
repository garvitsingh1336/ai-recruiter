import os
import json
from pathlib import Path
from fastapi import FastAPI, UploadFile, Form, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List

from src.jd_parser import parse_jd
from src.pdf_parser import parse_resume_to_candidate
from src.aggregator import _parse_all, TFIDFEngine, _score_one
from src.utils import load_config
from src.reasoning import generate_reasoning

app = FastAPI(title="AI Recruiter API")

# Ensure static directory exists
os.makedirs("static", exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
async def read_index():
    index_path = Path("static/index.html")
    if index_path.exists():
        return index_path.read_text(encoding="utf-8")
    return "<h1>AI Recruiter</h1><p>Static files not found.</p>"

@app.post("/api/rank")
async def rank_candidates(
    jd_text: str = Form(...),
    files: List[UploadFile] = File(...)
):
    try:
        config = load_config()
        weights = config.get("weights", {
            "semantic": 0.30,
            "structured": 0.45,
            "behavioral": 0.25,
        })
        
        role_profile = parse_jd(jd_text, config)
        
        raw_candidates = []
        for i, file in enumerate(files):
            content = await file.read()
            filename = file.filename.lower()
            
            if filename.endswith(".pdf"):
                candidate_id = f"CAND_PDF_{i:04d}"
                candidate = parse_resume_to_candidate(content, candidate_id)
                raw_candidates.append(candidate)
            
            elif filename.endswith(".json") or filename.endswith(".jsonl"):
                text = content.decode("utf-8")
                if filename.endswith(".json"):
                    data = json.loads(text)
                    if isinstance(data, list):
                        raw_candidates.extend(data)
                    else:
                        raw_candidates.append(data)
                else: # jsonl
                    for line in text.splitlines():
                        line = line.strip()
                        if line:
                            raw_candidates.append(json.loads(line))
            else:
                raise HTTPException(status_code=400, detail=f"Unsupported file type: {filename}")

        if not raw_candidates:
            raise HTTPException(status_code=400, detail="No candidates found in uploaded files.")

        parsed = _parse_all(raw_candidates)
        
        # TF-IDF
        engine = TFIDFEngine(max_features=8000, ngram_range=(1, 2))
        corpus = [role_profile["jd_text_blob"]] + [c["text_for_embedding"] for c in parsed]
        engine.fit(corpus)
        
        candidate_texts = [c["text_for_embedding"] for c in parsed]
        semantic_scores = engine.score_all(role_profile["jd_text_blob"], candidate_texts)
        
        results = []
        for i, candidate in enumerate(parsed):
            semantic = float(semantic_scores[i]) if i < len(semantic_scores) else 0.0
            result = _score_one(candidate, role_profile, config, weights, semantic)
            results.append(result)
            
        # Sort
        results.sort(key=lambda x: (-round(x["final_score"], 4), x["candidate_id"]))
        
        # Add reasoning and rank
        for rank_idx, result in enumerate(results):
            result["rank"] = rank_idx + 1
            reasoning = generate_reasoning(
                candidate=result["candidate"],
                role_profile=role_profile,
                structured_result=result["structured_detail"],
                behavioral_result=result["behavioral_detail"],
                semantic_score=result["semantic_score"],
                final_score=result["final_score"],
            )
            result["reasoning"] = reasoning

        # Return limited payload for UI
        ui_results = []
        for r in results:
            ui_results.append({
                "rank": r["rank"],
                "candidate_id": r["candidate_id"],
                "candidate_name": r["candidate_name"],
                "current_title": r["current_title"],
                "years_of_experience": r["years_of_experience"],
                "final_score": round(r["final_score"], 4),
                "reasoning": r["reasoning"],
                "scores": {
                    "semantic": round(r["semantic_score"], 4),
                    "structured": round(r["structured_score"], 4),
                    "behavioral": round(r["behavioral_score"], 4)
                }
            })
            
        return JSONResponse(content={"results": ui_results})
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
