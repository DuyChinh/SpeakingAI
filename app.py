import os
import tempfile

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from models import ScoreResponse
from utils import ensure_wav_16k_mono, safe_unlink
from services.transcription import transcribe_wav
from services.scoring import extract_features, score_baseline
from services.llm import llm_feedback

# ====== FastAPI setup ======
app = FastAPI(title="IELTS Speaking AI Service (MVP)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ====== API endpoints ======
@app.post("/transcribe")
async def api_transcribe(audio: UploadFile = File(...)):
    try:
        with tempfile.NamedTemporaryFile(delete=False) as f:
            raw_path = f.name
            content = await audio.read()
            f.write(content)
        wav = ensure_wav_16k_mono(raw_path)
        asr = transcribe_wav(wav)
        feats = extract_features(asr)
        return {
            "transcript": asr.text,
            "duration": asr.duration,
            "features": feats.dict(),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        safe_unlink(raw_path)
        safe_unlink(wav)


@app.post("/score", response_model=ScoreResponse)
async def api_score(audio: UploadFile = File(...)):
    try:
        with tempfile.NamedTemporaryFile(delete=False) as f:
            raw_path = f.name
            content = await audio.read()
            f.write(content)
        wav = ensure_wav_16k_mono(raw_path)
        asr = transcribe_wav(wav)
        feats = extract_features(asr)
        base = score_baseline(feats)
        extra = llm_feedback(asr.text, feats, base)
        if extra:
            base.feedback = extra
        return ScoreResponse(transcript=asr.text, features=feats, score=base)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        safe_unlink(raw_path)
        safe_unlink(wav)


# ====== requirements.txt helper ======
requirements_txt = """
fastapi==0.111.0
uvicorn[standard]==0.30.0
faster-whisper==1.0.1
pydantic==2.7.1
numpy==1.26.4
python-multipart==0.0.9
requests==2.32.2
""".strip()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-req", action="store_true", help="Ghi requirements.txt ra thư mục hiện tại")
    args = parser.parse_args()
    if args.write_req:
        with open("requirements.txt", "w", encoding="utf-8") as f:
            f.write(requirements_txt + "\n")
        print("Đã ghi requirements.txt")
    else:
        import uvicorn
        uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
