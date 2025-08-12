import os
from typing import Optional

from models import Features, Score

# ====== Optional: LLM-enhanced feedback ======
LLM_API_BASE = os.getenv("LLM_API_BASE")  # ví dụ: https://api.your-llm.com/v1
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")


def llm_feedback(transcript: str, features: Features, base: Score) -> Optional[str]:
    if not (LLM_API_BASE and LLM_API_KEY):
        return None
    try:
        import requests
        prompt = build_rubric_prompt(transcript, features, base)
        payload = {
            "model": LLM_MODEL,
            "messages": [
                {"role": "system", "content": "You are an IELTS Speaking Part 2 examiner. Score objectively and give actionable feedback in Vietnamese."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }
        headers = {"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"}
        r = requests.post(f"{LLM_API_BASE}/chat/completions", json=payload, headers=headers, timeout=60)
        r.raise_for_status()
        data = r.json()
        content = data["choices"][0]["message"]["content"].strip()
        return content
    except Exception as e:
        print("LLM error:", e)
        return None


def build_rubric_prompt(transcript: str, features: Features, base: Score) -> str:
    return f"""
Bạn chấm IELTS Speaking Part 2. Dùng rubric 4 tiêu chí: Fluency & Coherence (FC), Lexical Resource (LR), Grammatical Range & Accuracy (GRA), Pronunciation (Pron).
Người nói nói liên tục khoảng {features.duration:.1f}s, {features.num_words} từ, WPM {features.wpm}, TTR {features.type_token_ratio}, filler {features.fillers}, tỉ lệ ngắt dài {features.long_pause_ratio}.

Transcript (không sửa lỗi):\n{transcript}\n
1) Nêu 4 điểm mạnh-yếu theo 4 tiêu chí.
2) Gợi ý chỉnh sửa CỤ THỂ (tối đa 6 bullet), ưu tiên collocations, cấu trúc câu, và cách nối ý.
3) Nếu cần ví dụ thay thế từ/cụm từ, đưa 3-5 gợi ý.
Ngắn gọn, bằng tiếng Việt.
Điểm baseline hiện tại: FC {base.fc}, LR {base.lr}, GRA {base.gra}, Pron {base.pron}, Overall {base.overall}.
""".strip()
