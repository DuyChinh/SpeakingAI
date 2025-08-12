from typing import List

from models import ASRResult, Features, Score
from utils import count_fillers, clip_band


def extract_features(asr: ASRResult) -> Features:
    words = [w.word for w in asr.words if w.word.strip()]
    num_words = len(words)
    vocab = set([w.lower() for w in words])
    unique_words = len(vocab)
    duration = max(asr.duration, 1e-6)
    wpm = num_words / (duration / 60.0)

    # Tính pause từ khoảng cách giữa các word
    pauses: List[float] = []
    for i in range(1, len(asr.words)):
        gap = max(0.0, asr.words[i].start - asr.words[i - 1].end)
        pauses.append(gap)
    avg_pause = float(sum(pauses) / len(pauses)) if pauses else 0.0
    long_pause = [p for p in pauses if p >= 0.7]  # tạm coi >=700ms là dài
    long_pause_ratio = (len(long_pause) / len(pauses)) if pauses else 0.0

    ttr = (unique_words / num_words) if num_words else 0.0
    fillers = count_fillers(asr.text)

    return Features(
        duration=round(duration, 2),
        num_words=num_words,
        unique_words=unique_words,
        type_token_ratio=round(ttr, 3),
        wpm=round(wpm, 1),
        avg_pause=round(avg_pause, 2),
        long_pause_ratio=round(long_pause_ratio, 3),
        fillers=fillers,
    )


def score_baseline(f: Features) -> Score:
    # Fluency/Coherence (FC): dựa WPM, pause, fillers
    fc = 5.0
    if 90 <= f.wpm <= 130:
        fc += 1.5
    elif 70 <= f.wpm < 90 or 130 < f.wpm <= 160:
        fc += 0.8
    fc -= min(1.5, f.long_pause_ratio * 2.0)
    fc -= min(1.0, f.fillers * 0.05)
    fc = clip_band(fc)

    # Lexical Resource (LR): dựa TTR + unique words
    lr = 5.0
    if f.type_token_ratio >= 0.55:
        lr += 1.5
    elif f.type_token_ratio >= 0.45:
        lr += 0.8
    if f.unique_words >= 180:
        lr += 0.5
    lr = clip_band(lr)

    # Grammar Range & Accuracy (GRA): proxy từ độ dài transcript & tỉ lệ pause
    gra = 5.0
    if f.num_words >= 250:
        gra += 1.0
    elif f.num_words >= 180:
        gra += 0.5
    gra -= min(1.0, f.long_pause_ratio * 1.2)
    gra = clip_band(gra)

    # Pronunciation: proxy từ pause và wpm (đều quá nhanh/chậm → giảm)
    pron = 5.0
    if 90 <= f.wpm <= 140:
        pron += 1.0
    pron -= min(1.0, abs(f.wpm - 120) / 120)
    pron -= min(1.0, f.avg_pause / 1.2)
    pron = clip_band(pron)

    overall = round((fc + lr + gra + pron) / 4.0, 1)

    fb = make_feedback(f, fc, lr, gra, pron)
    return Score(fc=fc, lr=lr, gra=gra, pron=pron, overall=overall, feedback=fb)


def make_feedback(f: Features, fc: float, lr: float, gra: float, pron: float) -> str:
    hints = []
    if f.wpm < 90:
        hints.append("Tăng tốc độ nói một chút (mục tiêu ~110–130 wpm).")
    if f.wpm > 150:
        hints.append("Chậm lại một chút để rõ ràng hơn (~110–130 wpm).")
    if f.long_pause_ratio > 0.25:
        hints.append("Giảm khoảng ngắt dài; dùng liên từ để nối ý (moreover, however…).")
    if f.type_token_ratio < 0.45:
        hints.append("Đa dạng hoá từ vựng, thêm collocations/synonyms.")
    if f.num_words < 160:
        hints.append("Mở rộng câu trả lời thêm ví dụ/chi tiết để đạt 1.5–2 phút.")
    if f.fillers > 5:
        hints.append("Hạn chế filler như 'um/uh/like'; thay bằng tạm dừng ngắn.")
    if not hints:
        hints.append("Tiếp tục giữ mạch nói ổn định và từ vựng đa dạng.")
    return " ".join(hints)
