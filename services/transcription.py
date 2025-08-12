import os

from models import ASRResult, SegmentWord
from utils import normalize_text, has_cuda, get_optimal_whisper_settings, get_cpu_count

# ====== Whisper loader (lazy) ======
_model = None
_model_name, _device, _compute_type = get_optimal_whisper_settings()


def get_whisper():
    global _model
    if _model is not None:
        return _model
    try:
        from faster_whisper import WhisperModel
        print(f"Initializing Whisper with: model={_model_name}, device={_device}, compute_type={_compute_type}")
        
        # Tối ưu: thêm CPU threads cho macOS
        num_threads = get_cpu_count()
        
        # Sử dụng cài đặt tối ưu cho platform
        _model = WhisperModel(
            _model_name, 
            device=_device,
            compute_type=_compute_type,
            cpu_threads=num_threads,
            num_workers=min(2, num_threads // 2)  # Workers cho xử lý song song
        )
        return _model
    except Exception as e:
        raise RuntimeError(f"Không thể load Whisper: {e}")


def transcribe_wav(wav_path: str) -> ASRResult:
    model = get_whisper()
    # Tham số cân bằng tốc độ/chất lượng
    segments, info = model.transcribe(
        wav_path,
        language="en",
        beam_size=5,
        vad_filter=True,
        word_timestamps=True,
        condition_on_previous_text=False,
    )

    words: list[SegmentWord] = []
    all_text = []
    last_end = 0.0
    for seg in segments:
        if hasattr(seg, "words") and seg.words is not None:
            for w in seg.words:
                words.append(SegmentWord(word=w.word, start=w.start or 0.0, end=w.end or 0.0))
                last_end = max(last_end, w.end or 0.0)
        all_text.append(seg.text)
        last_end = max(last_end, seg.end)

    text = normalize_text(" ".join(all_text))
    return ASRResult(text=text, duration=last_end, words=words)
