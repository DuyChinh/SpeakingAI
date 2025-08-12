import os
import re
import subprocess
import platform
from typing import Optional, Set, Tuple

from fastapi import HTTPException


FILLERS: Set[str] = {
    "uh", "um", "erm", "hmm", "ah", "eh",
    "like", "you know", "i mean", "sort of", "kind of",
}


def normalize_text(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def count_fillers(text: str) -> int:
    t = text.lower()
    # Đếm cả cụm 2 từ như "you know", "i mean"
    cnt = 0
    for f in FILLERS:
        cnt += t.count(f)
    return cnt


def ensure_wav_16k_mono(in_path: str) -> str:
    """Dùng ffmpeg để chuyển mọi định dạng về WAV PCM 16kHz mono."""
    out_path = in_path + ".wav"
    # Tối ưu tham số ffmpeg cho macOS
    cmd = [
        "ffmpeg", "-y",
        "-i", in_path,
        "-ac", "1",
        "-ar", "16000",
        "-vn",
    ]
    
    # Thêm tham số tối ưu cho macOS
    if is_macos():
        cmd.extend(["-threads", str(get_cpu_count())])
    
    cmd.append(out_path)
    
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return out_path
    except subprocess.CalledProcessError as e:
        raise HTTPException(status_code=400, detail=f"ffmpeg chuyển đổi thất bại: {e}")


def safe_unlink(p: Optional[str]):
    try:
        if p and os.path.exists(p):
            os.unlink(p)
    except Exception:
        pass


def has_cuda() -> bool:
    # macOS không hỗ trợ CUDA, trả về False luôn nếu là macOS
    if is_macos():
        return False
        
    try:
        import torch  # type: ignore
        return torch.cuda.is_available()
    except Exception:
        return False


def is_macos() -> bool:
    """Kiểm tra xem hệ thống có phải là macOS không."""
    return platform.system() == "Darwin"


def get_optimal_whisper_settings() -> Tuple[str, str, str]:
    """Trả về các cài đặt tối ưu cho Whisper dựa trên hệ thống."""
    model = os.getenv("WHISPER_MODEL", "medium")
    device = os.getenv("WHISPER_DEVICE", "auto")
    compute_type = os.getenv("WHISPER_COMPUTE", "auto")
    
    # Tối ưu cho macOS (CPU-only)
    if is_macos():
        # Giảm model size nếu user chưa chỉ định
        if "WHISPER_MODEL" not in os.environ:
            model = "small"  # model nhỏ hơn, nhanh hơn trên CPU
        
        device = "cpu"  # Luôn dùng CPU trên macOS
        
        # Float16 thường nhanh hơn trên CPU của Apple Silicon
        if "WHISPER_COMPUTE" not in os.environ and platform.processor() == "arm":
            compute_type = "float16"
    
    return model, device, compute_type


def get_cpu_count() -> int:
    """Lấy số lượng CPU core để tối ưu đa luồng."""
    try:
        import multiprocessing
        return max(1, multiprocessing.cpu_count() - 1)  # Để lại 1 core cho hệ thống
    except:
        return 2  # Giá trị mặc định an toàn


def clip_band(x: float) -> float:
    # IELTS band 0–9, nhưng baseline của ta thường 4.5–8.0
    return round(max(4.0, min(8.5, x)) * 2) / 2
