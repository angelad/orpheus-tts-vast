import io
import os
import re
import threading
import time
from typing import Optional

import numpy as np
import requests
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from snac import SNAC

LLAMA_PORT = int(os.environ.get('LLAMA_PORT', '8081'))
LLAMA_URL = f'http://127.0.0.1:{LLAMA_PORT}'

START_OF_HUMAN = 128259
BOS_TOKEN = 128000
EOT_TOKEN = 128009
END_OF_HUMAN = 128260
START_OF_AI = 128261
START_OF_SPEECH = 128257
END_OF_SPEECH = 128258
AUDIO_CODE_BASE = 128266
CB_WIDTH = 4096
SAMPLE_RATE = 24000

VOICE_ALIASES = {
    'maria': 'maria',
    'maria-narrated': 'maria-narrated',
    'giulia': 'giulia',
    'javi': 'javi',
    'sergio': 'sergio',
    'pietro': 'pietro',
    'carlo': 'carlo',
    # Compatibility with existing SillyTavern vast-qwen3-* voice selections
    'shiro': 'maria',
    'shiro-es': 'maria',
    'shiro-whisper': 'maria',
    'orphie': 'maria',
    'orphie-es': 'maria',
    'orphie-whisper': 'maria',
    'stokie': 'maria',
    'stokie-es': 'maria',
    'stokie-whisper': 'maria',
    'valeria': 'maria',
    'valeria-es': 'maria',
    'valeria-whisper': 'maria',
    'whisper': 'maria',
    'luna': 'giulia',
    'luna-es': 'giulia',
    'luna-whisper': 'giulia',
    'sofia': 'giulia',
    'sofia-es': 'giulia',
    'sofia-whisper': 'giulia',
    'narrator': 'javi',
    'narrator-es': 'javi',
    'narrator-en': 'javi',
    'shiro-en': 'maria',
    'shiro-whisper-en': 'maria',
    'orphie-en': 'giulia',
    'orphie-whisper-en': 'giulia',
}

ORPHEUS_TAG_MAP = {
    'ríe': '<laugh>',
    'rie': '<laugh>',
    'carcajada': '<laugh>',
    'laughs': '<laugh>',
    'laugh': '<laugh>',
    'risita': '<chuckle>',
    'coqueta': '<chuckle>',
    'giggles': '<chuckle>',
    'chuckles': '<chuckle>',
    'chuckle': '<chuckle>',
    'feliz': '<chuckle>',
    'emocionada': '<chuckle>',
    'suspira': '<sigh>',
    'triste': '<sigh>',
    'sighs': '<sigh>',
    'sigh': '<sigh>',
    'jadea': '<gasp>',
    'jadeo': '<gasp>',
    'jadeando': '<gasp>',
    'agitada': '<gasp>',
    'sorprendida': '<gasp>',
    'asustada': '<gasp>',
    'gasps': '<gasp>',
    'gasp': '<gasp>',
    'panting': '<gasp>',
    'nerviosa': '<sigh>',
    'nervioso': '<sigh>',
    'gime': '<groan>',
    'gemido': '<groan>',
    'gemidos': '<groan>',
    'temblando': '<groan>',
    'suplica': '<groan>',
    'moans': '<groan>',
    'moaning': '<groan>',
    'groan': '<groan>',
    'llorando': '<sniffle>',
    'crying': '<sniffle>',
    'sniffle': '<sniffle>',
    'tose': '<cough>',
    'cough': '<cough>',
    'bosteza': '<yawn>',
    'yawn': '<yawn>',
}

WHISPER_TRIGGER_TAGS = {
    'susurro', 'susurrando', 'suave', 'tímida', 'timida',
    'whispering', 'whispers', 'soft',
}

app = FastAPI(title='Orpheus 3B Spanish TTS Worker')
_snac_lock = threading.Lock()
_snac_model = None
_http = requests.Session()


def get_snac():
    global _snac_model
    if _snac_model is None:
        torch.set_num_threads(min(8, os.cpu_count() or 4))
        _snac_model = SNAC.from_pretrained('hubertsiuzdak/snac_24khz').eval()
    return _snac_model


def convert_tags_to_orpheus(text: str) -> tuple[str, bool]:
    """Translate Spanish [bracket] tags to Orpheus native <tags> and flag whisper cues."""
    is_intimate = False

    def _repl(match):
        nonlocal is_intimate
        tag = match.group(1).strip().lower()
        if tag in WHISPER_TRIGGER_TAGS:
            is_intimate = True
            return ''
        mapped = ORPHEUS_TAG_MAP.get(tag)
        if mapped:
            return f' {mapped} '
        return ''

    cleaned = re.sub(r'\[([^\]]{1,40})\]', _repl, text or '')
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned, is_intimate


def split_narration_dialogue(text: str) -> list[tuple[bool, str]]:
    """Split *intimate narration* and spoken dialogue into ordered segments."""
    raw_parts = re.split(r'(\*[^*]+\*)', text or '')
    segments: list[tuple[bool, str]] = []
    for part in raw_parts:
        s = part.strip()
        if not s:
            continue
        is_narration = s.startswith('*') and s.endswith('*') and len(s) >= 2
        if is_narration:
            s = s[1:-1].strip()
        else:
            s = s.strip('"\u201c\u201d\u00ab\u00bb').strip()
        s = re.sub(r'\*+', '', s).strip()
        if not s or not re.search(r'[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]', s):
            continue
        if segments and segments[-1][0] == is_narration:
            segments[-1] = (is_narration, f'{segments[-1][1]} {s}')
        else:
            segments.append((is_narration, s))
    if len(segments) > 6:
        head = segments[:5]
        tail_is_narration = segments[5][0]
        tail_text = ' '.join(seg[1] for seg in segments[5:])
        head.append((tail_is_narration, tail_text))
        segments = head
    return segments


def chunk_long_text(text: str, max_chars: int = 260) -> list[str]:
    text = re.sub(r'\s+', ' ', text or '').strip()
    if len(text) <= max_chars:
        return [text] if text else []
    sentences = re.split(r'(?<=[.!?…])\s+', text)
    chunks: list[str] = []
    cur = ''
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ''
            words = sent.split(' ')
            sub = ''
            for w in words:
                if len(sub) + len(w) + 1 > max_chars and sub:
                    chunks.append(sub)
                    sub = w
                else:
                    sub = f'{sub} {w}'.strip()
            if sub:
                chunks.append(sub)
        elif len(cur) + len(sent) + 1 > max_chars and cur:
            chunks.append(cur)
            cur = sent
        else:
            cur = f'{cur} {sent}'.strip()
    if cur:
        chunks.append(cur)
    return chunks


def _fade_edges(wav: np.ndarray, sr: int = SAMPLE_RATE, ms: float = 10.0) -> np.ndarray:
    n = min(int(sr * ms / 1000.0), len(wav) // 4)
    if n <= 1:
        return wav
    out = wav.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def apply_intimate_narration_fx(wav: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Apply Option B intimate close-mic warmth and softer level (-4.2 dB) for *narration*."""
    if len(wav) == 0:
        return wav.astype(np.float32)
    x = wav.astype(np.float32) - float(np.mean(wav))
    n = len(x)
    freqs = np.fft.rfftfreq(n, 1.0 / float(sr))
    spec = np.fft.rfft(x)
    h_lp = 1.0 / np.sqrt(1.0 + (freqs / 4200.0) ** 2)
    h_bass = 1.0 / np.sqrt(1.0 + (freqs / 260.0) ** 4)
    h_total = (0.45 + 0.55 * h_lp + 0.12 * h_bass).astype(np.float32)
    y = np.fft.irfft(spec * h_total, n=n).astype(np.float32)
    y = y - float(np.mean(y))
    peak0 = max(float(np.max(np.abs(y))), 1e-6)
    y = np.tanh((y / peak0) * 1.25).astype(np.float32)
    y = y - float(np.mean(y))
    rms = float(np.sqrt(np.mean(y * y)))
    if rms > 1e-6:
        gain = min(0.055 / rms, 0.52 / max(float(np.max(np.abs(y))), 1e-6))
        y = y * gain
    peak = float(np.max(np.abs(y)))
    if peak > 0.52:
        y = y * (0.52 / peak)
    return _fade_edges(y, sr, ms=10.0)


def normalize_dialogue_audio(wav: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    if len(wav) == 0:
        return wav.astype(np.float32)
    y = wav.astype(np.float32) - float(np.mean(wav))
    rms = float(np.sqrt(np.mean(y * y)))
    if rms > 1e-6:
        gain = min(0.095 / rms, 0.90 / max(float(np.max(np.abs(y))), 1e-6))
        y = y * gain
    peak = float(np.max(np.abs(y)))
    if peak > 0.90:
        y = y * (0.90 / peak)
    return _fade_edges(y, sr, ms=10.0)


def decode_audio_ids_to_codes(audio_ids: list[int]) -> Optional[tuple[list[int], list[int], list[int]]]:
    """De-interleave Orpheus 7-token frames into SNAC 3-layer codebooks (0..4095)."""
    num_frames = len(audio_ids) // 7
    if num_frames <= 0:
        return None
    codes_0: list[int] = []
    codes_1: list[int] = []
    codes_2: list[int] = []
    for j in range(num_frames):
        base = 7 * j
        c0 = audio_ids[base + 0] - AUDIO_CODE_BASE
        c1_a = audio_ids[base + 1] - (AUDIO_CODE_BASE + CB_WIDTH)
        c2_a = audio_ids[base + 2] - (AUDIO_CODE_BASE + 2 * CB_WIDTH)
        c2_b = audio_ids[base + 3] - (AUDIO_CODE_BASE + 3 * CB_WIDTH)
        c1_b = audio_ids[base + 4] - (AUDIO_CODE_BASE + 4 * CB_WIDTH)
        c2_c = audio_ids[base + 5] - (AUDIO_CODE_BASE + 5 * CB_WIDTH)
        c2_d = audio_ids[base + 6] - (AUDIO_CODE_BASE + 6 * CB_WIDTH)
        frame_vals = (c0, c1_a, c1_b, c2_a, c2_b, c2_c, c2_d)
        if any(v < 0 or v >= CB_WIDTH for v in frame_vals):
            continue
        codes_0.append(c0)
        codes_1.extend((c1_a, c1_b))
        codes_2.extend((c2_a, c2_b, c2_c, c2_d))
    if not codes_0:
        return None
    return codes_0, codes_1, codes_2


def _extract_audio_token_ids(comp_json: dict) -> list[int]:
    raw_tokens = comp_json.get('tokens')
    if isinstance(raw_tokens, list) and raw_tokens:
        ids = [int(t) for t in raw_tokens if isinstance(t, int) and t >= AUDIO_CODE_BASE]
        if ids:
            return ids
    content = comp_json.get('content') or ''
    matches = re.findall(r'<custom_token_(\d+)>', content)
    out = []
    for m in matches:
        num = int(m)
        if num >= 10:
            out.append(128256 + num)
    return out


def synthesize_chunk(speaker: str, text: str, temperature: float) -> np.ndarray:
    tok_res = _http.post(
        f'{LLAMA_URL}/tokenize',
        json={'content': f'{speaker}: {text}', 'add_special': False},
        timeout=30,
    )
    tok_res.raise_for_status()
    text_tokens = [int(t) for t in (tok_res.json().get('tokens') or [])]
    if not text_tokens:
        return np.zeros(0, dtype=np.float32)

    prompt_ids = [START_OF_HUMAN, BOS_TOKEN] + text_tokens + [EOT_TOKEN, END_OF_HUMAN, START_OF_AI, START_OF_SPEECH]
    n_predict = min(2400, max(420, len(text) * 14))

    comp_res = _http.post(
        f'{LLAMA_URL}/completion',
        json={
            'prompt': prompt_ids,
            'n_predict': n_predict,
            'temperature': temperature,
            'top_p': 0.90,
            'repeat_penalty': 1.12,
            'stop': ['<custom_token_2>', '<|eot_id|>', '<|end_of_text|>'],
            'return_tokens': True,
            'stream': False,
        },
        timeout=90,
    )
    comp_res.raise_for_status()
    audio_ids = _extract_audio_token_ids(comp_res.json())
    decoded = decode_audio_ids_to_codes(audio_ids)
    if decoded is None:
        return np.zeros(0, dtype=np.float32)

    c0, c1, c2 = decoded
    with _snac_lock, torch.inference_mode():
        snac = get_snac()
        t_codes = [
            torch.tensor(c0, dtype=torch.long).unsqueeze(0),
            torch.tensor(c1, dtype=torch.long).unsqueeze(0),
            torch.tensor(c2, dtype=torch.long).unsqueeze(0),
        ]
        wav = snac.decode(t_codes).squeeze().detach().cpu().numpy().astype(np.float32)
    return wav


class SpeechRequest(BaseModel):
    input: str
    voice: str = 'maria'
    instructions: Optional[str] = None
    language: Optional[str] = None
    speed: Optional[float] = 1.0
    response_format: Optional[str] = 'wav'


@app.on_event('startup')
def warmup():
    for _ in range(90):
        try:
            r = _http.get(f'{LLAMA_URL}/health', timeout=2)
            if r.ok:
                break
        except Exception:
            pass
        time.sleep(1)

    get_snac()
    wav = synthesize_chunk('maria', 'Hola.', temperature=0.55)
    if len(wav) == 0:
        raise RuntimeError('Orpheus warmup synthesis returned empty audio')
    print(f'Orpheus-TTS ready (warmup samples={len(wav)})', flush=True)


@app.get('/health')
def health():
    return {
        'ok': True,
        'engine': 'orpheus-3b-es-it-q8_0',
        'voices': ['maria', 'maria-narrated', 'giulia', 'javi', 'sergio', 'pietro', 'carlo'],
    }


@app.post('/v1/audio/speech')
def synthesize(req: SpeechRequest):
    voice_key = (req.voice or 'maria').strip().lower()
    mapped_voice = VOICE_ALIASES.get(voice_key, 'maria')
    raw_input = req.input or ''

    if '*' in raw_input:
        segments = split_narration_dialogue(raw_input)
    else:
        segments = [(False, raw_input.strip('"\u201c\u201d\u00ab\u00bb').strip())]

    chunks: list[np.ndarray] = []
    prev_is_narration: Optional[bool] = None

    for is_narration, seg_text in segments:
        cleaned_seg, tag_intimate = convert_tags_to_orpheus(seg_text)
        if not cleaned_seg:
            continue

        if mapped_voice == 'maria-narrated':
            speaker = 'javi' if is_narration else 'maria'
            use_intimate_fx = False
        else:
            speaker = mapped_voice
            use_intimate_fx = is_narration or tag_intimate or ('whisper' in voice_key)

        temp = 0.50 if use_intimate_fx else 0.62
        sub_parts: list[np.ndarray] = []
        for sub_text in chunk_long_text(cleaned_seg, max_chars=260):
            part_wav = synthesize_chunk(speaker, sub_text, temperature=temp)
            if len(part_wav) > 0:
                sub_parts.append(part_wav)

        if not sub_parts:
            continue

        seg_wav = sub_parts[0] if len(sub_parts) == 1 else np.concatenate(sub_parts)
        if use_intimate_fx:
            seg_wav = apply_intimate_narration_fx(seg_wav, SAMPLE_RATE)
        else:
            seg_wav = normalize_dialogue_audio(seg_wav, SAMPLE_RATE)

        if chunks:
            pause_sec = 0.30 if (prev_is_narration is not None and prev_is_narration != is_narration) else 0.16
            chunks.append(np.zeros(int(SAMPLE_RATE * pause_sec), dtype=np.float32))
        chunks.append(seg_wav)
        prev_is_narration = is_narration

    if not chunks:
        raise HTTPException(status_code=400, detail='Empty audio synthesis')

    final_wav = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
    buf = io.BytesIO()
    sf.write(buf, final_wav, SAMPLE_RATE, format='WAV')
    return Response(content=buf.getvalue(), media_type='audio/wav')


if __name__ == '__main__':
    port = int(os.environ.get('MODEL_PORT', '8000'))
    uvicorn.run(app, host='0.0.0.0', port=port, log_level='info')
