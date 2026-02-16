import io
import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from kokoro import KPipeline

app = FastAPI(title="Kokoro TTS API")

REPO_ID = "hexgrad/Kokoro-82M"

# Available language codes
LANG_PIPELINES = {}

VOICES = [
    "af_heart", "af_bella", "af_nicole", "af_aoede", "af_kore",
    "af_sarah", "af_nova", "af_sky", "af_alloy", "af_jessica", "af_river",
    "am_michael", "am_fenrir", "am_puck", "am_echo", "am_eric",
    "am_liam", "am_onyx", "am_santa", "am_adam",
    "bf_emma", "bf_isabella", "bf_alice", "bf_lily",
    "bm_george", "bm_fable", "bm_lewis", "bm_daniel",
]


def get_pipeline(lang_code: str) -> KPipeline:
    if lang_code not in LANG_PIPELINES:
        LANG_PIPELINES[lang_code] = KPipeline(
            lang_code=lang_code, repo_id=REPO_ID, device="cpu"
        )
    return LANG_PIPELINES[lang_code]


@app.on_event("startup")
def startup():
    # Pre-load American English pipeline + default voice
    p = get_pipeline("a")
    p.load_voice("af_heart")


@app.get("/")
def root():
    return {"status": "ok", "service": "kokoro-tts"}


@app.get("/voices")
def list_voices():
    return {"voices": VOICES}


@app.post("/tts")
def text_to_speech(
    text: str = Query(..., description="Text to synthesize"),
    voice: str = Query("af_heart", description="Voice ID"),
    speed: float = Query(1.0, ge=0.5, le=2.0, description="Speech speed"),
    lang: str = Query("a", description="Language code: a=US English, b=UK English"),
    format: str = Query("wav", description="Output format: wav or mp3"),
):
    if not text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    pipeline = get_pipeline(lang)

    # Collect all audio chunks
    audio_chunks = []
    for result in pipeline(text, voice=voice, speed=speed):
        if result.audio is not None:
            audio_chunks.append(result.audio.numpy())

    if not audio_chunks:
        raise HTTPException(status_code=500, detail="No audio generated")

    audio = np.concatenate(audio_chunks)

    buf = io.BytesIO()
    sf.write(buf, audio, 24000, format="WAV")
    buf.seek(0)

    return StreamingResponse(
        buf,
        media_type="audio/wav",
        headers={"Content-Disposition": f"attachment; filename=tts.wav"},
    )


@app.get("/health")
def health():
    return {"status": "healthy"}
