"""One upload at a time. Send a JSON line for each completed window."""

import asyncio
import json
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from tempfile import NamedTemporaryFile

import torch
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from .assets import load_model, load_vocabulary
from .audio import RATE, WINDOW
from .transcribe import transcribe_samples

MAX_BYTES = 32 * 1024 * 1024
MAX_SECONDS = 600


@asynccontextmanager
async def lifespan(app):
    app.state.model = load_model()
    app.state.vocabulary = load_vocabulary()
    app.state.busy = asyncio.Lock()
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "web/index.html")


@app.get("/health")
def health():
    return {"ok": True}


async def save_upload(request, output):
    async for chunk in request.stream():
        if output.tell() + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "Choose a file under 32 MB.")
        else:
            output.write(chunk)
    output.flush()


def decode(path):
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-threads", "1",
        "-protocol_whitelist", "file", "-format_whitelist", "mov,mp3,wav,aac",
        "-i", path, "-map", "0:a:0", "-t", str(MAX_SECONDS + 1),
        "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-",
    ]
    try:
        output = subprocess.run(command, capture_output=True, timeout=25, check=True)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise HTTPException(422, "Cannot read this recording. Try MP3, M4A or WAV.") from error
    else:
        return parse_audio(output.stdout)


def parse_audio(data):
    if not data:
        raise HTTPException(422, "This recording has no audio.")
    elif len(data) > MAX_SECONDS * RATE * 4:
        raise HTTPException(413, "Choose a recording up to 10 minutes long.")
    else:
        return torch.frombuffer(bytearray(data), dtype=torch.float32)


async def results(state, samples, language):
    windows = samples.split(WINDOW)
    for number, window in enumerate(windows, 1):
        text = await run_in_threadpool(
            transcribe_samples, state.model, state.vocabulary, window, language
        )
        yield json.dumps({"part": number, "total": len(windows), "text": text}) + "\n"


async def reserve_model(request: Request):
    lock = request.app.state.busy
    if lock.locked():
        raise HTTPException(429, "Another recording is processing. Please try again shortly.")
    else:
        async with lock:
            yield


@app.post("/transcribe", dependencies=[Depends(reserve_model)])
async def upload(request: Request, language: Literal["en", "zh"] = "en"):
    with NamedTemporaryFile() as output:
        try:
            await asyncio.wait_for(save_upload(request, output), timeout=90)
        except asyncio.TimeoutError as error:
            raise HTTPException(408, "Upload timed out. Try a smaller file.") from error
        else:
            samples = await run_in_threadpool(decode, output.name)
    return StreamingResponse(
        results(request.app.state, samples, language), media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store, no-transform"},
    )
