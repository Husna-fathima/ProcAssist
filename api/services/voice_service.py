import math
from typing import Any, Dict, Optional, Tuple
import httpx
from openai import AsyncOpenAI, OpenAI

from api.core.config import settings

PROCUREMENT_WHISPER_PROMPT = (
    "Yalla, approve delivery note, item, row, cartons, pallets, damaged, "
    "QAR, copper pipe, UPVC, steel rebar, armored cable, cement, gate valve, "
    "SKU-CP-22, SKU-PVC-110, SKU-STL-16, SKU-CBL-4C, SKU-CEM-50, SKU-VAL-50."
)


class VoiceService:
    def __init__(self):
        self.openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.async_openai_client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        self.elevenlabs_api_key = settings.ELEVENLABS_API_KEY
        self.voice_id = "21m00Tcm4TlvDq8ikWAM"

    def transcribe_audio(self, audio_file) -> str:
        """Synchronous Whisper transcription (kept for backward compatibility)."""
        transcript = self.openai_client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            prompt=PROCUREMENT_WHISPER_PROMPT,
        )
        return transcript.text

    async def atranscribe_audio(self, audio_file) -> Tuple[str, float]:
        """
        Async domain-hinted Whisper transcription returning (text, acoustic_confidence).
        Uses verbose_json segment avg_logprob to estimate acoustic certainty.
        """
        response = await self.async_openai_client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            prompt=PROCUREMENT_WHISPER_PROMPT,
            response_format="verbose_json",
        )
        text = getattr(response, "text", "") or ""
        segments = getattr(response, "segments", None) or []

        if not segments:
            return text, 0.85

        logprobs = []
        for seg in segments:
            lp = seg.get("avg_logprob") if isinstance(seg, dict) else getattr(seg, "avg_logprob", None)
            if lp is not None:
                logprobs.append(float(lp))

        if not logprobs:
            return text, 0.85

        avg_lp = sum(logprobs) / len(logprobs)
        # Map avg_logprob (typically -1.5 to 0.0) into [0.0, 1.0]
        confidence = round(max(0.0, min(1.0, math.exp(avg_lp))), 3)
        return text, confidence

    def text_to_speech(self, text: str) -> Optional[bytes]:
        """Synchronous TTS (kept for backward compatibility)."""
        if not self.elevenlabs_api_key:
            return None
        import requests

        url = f"https://api.elevenlabs.io/v1/text-to-speech/{self.voice_id}"
        headers = {
            "Accept": "audio/mpeg",
            "Content-Type": "application/json",
            "xi-api-key": self.elevenlabs_api_key,
        }
        data = {
            "text": text,
            "model_id": "eleven_monolingual_v1",
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.5},
        }
        try:
            resp = requests.post(url, json=data, headers=headers, timeout=20)
            resp.raise_for_status()
            return resp.content
        except Exception as e:
            print(f"TTS error: {e}")
            return None

    async def atext_to_speech(self, text: str) -> Optional[bytes]:
        """Non-blocking async ElevenLabs TTS."""
        if not self.elevenlabs_api_key:
            return None

        url = f"https://api.elevenlabs.io/v1/text-to-speech/{self.voice_id}"
        headers = {
            "Accept": "audio/mpeg",
            "Content-Type": "application/json",
            "xi-api-key": self.elevenlabs_api_key,
        }
        data = {
            "text": text,
            "model_id": "eleven_monolingual_v1",
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.5},
        }
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(url, json=data, headers=headers)
                resp.raise_for_status()
                return resp.content
        except Exception as e:
            print(f"Async TTS error: {e}")
            return None


voice_service = VoiceService()
