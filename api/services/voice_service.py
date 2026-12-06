import math
from typing import Tuple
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

    def transcribe_audio(self, audio_file) -> str:
        """Synchronous Whisper transcription."""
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
        confidence = round(max(0.0, min(1.0, math.exp(avg_lp))), 3)
        return text, confidence


voice_service = VoiceService()
