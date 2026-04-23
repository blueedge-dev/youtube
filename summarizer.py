#!/usr/bin/env python3
"""YouTube transcript summarizer using Claude API."""

import sys
import re
import anthropic
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound


def extract_video_id(url: str) -> str:
    """Extract YouTube video ID from various URL formats."""
    patterns = [
        r"(?:v=|youtu\.be/|embed/|shorts/)([A-Za-z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError(f"유효한 YouTube URL이 아닙니다: {url}")


def get_transcript(video_id: str) -> tuple[str, str]:
    """Fetch transcript for a YouTube video. Returns (text, language)."""
    transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)

    # Prefer Korean, then English, then any available
    for lang in ("ko", "en"):
        try:
            transcript = transcript_list.find_transcript([lang])
            entries = transcript.fetch()
            text = " ".join(e["text"] for e in entries)
            return text, lang
        except NoTranscriptFound:
            continue

    # Fallback: first available (may auto-translate)
    transcript = transcript_list.find_manually_created_transcript(
        transcript_list._manually_created_transcripts.keys()
        or transcript_list._generated_transcripts.keys()
    )
    entries = transcript.fetch()
    text = " ".join(e["text"] for e in entries)
    return text, transcript.language_code


def summarize(transcript: str, lang: str) -> None:
    """Stream a summary of the transcript using Claude."""
    client = anthropic.Anthropic()

    lang_instruction = (
        "한국어로 요약해주세요." if lang == "ko" else "Please summarize in Korean."
    )

    system_prompt = (
        "당신은 유튜브 동영상 스크립트를 분석하고 핵심 내용을 정리하는 전문가입니다. "
        "주어진 스크립트를 읽고 아래 형식으로 한국어 요약을 작성하세요:\n\n"
        "## 핵심 요약\n"
        "동영상의 핵심 메시지를 2~3문장으로 작성합니다.\n\n"
        "## 주요 내용\n"
        "중요한 내용을 불릿 포인트로 5~7개 정리합니다.\n\n"
        "## 결론\n"
        "동영상에서 얻을 수 있는 인사이트나 시사점을 작성합니다."
    )

    user_message = f"{lang_instruction}\n\n스크립트:\n{transcript}"

    print("\n📝 요약 생성 중...\n")
    print("=" * 60)

    with client.messages.stream(
        model="claude-opus-4-7",
        max_tokens=2048,
        thinking={"type": "adaptive"},
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)

    print("\n" + "=" * 60)


def main() -> None:
    if len(sys.argv) < 2:
        print("사용법: python summarizer.py <YouTube URL>")
        print("예시:   python summarizer.py https://www.youtube.com/watch?v=XXXXXXXXXXX")
        sys.exit(1)

    url = sys.argv[1]

    try:
        print(f"🔍 영상 분석 중: {url}")
        video_id = extract_video_id(url)
        print(f"   Video ID: {video_id}")

        print("📥 자막 불러오는 중...")
        transcript, lang = get_transcript(video_id)
        word_count = len(transcript.split())
        print(f"   언어: {lang} | 단어 수: {word_count:,}")

        summarize(transcript, lang)

    except ValueError as e:
        print(f"❌ 오류: {e}")
        sys.exit(1)
    except TranscriptsDisabled:
        print("❌ 이 동영상은 자막이 비활성화되어 있습니다.")
        sys.exit(1)
    except NoTranscriptFound:
        print("❌ 사용 가능한 자막을 찾을 수 없습니다.")
        sys.exit(1)
    except Exception as e:
        print(f"❌ 예상치 못한 오류: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
