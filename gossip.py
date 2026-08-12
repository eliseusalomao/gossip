from __future__ import annotations

import argparse
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mlx_whisper
import yt_dlp

PROJECT_DIRECTORY = Path(__file__).resolve().parent
LOCAL_AUDIOS = PROJECT_DIRECTORY / "local-audios"
TRANSCRIPTIONS = PROJECT_DIRECTORY / "transcriptions"

DEFAULT_MODEL = "mlx-community/whisper-medium-mlx"
DEFAULT_LANGUAGE = "pt"

URL_PATTERN = re.compile(r"^https?://", flags=re.IGNORECASE)

class ResolvedSource:
    def __init__(self, path: Path, stem: str) -> None:
        self.path = path
        self.stem = stem
        self._cleanup = None

    def set_cleanup(self, cleanup) -> None:
        self._cleanup = cleanup

    def cleanup(self) -> None:
        if self._cleanup is not None:
            self._cleanup()
            self._cleanup = None


def sanitize_stem(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip("-.")
    return cleaned or "audio"


def resolve_local_source(source: str) -> ResolvedSource:
    candidate = Path(source).expanduser()
    if candidate.is_file():
        return ResolvedSource(candidate.resolve(), candidate.stem)

    bare_candidate = LOCAL_AUDIOS / source
    if bare_candidate.is_file():
        return ResolvedSource(bare_candidate.resolve(), bare_candidate.stem)

    raise FileNotFoundError(source)


def download_audio_from_url(url: str) -> ResolvedSource:
    temporary_directory = Path(tempfile.mkdtemp(prefix="transcription-"))

    def cleanup() -> None:
        shutil.rmtree(temporary_directory, ignore_errors=True)

    try:
        downloader = yt_dlp.YoutubeDL(
            {
                "format": "bestaudio/best",
                "outtmpl": str(temporary_directory / "%(id)s.%(ext)s"),
                "noplaylist": True,
                "quiet": True,
                "js_runtimes": {
                    "node": {}
                },
            }
        )
        with downloader:
            info = downloader.extract_info(url, download=True)

        title = (info or {}).get("title") or (info or {}).get("id") or url

        downloaded_files = list(temporary_directory.glob("*"))
        if len(downloaded_files) != 1:
            raise RuntimeError(
                f"could not find audio from {url}"
            )

        resolved = ResolvedSource(downloaded_files[0], sanitize_stem(title))
        resolved.set_cleanup(cleanup)
        return resolved
    except BaseException:
        cleanup()
        raise


def resolve_source(source: str) -> ResolvedSource:
    if URL_PATTERN.match(source):
        return download_audio_from_url(source)
    return resolve_local_source(source)


def default_output_path(stem: str) -> Path:
    return TRANSCRIPTIONS / f"{stem}.raw.txt"


def transcribe(audio_path: Path, model: str, language: str) -> str:
    result = mlx_whisper.transcribe(
        str(audio_path),
        path_or_hf_repo=model,
        language=language,
        verbose=False,
    )

    raw_text= result.get("text")
    if not isinstance(raw_text, str):
        raise RuntimeError("text could not be extracted from audio")

    content = raw_text.strip()
    if not content:
        raise RuntimeError("there is no content in text file")

    return content


def write_transcription(text: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary_file = destination.with_suffix(destination.suffix + ".tmp")
    temporary_file.write_text(text, encoding="utf-8")
    temporary_file.replace(destination)


@dataclass(frozen=True)
class Arguments:
    source: str
    output: Path | None
    model: str
    language: str


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="listen to audio and transcribe it using MLX-Whisper."
    )
    parser.add_argument(
        "source",
        help=(
            "audio source: a bare file name inside local-audios/, "
            "a local file path or an URL"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "text file that'll receive the transcription "
            "the default location is: transcriptions/<stem>.raw.txt"
        ),
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="local mlx-whisper model or model repository",
    )
    parser.add_argument(
        "--language",
        default=DEFAULT_LANGUAGE,
        help="language spoken in audio file",
    )
    return parser


def parse_arguments(parser: argparse.ArgumentParser) -> Arguments:
    return Arguments(**vars(parser.parse_args()))


def main() -> None:
    parser = build_parser()
    arguments = parse_arguments(parser)

    try:
        resolved = resolve_source(arguments.source)
    except FileNotFoundError:
        parser.error(f"audio not found: {arguments.source}")

    output_file = arguments.output
    if output_file is None:
        output_file = default_output_path(resolved.stem)
    else:
        output_file = output_file.expanduser().resolve()

    try:
        print(f"listening to {resolved.path.name} with model {arguments.model}")

        transcription_text = transcribe(
            audio_path=resolved.path,
            model=arguments.model,
            language=arguments.language,
        )

        write_transcription(text=transcription_text, destination=output_file)
    finally:
        resolved.cleanup()

    print(f"audio transcription saved to: {output_file}")


if __name__ == "__main__":
    main()