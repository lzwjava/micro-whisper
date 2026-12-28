import argparse
import logging
import subprocess

from .assets import load_model, load_vocabulary
from .transcribe import LANGUAGES, transcribe


def main():
    parser = argparse.ArgumentParser(description="Transcribe up to 30 seconds of English or Chinese.")
    parser.add_argument("audio", help="Audio file readable by FFmpeg")
    parser.add_argument("--trace", action="store_true", help="Show shapes and token bytes")
    language = parser.add_mutually_exclusive_group()
    language.add_argument("--language", "-l", choices=LANGUAGES, default="en")
    language.add_argument("--chinese", dest="language", action="store_const", const="zh",
                          help="Transcribe Chinese (same as --language zh)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.trace else logging.WARNING, format="%(message)s")
    model = load_model()
    vocabulary = load_vocabulary()
    try:
        text = transcribe(model, vocabulary, args.audio, args.language)
    except subprocess.CalledProcessError as error:
        parser.error(error.stderr.decode(errors="replace").strip())
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    else:
        print(text)


if __name__ == "__main__":
    main()
