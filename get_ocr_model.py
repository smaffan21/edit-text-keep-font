"""Download Tesseract's high-accuracy English model into ./tessdata (optional).

Without it, the default model that comes with Tesseract is used. The model is
from https://github.com/tesseract-ocr/tessdata_best (Apache-2.0), about 15 MB.
"""
import os
import sys
import urllib.request

URL = "https://github.com/tesseract-ocr/tessdata_best/raw/main/eng.traineddata"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tessdata", "eng.traineddata")


def main():
    if os.path.exists(OUT) and os.path.getsize(OUT) > 1_000_000:
        print(f"Already there: {OUT}")
        return
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    print(f"Downloading {URL} ...")
    tmp = OUT + ".part"
    try:
        urllib.request.urlretrieve(URL, tmp)
    except Exception as e:
        sys.exit(f"Download failed: {e}")
    os.replace(tmp, OUT)
    print(f"Saved {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
