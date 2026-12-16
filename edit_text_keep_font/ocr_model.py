"""Download Tesseract's high-accuracy English model (optional, about 15 MB).

    edit-text-keep-font-get-ocr-model

Without it, the model that comes with Tesseract is used. The model is from
https://github.com/tesseract-ocr/tessdata_best (Apache-2.0).
"""
import os
import sys
import urllib.request

from .core import user_data_dir

URL = "https://github.com/tesseract-ocr/tessdata_best/raw/main/eng.traineddata"


def main(out_dir=None):
    out_dir = out_dir or os.path.join(user_data_dir(), "tessdata")
    out = os.path.join(out_dir, "eng.traineddata")
    if os.path.exists(out) and os.path.getsize(out) > 1_000_000:
        print(f"Already there: {out}")
        return out
    os.makedirs(out_dir, exist_ok=True)
    print(f"Downloading {URL} ...")
    tmp = out + ".part"
    try:
        urllib.request.urlretrieve(URL, tmp)
    except Exception as e:
        sys.exit(f"Download failed: {e}")
    os.replace(tmp, out)
    print(f"Saved {out} ({os.path.getsize(out) / 1e6:.1f} MB)")
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
