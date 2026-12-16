# Edit Text Keep Font

**Edit text in scanned PDFs, images and photos of documents, and keep the exact same font.**

Can't find the font? You don't need it. Edit Text Keep Font builds your new text from the real
letters already in your scan, so it matches the original font, weight, blur and print quality
exactly. Free, open source, and it runs on your own computer: no upload, no sign-up.

![Fixing a typo in a scanned page: "untill" becomes "until" in the same font](docs/demo.gif)

[![Tests](https://github.com/smaffan21/edit-text-keep-font/actions/workflows/ci.yml/badge.svg)](https://github.com/smaffan21/edit-text-keep-font/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/smaffan21/edit-text-keep-font)](https://github.com/smaffan21/edit-text-keep-font/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

## Install

**Windows (easiest):** download `EditTextKeepFont-…-windows-x64.zip` from the
[latest release](https://github.com/smaffan21/edit-text-keep-font/releases/latest), unzip it and
double-click `EditTextKeepFont.exe`. Your browser opens the editor. Nothing else to install.
(Windows may say "Windows protected your PC" because the app isn't signed: click **More info**,
then **Run anyway**.)

**Mac, Linux or Windows with Python 3.10+:**

```bash
pip install git+https://github.com/smaffan21/edit-text-keep-font
edit-text-keep-font
```

For automatic letter learning, also install Tesseract OCR: `brew install tesseract` (Mac),
`sudo apt install tesseract-ocr` (Debian/Ubuntu) or `winget install UB-Mannheim.TesseractOCR`
(Windows). Optional, for better accuracy on punctuation and dates: `edit-text-keep-font-get-ocr-model`.

**Docker (any system, nothing else needed):**

```bash
docker run --rm -p 8765:8765 ghcr.io/smaffan21/edit-text-keep-font
```

Then open <http://localhost:8765>.

## How to use

1. **Upload** a scanned PDF or an image (PNG, JPG, TIFF, BMP, WebP), or click **Try a sample**.
   The editor reads the page and learns every letter it can cut out cleanly.
2. **Drag a box** over the words you want to change. It snaps to whole words.
3. **Type the new text** and press **Replace**. The rest of the line moves to fit. **Undo** if you
   want to try again.
4. **Export** the edited PDF or image.

If a character you need hasn't been learned, the editor tells you which one. Use **Teach letters**:
click a line that contains it and type exactly what the line says.

## Why it looks right

Most tools that "edit text in an image" put your words back in a similar font. Even a close match
gives itself away: a slightly different weight, sharper edges than the rest of the scan, letters
sitting a pixel off the line. This tool doesn't use a font at all:

- **Real letters.** Every new letter is cut from your own scan, so it has the same ink spread, blur,
  noise and paper grain.
- **Same size and style.** It uses letters from text of the same size and weight, so bold stays bold.
- **Clean cut-outs.** Touching letters are split along the gap between them, and copies of each
  letter are compared so stray bits of neighbouring letters (a slash, a dash) are trimmed off.
- **Sits on the line.** New text follows the original baseline, even on a slightly tilted scan,
  with the document's own letter spacing, and the rest of the line closes up or makes room.
- **Invisible erase.** The old text is replaced with matching paper grain, not a flat patch.
- **PDFs stay PDFs.** Each edited page keeps its original scan resolution. Hidden OCR text on edited
  pages is removed, so searching the PDF won't find the old words.

## Compared with other ways to do it

| | Same font | Free | Offline / private | Effort |
|---|---|---|---|---|
| **Edit Text Keep Font** | Yes: reuses the scan's own letters | Yes | Yes | Drag, type, done |
| Photoshop: clone stamp letter by letter | Yes, if you're patient | No | Yes | Minutes per word |
| Photoshop **Match Font**, Canva "Grab Text" | Close match from installed fonts | No | Partly | Retype, then blur to fit |
| Acrobat "Edit PDF" on a scan | Substitute font | No | Yes | Easy, but it looks different |
| Online "edit text in image" sites | Substitute or AI-generated letters | Often limited | No: you upload your file | Easy |
| AI image models (Nano Banana, AnyText…) | Similar, letters often garbled | Varies | Usually not | Several tries |

## Good for

- Fixing typos in scanned manuals, worksheets, forms and notices
- Updating an old flyer, menu, price list or sign when the original file is lost
- Correcting a name or number in your own scanned paperwork
- Restoring old printed material
- Changing text in screenshots and photos of printed text

![Three edits on a scanned page, highlighted](docs/before-after.png)

## Command line

```bash
scanedit autolearn page.png
scanedit replace page.png --box 300,420,160,40 --text "until" --out page_edited.png

scanedit pdf-pages scan.pdf --out pages        # PDF pages as images
scanedit autolearn pages/page_001.png
scanedit replace pages/page_001.png --box 300,420,160,40 --text "until" --out pages/page_001.png
scanedit pdf-build scan.pdf pages --out scan_edited.pdf
```

`--box` is `x,y,width,height` in pixels; it snaps to whole words (`--exact-box` turns that off).
`scanedit lines page.png` draws numbered boxes around every line to help you find coordinates.
Run any command with `-h` for all options.

## FAQ

**Are my files uploaded anywhere?** No. The editor runs on your computer and your files never leave
it. (If you use someone's hosted copy, files go to that server.)

**Which languages work?** English works out of the box. Other languages written in the Latin
alphabet should work if you teach lines by hand (automatic learning uses Tesseract's English model).
Other scripts aren't supported yet.

**Does it work on handwriting?** No, printed text only.

**Why can't it type a letter that isn't in my document?** Because it only uses letters it has seen
in your document, in the same size and style. That's what keeps the result identical. Teach a line
that contains the letter, or allow letters from other sizes under **Spacing**.

**It says a letter is missing in "this text size and style".** The letter exists in your document,
but only at a different size or weight (for example regular instead of bold). Teach a line in the
matching style, or tick **Allow letters from other sizes or styles**.

## Responsible use

This tool is for correcting and updating documents you own or are entitled to change. Don't use it
to alter documents in ways that mislead others, such as official records, contracts, receipts or
identity documents. That may be illegal where you live.

## Contributing

Issues and pull requests are welcome. Run the self-test with `python tests/test_basic.py`, and
rebuild the sample and README images with `python tools/make_media.py`.

## License

MIT (see [LICENSE](LICENSE)). Bundled fonts and optional components are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
