# edit-text-keep-font

Edit text in scanned PDFs, images and photos of documents **while keeping the original font**.

Most tools that "edit text in a scan" swap your words for a similar-looking font, and it never quite
matches: the weight, blur, ink spread and spacing give it away. This tool takes a different approach.
It reuses the **real letters already in your scan**: it reads the page, cuts out every letter it can,
and builds your new text out of them. The new text has the same font, the same print quality and the
same paper grain, because it *is* the same ink.

![Before and after: a date and an amount changed on a scanned delivery note](docs/before-after.png)

*Example made from a generated test page.*

Runs entirely on your computer. No uploads, no GPU, no account.

## Features

- **Same font, same look.** New text is made from letters cut out of the scan itself.
- **Learns automatically.** OCR (Tesseract) reads the page when you open it and learns every letter it
  can cut out cleanly. You can teach extra lines by hand if a letter is missing.
- **Scanned PDFs and images.** PDF, PNG, JPG, TIFF, BMP. Edited PDF pages keep their original
  resolution. Pages you don't edit are left untouched.
- **Simple web interface.** Upload, drag a box around the text, type the new text, export.
- **Careful cutting.** Splits touching letters along the gap between them, so a slanted `/` or a dash
  doesn't stick to the letter next to it. Compares copies of each letter to trim stray bits. Matches
  text size and weight, so bold text isn't rebuilt from regular letters.
- **Matches the page.** Follows a tilted scan's baseline, keeps the paper grain where old text is
  erased, and spaces letters like the rest of the document.
- **Command line too**, for scripting.

## Install

You need Python 3.9 or newer.

```bash
git clone https://github.com/smaffan21/edit-text-keep-font.git
cd edit-text-keep-font
pip install -r requirements.txt
```

**Tesseract OCR** (for automatic learning; recommended):

- Windows: `winget install UB-Mannheim.TesseractOCR`
- macOS: `brew install tesseract`
- Debian/Ubuntu: `sudo apt install tesseract-ocr`

Optional, for better OCR on punctuation and dates (downloads Tesseract's high-accuracy English model,
about 15 MB, into `./tessdata`):

```bash
python get_ocr_model.py
```

Without Tesseract everything still works, but you teach letters by hand (click a line, type what it says).

## Use the web interface

```bash
python scanedit_app.py
```

Open <http://localhost:8765>.

1. **Upload** a scanned PDF or image. Letters are learned automatically. The sidebar shows progress
   and which characters it has.
2. Go to **Replace text**, drag a box tightly around the words you want to change, type the new text and
   press **Replace**. Use **Undo** to try again.
3. **Export** downloads the edited PDF (or PNG).

If a character you need is missing, use **Teach letters**: click a line that contains it and type
exactly what the line says.

## Use the command line

```bash
# image
python scanedit.py autolearn scan.png
python scanedit.py replace scan.png --box 300,420,160,40 --text "1,250.00" --out edited.png

# PDF
python scanedit.py pdf-pages scan.pdf --out pages
python scanedit.py autolearn pages/page_001.png
python scanedit.py replace pages/page_001.png --box 300,420,160,40 --text "1,250.00" --out pages/page_001.png
python scanedit.py pdf-build scan.pdf pages --out scan_edited.pdf
```

`--box` is `x,y,width,height` in pixels around the text to replace. `python scanedit.py lines scan.png`
draws numbered boxes around every text line to help you find coordinates. Run any command with `-h`
for all options.

## How it works

1. **Read.** Tesseract finds each line and word and what it says.
2. **Cut out letters.** Each line is split into letter shapes and matched to its text, using typical
   letter widths (and, on a second pass, widths measured in your own document). Touching letters are
   split along the thinnest path between them. A letter is rejected if it's the wrong size or shape for
   its character, or joined to ink outside its box.
3. **Clean up.** Copies of the same character are compared, and ink that only one copy has (a bit of
   a neighbouring letter) is trimmed. The cleanest copies are used first.
4. **Replace.** The old text is erased and filled with matching paper grain. New letters of the same
   size and weight are placed on the old text's baseline with the document's own spacing.
5. **PDF.** The page's original scan image is taken out, edited and put back at the same resolution.
   Hidden OCR text on edited pages is removed, so searching the PDF won't find the old words.

## Limits

- It can only write characters that appear somewhere in the document, in the same size and style.
- Spacing is the same for every letter pair, so some pairs can look slightly tight or loose. Adjust it
  under **Spacing** in the Replace tab.
- Very small, blurry or low-contrast text is harder to learn from. Teach lines by hand if needed.
- Handwriting is not supported.

## Test

```bash
python tests/test_basic.py
```

Builds a fake scan, checks letter cutting against the known text, and runs a replace and a PDF round
trip (plus automatic learning if Tesseract is installed).

## Responsible use

This tool is meant for correcting and updating documents you own or are entitled to change. Don't use
it to alter documents in ways that mislead others, such as official records, contracts, receipts or
identity documents.

## License

MIT. See [LICENSE](LICENSE). The optional OCR model downloaded by `get_ocr_model.py` is from
[tesseract-ocr/tessdata_best](https://github.com/tesseract-ocr/tessdata_best) under Apache-2.0.
