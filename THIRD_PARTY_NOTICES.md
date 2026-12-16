# Third-party notices

edit-text-keep-font is MIT licensed (see LICENSE). It uses or ships these:

| Component | License | Where |
|---|---|---|
| Liberation Serif, Liberation Sans fonts | SIL Open Font License 1.1 | bundled in `edit_text_keep_font/fonts/` (full text in `LICENSE-Liberation.txt`) |
| OpenCV (`opencv-python-headless`) | Apache-2.0 | dependency |
| NumPy | BSD-3-Clause | dependency |
| Pillow | MIT-CMU (HPND) | dependency |
| pypdfium2 / PDFium | Apache-2.0 or BSD-3-Clause / BSD-3-Clause | dependency |
| Tesseract OCR | Apache-2.0 | optional; bundled in the Windows app and Docker image |
| tessdata_best English model | Apache-2.0 | optional download; bundled in the Windows app and Docker image |

The Windows app is built with PyInstaller (GPL-2.0 with the bootloader exception,
which allows distributing the built app under any license).
