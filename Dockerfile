# edit-text-keep-font in one container, with Tesseract and the high-accuracy model.
#
#   docker run --rm -p 8765:8765 ghcr.io/smaffan21/edit-text-keep-font
#   then open http://localhost:8765
#
# Public demo mode (limits + workspaces deleted after an hour): -e ETKF_HOSTED=1
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY edit_text_keep_font ./edit_text_keep_font
RUN pip install --no-cache-dir . \
 && python -m edit_text_keep_font.ocr_model /opt/tessdata \
 && rm -rf /src

RUN useradd --create-home --uid 1000 app
USER app
WORKDIR /home/app
ENV ETKF_TESSDATA=/opt/tessdata \
    HOST=0.0.0.0 \
    PORT=8765 \
    PYTHONUNBUFFERED=1
EXPOSE 8765
CMD ["edit-text-keep-font", "--no-browser"]
