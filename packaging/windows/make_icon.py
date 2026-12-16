"""Draw the app icon (packaging/windows/icon.ico)."""
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = os.path.join(HERE, "..", "..", "edit_text_keep_font", "fonts", "LiberationSerif-Regular.ttf")


def main():
    S = 256
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([8, 8, S - 8, S - 8], radius=48, fill=(29, 29, 27, 255))
    f = ImageFont.truetype(FONT, 150)
    d.text((S // 2, S // 2 - 8), "Aa", font=f, fill=(255, 255, 255, 255), anchor="mm")
    d.rounded_rectangle([60, 196, S - 60, 212], radius=8, fill=(47, 91, 211, 255))
    out = os.path.join(HERE, "icon.ico")
    img.save(out, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print(out)


if __name__ == "__main__":
    main()
