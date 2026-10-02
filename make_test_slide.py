from PIL import Image, ImageDraw, ImageFont

img = Image.new("RGB", (1280, 720), color="white")
draw = ImageDraw.Draw(img)
try:
    font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 48)
except Exception:
    font = ImageFont.load_default()

draw.text((60, 250), "def calculate_shipping_cost(weight):", fill="black", font=font)
draw.text((60, 320), "    return weight * 4.5 + 2.00", fill="black", font=font)
img.save("test_slide.png")
print("Saved test_slide.png")