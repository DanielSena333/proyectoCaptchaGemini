import google.generativeai as genai

# ✅ Pega aquí tu API key directamente
API_KEY = "AIzaSyCqX3mgcQmf9KlEJz2j36XpgQXulF1j6ig"
genai.configure(api_key=API_KEY)

def leer_texto_con_gemini(ruta_imagen, prompt="Extrae los caracteres del captcha y responde solo con ellos:"):
    model = genai.GenerativeModel("gemini-1.5-flash")

    with open(ruta_imagen, "rb") as f:
        image_bytes = f.read()

    response = model.generate_content([
        {"text": prompt},
        {"mime_type": "image/jpg", "data": image_bytes}
    ])

    return response.text.strip() if response.text else None
