import os
from suavisadoImg import aplicar_suavizado, IMG_DIR
from contrasteBrilloImg import aplicar_contraste_y_brillo
from maskImg import aplicar_mask
from gemini import leer_texto_con_gemini


def procesar_imagen(ruta_entrada):
    # Paso 1: Suavizado
    _, _, _, ruta_suavizado = aplicar_suavizado(
        ruta_entrada,
        os.path.join(IMG_DIR, "kapchan_suavizada.jpg"),
        metodo="median",
        kernel_size=3
    )

    # Paso 2: Contraste y Brillo
    _, _, _, ruta_contraste = aplicar_contraste_y_brillo(
        ruta_suavizado,
        os.path.join(IMG_DIR, "kapchan_contraste.jpg"),
        clipLimit=10.5,
        tileGridSize=(25, 5),
        beta=4
    )

    # Paso 3: Máscara binaria (👉 ESTA ES LA QUE VAMOS A USAR EN GEMINI)
    _, _, _, ruta_mask = aplicar_mask(
        ruta_contraste,
        os.path.join(IMG_DIR, "kaptcha_mask_binaria.jpg"),
        metodo_umbral="otsu",
        kernel_open=(1, 1),
        kernel_close=(1, 1),
        guardar_grises=True
    )

    return ruta_mask  # 🔹 devuelve la imagen de mask


if __name__ == "__main__":
    ruta_entrada = os.path.join(IMG_DIR, "kaptcha9.jpg")

    ruta_final = procesar_imagen(ruta_entrada)
    print("✅ Imagen final (mask):", ruta_final)

    prompt = "Analiza la imagen, extrae los caracteres y solo dame la respuesta de los caracteres"

    texto = leer_texto_con_gemini(ruta_final, prompt)

    print("🔍 Resultado OCR Gemini:", texto)
