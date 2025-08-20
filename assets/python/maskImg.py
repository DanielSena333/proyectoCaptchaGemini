import cv2
import os
import numpy as np

# Carpeta de imágenes
IMG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "img"))

def aplicar_mask(nombre_imagen_entrada: str, nombre_imagen_salida: str,
                 metodo_umbral="otsu", umbral_texto=180,
                 kernel_open=(2, 1), kernel_close=(2, 2),
                 guardar_grises=False):
    ruta_entrada = os.path.join(IMG_DIR, nombre_imagen_entrada)
    if not os.path.exists(ruta_entrada):
        raise FileNotFoundError(f"No se encontró la imagen: {ruta_entrada}")

    img_gray = cv2.imread(ruta_entrada, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        raise ValueError(f"No se pudo abrir la imagen: {ruta_entrada}")

    # --- Binarización ---
    if metodo_umbral == "otsu":
        _, mask_bin = cv2.threshold(img_gray, 0, 255,
                                    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    elif metodo_umbral == "adaptativo":
        mask_bin = cv2.adaptiveThreshold(img_gray, 255,
                                         cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY_INV, 11, 2)
    else:  # manual
        _, mask_bin = cv2.threshold(img_gray, umbral_texto, 255, cv2.THRESH_BINARY_INV)

    # --- Apertura para quitar ruido fino ---
    kernel_o = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_open)
    mask_bin = cv2.morphologyEx(mask_bin, cv2.MORPH_OPEN, kernel_o)

    # --- Cierre para rellenar huecos ---
    kernel_c = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_close)
    mask_bin = cv2.morphologyEx(mask_bin, cv2.MORPH_CLOSE, kernel_c)

    # --- Eliminar ruido pequeño ---
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bin, connectivity=8)
    min_area = max(4, (img_gray.shape[0] * img_gray.shape[1]) // 5000)  # adaptativo
    mask_filtrada = np.zeros_like(mask_bin)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            mask_filtrada[labels == i] = 255
    mask_bin = mask_filtrada

    # --- Filtro mediano para suavizar bordes ---
    mask_bin = cv2.medianBlur(mask_bin, 3)

    # --- Guardado ---
    ruta_salida_bin = os.path.join(IMG_DIR, "kaptcha_mask.jpg")
    cv2.imwrite(ruta_salida_bin, mask_bin)

    if guardar_grises:
        img_filtrada = cv2.bitwise_and(img_gray, img_gray, mask=mask_bin)
        ruta_salida_gris = os.path.join(IMG_DIR, "debug_" + nombre_imagen_salida)
        cv2.imwrite(ruta_salida_gris, img_filtrada)

    print(f"[INFO] Máscara binaria creada: método={metodo_umbral}, salida={ruta_salida_bin}")
    return img_gray, mask_bin, ruta_entrada, ruta_salida_bin

