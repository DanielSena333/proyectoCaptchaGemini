def aplicar_contraste_y_brillo(ruta_entrada, ruta_salida, clipLimit=2.0, tileGridSize=(8, 8), beta=0):
    import cv2
    import numpy as np

    img = cv2.imread(ruta_entrada)
    if img is None:
        raise FileNotFoundError(f"No se pudo cargar la imagen: {ruta_entrada}")

    # Escala de grises
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # CLAHE (Contraste adaptativo)
    clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)
    contraste = clahe.apply(gris)

    # Ajuste de brillo
    brillo = cv2.convertScaleAbs(contraste, alpha=1, beta=beta)

    # Guardar
    cv2.imwrite(ruta_salida, brillo)

    return img, gris, brillo, ruta_salida
