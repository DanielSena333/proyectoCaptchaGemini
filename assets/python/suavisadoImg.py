import cv2
import os

# Carpeta de imágenes
IMG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "img"))

def aplicar_suavizado(nombre_imagen_entrada: str, nombre_imagen_salida: str,
                      metodo="gaussian", kernel_size=(5, 5), d=9, sigma_color=75, sigma_space=75):
    """
    Aplica suavizado a una imagen con diferentes métodos.
    
    :param nombre_imagen_entrada: Nombre del archivo de entrada.
    :param nombre_imagen_salida: Nombre del archivo de salida.
    :param metodo: 'gaussian', 'median' o 'bilateral'.
    :param kernel_size: Tamaño del kernel (tupla para gaussian, entero para median).
    :param d: Parámetro d para bilateralFilter.
    :param sigma_color: Parámetro sigmaColor para bilateralFilter.
    :param sigma_space: Parámetro sigmaSpace para bilateralFilter.
    :return: gris, suavizada, ruta_entrada, ruta_salida
    """
    # Ruta completa de entrada
    ruta_entrada = os.path.join(IMG_DIR, nombre_imagen_entrada)
    if not os.path.exists(ruta_entrada):
        raise FileNotFoundError(f"No se encontró la imagen: {ruta_entrada}")

    # Cargar imagen
    img = cv2.imread(ruta_entrada)
    if img is None:
        raise ValueError(f"No se pudo abrir la imagen: {ruta_entrada}")

    # Convertir a escala de grises
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Selección de método de suavizado
    if metodo == "gaussian":
        suavizada = cv2.GaussianBlur(gris, kernel_size, 0)
    elif metodo == "median":
        if isinstance(kernel_size, tuple):
            k = kernel_size[0]
        else:
            k = kernel_size
        suavizada = cv2.medianBlur(gris, k)
    elif metodo == "bilateral":
        suavizada = cv2.bilateralFilter(gris, d, sigma_color, sigma_space)
    else:
        raise ValueError("Método de suavizado no válido. Usa 'gaussian', 'median' o 'bilateral'.")

    # Guardar resultado
    ruta_salida = os.path.join(IMG_DIR, nombre_imagen_salida)
    cv2.imwrite(ruta_salida, suavizada)

    return gris, suavizada, ruta_entrada, ruta_salida
