"""Clasifica una o varias imágenes con la CNN entrenada.

Uso (desde la carpeta raíz del repositorio):
    python src/predecir.py imagenes/ejemplos/colonca3108.jpeg
    python src/predecir.py imagenes/ejemplos/*.jpeg

Reconstruye la misma arquitectura del notebook y carga los pesos de
datos/EI/modelo/CNNEI1.weights.h5. Los pesos se guardaron con Keras 2,
por eso se leen capa por capa con h5py (Keras 3 no los abre directo).
"""
import glob
import os
import sys

import h5py
import numpy as np
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers

ALTURA, ANCHURA = 200, 200
CLASES = ["colon_aca", "colon_n", "lung_aca", "lung_n", "lung_scc"]
DESCRIPCION = {
    "colon_aca": "Colon - adenocarcinoma",
    "colon_n": "Colon - tejido benigno (normal)",
    "lung_aca": "Pulmón - adenocarcinoma",
    "lung_n": "Pulmón - tejido benigno (normal)",
    "lung_scc": "Pulmón - carcinoma de células escamosas",
}
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PESOS = os.path.join(RAIZ, "datos", "EI", "modelo", "CNNEI1.weights.h5")


def construir_modelo():
    """Misma arquitectura que en el notebook."""
    return keras.Sequential([
        keras.Input(shape=(ALTURA, ANCHURA, 3)),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(pool_size=(3, 3)),
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D(pool_size=(3, 3)),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(255, activation="relu"),
        layers.Dense(len(CLASES), activation="softmax"),
    ])


def cargar_pesos(modelo, ruta):
    """Copia los pesos del archivo HDF5 de Keras 2 a las capas con parámetros."""
    with h5py.File(ruta, "r") as f:
        nombres = [n.decode() if isinstance(n, bytes) else n for n in f.attrs["layer_names"]]
        con_pesos = [n for n in nombres if len(f[n].attrs.get("weight_names", [])) > 0]
        capas = [c for c in modelo.layers if c.weights]
        if len(con_pesos) != len(capas):
            raise ValueError("El archivo de pesos no coincide con la arquitectura.")
        for capa, nombre in zip(capas, con_pesos):
            grupo = f[nombre]
            pesos = []
            for w in grupo.attrs["weight_names"]:
                w = w.decode() if isinstance(w, bytes) else w
                pesos.append(np.array(grupo[w]))
            capa.set_weights(pesos)


def preparar(ruta):
    img = Image.open(ruta).convert("RGB").resize((ANCHURA, ALTURA))
    # Mismo reescalado que el ImageDataGenerator del notebook (rescale=1/200)
    return np.asarray(img, dtype="float32")[None] / 200.0


def main(argumentos):
    rutas = [r for patron in argumentos for r in glob.glob(patron)]
    if not rutas:
        print(__doc__)
        return 1
    modelo = construir_modelo()
    cargar_pesos(modelo, PESOS)
    for ruta in rutas:
        probs = modelo.predict(preparar(ruta), verbose=0)[0]
        i = int(np.argmax(probs))
        print(f"\n{os.path.basename(ruta)} -> {DESCRIPCION[CLASES[i]]} ({probs[i]:.1%})")
        for c, p in sorted(zip(CLASES, probs), key=lambda x: -x[1]):
            print(f"   {c:10s} {p:7.2%}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
