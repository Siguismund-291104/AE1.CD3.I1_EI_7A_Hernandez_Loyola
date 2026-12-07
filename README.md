# Clasificación de tejido de pulmón y colon con una red neuronal convolucional

Evidencia Integradora **AE1.CD3.I1** · Fundamentos de Inteligencia Artificial
Universidad Politécnica del Estado de Morelos · Grupo 7.° A
Profesor: Juan Paulo Sánchez Hernández

**Equipo:** Oscar Alberto Loyola García y Alan Sebastián Hernández García

---

## De qué trata

El diagnóstico de cáncer de pulmón y de colon lo confirma un patólogo revisando tejido al microscopio. Es un trabajo lento y hay pocos especialistas. Este proyecto entrena una red neuronal convolucional (CNN) que mira una imagen histológica y dice a cuál de estas cinco clases pertenece:

| Clase | Significado |
|---|---|
| `colon_aca` | Colon, adenocarcinoma |
| `colon_n` | Colon, tejido benigno |
| `lung_aca` | Pulmón, adenocarcinoma |
| `lung_n` | Pulmón, tejido benigno |
| `lung_scc` | Pulmón, carcinoma de células escamosas |

La idea es que sirva como apoyo al patólogo, no como reemplazo.

![Clases del conjunto LC25000](imagenes/figuras/clases_LC25000.png)

## Resultados

Con 1 500 imágenes de prueba que la red nunca vio durante el entrenamiento:

| Métrica | Valor |
|---|---|
| Exactitud | **95.6 %** |
| Pérdida (entropía cruzada) | 0.1564 |
| MSE | 0.0147 |

| Clase | Precisión | Recall | F1 |
|---|---|---|---|
| colon_aca | 96.8 % | 92.0 % | 94.4 % |
| colon_n | 92.5 % | 98.3 % | 95.3 % |
| lung_aca | 96.1 % | 91.3 % | 93.7 % |
| lung_n | 99.0 % | 100.0 % | 99.5 % |
| lung_scc | 93.8 % | 96.3 % | 95.1 % |

Los errores se dan entre tejidos del mismo órgano (adenocarcinoma de colon contra colon benigno, adenocarcinoma de pulmón contra carcinoma escamoso). Entre pulmón y colon casi no se confunde.

![Matriz de confusión](imagenes/figuras/matriz_confusion.png)

## Datos

Usamos el conjunto público **LC25000** (Borkowski et al., 2019): imágenes de 768 × 768 px teñidas con hematoxilina y eosina. Tomamos 3 400 imágenes por clase y las separamos así:

| Carpeta | Imágenes por clase | Total |
|---|---|---|
| `datos/EI/Entrenamiento` | 2 800 | 14 000 |
| `datos/EI/Validacion` | 300 | 1 500 |
| `datos/EI/Prueba` | 300 | 1 500 |

Las imágenes pesan 1.3 GB, así que **no están en el repositorio**. Las carpetas vacías marcan dónde van. Para correr el notebook, copia ahí las imágenes de cada clase o descarga LC25000 desde [Kaggle](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images) y repártelas con la misma proporción.

## Arquitectura

![Arquitectura de la CNN](imagenes/figuras/arquitectura_cnn.png)

| Capa | Detalle | Salida |
|---|---|---|
| Entrada | imagen RGB | 200 × 200 × 3 |
| Conv2D | 64 filtros 3×3, ReLU, padding same | 200 × 200 × 64 |
| MaxPooling2D | 3×3 | 66 × 66 × 64 |
| Conv2D | 128 filtros 3×3, ReLU, padding same | 66 × 66 × 128 |
| MaxPooling2D | 3×3 | 22 × 22 × 128 |
| Flatten | | 61 952 |
| Dropout | 30 % | 61 952 |
| Dense | 255 neuronas, ReLU | 255 |
| Dense | 5 neuronas, Softmax | 5 |

En total son 15 874 943 parámetros entrenables.

## Entrenamiento

- Optimizador Adam y pérdida de entropía cruzada categórica.
- Lotes de 32 imágenes, hasta 100 épocas.
- EarlyStopping con paciencia de 5 sobre `val_loss`, restaurando los mejores pesos.
- Se detuvo en la época 16 y se quedó con los pesos de la época 11.
- Cada época tardó unos 40 s en GPU, unos 11 minutos en total.

| Pérdida | Exactitud |
|---|---|
| ![Pérdida](imagenes/figuras/perdida_entrenamiento.png) | ![Exactitud](imagenes/figuras/exactitud_entrenamiento.png) |

## Interfaz

Al final del notebook hay una interfaz hecha con `ipywidgets`. Un botón abre el explorador de archivos y otro pega una imagen del portapapeles. Muestra la clase predicha, la confianza y la probabilidad de cada clase.

![Interfaz](imagenes/figuras/interfaz.png)

## Estructura del repositorio

```
AE1.CD3.I1_EI_7A_Hernandez_Loyola/
├── AE1.CD3.I1_EI_7A_Hernandez_Loyola.ipynb   notebook: datos, red, entrenamiento, métricas e interfaz
├── src/
│   └── predecir.py                            clasifica imágenes desde la terminal
├── datos/EI/
│   ├── Entrenamiento/<clase>/                 2 800 imágenes por clase (no incluidas)
│   ├── Validacion/<clase>/                    300 imágenes por clase (no incluidas)
│   ├── Prueba/<clase>/                        300 imágenes por clase (no incluidas)
│   └── modelo/
│       └── CNNEI1.weights.h5                  pesos de la red entrenada
├── imagenes/
│   ├── figuras/                               gráficas y diagramas
│   └── ejemplos/                              una imagen de prueba por clase y un gato
├── requirements.txt
└── README.md
```

## Cómo correrlo

1. Instala Python 3.13 (la versión con la que lo hicimos) y crea un entorno virtual:

   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Clasifica las imágenes de ejemplo con los pesos ya entrenados:

   ```powershell
   python src/predecir.py "imagenes/ejemplos/*"
   ```

3. Para volver a entrenar, copia las imágenes en `datos/EI/` y abre el notebook con Jupyter. La primera celda agrega las DLL de CUDA del entorno para usar la GPU. Si no tienes GPU, bórrala y el entrenamiento correrá en CPU (mucho más lento).

El modelo completo `CNNEI1.keras` pesa 190 MB y GitHub no acepta archivos de más de 100 MB, por eso está en la sección **Releases** del repositorio. Para usarlo, descárgalo y ponlo en `datos/EI/modelo/`.

## Demostración

Salida de `src/predecir.py` con las imágenes de `imagenes/ejemplos/`:

| Imagen | Clase real | Predicción | Confianza |
|---|---|---|---|
| colonca3108 | colon_aca | colon_aca | 99.5 % |
| colonn3108 | colon_n | colon_n | 97.2 % |
| lungn3108 | lung_n | lung_n | 100 % |
| lungscc3108 | lung_scc | lung_scc | 97.8 % |
| lungaca3108 | lung_aca | lung_scc ❌ | 60.8 % (la correcta quedó segunda con 39.2 %) |
| gato | fuera de clase | lung_n | 100 % |

El gato sale como pulmón benigno con 100 % porque Softmax siempre reparte la probabilidad entre las cinco clases que conoce. La red no tiene forma de decir "esto no es tejido". Por eso una confianza alta no garantiza que la respuesta sea correcta.

## Retos y trabajo futuro

- Solo una de nuestras computadoras tenía una GPU capaz de entrenar el modelo.
- Configurar la GPU con CUDA no fue sencillo. Bajamos la resolución a 200 px para que cupiera en memoria.
- Tuvimos poco tiempo para estudiar las redes convolucionales.

Como trabajo futuro quedan el aumento de datos, la transferencia de aprendizaje y una clase "otro" para imágenes que no sean tejido.

## Referencias

- Borkowski, A. A., Bui, M. M., Thomas, L. B., Wilson, C. P., DeLand, L. A. y Mastorides, S. M. (2019). *Lung and Colon Cancer Histopathological Image Dataset (LC25000)*. arXiv:1912.12142.
- Bray, F. et al. (2024). Global cancer statistics 2022: GLOBOCAN. *CA: A Cancer Journal for Clinicians*.
- Documentación de TensorFlow y Keras: https://www.tensorflow.org
