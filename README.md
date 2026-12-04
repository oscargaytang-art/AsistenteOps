# AsistenteOps — Asistente operativo multimodal para restaurantes

Proyecto final del curso **MBIA2602 Desarrollo de Aplicaciones de IA** · Alejandro Gaytán

AsistenteOps responde consultas operativas del personal de una cadena de restaurantes (apertura, cierre, inventario,
temperaturas, incidencias, RH, quejas, soporte POS) y revisa la calidad de fruta con una foto (manzana, plátano y
naranja; fresca o en mal estado).

## Arquitectura

```
Usuario ──► Streamlit (app.py) ──HTTP/JSON──► API Flask (api.py) ──► nucleo.py
                                                   │                  ├─ NLP: normalización → tokens → stopwords → stemming → TF‑IDF (1‑2 gramas) → SVM calibrado
                                                   │                  ├─ Visión: ResNet50 (ImageNet) + fine‑tuning, 6 clases, umbral de confianza 0.70
                                                   │                  └─ Agente: memoria de sesión, umbral de texto 0.30, reglas de dictamen (apto / merma / revisión manual)
Cloudflare Tunnel ──► URL pública
```

| Componente | Archivo | Tecnología |
|---|---|---|
| Front-end | `app.py` | Streamlit (chat + carga de imagen) |
| API REST | `api.py` | Flask: `GET /health`, `POST /chat`, `POST /imagen` |
| Lógica y modelos | `nucleo.py` | scikit-learn, NLTK, TensorFlow/Keras |
| Entrenamiento | `notebooks/Avance2_AsistenteOps_Multimodal.ipynb` | Google Colab (GPU T4) |
| Despliegue | `lanzar_colab.py` | Colab + Cloudflare Tunnel |

## Ejecutar en local

```bash
pip install -r requirements.txt
# coloca en modelos/: modelo_texto.joblib, resnet50_frutas.weights.h5, clases_imagen.json
python api.py                     # http://localhost:5000
API_URL=http://localhost:5000 streamlit run app.py
```

## Ejemplos de la API

```bash
curl -X POST $API/chat -H "Content-Type: application/json" -d '{"mensaje":"el refri marca 8 grados","sesion":"demo"}'
curl -X POST $API/imagen -F "archivo=@manzana.jpg" -F "sesion=demo"
```

## Resultados principales
| Componente | Resultado |
|---|---|
| Intenciones (16 clases, TF‑IDF + SVM) | accuracy 0.787 · F1 macro 0.800 (reglas del Avance 1: 0.760) |
| Visión – CNN desde cero | accuracy 0.954 |
| Visión – ResNet50 + fine‑tuning | accuracy 0.996 · F1 macro 0.996 (Kaggle) · fresca vs. en mal estado 0.998 |
| Fotos reales de supermercado | 13 de 20 manzanas correctas (65 %); 5 de 6 productos desconocidos recibieron dictamen “seguro” |
| API publicada | 11/11 consultas de texto correctas · latencia 4 ms (texto) y 109 ms (imagen) en servidor |

Detalle en `evidencias/` y en el documento técnico.

## Demo
- App: https://texas-interracial-safe-assurance.trycloudflare.com
- API: https://plug-std-immune-personally.trycloudflare.com/health

(URLs temporales de Cloudflare Tunnel: activas mientras la sesión de Colab está abierta.)

## Limitaciones
El modelo de imagen sólo conoce manzana, plátano y naranja y, ante otros productos, suele responder con confianza alta; falta un detector de “otro producto”. El dataset de Kaggle tiene imágenes aumentadas casi
duplicadas, por lo que su accuracy está inflada. El despliegue en Colab vive mientras la sesión está activa.
