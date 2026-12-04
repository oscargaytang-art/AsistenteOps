# AsistenteOps — Asistente operativo multimodal para restaurantes

Proyecto final del curso **MBIA2602 Desarrollo de Aplicaciones de IA** · Alejandro Gaytán

AsistenteOps responde consultas operativas del personal de una cadena de restaurantes (apertura, cierre, inventario,
temperaturas, incidencias, RH, quejas, soporte POS) y revisa la calidad de fruta con una foto (manzana, plátano y
naranja; fresca o en mal estado).

## Arquitectura

```
Usuario ──► Streamlit (app.py) ──HTTP/JSON──► API Flask (api.py) ──► nucleo.py
                                                   │                  ├─ NLP: normalización → tokens → stopwords → stemming → TF‑IDF (palabras + caracteres) → SVM calibrado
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
- Clasificador de intenciones (16 clases, TF‑IDF palabras+caracteres + SVM): accuracy 0.787 en prueba.
- Clasificador visual (ResNet50 + fine‑tuning, 6 clases): accuracy 0.994 en el conjunto de prueba de Kaggle.
- Prueba con fotos reales de supermercado: ver `evidencias/` y el documento técnico.

## Limitaciones
El modelo de imagen sólo conoce manzana, plátano y naranja. El dataset de Kaggle tiene imágenes aumentadas casi
duplicadas, por lo que su accuracy está inflada. El despliegue en Colab vive mientras la sesión está activa.
