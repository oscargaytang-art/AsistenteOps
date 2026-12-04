"""Núcleo de AsistenteOps: preprocesamiento, modelos y lógica del agente.
Lo usan la API Flask (api.py) y, como respaldo, la app Streamlit (app.py)."""
import json, os, re, unicodedata
import numpy as np
import joblib
import nltk
from PIL import Image

for _r in ['punkt', 'punkt_tab', 'stopwords']:
    nltk.download(_r, quiet=True)
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer

DIR_MODELOS = os.environ.get('DIR_MODELOS', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'modelos'))
IMG_SIZE = (224, 224)

RESPUESTAS = {
    'saludo': '¡Hola! Soy AsistenteOps 👋 ¿En qué puedo ayudarte en tu turno? También puedo revisar la calidad de una fruta si me mandas una foto.',
    'checklist_apertura': '📋 Checklist de apertura: 1) Temperatura de refrigeradores (máx. 4 °C) 2) Stock de insumos críticos 3) Encender y probar equipos 4) Fondo de caja 5) Firmar bitácora. Llega 45 min antes de abrir.',
    'checklist_cierre': '📋 Checklist de cierre: 1) Corte de caja vs. POS 2) Guardar insumos etiquetados con fecha 3) Limpieza profunda 4) Apagar equipos y revisar gas 5) Activar alarma y registrar en bitácora.',
    'horario': '🕐 Apertura 07:00 · Cierre 23:00 · Turno matutino 06:00–15:00 · Turno vespertino 14:00–23:00. Cambios de turno con tu supervisor.',
    'inventario': '📦 Inventario: POS → Módulo Inventario → Stock en tiempo real, filtra por categoría. Si un insumo está por debajo del 20 % del mínimo, avisa al supervisor.',
    'pedido_proveedor': '🛒 Pedido: llena el formulario F-INV-03; el supervisor aprueba en 2 h y el proveedor entrega en 24–48 h.',
    'reportar_incidencia': '⚠️ Incidencia: anótala en la bitácora, toma foto, llama a soporte (ext. 2000) y avisa al supervisor. Si hay riesgo de gas, electricidad o seguridad, evacua y llama al 911.',
    'temperatura': '🌡️ Refrigeración 0–4 °C · Congelación −18 °C o menos · Alimentos calientes mínimo 65 °C. Registra cada 4 h en F-CAL-01; si una unidad sale de rango, avisa y retira el producto.',
    'permiso_falta': '📝 Permiso: avisa a tu supervisor con 12 h de anticipación, llena F-RH-07 en el portal y adjunta comprobante. Emergencias: ext. 3001.',
    'nomina': '💳 Pago quincenal (días 15 y último del mes). Recibos en Portal de empleados → Mi Nómina. Aclaraciones: RH ext. 3050.',
    'higiene': '🧼 Lavado de manos antes de manipular alimentos y cada 30 min · Uniforme completo en cocina · Superficies cada 2 h con solución clorada.',
    'queja_cliente': '😟 Queja: 1) Escucha 2) Muestra empatía 3) Ofrece solución 4) Registra con código QJC 5) Escala al supervisor si persiste.',
    'soporte_pos': '💻 POS: cierra la app, reinicia la terminal y vuelve a abrir. Si sigue fallando: TI ext. 2500 (06:00–24:00).',
    'despedida': '¡Hasta pronto! 👋 Recuerda registrar tu salida.',
    'revisar_insumo': '📸 Mándame una foto del insumo (manzana, plátano o naranja) con buena luz y te digo si está apto o si va a merma.',
    'fuera_alcance': 'Esa consulta está fuera de mi alcance. Puedo ayudarte con apertura, cierre, inventario, incidencias, RH o revisar la calidad de fruta con una foto.',
}

# ---------- Preprocesamiento (idéntico al notebook) ----------
def quitar_acentos(texto):
    return ''.join(c for c in unicodedata.normalize('NFD', texto) if unicodedata.category(c) != 'Mn')

def normalizar(texto):
    texto = quitar_acentos(texto.lower())
    texto = re.sub(r'[^a-z0-9ñ\s]', ' ', texto)
    return re.sub(r'\s+', ' ', texto).strip()

CONSERVAR = {'no', 'sin', 'cuando', 'cuanto', 'cuanta', 'cuantos', 'cuantas', 'donde'}
STOPWORDS = {quitar_acentos(p) for p in stopwords.words('spanish')} - CONSERVAR
stemmer = SnowballStemmer('spanish')

def tokenizar(texto):
    try:
        return word_tokenize(texto, language='spanish')
    except LookupError:
        return texto.split()

def preprocesar(texto):
    tokens = [t for t in tokenizar(normalizar(texto)) if t not in STOPWORDS]
    return ' '.join(stemmer.stem(t) for t in tokens)

def nombre_legible(clase):
    c = clase.lower()
    fruta = 'manzana' if 'apple' in c else 'plátano' if 'banana' in c else 'naranja' if 'orange' in c else c
    estado = 'en mal estado' if 'rotten' in c else 'fresca' if 'fresh' in c else '?'
    return fruta, estado

# ---------- Modelo visual: misma arquitectura del notebook ----------
def construir_modelo_vision(num_clases):
    import tensorflow as tf
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.applications.resnet50 import preprocess_input
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip('horizontal_and_vertical'), layers.RandomRotation(0.10),
        layers.RandomZoom(0.15), layers.RandomContrast(0.15)], name='data_augmentation')
    base = ResNet50(weights=None, include_top=False, input_shape=IMG_SIZE + (3,))
    entradas = layers.Input(shape=IMG_SIZE + (3,))
    x = data_augmentation(entradas)
    x = layers.Lambda(preprocess_input, name='preprocesamiento_resnet')(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    salidas = layers.Dense(num_clases, activation='softmax')(x)
    return models.Model(entradas, salidas, name='resnet50_frutas')

WEIGHTS_URL = os.environ.get('WEIGHTS_URL',
    'https://github.com/oscargaytang-art/AsistenteOps/releases/download/v1.0/resnet50_frutas.weights.h5')

def _descargar_pesos(destino):
    """En la nube los pesos (~95 MB) no viven en el repo: se descargan del Release de GitHub."""
    import requests
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    with requests.get(WEIGHTS_URL, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(destino + '.tmp', 'wb') as f:
            for trozo in r.iter_content(1 << 20):
                f.write(trozo)
    os.replace(destino + '.tmp', destino)

def _entrenar_texto():
    """Respaldo: reentrena el clasificador con la misma configuración del notebook
    (TF-IDF 1-2 gramas + SVM calibrado, partición 80/20 estratificada, semilla 42)."""
    import pandas as pd
    from sklearn.pipeline import Pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import train_test_split
    df = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'dataset_intenciones.csv'))
    X = df.texto.apply(preprocesar)
    X_tr, _, y_tr, _ = train_test_split(X, df.intencion, test_size=0.2, stratify=df.intencion, random_state=42)
    return Pipeline([('vec', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                     ('clf', CalibratedClassifierCV(LinearSVC(C=1.0, random_state=42), cv=3))]).fit(X_tr, y_tr)

def cargar_modelos(dir_modelos=DIR_MODELOS):
    try:
        modelo_texto = joblib.load(os.path.join(dir_modelos, 'modelo_texto.joblib'))
    except Exception:
        modelo_texto = _entrenar_texto()
    ruta_clases = os.path.join(dir_modelos, 'clases_imagen.json')
    if os.path.exists(ruta_clases):
        with open(ruta_clases) as f:
            clases = json.load(f)
    else:
        clases = ['freshapples', 'freshbanana', 'freshoranges', 'rottenapples', 'rottenbanana', 'rottenoranges']
    ruta_pesos = os.path.join(dir_modelos, 'resnet50_frutas.weights.h5')
    if not os.path.exists(ruta_pesos):
        _descargar_pesos(ruta_pesos)
    modelo_vision = construir_modelo_vision(len(clases))
    modelo_vision.load_weights(ruta_pesos)
    return modelo_texto, modelo_vision, clases

# ---------- Agente ----------
class AsistenteOps:
    UMBRAL_TEXTO = 0.30
    UMBRAL_IMAGEN = 0.70

    def __init__(self, modelo_texto, modelo_vision, clases):
        self.modelo_texto, self.modelo_vision, self.clases = modelo_texto, modelo_vision, clases
        self.sesiones = {}          # memoria de conversación por sesión: última intención

    def clasificar_texto(self, texto):
        prob = self.modelo_texto.predict_proba([preprocesar(texto)])[0]
        i = int(np.argmax(prob))
        top = np.argsort(prob)[::-1][:3]
        return self.modelo_texto.classes_[i], float(prob[i]), [(self.modelo_texto.classes_[j], float(prob[j])) for j in top]

    def clasificar_imagen(self, imagen):
        if not isinstance(imagen, Image.Image):
            imagen = Image.open(imagen)
        arr = np.array(imagen.convert('RGB').resize(IMG_SIZE), dtype='float32')[None, ...]
        prob = self.modelo_vision.predict(arr, verbose=0)[0]
        i = int(np.argmax(prob))
        fruta, estado = nombre_legible(self.clases[i])
        return fruta, estado, float(prob[i]), {' '.join(nombre_legible(c)): float(p) for c, p in zip(self.clases, prob)}

    def interpretar_imagen(self, fruta, estado, conf):
        if conf < self.UMBRAL_IMAGEN:
            return ('revision_manual', f'🤔 No estoy seguro (confianza {conf:.0%}). Puede que no sea manzana, plátano o naranja, '
                    'o que la foto no sea clara. Toma otra con buena luz y la fruta sola; si dudas, consulta al supervisor.')
        if estado == 'en mal estado':
            return ('merma', f'🔴 Detecté {fruta} en mal estado (confianza {conf:.0%}). No la uses: sepárala, regístrala como '
                    'merma y revisa el resto del lote. Si llegó así del proveedor, levanta ticket a Calidad.')
        return ('apto', f'🟢 La {fruta} se ve fresca (confianza {conf:.0%}). Es apta; verifica la fecha de recepción '
                'y almacénala según la tabla de caducidad.')

    def responder_texto(self, texto, sesion='default'):
        intencion, conf, top = self.clasificar_texto(texto)
        ultima = self.sesiones.get(sesion)
        contexto = False
        if conf < self.UMBRAL_TEXTO and ultima:
            intencion, contexto = ultima, True
        elif conf < self.UMBRAL_TEXTO:
            intencion = 'fuera_alcance'
        if intencion not in ('saludo', 'despedida', 'fuera_alcance'):
            self.sesiones[sesion] = intencion
        return {'intencion': intencion, 'confianza': round(conf, 3), 'uso_contexto': contexto,
                'top3': [{'intencion': i, 'prob': round(p, 3)} for i, p in top], 'respuesta': RESPUESTAS[intencion]}

    def responder_imagen(self, imagen, sesion='default'):
        fruta, estado, conf, probs = self.clasificar_imagen(imagen)
        dictamen, texto = self.interpretar_imagen(fruta, estado, conf)
        self.sesiones[sesion] = 'revisar_insumo'
        return {'intencion': 'revisar_insumo', 'prediccion': f'{fruta} {estado}', 'confianza': round(conf, 3),
                'dictamen': dictamen, 'probabilidades': {k: round(v, 3) for k, v in probs.items()}, 'respuesta': texto}
