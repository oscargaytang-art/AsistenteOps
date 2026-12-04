"""API REST de AsistenteOps (Flask).

Endpoints
  GET  /health            estado del servicio y modelos cargados
  POST /chat              {"mensaje": str, "sesion": str}      -> intención + respuesta
  POST /imagen            multipart: archivo=<foto>, sesion=str -> dictamen de calidad
"""
import io, os, time, logging
from flask import Flask, request, jsonify
from PIL import Image
from nucleo import cargar_modelos, AsistenteOps

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
app = Flask(__name__)

t0 = time.time()
modelo_texto, modelo_vision, clases = cargar_modelos()
asistente = AsistenteOps(modelo_texto, modelo_vision, clases)
logging.info('Modelos cargados en %.1f s', time.time() - t0)

EXT_PERMITIDAS = {'jpg', 'jpeg', 'png', 'webp'}
MAX_BYTES = 8 * 1024 * 1024


@app.get('/health')
def health():
    return jsonify(status='ok', clases_imagen=clases, intenciones=list(modelo_texto.classes_))


@app.post('/chat')
def chat():
    datos = request.get_json(silent=True) or {}
    mensaje = (datos.get('mensaje') or '').strip()
    if not mensaje:
        return jsonify(error='El campo "mensaje" es obligatorio'), 400
    if len(mensaje) > 500:
        return jsonify(error='El mensaje excede 500 caracteres'), 400
    t = time.time()
    r = asistente.responder_texto(mensaje, datos.get('sesion', 'default'))
    r['latencia_ms'] = round((time.time() - t) * 1000, 1)
    logging.info('chat intencion=%s conf=%.3f', r['intencion'], r['confianza'])
    return jsonify(r)


@app.post('/imagen')
def imagen():
    archivo = request.files.get('archivo')
    if archivo is None or not archivo.filename:
        return jsonify(error='Adjunta una imagen en el campo "archivo"'), 400
    if archivo.filename.rsplit('.', 1)[-1].lower() not in EXT_PERMITIDAS:
        return jsonify(error='Formato no permitido (usa jpg, png o webp)'), 415
    contenido = archivo.read()
    if len(contenido) > MAX_BYTES:
        return jsonify(error='La imagen excede 8 MB'), 413
    try:
        img = Image.open(io.BytesIO(contenido))
    except Exception:
        return jsonify(error='No se pudo leer la imagen'), 400
    t = time.time()
    r = asistente.responder_imagen(img, request.form.get('sesion', 'default'))
    r['latencia_ms'] = round((time.time() - t) * 1000, 1)
    logging.info('imagen pred=%s conf=%.3f dictamen=%s', r['prediccion'], r['confianza'], r['dictamen'])
    return jsonify(r)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))
