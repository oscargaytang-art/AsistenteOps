"""Front-end de AsistenteOps (Streamlit). Consume la API Flask definida en api.py."""
import os, uuid
import requests
import streamlit as st

API_URL = os.environ.get('API_URL', 'http://localhost:5000')

st.set_page_config(page_title='AsistenteOps', page_icon='🍽️', layout='centered')


@st.cache_resource(show_spinner='Iniciando la API y cargando los modelos (solo la primera vez, ~1 min)…')
def asegurar_api():
    """Si no hay una API Flask externa (p. ej. en Streamlit Community Cloud), la levanta en un hilo
    dentro del mismo contenedor, en el puerto 5000. La app sigue hablando con ella por HTTP/JSON."""
    try:
        if requests.get(f'{API_URL}/health', timeout=3).ok:
            return 'externa'
    except Exception:
        pass
    import threading, time
    import api                                      # al importarse carga los modelos
    threading.Thread(target=lambda: api.app.run(host='127.0.0.1', port=5000, use_reloader=False),
                     daemon=True).start()
    for _ in range(60):
        try:
            if requests.get('http://127.0.0.1:5000/health', timeout=2).ok:
                return 'interna'
        except Exception:
            time.sleep(1)
    return 'sin api'


if API_URL.startswith('http://localhost') or API_URL.startswith('http://127.0.0.1'):
    asegurar_api()

if 'sesion' not in st.session_state:
    st.session_state.sesion = str(uuid.uuid4())
    st.session_state.historial = [{'rol': 'assistant', 'texto':
        '¡Hola! Soy **AsistenteOps** 👋 Te ayudo con apertura, cierre, inventario, temperaturas, incidencias, RH '
        'y puedo revisar si una fruta está apta: súbela en el panel de la izquierda.'}]
    st.session_state.foto_id = None
    st.session_state.uploader_n = st.session_state.get('uploader_n', 0) + 1

# ---------------- Barra lateral ----------------
with st.sidebar:
    st.header('📸 Revisar insumo')
    foto = st.file_uploader('Foto de manzana, plátano o naranja', type=['jpg', 'jpeg', 'png', 'webp'],
                            key=f"foto_{st.session_state.uploader_n}")   # clave nueva = uploader vacío
    st.divider()
    st.header('⚙️ Estado del servicio')
    try:
        salud = requests.get(f'{API_URL}/health', timeout=5).json()
        st.success(f"API en línea · {len(salud['intenciones'])} intenciones · {len(salud['clases_imagen'])} clases de imagen")
    except Exception:
        st.error('No hay conexión con la API Flask')
    ver_detalle = st.toggle('Mostrar detalle técnico (intención y confianza)', value=True)
    if st.button('🗑️ Nueva conversación'):
        for k in ['sesion', 'historial', 'foto_id']:
            st.session_state.pop(k, None)
        st.rerun()

st.title('🍽️ AsistenteOps')
st.caption('Asistente operativo multimodal para restaurantes · NLP (TF‑IDF + SVM) · Visión (ResNet50)')


def mostrar(msg):
    with st.chat_message(msg['rol']):
        if msg.get('imagen') is not None:
            st.image(msg['imagen'], width=220)
        st.markdown(msg['texto'])
        if ver_detalle and msg.get('detalle'):
            st.caption(msg['detalle'])


for m in st.session_state.historial:
    mostrar(m)

# ---------------- Foto nueva ----------------
if foto is not None and foto.file_id != st.session_state.foto_id:
    st.session_state.foto_id = foto.file_id
    usuario = {'rol': 'user', 'texto': 'Revisa este insumo, por favor.', 'imagen': foto.getvalue()}
    st.session_state.historial.append(usuario); mostrar(usuario)
    try:
        with st.spinner('Analizando la imagen…'):
            r = requests.post(f'{API_URL}/imagen', files={'archivo': (foto.name, foto.getvalue(), foto.type)},
                              data={'sesion': st.session_state.sesion}, timeout=60).json()
        top = sorted(r['probabilidades'].items(), key=lambda kv: -kv[1])[:3]
        detalle = (f"Predicción: **{r['prediccion']}** · confianza {r['confianza']:.0%} · dictamen: {r['dictamen']} · "
                   f"{r['latencia_ms']} ms  \nTop 3: " + ', '.join(f'{k} {v:.0%}' for k, v in top))
        bot = {'rol': 'assistant', 'texto': r['respuesta'], 'detalle': detalle}
    except Exception as e:
        bot = {'rol': 'assistant', 'texto': f'⚠️ No pude analizar la imagen ({e}).'}
    st.session_state.historial.append(bot); mostrar(bot)

# ---------------- Mensaje de texto ----------------
if pregunta := st.chat_input('Escribe tu consulta…'):
    usuario = {'rol': 'user', 'texto': pregunta}
    st.session_state.historial.append(usuario); mostrar(usuario)
    try:
        r = requests.post(f'{API_URL}/chat', json={'mensaje': pregunta, 'sesion': st.session_state.sesion},
                          timeout=30).json()
        detalle = (f"Intención: **{r['intencion']}** · confianza {r['confianza']:.0%}"
                   + (' · usé el contexto de la conversación' if r['uso_contexto'] else '')
                   + f" · {r['latencia_ms']} ms")
        bot = {'rol': 'assistant', 'texto': r['respuesta'], 'detalle': detalle}
    except Exception as e:
        bot = {'rol': 'assistant', 'texto': f'⚠️ No hay conexión con la API ({e}).'}
    st.session_state.historial.append(bot); mostrar(bot)
