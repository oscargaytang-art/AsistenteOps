# =====================================================================
# CELDA 3 — Desplegar AsistenteOps desde Colab (API Flask + Streamlit + Cloudflare Tunnel)
# Requisitos: haber corrido la CELDA 1 (carpeta modelos/) y subir AsistenteOps.zip cuando lo pida.
# =====================================================================
import subprocess, time, re, os, shutil, zipfile, requests
from google.colab import files

print('Sube AsistenteOps.zip'); sub = files.upload()
zipfile.ZipFile(next(iter(sub))).extractall('/content/app')
REPO = '/content/app/AsistenteOps'
shutil.copytree('/content/modelos', f'{REPO}/modelos', dirs_exist_ok=True)

subprocess.run('pip install -q streamlit flask', shell=True)
if not os.path.exists('/content/cloudflared'):
    subprocess.run('wget -q -O /content/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /content/cloudflared', shell=True)

# 1) API Flask
api = subprocess.Popen('python api.py > /content/api.log 2>&1', shell=True, cwd=REPO)
for _ in range(90):
    try:
        if requests.get('http://localhost:5000/health', timeout=2).ok: break
    except Exception: time.sleep(2)
print('API:', requests.get('http://localhost:5000/health').json()['status'])

# 2) Front-end Streamlit
st = subprocess.Popen('streamlit run app.py --server.port 8501 --server.headless true > /content/st.log 2>&1',
                      shell=True, cwd=REPO, env={**os.environ, 'API_URL': 'http://localhost:5000'})
time.sleep(8)

# 3) Túneles públicos de Cloudflare (app y API)
def tunel(puerto, log):
    subprocess.Popen(f'/content/cloudflared tunnel --url http://localhost:{puerto} --no-autoupdate > {log} 2>&1', shell=True)
    for _ in range(40):
        time.sleep(1.5)
        m = re.search(r'https://[a-z0-9-]+\.trycloudflare\.com', open(log).read()) if os.path.exists(log) else None
        if m: return m.group(0)
URL_APP, URL_API = tunel(8501, '/content/cf_app.log'), tunel(5000, '/content/cf_api.log')
print('\n🌐 App pública (Streamlit):', URL_APP)
print('🔌 API pública (Flask):     ', URL_API, ' → prueba', URL_API + '/health')


# =====================================================================
# CELDA 4 — Pruebas funcionales de la API publicada (evidencia para el documento)
# =====================================================================
import pandas as pd, glob, json
casos = ['Hola, buenos días', 'me toca cerrar, ¿qué hago?', 'el refri marca 8 grados', '¿y luego qué hago?',
         'la freidora no funciona', '¿cuándo pagan la quincena?', 'tengo un cliente molesto', 'el POS no imprime',
         'quiero pedir permiso el viernes', 'cuéntame un chiste', 'gracias, hasta luego']
pruebas = []
for t in casos:
    r = requests.post(f'{URL_API}/chat', json={'mensaje': t, 'sesion': 'prueba'}).json()
    pruebas.append({'tipo': 'texto', 'entrada': t, 'salida': r['intencion'], 'confianza': r['confianza'],
                    'contexto': r['uso_contexto'], 'latencia_ms': r['latencia_ms']})
for ruta in sorted(glob.glob('fotos_reales/recortes/*/*.jpg'))[::3]:
    with open(ruta, 'rb') as f:
        r = requests.post(f'{URL_API}/imagen', files={'archivo': (os.path.basename(ruta), f, 'image/jpeg')}).json()
    pruebas.append({'tipo': 'imagen', 'entrada': os.path.basename(ruta), 'salida': f"{r['prediccion']} → {r['dictamen']}",
                    'confianza': r['confianza'], 'contexto': None, 'latencia_ms': r['latencia_ms']})
# Errores controlados
pruebas.append({'tipo': 'error', 'entrada': 'POST /chat sin mensaje', 'salida': requests.post(f'{URL_API}/chat', json={}).status_code})
pruebas.append({'tipo': 'error', 'entrada': 'POST /imagen sin archivo', 'salida': requests.post(f'{URL_API}/imagen').status_code})
df_pruebas = pd.DataFrame(pruebas); display(df_pruebas)
print('Latencia media texto:', df_pruebas[df_pruebas.tipo=='texto'].latencia_ms.mean().round(1), 'ms | imagen:',
      df_pruebas[df_pruebas.tipo=='imagen'].latencia_ms.mean().round(1), 'ms')
df_pruebas.to_csv('pruebas_api.csv', index=False)
with open('urls.json', 'w') as f: json.dump({'app': URL_APP, 'api': URL_API}, f)
with zipfile.ZipFile('evidencias_despliegue.zip', 'w') as z:
    for a in ['pruebas_api.csv', 'urls.json', '/content/api.log']: z.write(a, os.path.basename(a))
files.download('evidencias_despliegue.zip')
