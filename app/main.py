import hashlib, hmac, json, os, re, threading, time
from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Header, Depends, Response
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.openapi.docs import get_swagger_ui_html, get_redoc_html
from pydantic import BaseModel, Field
from app.rag import KnowledgeBase
from app.conversation import ChatRequest, chat as contextual_chat
from app.access import Access, LoginRequest
from ml.train import ART, FEATURES

ROOT=Path(__file__).resolve().parents[1]
MODEL=None; REPORT=None; KB=None
lock=threading.Lock(); counts={'predict':0,'ask':0,'errors':0}; latencies={'predict':0.,'ask':0.}; recent=[]
API_KEY=os.getenv('APP_API_KEY','')
RBAC=None

def require_roles(*roles):
    def dependency(x_api_key:str=Header(default=''), authorization:str=Header(default='')):
        if RBAC is None:
            if API_KEY and not hmac.compare_digest(x_api_key,API_KEY): raise HTTPException(401,'Invalid API key')
            return None
        scheme, _, token=authorization.partition(' ')
        principal=RBAC.authenticate(token) if scheme.lower()=='bearer' and token else None
        if not principal: raise HTTPException(401,'Authentication required',headers={'WWW-Authenticate':'Bearer'})
        if principal['role'] not in roles: raise HTTPException(403,'Insufficient permission')
        return principal
    return dependency

auth=require_roles('admin','helpdesk','user')
ops=require_roles('admin','helpdesk')
admin=require_roles('admin')

@asynccontextmanager
async def lifespan(app):
    global MODEL,REPORT,KB,RBAC
    mode=os.getenv('APP_AUTH_MODE','legacy')
    if mode not in ('legacy','rbac'): raise RuntimeError('Invalid APP_AUTH_MODE')
    if mode=='rbac' and os.getenv('APP_ENV')=='production': raise RuntimeError('Local RBAC lab is not a production identity provider')
    RBAC=Access.from_env() if mode=='rbac' else None
    version=(ART/'current.txt').read_text().strip()
    if not re.fullmatch(r'[0-9]{8}T[0-9]{6}-[a-f0-9]{6}',version): raise RuntimeError('Invalid model version')
    p=ART/version
    REPORT=json.loads((p/'report.json').read_text())
    if hashlib.sha256((p/'model.joblib').read_bytes()).hexdigest()!=REPORT['model_sha256']: raise RuntimeError('Model checksum mismatch')
    MODEL=joblib.load(p/'model.joblib') # trusted, locally generated artifact only
    KB=KnowledgeBase()
    if os.getenv('APP_ENV')=='production' and not API_KEY: raise RuntimeError('Production requires APP_API_KEY')
    yield

app=FastAPI(title='AVITECHNO AIOps ML',version='1.0.0',lifespan=lifespan,docs_url=None,redoc_url=None)
app.mount('/static', StaticFiles(directory=ROOT/'app/static'), name='static')

@app.get('/favicon.ico', include_in_schema=False)
def favicon(): return FileResponse(ROOT/'app/static/avitechno-favicon.png', media_type='image/png')

@app.get('/docs', include_in_schema=False)
def swagger_docs():
    return get_swagger_ui_html(openapi_url=app.openapi_url,title='AVITECHNO | API documentation',swagger_favicon_url='/favicon.ico')

@app.get('/redoc', include_in_schema=False)
def redoc():
    return get_redoc_html(openapi_url=app.openapi_url,title='AVITECHNO | API reference',redoc_favicon_url='/favicon.ico')
class Telemetry(BaseModel):
    cpu_pct:float=Field(ge=0,le=100)
    memory_pct:float=Field(ge=0,le=100)
    disk_pct:float=Field(ge=0,le=100)
    latency_ms:float=Field(ge=0,le=100000)
    error_rate_pct:float=Field(ge=0,le=100)
    packet_loss_pct:float=Field(ge=0,le=100)
class Question(BaseModel):
    question:str=Field(min_length=3,max_length=1000)
def record(route,started,error=False):
    with lock:
        counts[route]+=1; latencies[route]+=time.perf_counter()-started
        if error: counts['errors']+=1
@app.get('/',response_class=HTMLResponse)
def home(): return (ROOT/'app/dashboard.html').read_text(encoding='utf-8')
@app.get('/chatbot',response_class=HTMLResponse,include_in_schema=False)
def chatbot(): return (ROOT/'app/chatbot.html').read_text(encoding='utf-8')
@app.get('/healthz')
def health(): return {'status':'ok'}
@app.get('/readyz')
def ready():
    if MODEL is None or KB is None: raise HTTPException(503,'Not ready')
    return {'status':'ready','model_version':REPORT['version']}
@app.get('/auth/mode')
def access_mode(): return {'mode':'rbac' if RBAC is not None else 'legacy'}

@app.post('/auth/login')
def login(credentials:LoginRequest,response:Response):
    if RBAC is None: raise HTTPException(404,'Login disabled')
    try:
        result=RBAC.login(credentials.username,credentials.password)
    except BlockingIOError:
        raise HTTPException(429,'Too many login attempts or login busy',headers={'Retry-After':'60'})
    if result is None: raise HTTPException(401,'Invalid credentials')
    response.headers['Cache-Control']='no-store'
    return result

@app.get('/auth/me')
def me(principal=Depends(auth)):
    if RBAC is None: raise HTTPException(404,'Login disabled')
    return principal

@app.get('/auth/users',dependencies=[Depends(admin)])
def list_users():
    if RBAC is None: raise HTTPException(404,'Login disabled')
    return RBAC.store.users()

@app.get('/model',dependencies=[Depends(ops)])
def model_info(): return REPORT
@app.post('/predict',dependencies=[Depends(ops)])
def predict(x:Telemetry):
    start=time.perf_counter()
    try:
        row=[getattr(x,f) for f in FEATURES]; p=float(MODEL.predict_proba([row])[0,1])
        with lock:
            recent.append(row)
            if len(recent)>500: recent.pop(0)
        record('predict',start)
        return {'incident_probability':round(p,4),'risk':'HIGH' if p>=REPORT['threshold'] else 'LOW','threshold':REPORT['threshold'],'model_version':REPORT['version'],'advisory_only':True}
    except Exception:
        record('predict',start,True); raise HTTPException(500,'Inference failed')
@app.post('/ask',dependencies=[Depends(auth)])
def ask(q:Question):
    start=time.perf_counter()
    try: result=KB.ask(q.question)
    except Exception as exc:
        import logging
        logging.getLogger(__name__).error(
            "RAG failure: %s, upstream_status=%s",
            type(exc).__name__,
            getattr(getattr(exc, "response", None), "status_code", None)
        )
        record('ask',start,True)
        raise HTTPException(502,'Knowledge service unavailable')
    record('ask',start); return result
@app.post('/chat',dependencies=[Depends(auth)])
def chat(q:ChatRequest):
    start=time.perf_counter()
    try:
        result=contextual_chat(KB,q)
    except Exception as exc:
        import logging
        logging.getLogger(__name__).error("Chat failure: %s",type(exc).__name__)
        record('ask',start,True)
        raise HTTPException(502,'Knowledge service unavailable')
    record('ask',start)
    return result

@app.get('/drift',dependencies=[Depends(ops)])
def drift():
    with lock: x=np.array(recent)
    if len(x)<30: return {'status':'insufficient_data','samples':len(x),'minimum':30}
    z=np.abs(x.mean(axis=0)-REPORT['baseline_mean'])/np.maximum(REPORT['baseline_std'],1e-6)
    return {'status':'review' if max(z)>1 else 'ok','samples':len(x),'mean_shift_in_std':dict(zip(FEATURES,z.round(3).tolist())),'note':'Heuristic, not proof of performance degradation'}
@app.get('/metrics',dependencies=[Depends(admin)])
def metrics():
    with lock:
        lines=['# TYPE avitechno_requests_total counter']+[f'avitechno_requests_total{{route="{r}"}} {counts[r]}' for r in ('predict','ask')]
        lines+=['# TYPE avitechno_errors_total counter',f'avitechno_errors_total {counts["errors"]}','# TYPE avitechno_request_seconds_sum counter']+[f'avitechno_request_seconds_sum{{route="{r}"}} {latencies[r]}' for r in ('predict','ask')]
    return Response('\n'.join(lines)+'\n',media_type='text/plain; version=0.0.4')

