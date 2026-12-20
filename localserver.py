"""Serve the study form and both prediction models on the loopback interface."""
import json, os, math, sys
from pathlib import Path
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route
from starlette.middleware.trustedhost import TrustedHostMiddleware
from localcore import predict
ROOT=Path(__file__).parent
ROOTUI=ROOT/'publicsite'
html=(ROOTUI/'page.html').read_text('utf-8').replace('DATA_JSON',(ROOTUI/'summary.json').read_text('utf-8').replace('</','<\\/')).replace('LOCAL_MODE','true')
html='<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>脓毒症重度 AKI 研究模型</title><body><script>'+(ROOTUI/'form.js').read_text('utf-8')+'</script>'+html+'</body></html>'
HEAD={'Cache-Control':'no-store','X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer','Content-Security-Policy':"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"}
async def view(request):return HTMLResponse(html,headers=HEAD)
def reply(d,status=200):return JSONResponse(d,status_code=status,headers=HEAD)
async def score(request):
    if (request.client is None or request.client.host not in ('127.0.0.1','::1')
            or request.headers.get('origin')!='http://'+request.headers['host']
            or request.headers.get('content-type','').split(';')[0]!='application/json'
            or request.headers.get('X-Study')!='local'):
        return reply({},403)
    try:
        if not 1<=int(request.headers.get('content-length','0'))<=25000:return reply({},413)
        body=await request.body()
        if len(body)>25000:return reply({},413)
        data=json.loads(body)
        if not isinstance(data,dict):return reply({},422)
        if set(data)-{'static','hourly','counts','renal','first'}:return reply({},422)
        if not isinstance(data.get('renal'),dict) or len(data['hourly'])!=6:return reply({},422)
        r=data['renal'];seq=data['hourly']
        values=[row.get('l_SCr') for row in seq if row.get('l_SCr') is not None]
        if r.get('source')=='first' and (not values or abs((data.get('first') or {}).get('l_SCr',values[0])-r['base'])>1e-5):return reply({'error':'首值与参考肌酐不一致，请核对来源 / Check the reference creatinine.'},422)
        if not any(any(v is not None for v in row.values()) for row in seq):return reply({},422)
        if values and r.get('last') is None:return reply({'error':'逐时肌酐与最近结果不符 / Missing latest creatinine.'},422)
        if values and r.get('last') is not None and (r.get('lag') is None or r['lag']>6 or r['n48']<len(values)):return reply({'error':'请核对肌酐的可见时点和次数 / Check creatinine timing and counts.'},422)
        pred=predict(data)
        return reply({x:round(100*y,5) for x,y in pred.items()})
    except (TypeError,ValueError,KeyError,OverflowError,IndexError,AttributeError,RecursionError) as e:
        msg=str(e) if type(e)==ValueError and str(e)[:1] in '数请字同近最参无测首' else '输入有误，请核对类型、范围与缺失 / Check inputs.'
        return reply({'error':msg},422)
app=Starlette(routes=[Route('/',view),Route('/score',score,methods=['POST'])])
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['localhost','127.0.0.1'])
if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8178,proxy_headers=False,access_log=False,log_level='error')

