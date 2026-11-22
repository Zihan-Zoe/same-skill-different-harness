"""Local API bridge for pinned Bedrock profiles or an OpenAI-compatible API."""
import argparse,hashlib,json,os,sys,threading,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def send(self,status,obj):
  payload=json.dumps(obj).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(payload)));self.end_headers()
  try:self.wfile.write(payload)
  except (BrokenPipeError,ConnectionResetError):pass
 def do_GET(self):self.send(200,{'data':[{'id':self.server.profile['model_id'],'object':'model'}]})
 def do_POST(self):
  if self.path!='/v1/chat/completions':self.send(404,{'error':'unknown path'});return
  p=self.server.profile;body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));cap=body.get('max_tokens');timeouts={4096:120,16384:360,32768:720}
  if cap not in timeouts:self.send(400,{'error':'Unexpected token budget; bridge only accepts the frozen target sweep caps'});return
  timeout=timeouts[cap];start=time.time();requested={k:body.get(k) for k in ('model','max_tokens','temperature','top_p','seed','chat_template_kwargs')};usage={};request_id=None
  effective={'model':p['model_id'],'max_tokens':cap,'temperature':body.get('temperature') if p['temperature_supported'] else None,'seed':None,'top_p':None,'thinking_control':'provider_native; Qwen enable_thinking is not forwarded','timeout':timeout,'backend':p['backend']}
  try:
   if p['backend']=='bedrock':
    import boto3
    from botocore.config import Config
    from scripts.budget_api.converse import to_converse,from_converse
    messages,system,tools,_=to_converse(body);inference={'maxTokens':cap}
    if p['temperature_supported']:inference['temperature']=body.get('temperature',0)
    kwargs={'modelId':p['model_id'],'messages':messages,'inferenceConfig':inference}
    if system:kwargs['system']=system
    if tools:kwargs['toolConfig']=tools
    client=boto3.Session().client('bedrock-runtime',region_name=os.environ.get('AWS_REGION',p['region']),config=Config(connect_timeout=15,read_timeout=timeout,retries={'max_attempts':0}))
    raw=client.converse(**kwargs);result=from_converse(raw,p['model_id']);usage=raw.get('usage',{});request_id=raw.get('ResponseMetadata',{}).get('RequestId')
   elif p['backend']=='openai_compatible':
    from openai import OpenAI
    base=os.environ[p['base_url_env']];key=os.environ[p['api_key_env']]
    from urllib.parse import urlparse
    url=urlparse(base)
    if url.username or url.password or url.query:raise ValueError('Base URL must not contain credentials or query parameters')
    payload={k:v for k,v in body.items() if k not in ('seed','top_p','temperature','chat_template_kwargs','model','parallel_tool_calls')};payload['model']=p['model_id']
    if p['temperature_supported']:payload['temperature']=body.get('temperature',0)
    raw=OpenAI(base_url=base,api_key=key,timeout=timeout,max_retries=0).chat.completions.create(**payload);result=raw.model_dump();usage=result.get('usage') or {};request_id=result.get('id')
   else:raise ValueError('Unknown backend')
   # Empty completions at the cap are genuine model outcomes, not transport errors.
   status=200;response=result;error=None
  except Exception as e:
   status=502;error=type(e).__name__;response={'error':{'type':error,'code':(getattr(e,'response',{}).get('Error',{}).get('Code') if isinstance(getattr(e,'response',None),dict) else None),'message':'Provider request failed; check error type/code and account permissions. Raw exception text is withheld to avoid credential leakage.'}}
  audit={'time':time.time(),'ok':status==200,'requested':requested,'effective':effective,'request_sha256':hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest(),'usage':usage,'request_id':request_id,'elapsed_seconds':time.time()-start,'error_type':error}
  with self.server.lock,self.server.audit.open('a') as f:f.write(json.dumps(audit)+'\n')
  self.send(status,response)
def main():
 q=argparse.ArgumentParser();q.add_argument('--profile',required=True);q.add_argument('--port',type=int,default=9300);a=q.parse_args();p=json.loads((ROOT/f'configs/budget_api/{a.profile}.json').read_text());server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler);server.profile=p;server.lock=threading.Lock();server.audit=ROOT/'runs'/a.profile/'provider_audit.jsonl';server.audit.parent.mkdir(parents=True,exist_ok=True);print(json.dumps({'listening':a.port,'profile':p}),flush=True);server.serve_forever()
if __name__=='__main__':main()
