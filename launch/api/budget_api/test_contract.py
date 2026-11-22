"""Offline bridge/matrix contract tests; never sends a network request."""
import io,json,sys,tempfile,threading,types,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.budget_api.bridge import Handler
from scripts.budget_api.run import matrix,PROFILES
from scripts.budget_api.cell import ROOT,read
from scripts.budget_api.converse import to_converse
class Contract(unittest.TestCase):
 def test_full_matrix(self):
  for profile in PROFILES:
   jobs=matrix(profile);self.assertEqual(len(jobs),216);self.assertEqual(sum(x['tasks'] for x in jobs),44928);self.assertEqual({j['repeat'] for j in jobs},{1});self.assertEqual(len({tuple(j.items()) for j in jobs}),216)
 def test_provider_caps_and_empty_completion(self):
  for profile in PROFILES:
   for cap in (4096,16384,32768):
    captured={}
    def converse(**kw):captured.update(kw);return {'output':{'message':{'content':[]}},'stopReason':'max_tokens','usage':{'inputTokens':2,'outputTokens':cap}}
    fake=types.SimpleNamespace(Session=lambda:types.SimpleNamespace(client=lambda *a,**k:types.SimpleNamespace(converse=converse)))
    with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,{'boto3':fake,'botocore.config':types.SimpleNamespace(Config=lambda **kw:None)}):
     p=read(ROOT/f'configs/budget_api/{profile}.json');body={'model':'legacy-alias','messages':[{'role':'user','content':'test'}],'max_tokens':cap,'temperature':0,'top_p':1,'seed':42,'chat_template_kwargs':{'enable_thinking':False}}
     raw=json.dumps(body).encode();handler=Handler.__new__(Handler);handler.path='/v1/chat/completions';handler.headers={'Content-Length':str(len(raw))};handler.rfile=io.BytesIO(raw);handler.server=types.SimpleNamespace(profile=p,lock=threading.Lock(),audit=Path(tmp)/'audit.jsonl');response=[];handler.send=lambda *x:response.append(x);handler.do_POST()
     self.assertEqual(response[0][0],200);self.assertEqual(response[0][1]['choices'][0]['finish_reason'],'length');self.assertEqual(captured['modelId'],p['model_id']);self.assertEqual(captured['inferenceConfig']['maxTokens'],cap);self.assertEqual('temperature' in captured['inferenceConfig'],p['temperature_supported']);self.assertNotIn('seed',captured);self.assertNotIn('chat_template_kwargs',captured);audit=json.loads(handler.server.audit.read_text());self.assertEqual(audit['effective']['seed'],None)
 def test_tool_results_preserve_order(self):
  messages,_,_,_=to_converse({'messages':[{'role':'tool','tool_call_id':'a','content':'first'},{'role':'tool','tool_call_id':'b','content':'second'}]})
  self.assertEqual(len(messages),1);self.assertEqual([x['toolResult']['toolUseId'] for x in messages[0]['content']],['a','b'])
if __name__=='__main__':unittest.main()
