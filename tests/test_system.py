import os, unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from app.main import app, FEATURES
from app.rag import KnowledgeBase

class Integration(unittest.TestCase):
    def test_local_workflow(self):
        with TestClient(app) as c:
            self.assertEqual(c.get('/readyz').status_code,200)
            model=c.get('/model').json()
            self.assertGreaterEqual(model['metrics']['roc_auc'],.60)
            self.assertTrue(model['synthetic'])
            row=dict(zip(FEATURES,[85,89,75,150,3,2]))
            r=c.post('/predict',json=row)
            self.assertEqual(r.status_code,200)
            self.assertTrue(0<=r.json()['incident_probability']<=1)
            self.assertEqual(r.json()['model_version'],model['version'])
            self.assertEqual(c.post('/predict',json={**row,'cpu_pct':101}).status_code,422)
            self.assertEqual(c.post('/predict',json={}).status_code,422)
            a=c.post('/ask',json={'question':'WAN packet loss VPN latency'}).json()
            self.assertEqual(a['sources'][0]['id'],'RB-002')
            self.assertIn('[RB-002]',a['answer'])
            self.assertEqual(c.post('/ask',json={'question':'xylophone unicorn'}).json()['sources'],[])
            self.assertEqual(c.get('/drift').json()['status'],'insufficient_data')
            for _ in range(30): self.assertEqual(c.post('/predict',json=row).status_code,200)
            self.assertEqual(c.get('/drift').json()['status'],'review')
            self.assertIn('avitechno_requests_total{route="predict"} 31',c.get('/metrics').text)
            with patch('app.main.API_KEY','test-only'):
                self.assertEqual(c.get('/model').status_code,401)
                self.assertEqual(c.get('/model',headers={'X-API-Key':'test-only'}).status_code,200)
    def test_api_mode_mock(self):
        def post(self,path,payload):
            if path=='/embeddings': return {'data':[{'index':i,'embedding':[1.,0.] if 'WAN' in t else [0.,1.]} for i,t in enumerate(payload['input'])]}
            return {'choices':[{'message':{'content':'Inspect network logs [RB-002].'}}]}
        with patch.dict(os.environ,{'AI_PROVIDER':'api','LLM_BASE_URL':'https://example.invalid','LLM_API_KEY':'test','EMBEDDING_MODEL':'embed','CHAT_MODEL':'chat'}), patch.object(KnowledgeBase,'post',post):
            result=KnowledgeBase().ask('WAN')
            self.assertEqual(result['sources'][0]['id'],'RB-002')
            self.assertIn('RB-002',result['answer'])
            self.assertEqual(result['mode'],'api')

if __name__=='__main__': unittest.main()
