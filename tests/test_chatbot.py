import os, unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from app.main import app
from app.rag import KnowledgeBase

class ChatbotTests(unittest.TestCase):
    def test_catalog_and_retrieval(self):
        with patch.dict(os.environ, {'AI_PROVIDER':'local','VECTOR_BACKEND':'numpy'}):
            kb=KnowledgeBase()
            self.assertGreaterEqual(len(kb.docs),40)
            self.assertEqual(len({d['id'] for d in kb.docs}),len(kb.docs))
            for question,expected in [
                ('Outlook cannot send receive email','RB-010'),
                ('Teams meeting microphone camera not working','RB-012'),
                ('Wi-Fi connected no internet','RB-017'),
                ('Printer offline print queue stuck','RB-019'),
                ('Kubernetes pod CrashLoopBackOff','RB-033'),
                ('WAN packet loss VPN latency','RB-002')]:
                with self.subTest(question=question):
                    result=kb.ask(question)
                    self.assertEqual(result['sources'][0]['id'],expected)
                    self.assertTrue(result['human_approval_required'])
            self.assertEqual(kb.ask('xylophone unicorn')['sources'],[])

    def test_invalid_generation_citations(self):
        def fake_post(self, path, payload):
            if path == '/embeddings':
                return {'data':[{'index':i,'embedding':[1.,0.] if 'WAN' in t else [0.,1.]} for i,t in enumerate(payload['input'])]}
            return {'choices':[{'message':{'content':'Unsupported advice [RB-999].'}}]}
        env={'AI_PROVIDER':'api','VECTOR_BACKEND':'numpy','LLM_BASE_URL':'https://example.invalid','LLM_API_KEY':'test','EMBEDDING_MODEL':'embed','CHAT_MODEL':'chat'}
        with patch.dict(os.environ,env), patch.object(KnowledgeBase,'post',fake_post):
            r=KnowledgeBase().ask('WAN')
            self.assertEqual(r['answer_type'],'retrieved_excerpts')
            self.assertIn('[RB-002]',r['answer'])
            self.assertNotIn('RB-999',r['answer'])

    def test_chatbot_page(self):
        with TestClient(app) as c:
            r=c.get('/chatbot')
            self.assertEqual(r.status_code,200)
            self.assertIn('IT Support Assistant',r.text)
            self.assertIn('/chat',r.text)
