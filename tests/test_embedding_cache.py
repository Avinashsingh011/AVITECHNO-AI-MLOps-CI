import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from app.rag import KnowledgeBase
from app.knowledge import Catalog

class EmbeddingCacheTests(unittest.TestCase):
    def test_restart_invalidation_and_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            cache=Path(directory)/"embeddings.db"
            catalog=Path(directory)/"knowledge.db"
            cat=Catalog(catalog)
            cat.initialize()
            calls=[]
            def fake_post(self,path,payload):
                if path=='/embeddings':
                    calls.append(len(payload['input']))
                    return {'data':[{'index':i,'embedding':[1.,0.] if 'WAN' in t else [0.,1.]} for i,t in enumerate(payload['input'])]}
                return {'choices':[{'message':{'content':'Inspect interface errors [RB-002].'}}]}
            env={'AI_PROVIDER':'api','VECTOR_BACKEND':'numpy','LLM_BASE_URL':'https://example.invalid',
                 'LLM_API_KEY':'test','EMBEDDING_MODEL':'embed','CHAT_MODEL':'chat',
                 'KB_EMBED_CACHE_PATH':str(cache),'KB_CATALOG_PATH':str(catalog),'KB_EMBED_REVISION':'rev-a'}
            with patch.dict(os.environ,env),patch.object(KnowledgeBase,'post',fake_post):
                cold=KnowledgeBase()
                self.assertEqual(cold.embedding_cache_status,'miss')
                self.assertEqual(sum(calls),40)
                calls.clear()
                warm=KnowledgeBase()
                self.assertEqual(warm.embedding_cache_status,'hit')
                self.assertEqual(calls,[])
                self.assertEqual(warm.ask('WAN')['sources'][0]['id'],'RB-002')
                self.assertEqual(calls,[1])
                calls.clear()
                cat.add("new.txt",b"Approved document for calibration")
                updated=KnowledgeBase()
                self.assertEqual(updated.embedding_cache_status,'miss')
                self.assertEqual(sum(calls),41)
                calls.clear()
                # Close the file handle as well as committing the test mutation.
                with closing(sqlite3.connect(cache)) as c, c:
                    c.execute("UPDATE vectors SET sha='invalid'")
                self.assertEqual(KnowledgeBase().embedding_cache_status,'miss')
                self.assertEqual(sum(calls),41)
                calls.clear()
                with patch.dict(os.environ,{'KB_EMBED_REVISION':'rev-b'}):
                    self.assertEqual(KnowledgeBase().embedding_cache_status,'miss')
                    self.assertEqual(sum(calls),41)

    def test_invalid_embedding_response(self):
        env={'AI_PROVIDER':'api','VECTOR_BACKEND':'numpy','LLM_BASE_URL':'https://example.invalid',
             'LLM_API_KEY':'test','EMBEDDING_MODEL':'embed','CHAT_MODEL':'chat','KB_EMBED_CACHE_PATH':'','KB_CATALOG_PATH':''}
        with patch.dict(os.environ,env),patch.object(KnowledgeBase,'post',return_value={'data':[]}):
            with self.assertRaises(RuntimeError):
                KnowledgeBase()
