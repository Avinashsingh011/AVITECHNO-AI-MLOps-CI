import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import jwt
from fastapi.testclient import TestClient
from app.main import app
from app.access import Access, UserStore, ISSUER, AUDIENCE

class AccessTests(unittest.TestCase):
    def test_rbac_login_roles_expiration_and_revocation(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'auth.db'
            store=UserStore(path);store.initialize()
            password='test-only-long-password'
            for role in ('admin','helpdesk','user'):
                store.add(role,password,role)
            secret='test-only-key-material-32-bytes-long'
            env={'APP_AUTH_MODE':'rbac','APP_USER_DB':str(path),'APP_JWT_SECRET':secret,
                 'AI_PROVIDER':'local','VECTOR_BACKEND':'numpy','KB_CATALOG_PATH':''}
            with patch.dict(os.environ,env),TestClient(app) as c:
                self.assertEqual(c.get('/auth/mode').json()['mode'],'rbac')
                self.assertEqual(c.post('/ask',json={'question':'WAN packet loss'}).status_code,401)
                self.assertEqual(c.post('/auth/login',json={'username':'user','password':'wrong'}).status_code,401)
                headers={}
                for role in ('admin','helpdesk','user'):
                    r=c.post('/auth/login',json={'username':role,'password':password})
                    self.assertEqual(r.status_code,200)
                    self.assertEqual(r.headers['cache-control'],'no-store')
                    self.assertEqual(r.json()['role'],role)
                    headers[role]={'Authorization':'Bearer '+r.json()['access_token']}
                self.assertEqual(c.get('/auth/me',headers=headers['user']).json()['role'],'user')
                self.assertEqual(c.post('/chat',json={'question':'WAN packet loss'},headers=headers['user']).status_code,200)
                self.assertEqual(c.get('/model',headers=headers['user']).status_code,403)
                self.assertEqual(c.get('/model',headers=headers['helpdesk']).status_code,200)
                self.assertEqual(c.get('/auth/users',headers=headers['helpdesk']).status_code,403)
                self.assertEqual(c.get('/metrics',headers=headers['helpdesk']).status_code,403)
                self.assertEqual(c.get('/metrics',headers=headers['admin']).status_code,200)
                users=c.get('/auth/users',headers=headers['admin']).json()
                self.assertEqual(len(users),3)
                self.assertNotIn('digest',users[0])
                self.assertEqual(c.get('/model',headers={'X-API-Key':'anything'}).status_code,401)
                expired=jwt.encode({'sub':'admin','ver':1,'iss':ISSUER,'aud':AUDIENCE,'iat':int(time.time())-20,'exp':int(time.time())-10},secret,algorithm='HS256')
                self.assertEqual(c.get('/auth/me',headers={'Authorization':'Bearer '+expired}).status_code,401)
                store.set_active('user',False)
                self.assertEqual(c.get('/auth/me',headers=headers['user']).status_code,401)
                store.set_active('user',True)
                self.assertEqual(c.get('/auth/me',headers=headers['user']).status_code,401)

    def test_invalid_secret_and_rate_limit(self):
        with self.assertRaises(ValueError):
            Access(None,'short')
        access=Access(None,'test-only-key-material-32-bytes-long')
        access._attempts=[time.monotonic()]*12
        with self.assertRaises(BlockingIOError):
            access.login('user','password')

    def test_password_reset_preserves_role_and_revokes_old_token(self):
        with tempfile.TemporaryDirectory() as directory:
            store=UserStore(Path(directory)/"auth.db")
            store.initialize()
            original="old-test-password"
            changed="new-test-password"
            store.add("labuser",original,"user")
            access=Access(store,"test-only-key-material-32-bytes-long")
            issued=access.login("labuser",original)
            old=issued["access_token"]
            before=store.get("labuser")
            store.reset_password("labuser",changed)
            after=store.get("labuser")
            self.assertNotEqual(before["salt"],after["salt"])
            self.assertEqual(after["role"],"user")
            self.assertEqual(after["revision"],before["revision"]+1)
            self.assertIsNone(access.authenticate(old))
            self.assertIsNone(access.login("labuser",original))
            self.assertIsNone(store.verify_credentials("labuser",original))
            self.assertEqual(store.verify_credentials("labuser",changed)["role"],"user")
            self.assertIsNotNone(access.login("labuser",changed))
            store.set_active("labuser",False)
            self.assertIsNone(store.verify_credentials("labuser",changed))
