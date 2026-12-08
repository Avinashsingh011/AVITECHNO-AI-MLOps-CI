"""Opt-in local RBAC lab. Not an enterprise identity provider."""
import argparse
import getpass
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

import jwt
from pydantic import BaseModel, ConfigDict, Field

ROLES = ("admin", "helpdesk", "user")
ISSUER = "avitechno-local"
AUDIENCE = "avitechno-aiops"
TOKEN_SECONDS = 900
N, R, P = 2**17, 8, 1

class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)

def normalize(name):
    name = name.strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,63}", name):
        raise ValueError("Invalid username")
    return name

def derive(password, salt):
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=N, r=R, p=P, dklen=32, maxmem=256*1024*1024)

class UserStore:
    def __init__(self,path):
        self.path = Path(path).resolve()

    def connect(self, readonly=False):
        con = sqlite3.connect(self.path.as_uri()+"?mode=ro", uri=True, timeout=5) if readonly else sqlite3.connect(self.path,timeout=5)
        con.row_factory=sqlite3.Row
        return con

    def initialize(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with closing(self.connect()) as c,c:
            c.execute("""CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY, role TEXT NOT NULL CHECK(role IN ('admin','helpdesk','user')),
                salt BLOB NOT NULL, digest BLOB NOT NULL, active INTEGER NOT NULL DEFAULT 1,
                revision INTEGER NOT NULL DEFAULT 1)""")

    def add(self,username,password,role):
        username=normalize(username)
        if role not in ROLES or not 12<=len(password)<=128:
            raise ValueError("Use a valid role and a password of 12–128 characters")
        salt=secrets.token_bytes(16)
        digest=derive(password,salt)
        with closing(self.connect()) as c,c:
            c.execute("INSERT INTO users(username,role,salt,digest) VALUES(?,?,?,?)",(username,role,salt,digest))

    def get(self,username):
        with closing(self.connect(readonly=True)) as c:
            return c.execute("SELECT * FROM users WHERE username=?",(username,)).fetchone()

    def users(self):
        with closing(self.connect(readonly=True)) as c:
            return [dict(r) for r in c.execute("SELECT username,role,active FROM users ORDER BY username")]

    def reset_password(self,username,password):
        username=normalize(username)
        if not 12<=len(password)<=128:
            raise ValueError("Use a password of 12–128 characters")
        salt=secrets.token_bytes(16)
        digest=derive(password,salt)
        with closing(self.connect()) as c,c:
            if c.execute("UPDATE users SET salt=?,digest=?,revision=revision+1 WHERE username=?",
                         (salt,digest,username)).rowcount!=1:
                raise ValueError("Unknown username")

    def verify_credentials(self,username,password):
        try:
            user=self.get(normalize(username))
        except ValueError:
            user=None
        salt=user["salt"] if user else b"\0"*16
        expected=user["digest"] if user else b"\0"*32
        valid=hmac.compare_digest(derive(password,salt),expected)
        return user if user and user["active"] and valid else None

    def set_active(self,username,active):
        with closing(self.connect()) as c,c:
            if c.execute("UPDATE users SET active=?,revision=revision+1 WHERE username=?",(int(active),normalize(username))).rowcount!=1:
                raise ValueError("Unknown username")

class Access:
    def __init__(self,store,secret):
        if len(secret.encode("utf-8"))<32:
            raise ValueError("APP_JWT_SECRET must contain at least 32 bytes of random secret material")
        self.store=store
        self.secret=secret
        self._login_lock=threading.Lock()
        self._attempts=[]

    @classmethod
    def from_env(cls):
        path=os.environ.get("APP_USER_DB","")
        if not path or not Path(path).is_file():
            raise RuntimeError("Initialize APP_USER_DB before starting RBAC mode")
        store=UserStore(path)
        if not any(u["role"]=="admin" and u["active"] for u in store.users()):
            raise RuntimeError("RBAC mode requires an active admin")
        return cls(store,os.environ.get("APP_JWT_SECRET",""))

    def login(self,username,password):
        # Local process-wide throttle; do not trust proxy headers. Serialize expensive hashing.
        if not self._login_lock.acquire(blocking=False):
            raise BlockingIOError("Login busy")
        try:
            now=time.monotonic()
            self._attempts=[t for t in self._attempts if now-t<60]
            if len(self._attempts)>=12:
                raise BlockingIOError("Login rate limit")
            self._attempts.append(now)
            user=self.store.verify_credentials(username,password)
            if user is None:
                return None
            now=int(time.time())
            token=jwt.encode({"sub":user["username"],"ver":user["revision"],"iss":ISSUER,
                              "aud":AUDIENCE,"iat":now,"exp":now+TOKEN_SECONDS},
                             self.secret,algorithm="HS256")
            return {"access_token":token,"token_type":"bearer","expires_in":TOKEN_SECONDS,
                    "username":user["username"],"role":user["role"]}
        finally:
            self._login_lock.release()

    def authenticate(self,token):
        try:
            claims=jwt.decode(token,self.secret,algorithms=["HS256"],issuer=ISSUER,audience=AUDIENCE,
                              options={"require":["sub","ver","iss","aud","iat","exp"]})
            user=self.store.get(claims["sub"])
            if not user or not user["active"] or user["revision"]!=claims["ver"]:
                return None
            return {"username":user["username"],"role":user["role"]}
        except (jwt.InvalidTokenError, ValueError, TypeError):
            return None

def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="command",required=True)
    add=sub.add_parser("add");add.add_argument("username");add.add_argument("role",choices=ROLES)
    sub.add_parser("list")
    for action in ("disable","enable","reset-password","verify-password"):
        cmd=sub.add_parser(action);cmd.add_argument("username")
    args=parser.parse_args()
    path=os.environ.get("APP_USER_DB")
    if not path:
        parser.error("Set APP_USER_DB to a private local SQLite file")
    store=UserStore(path)
    store.initialize()
    try:
        if args.command in ("add","reset-password"):
            prompt="New password (12–128 characters): " if args.command=="reset-password" else "Password (12–128 characters): "
            password=getpass.getpass(prompt)
            if password!=getpass.getpass("Confirm password: "):
                parser.error("Passwords do not match")
            if args.command=="add":
                store.add(args.username,password,args.role)
                print("User created:",normalize(args.username),args.role)
            else:
                store.reset_password(args.username,password)
                print("Password reset:",normalize(args.username),"(old tokens invalidated)")
        elif args.command=="verify-password":
            password=getpass.getpass("Password: ")
            user=store.verify_credentials(args.username,password) if 1<=len(password)<=128 else None
            if user is None:
                parser.exit(1,"Password verification FAILED (invalid credentials or disabled account)\n")
            print("Password verification PASSED:",user["username"],user["role"])
        elif args.command=="list":
            for user in store.users():
                print(user["username"],user["role"],"active" if user["active"] else "disabled")
        else:
            store.set_active(args.username,args.command=="enable")
            print("Account updated:",normalize(args.username))
    except sqlite3.IntegrityError:
        parser.error("Account already exists or database constraint failed")
    except ValueError as exc:
        parser.error(str(exc))

if __name__=="__main__":
    main()
