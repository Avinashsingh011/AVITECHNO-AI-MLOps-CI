import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from app.knowledge import Catalog, chunk_text, extract
from app.knowledge_admin import app
from app.rag import KnowledgeBase

class KnowledgeTest(unittest.TestCase):
    def test_catalog_and_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"knowledge.db"
            cat=Catalog(path)
            first=cat.add("test.md",b"Zircon calibration: verify the violet calibration module before testing.")
            with self.assertRaises(ValueError):
                cat.add("duplicate.txt",b"Zircon calibration: verify the violet calibration module before testing.")
            with patch.dict(os.environ,{"KB_CATALOG_PATH":str(path),"AI_PROVIDER":"local","VECTOR_BACKEND":"numpy"}):
                kb=KnowledgeBase()
                result=kb.ask("Zircon calibration violet module")
                self.assertTrue(result["sources"][0]["id"].startswith("DOC-"))
                self.assertIn("Zircon calibration",result["answer"])
                self.assertTrue(cat.disable(first["id"]))
                self.assertEqual(len(KnowledgeBase().docs),40)
                self.assertEqual(len(kb.docs),41)
    def test_admin_auth_and_approval(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ,{"KB_CATALOG_PATH":str(Path(folder)/"kb.db"),"KB_ADMIN_KEY":"test-admin-key-not-production-123"}):
            with TestClient(app,base_url="http://127.0.0.1") as c:
                h={"X-Admin-Key":"test-admin-key-not-production-123"}
                self.assertEqual(c.get("/api/documents").status_code,401)
                self.assertEqual(c.get("/api/documents",headers=h).json(),[])
                self.assertEqual(c.post("/api/documents?filename=a.txt",headers=h,content=b"test").status_code,400)
                r=c.post("/api/documents?filename=a.txt&approved=true",headers=h,content=b"Approved testing guide")
                self.assertEqual(r.status_code,201)
                self.assertEqual(len(c.get("/api/documents",headers=h).json()),1)
                self.assertEqual(c.post("/api/documents?filename=bad.exe&approved=true",headers=h,content=b"test").status_code,422)
                self.assertEqual(c.post("/api/documents/"+r.json()["id"]+"/disable",headers=h).status_code,200)
    def test_docx_and_chunk_limits(self):
        from docx import Document
        f=io.BytesIO()
        doc=Document()
        doc.add_paragraph("Word documentation example")
        doc.save(f)
        self.assertIn("Word documentation",extract("file.docx",f.getvalue()))
        self.assertTrue(all(0<len(c)<=1000 for c in chunk_text("word "*1000)))
        with self.assertRaises(ValueError):
            extract("file.md",b"")
    def test_pdf_extraction(self):
        from pypdf import PdfWriter
        from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
        writer=PdfWriter()
        page=writer.add_blank_page(width=612,height=792)
        font=DictionaryObject({NameObject("/Type"):NameObject("/Font"),NameObject("/Subtype"):NameObject("/Type1"),NameObject("/BaseFont"):NameObject("/Helvetica")})
        page[NameObject("/Resources")]=DictionaryObject({NameObject("/Font"):DictionaryObject({NameObject("/F1"):font})})
        stream=DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 72 720 Td (Example IT PDF) Tj ET")
        page[NameObject("/Contents")]=writer._add_object(stream)
        f=io.BytesIO()
        writer.write(f)
        self.assertIn("Example IT PDF",extract("file.pdf",f.getvalue()))
