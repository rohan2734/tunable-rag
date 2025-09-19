from typing import List, Dict

PageBlock = Dict  # {"file_id", "page_no", "text", "char_start", "char_end"}

class DocumentLoader:
    def load(self, path: str, file_id: str) -> List[PageBlock]:
        raise NotImplementedError

class PDFLoader(DocumentLoader):
    def load(self, path: str, file_id: str):
        from pypdf import PdfReader
        pages = []
        reader = PdfReader(path)
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            pages.append({"file_id": file_id, "page_no": i, "text": text, "char_start": 0, "char_end": len(text)})
        return pages

class DocxLoader(DocumentLoader):
    def load(self, path: str, file_id: str):
        import docx
        doc = docx.Document(path)
        paragraphs = [p.text for p in doc.paragraphs if p.text]
        text = "\n".join(paragraphs)
        return [{"file_id": file_id, "page_no": 1, "text": text, "char_start": 0, "char_end": len(text)}]

class TextLoader(DocumentLoader):
    def load(self, path: str, file_id: str):
        with open(path, "r", encoding="utf8", errors="ignore") as f:
            text = f.read()
        return [{"file_id": file_id, "page_no": 1, "text": text, "char_start": 0, "char_end": len(text)}]

class LoaderFactory:
    @staticmethod
    def get_loader(path: str, mime: str = "") -> DocumentLoader:
        p = path.lower()
        if p.endswith(".pdf") or "pdf" in mime:
            return PDFLoader()
        if p.endswith(".docx") or "word" in mime:
            return DocxLoader()
        return TextLoader()
