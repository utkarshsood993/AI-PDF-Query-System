import os
from backend.ingest import Ingestor, IngestConfig


def test_ingest_smoke(tmp_path):
    cfg = IngestConfig(
        index_path=str(tmp_path / "faiss.index"),
        metadata_path=str(tmp_path / "metadata.jsonl"),
    )
    ing = Ingestor(cfg)

    import fitz
    pdf_path = tmp_path / "tiny.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Hello RAG! This is a test PDF.")
    doc.save(str(pdf_path))
    doc.close()

    res = ing.ingest_pdf(str(pdf_path))

    assert res["pages"] == 1
    assert res["chunks"] >= 1
    assert os.path.exists(cfg.index_path)
    assert os.path.exists(cfg.metadata_path)
