from backend.ingest import Ingestor, IngestConfig


def test_query_returns_hits(tmp_path):
    cfg = IngestConfig(
        index_path=str(tmp_path / "faiss.index"),
        metadata_path=str(tmp_path / "metadata.jsonl"),
    )
    ing = Ingestor(cfg)

    import fitz
    pdf_path = tmp_path / "tiny.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Cats and dogs are common pets. Dogs bark.")
    doc.save(str(pdf_path))
    doc.close()

    ing.ingest_pdf(str(pdf_path))

    hits = ing.search("What do dogs do?", top_k=3)
    assert len(hits) >= 1
    assert any("dog" in h[1]["text"].lower() for h in hits)
