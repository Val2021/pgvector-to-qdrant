from pathlib import Path
from typing import Any

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption,
)
from docling.chunking import HybridChunker
from docling_core.types.doc import DoclingDocument
from docling_core.transforms.chunker.tokenizer.huggingface import (
    HuggingFaceTokenizer,
)
from transformers import AutoTokenizer


class DocumentIngestionService:
    def __init__(
        self,
        tokenizer_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        max_tokens: int = 500,
    ) -> None:

        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = False

        self.converter = DocumentConverter(
            allowed_formats=[InputFormat.PDF],
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options
                )
            },
        )

        huggingface_tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_model
        )

        self.tokenizer = HuggingFaceTokenizer(
            tokenizer=huggingface_tokenizer,
            max_tokens=max_tokens,
        )

        self.chunker = HybridChunker(
            tokenizer=self.tokenizer,
            merge_peers=True,
        )

    def load_document(
        self,
        file_path: Path,
    ) -> DoclingDocument:

        result = self.converter.convert(source=file_path)

        return result.document

    def create_chunks(
        self,
        document: DoclingDocument,
        source_name: str,
    ) -> list[dict[str, Any]]:

        chunks = []

        for chunk in self.chunker.chunk(dl_doc=document):

            text = self.chunker.contextualize(
                chunk=chunk
            ).strip()

            if not text:
                continue

            page_numbers = sorted({
                prov.page_no
                for item in chunk.meta.doc_items
                for prov in item.prov
            })

            metadata = {
                "chunk_id": len(chunks),
                "source": source_name,
                "headings": chunk.meta.headings or [],
                "page_numbers": page_numbers,
                "token_count": self.tokenizer.count_tokens(text),
            }

            chunks.append(
                {
                    "text": text,
                    "metadata": metadata,
                }
            )

        return chunks

    def process_file(
        self,
        file_path: Path,
    ) -> list[dict[str, Any]]:

        document = self.load_document(file_path)

        return self.create_chunks(
            document=document,
            source_name=file_path.name,
        )

    def process_directory(
        self,
        directory: Path,
    ) -> list[dict[str, Any]]:

        all_chunks = []

        for pdf_file in sorted(directory.glob("*.pdf")):

            chunks = self.process_file(pdf_file)

            all_chunks.extend(chunks)

        return all_chunks
