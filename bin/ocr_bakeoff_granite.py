#!/usr/bin/env python3
"""
Convert the PDFs of an OCR bake-off manifest with Granite Docling V2.

Runs inside the ``docling3.14`` conda env (Trello JnXFTlbK), which has
Transformers >= 5.23, docling-core's DocLang reader and pypdfium2.  Each
page is rendered at 144 DPI and sent alone to the model with the prompt
``<doclang>``, decoding greedily (``do_sample=False``), so a rerun gives
the same output.  The pages' DocLang is read into one DoclingDocument.

For each document it writes ``<stem>.md`` (the markdown the scorer
reads), ``<stem>.doclang.xml`` (the raw DocLang: one ``<doclang>`` root,
pages separated by ``<page_break/>``),
``<stem>.docling.json``, and the figure crops with their index (see
``ocr_bakeoff_figures``); and ``timings.json`` with pages and seconds per
document.  Scans are treated like any other PDF: the model reads the
page image either way.

The model defaults to ``ibm-granite/granite-docling-v2-2b`` (Apache-2.0;
5.4 GB of weights, about 5 GiB of VRAM on one page);
``ibm-granite/granite-docling-v2-500m`` is the smaller sibling.  The
``-mlx`` builds are for Apple silicon and do not run here.

Torch, Transformers, docling-core and pypdfium2 are imported only when
used, so the module can be imported (and tested) without them.

Usage (normally via the runner)::

    PYTHONPATH=.:bin conda run -n docling3.14 python \\
        bin/ocr_bakeoff_granite.py --manifest m.json --out-dir runs/granite
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from env_config import common_parser, get_env_config
from ocr_bakeoff_figures import Figure, crop_box, write_figures
from ocr_bakeoff_manifest import Entry, load_manifest

DEFAULT_MODEL = 'ibm-granite/granite-docling-v2-2b'
MODELS = (DEFAULT_MODEL, 'ibm-granite/granite-docling-v2-500m')
DPI = 144
PROMPT = '<doclang>'
MAX_NEW_TOKENS = 16384
DOCLANG_OPEN = '<doclang>'
DOCLANG_CLOSE = '</doclang>'
PAGE_BREAK = '<page_break/>'

# A page image in, the model's DocLang out.
Generate = Callable[[Any], str]


def granite_settings(model: str = DEFAULT_MODEL) -> Dict[str, Any]:
    """The settings recorded in run.json."""
    return {'model': model, 'dpi': DPI, 'prompt': PROMPT,
            'do_sample': False, 'max_new_tokens': MAX_NEW_TOKENS}


def render_pages(pdf: Path, dpi: int = DPI) -> List[Any]:
    """Every page of ``pdf`` as an RGB PIL image."""
    import pypdfium2 as pdfium

    document = pdfium.PdfDocument(str(pdf))
    try:
        return [page.render(scale=dpi / 72).to_pil().convert('RGB')
                for page in document]
    finally:
        document.close()


def build_generator(model: str = DEFAULT_MODEL) -> Generate:
    """Load ``model`` on the GPU; return a greedy page -> DocLang function."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model)
    network = AutoModelForImageTextToText.from_pretrained(
        model, dtype=torch.bfloat16, device_map='cuda')
    eos = processor.tokenizer.eos_token

    def generate(image: Any) -> str:
        messages = [{'role': 'user', 'content': [
            {'type': 'image', 'image': image},
            {'type': 'text', 'text': PROMPT}]}]
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors='pt',
        ).to(network.device, dtype=torch.bfloat16)
        with torch.inference_mode():
            output = network.generate(**inputs,
                                      max_new_tokens=MAX_NEW_TOKENS,
                                      do_sample=False)
        prompt_length = inputs['input_ids'].shape[1]
        # DocLang tags and locations are special tokens: keep them.
        text: str = processor.decode(output[0, prompt_length:],
                                     skip_special_tokens=False)
        return text.removesuffix(eos)

    return generate


def deserialize(doclangs: List[str]) -> Any:
    """One DoclingDocument from per-page DocLang (page i is page_no i+1)."""
    from docling_core.transforms.deserializer.doclang import (
        DocLangDocDeserializer)
    from docling_core.types.doc import DoclingDocument

    pages = [DocLangDocDeserializer().deserialize_str(text, page_no=i + 1)
             for i, text in enumerate(doclangs)]
    return DoclingDocument.concatenate(pages)


def join_doclang(pages: List[str]) -> str:
    """The pages' DocLang as one document: a single ``<doclang>`` root,
    pages separated by ``<page_break/>``.  ValueError for a page that
    is not wrapped in ``<doclang>``…``</doclang>``."""
    inner: List[str] = []
    for number, page in enumerate(pages, start=1):
        if not (page.startswith(DOCLANG_OPEN)
                and page.endswith(DOCLANG_CLOSE)):
            raise ValueError(f'page {number}: not a <doclang> document')
        inner.append(page[len(DOCLANG_OPEN):-len(DOCLANG_CLOSE)])
    return DOCLANG_OPEN + PAGE_BREAK.join(inner) + DOCLANG_CLOSE


def granite_figures(document: Any, page_images: List[Any]) -> List[Figure]:
    """Crop each picture of ``document`` out of its page image."""
    figures: List[Figure] = []
    for picture in document.pictures:
        if not picture.prov:
            continue
        prov = picture.prov[0]
        page = document.pages[prov.page_no]
        size = (page.size.width, page.size.height)
        box = prov.bbox.to_top_left_origin(page.size.height)
        bbox = (box.l, box.t, box.r, box.b)
        image = crop_box(page_images[prov.page_no - 1], bbox, size)
        figures.append(Figure(image, prov.page_no, bbox,
                              picture.caption_text(document)))
    return figures


def convert_all(entries: List[Entry], out_dir: Path, generate: Generate,
                render: Callable[[Path], List[Any]] = render_pages,
                read: Callable[[List[str]], Any] = deserialize,
                ) -> Dict[str, Dict[str, Any]]:
    """Convert every entry into ``out_dir``; per stem ``pages`` and
    ``seconds``, or ``error`` -- one failure does not stop the rest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        started = time.time()
        try:
            images = render(entry.pdf)
            doclangs = [generate(image) for image in images]
            document = read(doclangs)
            stem = entry.stem
            (out_dir / f'{stem}.md').write_text(
                document.export_to_markdown(), encoding='utf-8')
            (out_dir / f'{stem}.doclang.xml').write_text(
                join_doclang(doclangs), encoding='utf-8')
            (out_dir / f'{stem}.docling.json').write_text(
                json.dumps(document.export_to_dict()), encoding='utf-8')
            write_figures(stem, out_dir, granite_figures(document, images))
        except Exception as exc:  # one bad PDF must not stop the run
            results[entry.stem] = {'error': str(exc)}
            print(f'{entry.stem}: FAILED {exc}', flush=True)
            continue
        results[entry.stem] = {'pages': len(images),
                               'seconds': round(time.time() - started, 2)}
        print(f'{entry.stem}: {results[entry.stem]}', flush=True)
    return results


def build_parser() -> argparse.ArgumentParser:
    """The CLI parser (strict; see docs/bin-argparse-strict.md)."""
    parser = argparse.ArgumentParser(
        parents=[common_parser()],
        description='Convert an OCR bake-off manifest with Granite '
                    'Docling V2 (Trello JnXFTlbK).')
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--model', choices=MODELS, default=DEFAULT_MODEL)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Convert the manifest and write ``timings.json``; 0 unless every
    document failed."""
    args = build_parser().parse_args(argv)
    get_env_config(cli_args=args)
    entries = load_manifest(args.manifest)
    generate = build_generator(args.model)
    # Looked up at call time, so tests can replace them.
    results = convert_all(entries, args.out_dir, generate, render_pages,
                          deserialize)
    (args.out_dir / 'timings.json').write_text(
        json.dumps(results, indent=1), encoding='utf-8')
    failed = [stem for stem, r in results.items() if 'error' in r]
    return 1 if entries and len(failed) == len(entries) else 0


if __name__ == '__main__':
    raise SystemExit(main())
