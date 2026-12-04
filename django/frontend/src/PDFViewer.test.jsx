/**
 * Approved by the user 2026-12-04.
 * PDFViewer must not let PDF.js compile font code with eval.
 *
 * pdfjs-dist <= 4.1.392 runs attacker-supplied JavaScript when it opens
 * a malicious PDF (GHSA-wgrm-67xf-hhpq, CVE-2024-4367) through the
 * font-glyph path that ``isEvalSupported`` gates.  We serve third-party
 * PDFs and are pinned to pdfjs-dist 3.11.174 by @react-pdf-viewer 3.12,
 * whose last release was 2023, so until the viewer is replaced the
 * upstream mitigation applies: pass ``isEvalSupported: false`` through
 * the Viewer's ``transformGetDocumentParams``.
 *
 * test.failing is Jest's strict xfail: it fails if the test passes.
 */
import { render } from '@testing-library/react';
import PDFViewer from './PDFViewer';

const viewerProps = [];

jest.mock('@react-pdf-viewer/core', () => ({
  Worker: ({ children }) => <div>{children}</div>,
  Viewer: (props) => {
    viewerProps.push(props);
    return <div>viewer</div>;
  },
}));
jest.mock('@react-pdf-viewer/default-layout', () => ({
  defaultLayoutPlugin: () => ({}),
}));

beforeEach(() => {
  viewerProps.length = 0;
});

function renderedViewer() {
  render(<PDFViewer pdfUrl="/skol/pdf/abc" />);
  return viewerProps[viewerProps.length - 1];
}

test('still passes the document URL and page through', () => {
  const props = renderedViewer();
  expect(props.fileUrl).toBe('/skol/pdf/abc');
  expect(props.initialPage).toBe(0);
});

test.failing('turns eval off for PDF.js', () => {
  const props = renderedViewer();
  const params = props.transformGetDocumentParams({ url: '/skol/pdf/abc' });
  expect(params.isEvalSupported).toBe(false);
});

test.failing('keeps the other document parameters', () => {
  const props = renderedViewer();
  const params = props.transformGetDocumentParams({ url: '/skol/pdf/abc' });
  expect(params.url).toBe('/skol/pdf/abc');
});
