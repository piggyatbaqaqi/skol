/**
 * Approved by the user 2026-12-04.
 * Smoke tests for CodeBlockExample, the example query on the search
 * page (templates/index.html, #example-code-block).
 *
 * Its whole dependency chain (react-code-blocks 0.1.6 ->
 * react-syntax-highlighter 15 -> refractor 3 -> prismjs, and
 * styled-components) runs under package.json "overrides" since the
 * 2026-12-04 npm audit cleanup: refractor declares prismjs ~1.27.0 and
 * is given ^1.30.0.  Nothing else exercised this component, so these
 * pin that the overridden chain still renders and highlights.
 */
import { render, screen, waitFor } from '@testing-library/react';
import CodeBlockExample from './CodeBlockExample';

const QUERY = 'campanulate pileus, stipe stains blue when cut';

test('renders the example text', () => {
  const { container } = render(<CodeBlockExample text={QUERY} />);
  expect(container).toHaveTextContent(QUERY);
});

test('offers a copy button', () => {
  render(<CodeBlockExample text={QUERY} />);
  expect(screen.getByRole('button')).toBeInTheDocument();
});

test('highlights a real language through refractor and prismjs',
     async () => {
  // 'text' is plain; a grammar exercises the overridden prismjs.  The
  // highlighter loads grammars asynchronously, hence waitFor.  The
  // theme turns 'keyword' into an inline style; 'operator' keeps its
  // Prism class.
  const { container } = render(
    <CodeBlockExample text="const x = 1;" language="javascript" />);
  expect(container).toHaveTextContent('const x = 1;');
  await waitFor(() =>
    expect(container.querySelector('.token.operator')).not.toBeNull());
});

test('line numbers appear only when asked for', () => {
  const { container: plain } = render(
    <CodeBlockExample text={'a\nb'} />);
  const { container: numbered } = render(
    <CodeBlockExample text={'a\nb'} showLineNumbers />);
  expect(plain.querySelector('.linenumber')).toBeNull();
  expect(numbered.querySelector('.linenumber')).not.toBeNull();
});
