import ReactMarkdown from 'react-markdown';
import rehypeSanitize from 'rehype-sanitize';
import { cn } from '@/lib/utils';

interface SafeMarkdownProps {
  content: string;
  className?: string;
}

/**
 * Renders assistant Markdown safely without raw HTML injection.
 * Uses rehype-sanitize and disables javascript:/data: links.
 */
export function SafeMarkdown({ content, className }: SafeMarkdownProps) {
  return (
    <div
      className={cn(
        'prose prose-sm max-w-none leading-relaxed text-[var(--fg)] [&_p]:my-2 [&_ul]:my-2 [&_ul]:list-disc [&_ul]:pl-5 [&_ol]:my-2 [&_ol]:list-decimal [&_ol]:pl-5 [&_code]:rounded [&_code]:bg-[var(--surface-muted)] [&_code]:px-1 [&_code]:py-0.5 [&_code]:text-[0.85em] [&_a]:text-[var(--accent)] [&_a]:underline',
        className,
      )}
    >
      <ReactMarkdown
        rehypePlugins={[rehypeSanitize]}
        allowedElements={[
          'p',
          'br',
          'strong',
          'em',
          'code',
          'pre',
          'ul',
          'ol',
          'li',
          'blockquote',
          'h1',
          'h2',
          'h3',
          'h4',
          'a',
        ]}
        urlTransform={(url) => {
          const trimmed = url.trim().toLowerCase();
          if (trimmed.startsWith('http://') || trimmed.startsWith('https://')) return url;
          return '';
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}
