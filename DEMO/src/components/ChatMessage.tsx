import React from 'react';
import { Message } from '../types/index';
import { parseModelResponse } from '../utils/modelResponse';
import '../styles/ChatMessage.css';

interface ChatMessageProps {
  message: Message;
}

const copyText = async (text: string) => {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }

  const textarea = document.createElement('textarea');
  textarea.value = text;
  textarea.setAttribute('readonly', '');
  textarea.style.position = 'fixed';
  textarea.style.opacity = '0';
  document.body.appendChild(textarea);
  textarea.select();
  document.execCommand('copy');
  document.body.removeChild(textarea);
};

const DELIMITED_MATH_PATTERN = /(\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|\$\$[\s\S]*?\$\$|\$(?!\$)[^$\n]+?\$)/g;
const RAW_TEX_COMMAND_PATTERN =
  /\\(?:boxed|frac|sqrt|pmod|equiv|cdot|times|leq|geq|neq|approx|sum|prod|int|lim|alpha|beta|gamma|delta|theta|lambda|mu|pi|infty|left|right)(?:\{[^{}]*\})*/g;

const stripMathDelimiters = (value: string) => {
  const trimmed = value.trim();

  if (trimmed.startsWith('$$') && trimmed.endsWith('$$')) {
    return { latex: trimmed.slice(2, -2).trim(), display: true };
  }

  if (trimmed.startsWith('\\[') && trimmed.endsWith('\\]')) {
    return { latex: trimmed.slice(2, -2).trim(), display: true };
  }

  if (trimmed.startsWith('\\(') && trimmed.endsWith('\\)')) {
    return { latex: trimmed.slice(2, -2).trim(), display: false };
  }

  if (trimmed.startsWith('$') && trimmed.endsWith('$')) {
    return { latex: trimmed.slice(1, -1).trim(), display: false };
  }

  return { latex: trimmed, display: false };
};

const sanitizeLatex = (raw: string) =>
  raw
    .replace(/(^|[^\\])#/g, '$1\\#')
    .replace(/(^|[^\\])%/g, '$1\\%')
    .replace(/(^|[^\\])&(?!amp;|[a-zA-Z]+;|#\d+;|#x[0-9a-fA-F]+;)/g, '$1\\&')
    .replace(/(^|[^\\])_($|\s|[^\w{\\])/g, '$1\\_$2')
    .replace(/(^|[^\\])\^($|\s|[^\w{\\])/g, '$1\\^$2')
    .trim();

const getMathMarkup = (latex: string, display: boolean) =>
  display ? `$$\n${sanitizeLatex(latex)}\n$$` : `\\(${sanitizeLatex(latex)}\\)`;

const showCopyTooltip = (target: HTMLElement) => {
  target.querySelector('.math-copy-tooltip')?.remove();

  const tooltip = document.createElement('span');
  tooltip.className = 'math-copy-tooltip';
  tooltip.textContent = 'Copied!';
  target.appendChild(tooltip);
  window.setTimeout(() => tooltip.remove(), 1500);
};

const renderMathCopyable = (latex: string, key: React.Key, display = false) => (
  <span
    className={`math-copyable ${display ? 'display' : ''}`}
    data-latex={latex}
    key={key}
    onClick={(event) => {
      event.stopPropagation();
      const target = event.currentTarget;
      void copyText(latex).then(() => showCopyTooltip(target));
    }}
    aria-label="Click to copy LaTeX"
    title="Click to copy LaTeX"
  >
    {getMathMarkup(latex, display)}
  </span>
);

const isStandaloneMathText = (text: string) => {
  const trimmed = text.trim();
  if (!trimmed) return false;

  const proseWords = trimmed
    .replace(RAW_TEX_COMMAND_PATTERN, '')
    .match(/\b[A-Za-z]{3,}\b/g);

  return /\\[A-Za-z]+|[_^=<>]|[A-Za-z]\s*[+\-*/]\s*[A-Za-z0-9]/.test(trimmed)
    && (proseWords?.length || 0) <= 1;
};

const renderRawMathAwareText = (text: string, keyPrefix: string) => {
  if (!text) return [];

  if (isStandaloneMathText(text)) {
    return [renderMathCopyable(text.trim(), `${keyPrefix}-standalone`)];
  }

  const nodes: React.ReactNode[] = [];
  let cursor = 0;

  Array.from(text.matchAll(RAW_TEX_COMMAND_PATTERN)).forEach((match, matchIndex) => {
    const index = match.index ?? 0;
    const rawLatex = match[0];

    if (index > cursor) {
      nodes.push(
        <React.Fragment key={`${keyPrefix}-text-${matchIndex}`}>
          {text.slice(cursor, index)}
        </React.Fragment>
      );
    }

    nodes.push(renderMathCopyable(rawLatex, `${keyPrefix}-math-${matchIndex}`));
    cursor = index + rawLatex.length;
  });

  if (cursor < text.length) {
    nodes.push(<React.Fragment key={`${keyPrefix}-text-end`}>{text.slice(cursor)}</React.Fragment>);
  }

  return nodes;
};

const renderMathAwareText = (text: string, keyPrefix: string) => {
  const nodes: React.ReactNode[] = [];
  let cursor = 0;

  Array.from(text.matchAll(DELIMITED_MATH_PATTERN)).forEach((match, matchIndex) => {
    const index = match.index ?? 0;

    if (index > cursor) {
      nodes.push(...renderRawMathAwareText(text.slice(cursor, index), `${keyPrefix}-raw-${matchIndex}`));
    }

    const { latex, display } = stripMathDelimiters(match[0]);
    nodes.push(renderMathCopyable(latex, `${keyPrefix}-delimited-${matchIndex}`, display));
    cursor = index + match[0].length;
  });

  if (cursor < text.length) {
    nodes.push(...renderRawMathAwareText(text.slice(cursor), `${keyPrefix}-raw-end`));
  }

  return nodes;
};

const renderInline = (text: string) => {
  const mathText = normalizeMathText(text);
  const parts = mathText.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);

  return parts.map((part, index) => {
    if (part.startsWith('**') && part.endsWith('**')) {
      return <strong key={index}>{part.slice(2, -2)}</strong>;
    }

    if (part.startsWith('`') && part.endsWith('`')) {
      return <code key={index}>{part.slice(1, -1)}</code>;
    }

    return <React.Fragment key={index}>{renderMathAwareText(part, `inline-${index}`)}</React.Fragment>;
  });
};

const normalizeMathText = (text: string) => {
  if (/\\(?:[([]|[$]|[A-Za-z]+)/.test(text)) {
    return text;
  }

  return text
    .replace(/\b([A-Za-z])_\{([^}]+)\}/g, '\\($1_{$2}\\)')
    .replace(/\b([A-Za-z])_(\d+|[A-Za-z])/g, '\\($1_{$2}\\)')
    .replace(/\b([A-Za-z])\^\{([^}]+)\}/g, '\\($1^{$2}\\)')
    .replace(/\b([A-Za-z])\^(\d+|[A-Za-z])/g, '\\($1^{$2}\\)');
};

const renderMarkdown = (content: string) => {
  const blocks: React.ReactNode[] = [];
  const lines = content.split('\n');
  let index = 0;

  while (index < lines.length) {
    const line = lines[index];

    if (!line.trim()) {
      index += 1;
      continue;
    }

    if (line.trim().startsWith('```')) {
      const codeLines: string[] = [];
      index += 1;

      while (index < lines.length && !lines[index].trim().startsWith('```')) {
        codeLines.push(lines[index]);
        index += 1;
      }

      index += 1;
      blocks.push(<pre key={blocks.length} className="markdown-code">{codeLines.join('\n')}</pre>);
      continue;
    }

    if (line.trim() === '$$') {
      const mathLines: string[] = [];
      index += 1;

      while (index < lines.length && lines[index].trim() !== '$$') {
        mathLines.push(lines[index]);
        index += 1;
      }

      index += 1;
      blocks.push(
        <div key={blocks.length} className="math-display">
          {renderMathCopyable(mathLines.join('\n'), `math-display-${blocks.length}`, true)}
        </div>
      );
      continue;
    }

    if (/^\$\$[\s\S]*\$\$$/.test(line.trim())) {
      const { latex } = stripMathDelimiters(line.trim());
      blocks.push(
        <div key={blocks.length} className="math-display">
          {renderMathCopyable(latex, `math-display-${blocks.length}`, true)}
        </div>
      );
      index += 1;
      continue;
    }

    if (isStandaloneMathText(line)) {
      blocks.push(
        <div key={blocks.length} className="math-display">
          {renderMathCopyable(line.trim(), `math-line-${blocks.length}`, true)}
        </div>
      );
      index += 1;
      continue;
    }

    if (/^#{1,4}\s+/.test(line)) {
      const headingText = line.replace(/^#{1,4}\s+/, '');
      blocks.push(
        <p key={blocks.length} className="markdown-heading">
          {renderInline(headingText)}
        </p>
      );
      index += 1;
      continue;
    }

    if (/^\s*[-*]\s+/.test(line)) {
      const items: string[] = [];

      while (index < lines.length && /^\s*[-*]\s+/.test(lines[index])) {
        items.push(lines[index].replace(/^\s*[-*]\s+/, ''));
        index += 1;
      }

      blocks.push(
        <ul key={blocks.length} className="markdown-list">
          {items.map((item, itemIndex) => (
            <li key={`${item}-${itemIndex}`}>{renderInline(item)}</li>
          ))}
        </ul>
      );
      continue;
    }

    blocks.push(<p key={blocks.length} className="message-text">{renderInline(line)}</p>);
    index += 1;
  }

  return blocks;
};

const uniqueValues = (values: string[]) => Array.from(new Set(values.filter(Boolean)));

const extractLatexSnippets = (content: string) => {
  const snippets: string[] = [];
  const patterns = [
    /\$\$([\s\S]*?)\$\$/g,
    /\\\[([\s\S]*?)\\\]/g,
    /\\\(([\s\S]*?)\\\)/g,
  ];

  patterns.forEach((pattern) => {
    Array.from(content.matchAll(pattern)).forEach((match) => {
      if (match[1]?.trim()) {
        snippets.push(match[1].trim());
      }
    });
  });

  if (snippets.length > 0) {
    return uniqueValues(snippets);
  }

  return uniqueValues(
    content
      .split('\n')
      .map((line) => line.trim())
      .filter((line) => line.length <= 160)
      .filter((line) => /\\frac|\\sqrt|[_^=<>]|[A-Za-z]\s*[+\-*/]\s*[A-Za-z0-9]/.test(line))
  );
};

interface ReasoningBlockProps {
  content: string;
  isStreaming?: boolean;
  isThinking?: boolean;
}

const estimateTokens = (text: string) => Math.ceil(text.length / 3.5);

const ReasoningBlock: React.FC<ReasoningBlockProps> = ({ content, isStreaming, isThinking }) => {
  const [isOpen, setIsOpen] = React.useState(false);
  const shouldShow = Boolean(content) || Boolean(isStreaming && isThinking);
  const thinkingTokenCount = content ? estimateTokens(content) : 0;

  React.useEffect(() => {
    if (isStreaming && isThinking) {
      setIsOpen(true);
    }
  }, [isStreaming, isThinking]);

  if (!shouldShow) return null;

  return (
    <div className={`reasoning-card ${isOpen ? 'open' : ''}`}>
      <button
        className="reasoning-header"
        type="button"
        onClick={() => setIsOpen((value) => !value)}
        aria-expanded={isOpen}
      >
        <span className="reasoning-title">
          <span className="reasoning-icon" aria-hidden="true">i</span>
          <span>Reasoning</span>
          {thinkingTokenCount > 0 && (
            <span className="reasoning-token-count">{thinkingTokenCount} tokens</span>
          )}
          {isStreaming && isThinking && <span className="reasoning-spinner" aria-hidden="true" />}
        </span>
        <span className="reasoning-arrow" aria-hidden="true" />
      </button>
      <div className="reasoning-content-wrap">
        <div className="reasoning-content">
          {content ? renderMarkdown(content) : 'Thinking...'}
        </div>
      </div>
    </div>
  );
};

const formatSeconds = (seconds: number) => seconds.toFixed(1);
const formatSpeed = (tokensPerSecond: number) => tokensPerSecond.toFixed(2);

interface TokenFooterProps {
  message: Message;
}

const TokenFooter: React.FC<TokenFooterProps> = ({ message }) => {
  if (!message.stats || message.isStreaming) return null;

  return (
    <div className="token-footer">
      <span className="model-name">Model: {message.modelName || 'model'}</span>
      <span className="divider">|</span>
      <span>Time: {formatSeconds(message.stats.elapsedSeconds)}s</span>
      <span className="divider">|</span>
      <span>Tokens: {message.stats.tokenCount}</span>
      <span className="divider">|</span>
      <span>Speed: {formatSpeed(message.stats.tokensPerSecond)} t/s</span>
    </div>
  );
};

export const ChatMessage: React.FC<ChatMessageProps> = ({ message }) => {
  const messageRef = React.useRef<HTMLDivElement>(null);
  const parsedAssistantMessage = React.useMemo(() => {
    if (message.role !== 'assistant') {
      return { thinking: '', content: message.content };
    }

    if (message.thinking !== undefined) {
      const parsedContent = parseModelResponse(message.content);
      const combinedThinking = [message.thinking, parsedContent.thinking]
        .filter(Boolean)
        .join('\n\n');

      return { thinking: combinedThinking, content: parsedContent.content };
    }

    return parseModelResponse(message.content);
  }, [message.content, message.role, message.thinking]);
  const thinking = parsedAssistantMessage.thinking;
  const visibleAnswer = parsedAssistantMessage.content;
  const isError = message.role === 'assistant' && visibleAnswer.toLowerCase().includes('error');
  const isWaitingForAnswer = Boolean(message.isStreaming) && !visibleAnswer;
  const latexSnippets = React.useMemo(() => extractLatexSnippets(visibleAnswer), [visibleAnswer]);
  const latexText = latexSnippets.join('\n\n');
  const [didCopyLatex, setDidCopyLatex] = React.useState(false);

  const handleCopyLatex = async () => {
    if (!latexText) return;

    await copyText(latexText);
    setDidCopyLatex(true);
    window.setTimeout(() => setDidCopyLatex(false), 1400);
  };

  React.useEffect(() => {
    const target = messageRef.current;
    if (!target) return;

    let frameId = 0;
    let retryId = 0;
    let isCancelled = false;

    const typesetWhenReady = (attempt = 0) => {
      const mathJax = (window as any).MathJax;

      if (!mathJax?.typesetPromise) {
        if (attempt < 20 && !isCancelled) {
          retryId = window.setTimeout(() => typesetWhenReady(attempt + 1), 100);
        }
        return;
      }

      mathJax.typesetClear?.([target]);
      mathJax.typesetPromise([target]).catch((err: unknown) =>
        console.log('MathJax error:', err)
      );
    };

    frameId = window.requestAnimationFrame(() => {
      const mathJax = (window as any).MathJax;

      if (mathJax.startup?.promise) {
        mathJax.startup.promise.then(() => typesetWhenReady());
      } else {
        typesetWhenReady();
      }
    });

    return () => {
      isCancelled = true;
      window.cancelAnimationFrame(frameId);
      window.clearTimeout(retryId);
    };
  }, [visibleAnswer, thinking]);

  if (message.role === 'assistant') {
    return (
      <div className={`chat-message assistant ${isError ? 'error' : ''}`} ref={messageRef}>
        <div className="assistant-message-body">
          <ReasoningBlock
            content={thinking}
            isStreaming={message.isStreaming}
            isThinking={message.isThinking}
          />

          {visibleAnswer && latexText && (
            <div className="answer-toolbar">
              <button
                className={`latex-copy-btn ${didCopyLatex ? 'copied' : ''}`}
                type="button"
                onClick={handleCopyLatex}
              >
                {didCopyLatex ? 'Copied' : 'Copy LaTeX'}
              </button>
            </div>
          )}
          {visibleAnswer && <div className="answer-block">{renderMarkdown(visibleAnswer)}</div>}
          {isWaitingForAnswer && (
            <div className="answer-pending">
              <span className="answer-pending-spinner" aria-hidden="true" />
              <span>Preparing answer...</span>
            </div>
          )}
          <TokenFooter message={message} />
        </div>
      </div>
    );
  }

  return (
    <div className="chat-message user" ref={messageRef}>
      <div className="message-content">
        {visibleAnswer && <div className="answer-block">{renderMarkdown(visibleAnswer)}</div>}
      </div>
    </div>
  );
};
