import { ApiResponse } from '../types/index';

const API_ENDPOINT = ((import.meta.env.VITE_API_URL || 'http://localhost:8080') as string)
  .trim()
  .replace(/\/$/, '');
const THINKING_BUDGET_TOKENS = 512;

export interface StreamMetadata {
  modelName?: string;
  reasoningChunk?: string;
  usage?: {
    completion_tokens?: number;
    total_tokens?: number;
  };
}

type StreamHandler = (chunk: string, metadata?: StreamMetadata) => void;

const postJson = (path: string, body: unknown) =>
  fetch(`${API_ENDPOINT}${path}`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(body),
  });

const extractResponseText = (
  data: ApiResponse & {
    content?: string;
    model?: string;
    usage?: StreamMetadata['usage'];
    choices?: Array<{
      delta?: { content?: string; reasoning_content?: string };
      message?: { content?: string; reasoning_content?: string };
      text?: string;
    }>;
  }
) => data.response || data.content || data.choices?.[0]?.delta?.content || data.choices?.[0]?.message?.content || data.choices?.[0]?.text || '';

const extractReasoningText = (
  data: ApiResponse & {
    choices?: Array<{
      delta?: { reasoning_content?: string };
      message?: { reasoning_content?: string };
    }>;
  }
) => data.choices?.[0]?.delta?.reasoning_content || data.choices?.[0]?.message?.reasoning_content || '';

const readStream = async (response: Response, onChunk: StreamHandler) => {
  const contentType = response.headers.get('content-type') || '';

  if (!response.body || contentType.includes('application/json')) {
    const data = await response.json();
    const content = extractResponseText(data);
    const reasoningChunk = extractReasoningText(data);
    if (content || reasoningChunk) {
      onChunk(content, { modelName: data.model, reasoningChunk, usage: data.usage });
    }
    return content || reasoningChunk;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let fullContent = '';

  const processLine = (rawLine: string) => {
    const line = rawLine.trim();
    if (!line || !line.startsWith('data:')) return;

    const payload = line.slice(5).trim();
    if (payload === '[DONE]') return;

    try {
      const data = JSON.parse(payload);
      const token = extractResponseText(data);
      const reasoningChunk = extractReasoningText(data);
      const metadata = { modelName: data.model, reasoningChunk, usage: data.usage };
      if (token || reasoningChunk) {
        fullContent += token || reasoningChunk;
        onChunk(token, metadata);
      } else if (metadata.modelName || metadata.usage) {
        onChunk('', metadata);
      }
    } catch {
      if (payload) {
        fullContent += payload;
        onChunk(payload);
      }
    }
  };

  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop() || '';

    for (const rawLine of lines) {
      processLine(rawLine);
    }
  }

  processLine(buffer);

  return fullContent;
};

export const chatApi = {
  sendMessageStream: async (
    message: string,
    systemPrompt: string | undefined,
    onChunk: StreamHandler
  ): Promise<string> => {
    const gsmPrompt = `${message.trim()}\n`;
    const messages = [
      ...(systemPrompt ? [{ role: 'system', content: systemPrompt }] : []),
      { role: 'user', content: gsmPrompt },
    ];

    let response = await postJson('/v1/chat/completions', {
      messages,
      stream: true,
      temperature: 0.1,
      top_p: 0.9,
      top_k: 40,
      min_p: 0.05,
      repeat_penalty: 1.15,
      max_tokens: 4096,
      thinking_budget_tokens: THINKING_BUDGET_TOKENS,
      stop: ['<|im_end|>', '<|endoftext|>'],
    });

    if (response.status === 404) {
      response = await postJson('/completion', {
        prompt: gsmPrompt,
        n_predict: 4096,
        temperature: 0.1,
        top_p: 0.9,
        top_k: 40,
        min_p: 0.05,
        repeat_penalty: 1.15,
        stream: true,
        reasoning_budget_tokens: THINKING_BUDGET_TOKENS,
        stop: ['<|endoftext|>'],
      });
    }

    if (response.status === 404) {
      response = await postJson('/api/chat', {
        message: gsmPrompt,
        ...(systemPrompt ? { system: systemPrompt } : {}),
      });
    }

    if (!response.ok) {
      throw new Error(`API error: ${response.status}`);
    }

    const content = await readStream(response, onChunk);

    if (!content) {
      throw new Error('Invalid API response');
    }

    return content;
  },

  sendMessage: async (message: string, systemPrompt?: string): Promise<string> => {
    let content = '';
    await chatApi.sendMessageStream(message, systemPrompt, (chunk) => {
      content += chunk;
    });
    return content;
  },
};

export const generateId = (): string => {
  return Math.random().toString(36).substring(2, 11);
};

const cleanTitleText = (message: string) =>
  message
    .replace(/\\\[/g, '')
    .replace(/\\\]/g, '')
    .replace(/\\\(/g, '')
    .replace(/\\\)/g, '')
    .replace(/\${1,2}/g, '')
    .replace(/\s+/g, ' ')
    .trim();

const compactExpression = (value: string) =>
  value
    .replace(/\s*([+=<>/-])\s*/g, '$1')
    .replace(/\s*,\s*/g, ', ')
    .trim();

const getConstraint = (text: string) => {
  const normalized = compactExpression(text);
  const commonConstraint = normalized.match(/[a-z](?:\+[a-z]){1,4}=\d+(?:\/\d+)?/i);
  return commonConstraint?.[0];
};

const getTargetSymbol = (text: string) => {
  const actionTarget = text.match(
    /\b(?:minimize|maximize|min|maximum|minimum)(?:\s+the)?\s+(?:(?:value|expression|quantity)\s+of\s+|expression\s+|quantity\s+)?([A-Z][A-Za-z0-9_]*)\b/i
  );
  if (actionTarget) return actionTarget[1];

  const directTarget = text.match(/\b([A-Z][A-Za-z0-9_]*)\s*=/);
  if (directTarget) return directTarget[1];

  const namedTarget = text.match(/\b(?:of|expression|quantity)\s+([A-Z][A-Za-z0-9_]*)\b/i);
  return namedTarget?.[1] || 'expression';
};

const buildOptimizationTitle = (text: string, action: 'Minimize' | 'Maximize') => {
  const target = getTargetSymbol(text);
  const constraint = getConstraint(text);

  return constraint ? `${action} ${target} with ${constraint}` : `${action} ${target}`;
};

const fallbackTitle = (text: string) => {
  const withoutSetup = text
    .replace(/^let\s+.+?\s+be\s+/i, '')
    .replace(/^given\s+/i, '')
    .replace(/\bpositive real numbers?\b/i, 'positive reals')
    .replace(/\bnonnegative real numbers?\b/i, 'nonnegative reals');
  const words = withoutSetup.split(' ').filter(Boolean);
  const title = words.slice(0, 8).join(' ');

  return title.length < withoutSetup.length ? `${title}...` : title || 'New Session';
};

export const generateTitle = (message: string): string => {
  const text = cleanTitleText(message);
  const lower = text.toLowerCase();

  if (/\b(minimize|minimum|min)\b/.test(lower)) {
    return buildOptimizationTitle(text, 'Minimize');
  }

  if (/\b(maximize|maximum|max)\b/.test(lower)) {
    return buildOptimizationTitle(text, 'Maximize');
  }

  if (/\b(prove|show)\b/.test(lower)) {
    const constraint = getConstraint(text);
    return constraint ? `Prove result with ${constraint}` : 'Prove the statement';
  }

  if (/\b(solve|find)\b/.test(lower)) {
    const equation = text.match(/[A-Za-z0-9^_+\-*/().\s]+=\s*[A-Za-z0-9^_+\-*/().\s]+/);
    return equation ? `Solve ${compactExpression(equation[0]).slice(0, 32)}` : fallbackTitle(text);
  }

  return fallbackTitle(text);
};
