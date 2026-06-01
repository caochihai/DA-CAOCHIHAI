export interface ParsedModelResponse {
  thinking: string;
  content: string;
  isThinking?: boolean;
}

const CLOSE_THINK_TAG = /<\/think>/i;
const THINK_TAG = /<\/?think\b[^>]*>/gi;
const STREAM_THINK_TAG = /<\/?think\b[^>]*>/i;

const isCloseThinkTag = (tag: string) => tag.toLowerCase().startsWith('</');

export const parseModelResponse = (rawText: string): ParsedModelResponse => {
  let thinking = '';
  let content = '';
  let cursor = 0;
  let isInsideThink = false;

  Array.from(rawText.matchAll(THINK_TAG)).forEach((match) => {
    const tag = match[0];
    const index = match.index ?? 0;
    const textBeforeTag = rawText.slice(cursor, index);

    if (isInsideThink) {
      thinking += textBeforeTag;
    } else {
      content += textBeforeTag;
    }

    if (isCloseThinkTag(tag)) {
      isInsideThink = false;
    } else {
      isInsideThink = true;
    }

    cursor = index + tag.length;
  });

  if (isInsideThink) {
    thinking += rawText.slice(cursor);
  } else {
    content += rawText.slice(cursor);
  }

  return {
    thinking: thinking.trim(),
    content: content.trim(),
    isThinking: isInsideThink,
  };
};

const findPartialTagStart = (text: string, tag: string) => {
  const lowerText = text.toLowerCase();
  const lowerTag = tag.toLowerCase();
  const start = Math.max(0, lowerText.length - lowerTag.length + 1);

  for (let index = start; index < lowerText.length; index += 1) {
    const suffix = lowerText.slice(index);
    if (lowerTag.startsWith(suffix) || suffix.startsWith(lowerTag.slice(0, -1))) {
      return index;
    }
  }

  return -1;
};

export const createModelResponseStreamParser = () => {
  let buffer = '';
  let isInsideThink = false;
  let thinkingContent = '';
  let mainContent = '';

  const snapshot = (): ParsedModelResponse => ({
    thinking: thinkingContent.trim(),
    content: mainContent.trim(),
    isThinking: isInsideThink,
  });

  const getPartialTagStart = (...tags: string[]) => {
    const starts = tags
      .map((tag) => findPartialTagStart(buffer, tag))
      .filter((index) => index !== -1);

    return starts.length > 0 ? Math.min(...starts) : -1;
  };

  const flushOutsideThink = () => {
    const partialStart = getPartialTagStart('<think>', '</think>');
    if (partialStart === -1) {
      mainContent += buffer;
      buffer = '';
      return;
    }

    mainContent += buffer.slice(0, partialStart);
    buffer = buffer.slice(partialStart);
  };

  const flushInsideThink = () => {
    const partialStart = findPartialTagStart(buffer, '</think>');
    if (partialStart === -1) {
      thinkingContent += buffer;
      buffer = '';
      return;
    }

    thinkingContent += buffer.slice(0, partialStart);
    buffer = buffer.slice(partialStart);
  };

  const processChunk = (chunk: string): ParsedModelResponse => {
    buffer += chunk;

    while (buffer) {
      if (!isInsideThink) {
        const tagMatch = buffer.match(STREAM_THINK_TAG);

        if (!tagMatch || tagMatch.index === undefined) {
          flushOutsideThink();
          break;
        }

        mainContent += buffer.slice(0, tagMatch.index);
        buffer = buffer.slice(tagMatch.index + tagMatch[0].length);
        isInsideThink = !isCloseThinkTag(tagMatch[0]);
        continue;
      }

      const closeMatch = buffer.match(CLOSE_THINK_TAG);

      if (!closeMatch || closeMatch.index === undefined) {
        flushInsideThink();
        break;
      }

      thinkingContent += buffer.slice(0, closeMatch.index);
      buffer = buffer.slice(closeMatch.index + closeMatch[0].length);
      isInsideThink = false;
    }

    return {
      ...snapshot(),
      isThinking: isInsideThink,
    };
  };

  const finish = (): ParsedModelResponse => {
    if (isInsideThink) {
      thinkingContent += buffer;
    } else {
      mainContent += buffer;
    }

    buffer = '';
    return snapshot();
  };

  return {
    processChunk,
    finish,
  };
};
