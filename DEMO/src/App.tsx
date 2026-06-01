import React from 'react';
import { Sidebar } from './components/Sidebar';
import { ChatArea } from './components/ChatArea';
import { ChatInput } from './components/ChatInput';
import { Message, Conversation } from './types/index';
import { chatApi, generateId, generateTitle } from './utils/api';
import { createModelResponseStreamParser } from './utils/modelResponse';
import { MATH_SYSTEM_PROMPT } from './config/mathConfig';
import './App.css';

const DEFAULT_MODEL_NAME = 'qwen3-gsm8k-q4';

const estimateTokens = (text: string) => Math.ceil(text.length / 3.5);

const createStats = (tokenCount: number, startTime: number) => {
  const elapsedSeconds = Math.max((Date.now() - startTime) / 1000, 0.1);

  return {
    tokenCount,
    elapsedSeconds,
    tokensPerSecond: tokenCount / elapsedSeconds,
  };
};

function App() {
  const [conversations, setConversations] = React.useState<Conversation[]>(() => {
    const saved = localStorage.getItem('conversations');
    if (!saved) return [];

    return (JSON.parse(saved) as Conversation[]).map((conversation) => {
      const firstUserMessage = conversation.messages.find((message) => message.role === 'user');
      return firstUserMessage
        ? { ...conversation, title: generateTitle(firstUserMessage.content) }
        : conversation;
    });
  });

  const [activeConversationId, setActiveConversationId] = React.useState<string | null>(null);
  const [isSidebarOpen, setIsSidebarOpen] = React.useState(false);
  const [isLoading, setIsLoading] = React.useState(false);

  const activeConversation = conversations.find(
    (conv) => conv.id === activeConversationId
  );

  const messages = activeConversation?.messages || [];
  const sessionTitle = activeConversation?.title || 'Math Studio';

  React.useEffect(() => {
    document.title = sessionTitle === 'Math Studio' ? 'Math Studio' : `${sessionTitle} - Math Studio`;
  }, [sessionTitle]);

  React.useEffect(() => {
    localStorage.setItem('conversations', JSON.stringify(conversations));
  }, [conversations]);

  React.useEffect(() => {
    localStorage.setItem('activeConversationId', activeConversationId || '');
  }, [activeConversationId]);

  const handleNewConversation = () => {
    const newConversation: Conversation = {
      id: generateId(),
      title: 'New Session',
      messages: [],
      createdAt: Date.now(),
      updatedAt: Date.now(),
    };
    setConversations([newConversation, ...conversations]);
    setActiveConversationId(newConversation.id);
    setIsSidebarOpen(false);
  };

  const handleSelectConversation = (id: string) => {
    setActiveConversationId(id);
  };

  const handleDeleteConversation = (id: string) => {
    setConversations(conversations.filter((conv) => conv.id !== id));
    if (activeConversationId === id) {
      const remaining = conversations.filter((conv) => conv.id !== id);
      setActiveConversationId(remaining.length > 0 ? remaining[0].id : null);
    }
  };

  const handleClearConversations = () => {
    setConversations([]);
    setActiveConversationId(null);
    localStorage.removeItem('conversations');
    localStorage.removeItem('activeConversationId');
  };

  const handleSendMessage = async (content: string) => {
    if (!activeConversation) return;

    const conversationId = activeConversationId;
    const assistantMessageId = generateId();
    const userMessage: Message = {
      id: generateId(),
      role: 'user',
      content,
      timestamp: Date.now(),
    };
    const assistantMessage: Message = {
      id: assistantMessageId,
      role: 'assistant',
      content: '',
      thinking: '',
      isStreaming: true,
      isThinking: false,
      modelName: DEFAULT_MODEL_NAME,
      timestamp: Date.now(),
    };

    const updatedConversations = conversations.map((conv) => {
      if (conv.id === activeConversationId) {
        return {
          ...conv,
          messages: [
            ...conv.messages,
            userMessage,
            assistantMessage,
          ],
          title: conv.messages.length === 0 ? generateTitle(content) : conv.title,
          updatedAt: Date.now(),
        };
      }
      return conv;
    });

    setConversations(updatedConversations);
    setIsLoading(true);

    try {
      const responseParser = createModelResponseStreamParser();
      const startTime = Date.now();
      let estimatedTokenCount = 0;
      let apiCompletionTokens: number | undefined;
      let modelName = DEFAULT_MODEL_NAME;
      let structuredThinking = '';

      await chatApi.sendMessageStream(content, MATH_SYSTEM_PROMPT, (chunk, metadata) => {
        const reasoningChunk = metadata?.reasoningChunk || '';
        if (chunk || reasoningChunk) {
          estimatedTokenCount += estimateTokens(`${reasoningChunk}${chunk}`);
        }

        if (metadata?.usage?.completion_tokens !== undefined) {
          apiCompletionTokens = metadata.usage.completion_tokens;
        }

        if (metadata?.modelName) {
          modelName = metadata.modelName;
        }

        const parsedResponse = responseParser.processChunk(chunk);
        if (reasoningChunk) {
          structuredThinking += reasoningChunk;
        }

        const visibleThinking = structuredThinking || parsedResponse.thinking;
        const tokenCount = apiCompletionTokens ?? estimatedTokenCount;

        setConversations((prevConversations) =>
          prevConversations.map((conv) => {
            if (conv.id === conversationId) {
              return {
                ...conv,
                messages: conv.messages.map((message) =>
                  message.id === assistantMessageId
                    ? {
                        ...message,
                        content: parsedResponse.content,
                        thinking: visibleThinking,
                        isStreaming: true,
                        isThinking: Boolean(reasoningChunk) || parsedResponse.isThinking,
                        modelName,
                        stats: createStats(tokenCount, startTime),
                      }
                    : message
                ),
                updatedAt: Date.now(),
              };
            }
            return conv;
          })
        );
      });

      const parsedResponse = responseParser.finish();
      const visibleThinking = structuredThinking || parsedResponse.thinking;
      const finalTokenCount = apiCompletionTokens ?? estimatedTokenCount;
      setConversations((prevConversations) =>
        prevConversations.map((conv) => {
          if (conv.id === conversationId) {
            return {
              ...conv,
              messages: conv.messages.map((message) =>
                message.id === assistantMessageId
                  ? {
                      ...message,
                      content: parsedResponse.content,
                      thinking: visibleThinking,
                      isStreaming: false,
                      isThinking: false,
                      modelName,
                      stats: createStats(finalTokenCount, startTime),
                    }
                  : message
              ),
              updatedAt: Date.now(),
            };
          }
          return conv;
        })
      );
    } catch (error) {
      console.error('Error sending message:', error);

      setConversations((prevConversations) =>
        prevConversations.map((conv) => {
          if (conv.id === conversationId) {
            return {
              ...conv,
              messages: conv.messages.map((message) =>
                message.id === assistantMessageId
                  ? {
                      ...message,
                      thinking: '',
                      isStreaming: false,
                      isThinking: false,
                      stats: undefined,
                      content: `API connection error: ${
                        error instanceof Error ? error.message : 'Unable to connect'
                      }.`,
                    }
                  : message
              ),
              updatedAt: Date.now(),
            };
          }
          return conv;
        })
      );
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="app">
      <Sidebar
        conversations={conversations}
        activeConversationId={activeConversationId}
        isOpen={isSidebarOpen}
        onSelectConversation={handleSelectConversation}
        onNewConversation={handleNewConversation}
        onDeleteConversation={handleDeleteConversation}
        onClearConversations={handleClearConversations}
        onClose={() => setIsSidebarOpen(false)}
      />
      <div className="main-container">
        <ChatArea
          messages={messages}
          sessionTitle={sessionTitle}
          isLoading={isLoading}
          onMenuClick={() => setIsSidebarOpen(true)}
        />
        {activeConversation && (
          <ChatInput onSend={handleSendMessage} disabled={isLoading} isLoading={isLoading} />
        )}
      </div>
    </div>
  );
}

export default App;
