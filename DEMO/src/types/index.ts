export interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  thinking?: string;
  isStreaming?: boolean;
  isThinking?: boolean;
  modelName?: string;
  stats?: AssistantMessageStats;
  timestamp: number;
}

export interface AssistantMessageStats {
  tokenCount: number;
  elapsedSeconds: number;
  tokensPerSecond: number;
}

export interface Conversation {
  id: string;
  title: string;
  messages: Message[];
  createdAt: number;
  updatedAt: number;
}

export interface ApiResponse {
  response: string;
  error?: string;
}
