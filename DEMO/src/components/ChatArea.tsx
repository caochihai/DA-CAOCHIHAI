import React from 'react';
import { Message } from '../types/index';
import { ChatMessage } from './ChatMessage';
import { Welcome } from './Welcome';
import '../styles/ChatArea.css';

interface ChatAreaProps {
  messages: Message[];
  sessionTitle: string;
  isLoading?: boolean;
  onMenuClick: () => void;
}

export const ChatArea: React.FC<ChatAreaProps> = ({
  messages,
  sessionTitle,
  isLoading = false,
  onMenuClick,
}) => {
  const messagesEndRef = React.useRef<HTMLDivElement>(null);
  const statusLabel = isLoading ? 'Thinking' : messages.length > 0 ? 'Complete' : 'Ready';

  React.useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  return (
    <div className="chat-area">
      <header className="chat-header">
        <button className="mobile-menu-btn" type="button" onClick={onMenuClick}>
          Menu
        </button>
        <div className="chat-title-group">
          <h1>{sessionTitle}</h1>
          <p>Concise step-by-step reasoning for arithmetic, algebra, and word problems.</p>
        </div>
        <div className={`chat-status ${isLoading ? 'thinking' : 'complete'}`}>
          <span className="status-dot" aria-hidden="true" />
          <span>{statusLabel}</span>
        </div>
      </header>
      <div className={`chat-progress ${isLoading ? 'active' : ''}`} aria-hidden="true">
        <span />
      </div>

      <div className="messages-container">
        {messages.length === 0 ? (
          <Welcome />
        ) : (
          messages.map((message) => <ChatMessage key={message.id} message={message} />)
        )}
        <div ref={messagesEndRef} />
      </div>
    </div>
  );
};
