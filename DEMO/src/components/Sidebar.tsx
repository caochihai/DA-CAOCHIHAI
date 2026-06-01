import React from 'react';
import { Conversation } from '../types/index';
import '../styles/Sidebar.css';

interface SidebarProps {
  conversations: Conversation[];
  activeConversationId: string | null;
  isOpen: boolean;
  onSelectConversation: (id: string) => void;
  onNewConversation: () => void;
  onDeleteConversation: (id: string) => void;
  onClearConversations: () => void;
  onClose: () => void;
}

const getTopicIcon = (title: string) => {
  const lower = title.toLowerCase();
  if (lower.includes('triangle') || lower.includes('geometry') || lower.includes('angle')) return 'G';
  if (lower.includes('prob') || lower.includes('chance')) return '%';
  if (lower.includes('graph') || lower.includes('function')) return 'f';
  return 'M';
};

const getDescription = (conversation: Conversation) => {
  const firstUserMessage = conversation.messages.find((message) => message.role === 'user');
  return firstUserMessage?.content || 'New math problem';
};

const formatTime = (timestamp: number) => {
  const date = new Date(timestamp);
  const today = new Date();
  const isToday = date.toDateString() === today.toDateString();

  if (isToday) {
    return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  }

  return date.toLocaleDateString([], { month: 'short', day: 'numeric' });
};

export const Sidebar: React.FC<SidebarProps> = ({
  conversations,
  activeConversationId,
  isOpen,
  onSelectConversation,
  onNewConversation,
  onDeleteConversation,
  onClearConversations,
  onClose,
}) => {
  const [query, setQuery] = React.useState('');
  const filteredConversations = conversations.filter((conversation) => {
    const searchable = `${conversation.title} ${getDescription(conversation)}`.toLowerCase();
    return searchable.includes(query.trim().toLowerCase());
  });

  const handleSelect = (id: string) => {
    onSelectConversation(id);
    onClose();
  };

  return (
    <>
      <button
        className={`sidebar-backdrop ${isOpen ? 'open' : ''}`}
        type="button"
        aria-label="Close sidebar"
        onClick={onClose}
      />
      <aside className={`sidebar ${isOpen ? 'open' : ''}`}>
        <div className="sidebar-header">
          <div className="sidebar-title">
            <span className="title-icon">fx</span>
            <span className="title-text">Math Studio</span>
          </div>
        </div>

        <label className="session-search">
          <span>Search</span>
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search sessions..."
          />
        </label>

        <div className="conversations-list">
          {filteredConversations.length === 0 ? (
            <p className="empty-message">No sessions yet</p>
          ) : (
            filteredConversations.map((conversation) => (
              <div
                key={conversation.id}
                className={`conversation-item ${
                  activeConversationId === conversation.id ? 'active' : ''
                }`}
                onClick={() => handleSelect(conversation.id)}
              >
                <span className="conversation-icon">{getTopicIcon(conversation.title)}</span>
                <div className="conversation-copy">
                  <div className="conversation-row">
                    <span className="conv-title">{conversation.title}</span>
                    <span className="conv-time">{formatTime(conversation.createdAt)}</span>
                  </div>
                  <span className="conv-description">{getDescription(conversation)}</span>
                </div>
                <button
                  className="delete-btn"
                  onClick={(event) => {
                    event.stopPropagation();
                    onDeleteConversation(conversation.id);
                  }}
                  title="Delete"
                  aria-label="Delete session"
                >
                  x
                </button>
              </div>
            ))
          )}
        </div>

        <div className="sidebar-footer">
          <button className="new-chat-btn" onClick={onNewConversation}>
            + New session
          </button>
          {conversations.length > 0 && (
            <button className="clear-chat-btn" onClick={onClearConversations}>
              Clear all
            </button>
          )}
        </div>
      </aside>
    </>
  );
};
