import React from 'react';
import '../styles/Welcome.css';

const samples = [
  'A store sells 24 notebooks at $8 each. What is the total revenue?',
  'Ana has 15 marbles, gives 4 away, then buys 7 more. How many does she have?',
  'A class has 32 students, and 3/8 are boys. How many boys are in the class?',
];

export const Welcome: React.FC = () => {
  return (
    <div className="welcome-container">
      <div className="welcome-mark">fx</div>
      <h2>Ready for the next math problem</h2>
      <p>Start a new session and enter a problem to get a concise, structured solution.</p>
      <div className="sample-list">
        {samples.map((sample) => (
          <div className="sample-item" key={sample}>
            {sample}
          </div>
        ))}
      </div>
    </div>
  );
};
