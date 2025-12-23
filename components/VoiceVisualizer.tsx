
import React from 'react';

interface VoiceVisualizerProps {
  isSpeaking: boolean;
  isListening: boolean;
}

export const VoiceVisualizer: React.FC<VoiceVisualizerProps> = ({ isSpeaking, isListening }) => {
  return (
    <div className="flex items-center justify-center h-48 w-48 relative">
      {/* Background circles */}
      <div className={`absolute inset-0 rounded-full transition-all duration-700 bg-indigo-100 ${isSpeaking ? 'scale-125 opacity-40 pulse-ring' : 'scale-100 opacity-20'}`}></div>
      <div className={`absolute inset-4 rounded-full transition-all duration-500 bg-indigo-200 ${isListening ? 'scale-110 opacity-60' : 'scale-100 opacity-30'}`}></div>
      
      {/* Main Avatar Circle */}
      <div className="z-10 bg-gradient-to-br from-indigo-500 to-purple-600 rounded-full w-24 h-24 flex items-center justify-center shadow-xl transform transition-transform duration-300 hover:scale-105">
        {isSpeaking ? (
          <svg className="w-10 h-10 text-white animate-bounce" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 11a7 7 0 01-7 7m0 0a7 7 0 01-7-7m7 7v4m0 0H8m4 0h4m-4-8a3 3 0 01-3-3V5a3 3 0 116 0v6a3 3 0 01-3 3z" />
          </svg>
        ) : (
          <div className="w-10 h-10 rounded-full bg-white/20 flex items-center justify-center">
            <div className={`w-3 h-3 rounded-full bg-white transition-all ${isListening ? 'scale-150' : 'scale-100'}`}></div>
          </div>
        )}
      </div>
    </div>
  );
};
