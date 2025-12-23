
export interface TranscriptionEntry {
  role: 'user' | 'assistant';
  text: string;
  timestamp: Date;
  audioUrl?: string; // URL for downloading the generated audio
}

export enum ConnectionStatus {
  IDLE = 'IDLE',
  CONNECTING = 'CONNECTING',
  CONNECTED = 'CONNECTED',
  ERROR = 'ERROR'
}
