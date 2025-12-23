
import React, { useState, useEffect, useRef, useCallback } from 'react';
import { GoogleGenAI, Modality, LiveServerMessage } from '@google/genai';
import { VoiceVisualizer } from './components/VoiceVisualizer';
import { TranscriptionEntry, ConnectionStatus } from './types';
import { encode, decode, decodeAudioData, createWavBlob } from './services/audioUtils';

// --- Constants ---
const LIVE_MODEL = 'gemini-2.5-flash-native-audio-preview-09-2025';
const TTS_MODEL = 'gemini-2.5-flash-preview-tts';
const SAMPLE_RATE_IN = 16000;
const SAMPLE_RATE_OUT = 24000;
const MAX_RETRIES = 3;

interface Emotion {
  label: string;
  emoji: string;
  color: string;
  style: string;
  spontaneous: string;
}

const EMOTIONS: Emotion[] = [
  { 
    label: 'Natural', 
    emoji: '🎙️', 
    color: 'bg-slate-500', 
    style: 'con tu voz natural informativa, cercana y equilibrada',
    spontaneous: 'Dime un saludo natural y breve como "¡Hola! ¿Cómo va todo por allá?"'
  },
  { 
    label: 'Alegría', 
    emoji: '☀️', 
    color: 'bg-amber-400', 
    style: 'con muchísima alegría, entusiasmo y una energía caribeña desbordante',
    spontaneous: 'Di algo corto y alegre como "¡Ay qué emoción, me siento de maravilla hoy!"'
  },
  { 
    label: 'Cariño', 
    emoji: '❤️', 
    color: 'bg-pink-400', 
    style: 'con mucha dulzura, ternura, calidez y un tono meloso caribeño',
    spontaneous: 'Di algo muy tierno como "¡Ay mi amor, qué alegría saludarte, te envío un abrazo!"'
  },
  { 
    label: 'Picardía', 
    emoji: '😉', 
    color: 'bg-yellow-500', 
    style: 'con mucha picardía, gracia y ese tigueraje sano dominicano. Habla con viveza y chispa.',
    spontaneous: 'Di algo pícaro como "¡Ay Dios mío! Pero tú no eres fácil... dime a ver qué es lo que es."'
  },
  { 
    label: 'Sensualidad', 
    emoji: '✨', 
    color: 'bg-red-400', 
    style: 'con un tono sensual, suave, pausado y muy femenino. Una voz cálida y envolvente.',
    spontaneous: 'Di algo con un tono suave y sugerente como "Hola... me encanta que estemos hablando así..."'
  },
  { 
    label: 'Ironía', 
    emoji: '🤨', 
    color: 'bg-orange-400', 
    style: 'con un tono irónico, sutil y burlón dominicano.',
    spontaneous: 'Di algo irónico como "¡Qué cosa más buena! Como si uno no supiera ya por dónde viene la cosa..."'
  },
  { 
    label: 'Sarcasmo', 
    emoji: '🙄', 
    color: 'bg-slate-600', 
    style: 'con un tono sarcástico, mordaz y directo.',
    spontaneous: 'Di algo sarcástico como "¡Claro que sí! Porque tú eres el que más sabe de esto aquí, ¿verdad?"'
  },
  { 
    label: 'Sorpresa', 
    emoji: '😲', 
    color: 'bg-purple-400', 
    style: 'con un tono de total sorpresa, asombro y exclamaciones altas',
    spontaneous: 'Di algo sorprendida como "¡Wao! ¡Pero qué cosa más increíble, no me lo creo!"'
  },
  { 
    label: 'Pique', 
    emoji: '💢', 
    color: 'bg-rose-500', 
    style: 'con mucho enojo o pique dominicano, tajante y fuerte',
    spontaneous: 'Di algo con pique como "¡Oye! Pero eso sí que me dio un pique increíble, no te lo niego."'
  },
  { 
    label: 'Tristeza', 
    emoji: '🌧️', 
    color: 'bg-blue-400', 
    style: 'con un tono triste, melancólico, pausado y voz bajita',
    spontaneous: 'Ay... hoy me siento un chin bajita de nota, la verdad.'
  },
];

const App: React.FC = () => {
  const [status, setStatus] = useState<ConnectionStatus>(ConnectionStatus.IDLE);
  const [history, setHistory] = useState<TranscriptionEntry[]>([]);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [textInput, setTextInput] = useState('');
  const [isProcessingTTS, setIsProcessingTTS] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [isRetrying, setIsRetrying] = useState(false);
  
  const [attachedText, setAttachedText] = useState<string>('');
  const [attachedFileName, setAttachedFileName] = useState<string>('');
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [editingIdx, setEditingIdx] = useState<number | null>(null);
  const [editValue, setEditValue] = useState('');

  const inputAudioContextRef = useRef<AudioContext | null>(null);
  const outputAudioContextRef = useRef<AudioContext | null>(null);
  const nextStartTimeRef = useRef<number>(0);
  const sourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());
  const streamRef = useRef<MediaStream | null>(null);
  const sessionPromiseRef = useRef<Promise<any> | null>(null);
  const historyEndRef = useRef<HTMLDivElement>(null);

  const currentInputTranscription = useRef('');
  const currentOutputTranscription = useRef('');
  const currentTurnAudioChunks = useRef<Uint8Array[]>([]);

  const delay = (ms: number) => new Promise(res => setTimeout(res, ms));

  // Improved Exponential Backoff
  const wrapApiCall = async (fn: () => Promise<any>, retries = MAX_RETRIES): Promise<any> => {
    try {
      return await fn();
    } catch (error: any) {
      const isQuotaError = error.message?.includes('429') || error.status === 429 || error.message?.includes('quota');
      if (isQuotaError && retries > 0) {
        setIsRetrying(true);
        const waitTime = Math.pow(2, MAX_RETRIES - retries + 1) * 1500; // slightly longer base
        await delay(waitTime);
        return wrapApiCall(fn, retries - 1);
      }
      throw error;
    } finally {
      setIsRetrying(false);
    }
  };

  const resumeAudioContexts = useCallback(() => {
    if (outputAudioContextRef.current?.state === 'suspended') outputAudioContextRef.current.resume().catch(console.error);
    if (inputAudioContextRef.current?.state === 'suspended') inputAudioContextRef.current.resume().catch(console.error);
  }, []);

  const scrollToBottom = () => historyEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  useEffect(() => { scrollToBottom(); }, [history]);

  useEffect(() => {
    return () => {
      history.forEach(entry => { if (entry.audioUrl) URL.revokeObjectURL(entry.audioUrl); });
    };
  }, [history]);

  const initOutputContext = () => {
    if (!outputAudioContextRef.current) {
      outputAudioContextRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: SAMPLE_RATE_OUT });
    }
    resumeAudioContexts();
    return outputAudioContextRef.current;
  };

  const stopSession = useCallback(async () => {
    if (sessionPromiseRef.current) {
      try {
        const session = await sessionPromiseRef.current;
        session.close();
      } catch (e) { console.warn("Session cleanup failed", e); }
      sessionPromiseRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    sourcesRef.current.forEach(source => { try { source.stop(); } catch(e) {} });
    sourcesRef.current.clear();
    setStatus(ConnectionStatus.IDLE);
    setIsSpeaking(false);
    setIsListening(false);
  }, []);

  const playAudio = async (url: string) => {
    resumeAudioContexts();
    try {
      const ctx = initOutputContext();
      const response = await fetch(url);
      const arrayBuffer = await response.arrayBuffer();
      const audioBuffer = await ctx.decodeAudioData(arrayBuffer);
      const source = ctx.createBufferSource();
      source.buffer = audioBuffer;
      source.connect(ctx.destination);
      setIsSpeaking(true);
      source.onended = () => {
        sourcesRef.current.delete(source);
        if (sourcesRef.current.size === 0) setIsSpeaking(false);
      };
      source.start();
      sourcesRef.current.add(source);
    } catch (e) { console.error("Error playing audio", e); }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorMsg(null);
    setAttachedFileName(file.name);
    try {
      if (file.type === 'application/pdf') {
        const arrayBuffer = await file.arrayBuffer();
        const pdf = await (window as any).pdfjsLib.getDocument({ data: arrayBuffer }).promise;
        let text = '';
        for (let i = 1; i <= pdf.numPages; i++) {
          const page = await pdf.getPage(i);
          const content = await page.getTextContent();
          text += content.items.map((item: any) => item.str).join(' ') + '\n';
        }
        setAttachedText(text);
      } else if (file.type === 'application/vnd.openxmlformats-officedocument.wordprocessingml.document') {
        const arrayBuffer = await file.arrayBuffer();
        const result = await (window as any).mammoth.extractRawText({ arrayBuffer });
        setAttachedText(result.value);
      } else {
        const reader = new FileReader();
        reader.onload = (event) => setAttachedText(event.target?.result as string);
        reader.readAsText(file);
      }
    } catch (err) {
      setErrorMsg("No pude leer el archivo. Intenta con un PDF estándar.");
      clearAttachment();
    }
  };

  const clearAttachment = () => {
    setAttachedFileName('');
    setAttachedText('');
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const handleTTS = async (text: string, isReRead: boolean = false, emotion?: Emotion) => {
    if (isProcessingTTS || isRetrying) return; // Lock concurrency
    
    resumeAudioContexts();
    const manualText = text.trim() || textInput.trim();
    const contentToRead = attachedText.trim() || manualText;
    const isSpontaneous = !contentToRead && emotion;
    const isFromDoc = !!attachedText.trim() && !manualText;
    
    if (!contentToRead && !emotion) return;

    const wasListening = isListening;
    if (wasListening) setIsListening(false);

    try {
      setErrorMsg(null);
      setIsProcessingTTS(true);
      
      // FRESH INSTANCE
      const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });

      if (!isReRead && contentToRead) {
        setHistory(prev => [...prev, { 
          role: 'user', 
          text: isFromDoc ? `Documento cargado: ${attachedFileName}` : contentToRead, 
          timestamp: new Date() 
        }]);
        setTextInput('');
        if (isFromDoc) clearAttachment();
      }

      let instruction = '';
      if (isSpontaneous) {
        instruction = `Eres Renata, dominicana de 25 años. ${emotion.spontaneous} Acento dominicano auténtico y natural.`;
      } else {
        const prefix = isFromDoc ? `Contenido de documento: ` : ``;
        instruction = `Eres Renata, dominicana de 25 años. Lee esto ${emotion?.style || 'de forma cercana'}: "${prefix}${contentToRead}". Sé natural y auténtica.`;
      }

      const response = await wrapApiCall(() => ai.models.generateContent({
        model: TTS_MODEL,
        contents: [{ parts: [{ text: instruction }] }],
        config: {
          responseModalities: [Modality.AUDIO],
          speechConfig: {
            voiceConfig: { prebuiltVoiceConfig: { voiceName: 'Kore' } },
          },
        },
      }));

      const audioBase64 = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
      const responseText = response.text || (isSpontaneous ? `(Renata en modo ${emotion.label})` : (isFromDoc ? `Lectura de ${attachedFileName}` : contentToRead));
      
      if (audioBase64) {
        const ctx = initOutputContext();
        setIsSpeaking(true);
        const pcmData = decode(audioBase64);
        const wavBlob = createWavBlob(pcmData, SAMPLE_RATE_OUT);
        const audioUrl = URL.createObjectURL(wavBlob);

        setHistory(prev => [...prev, { role: 'assistant', text: responseText, timestamp: new Date(), audioUrl }]);

        nextStartTimeRef.current = Math.max(nextStartTimeRef.current, ctx.currentTime);
        const buffer = await decodeAudioData(pcmData, ctx, SAMPLE_RATE_OUT, 1);
        const source = ctx.createBufferSource();
        source.buffer = buffer;
        source.connect(ctx.destination);
        source.onended = () => {
          sourcesRef.current.delete(source);
          if (sourcesRef.current.size === 0) {
            setIsSpeaking(false);
            if (wasListening) setIsListening(true);
          }
        };
        source.start(nextStartTimeRef.current);
        nextStartTimeRef.current += buffer.duration;
        sourcesRef.current.add(source);
      }
    } catch (error: any) {
      console.error('TTS Error:', error);
      const isQuota = error.message?.includes('429') || error.message?.includes('quota');
      setErrorMsg(isQuota ? "¡Ay! Se me agotó el permiso de lectura momentáneo. Espera un poquito y dale otra vez." : "Renata tuvo un pequeño fallo técnico. Intenta de nuevo.");
      if (wasListening) setIsListening(true);
    } finally {
      setIsProcessingTTS(false);
    }
  };

  const startSession = async () => {
    resumeAudioContexts();
    try {
      setErrorMsg(null);
      setStatus(ConnectionStatus.CONNECTING);
      
      const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      inputAudioContextRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: SAMPLE_RATE_IN });
      outputAudioContextRef.current = initOutputContext();

      const sessionPromise = ai.live.connect({
        model: LIVE_MODEL,
        config: {
          responseModalities: [Modality.AUDIO],
          speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName: 'Kore' } } },
          systemInstruction: 'Eres Renata, una dominicana de 25 años. Voz cercana, informativa y muy agradable. Usa acento dominicano natural.',
          inputAudioTranscription: {},
          outputAudioTranscription: {},
        },
        callbacks: {
          onopen: () => {
            setStatus(ConnectionStatus.CONNECTED);
            setIsListening(true);
            const source = inputAudioContextRef.current!.createMediaStreamSource(stream);
            const scriptProcessor = inputAudioContextRef.current!.createScriptProcessor(4096, 1, 1);
            scriptProcessor.onaudioprocess = (e) => {
              if (!isListening) return;
              const inputData = e.inputBuffer.getChannelData(0);
              const int16 = new Int16Array(inputData.length);
              for (let i = 0; i < inputData.length; i++) int16[i] = inputData[i] * 32768;
              const pcmData = { data: encode(new Uint8Array(int16.buffer)), mimeType: 'audio/pcm;rate=16000' };
              sessionPromise.then((session) => session.sendRealtimeInput({ media: pcmData }));
            };
            source.connect(scriptProcessor);
            scriptProcessor.connect(inputAudioContextRef.current!.destination);
          },
          onmessage: async (message: LiveServerMessage) => {
            if (message.serverContent?.inputTranscription) currentInputTranscription.current += message.serverContent.inputTranscription.text;
            if (message.serverContent?.outputTranscription) {
              currentOutputTranscription.current += message.serverContent.outputTranscription.text;
              setIsSpeaking(true);
            }
            const audioDataBase64 = message.serverContent?.modelTurn?.parts[0]?.inlineData?.data;
            if (audioDataBase64) {
              const decodedData = decode(audioDataBase64);
              currentTurnAudioChunks.current.push(decodedData);
              const ctx = outputAudioContextRef.current!;
              nextStartTimeRef.current = Math.max(nextStartTimeRef.current, ctx.currentTime);
              const buffer = await decodeAudioData(decodedData, ctx, SAMPLE_RATE_OUT, 1);
              const source = ctx.createBufferSource();
              source.buffer = buffer;
              source.connect(ctx.destination);
              source.onended = () => {
                sourcesRef.current.delete(source);
                if (sourcesRef.current.size === 0) setIsSpeaking(false);
              };
              source.start(nextStartTimeRef.current);
              nextStartTimeRef.current += buffer.duration;
              sourcesRef.current.add(source);
            }
            if (message.serverContent?.turnComplete) {
              const userText = currentInputTranscription.current.trim();
              const aiText = currentOutputTranscription.current.trim();
              let audioUrl: string | undefined = undefined;
              if (currentTurnAudioChunks.current.length > 0) {
                const totalLength = currentTurnAudioChunks.current.reduce((acc, chunk) => acc + chunk.length, 0);
                const mergedPcm = new Uint8Array(totalLength);
                let offset = 0;
                for (const chunk of currentTurnAudioChunks.current) { mergedPcm.set(chunk, offset); offset += chunk.length; }
                const wavBlob = createWavBlob(mergedPcm, SAMPLE_RATE_OUT);
                audioUrl = URL.createObjectURL(wavBlob);
              }
              if (userText || aiText) {
                setHistory(prev => [
                  ...prev,
                  ...(userText ? [{ role: 'user', text: userText, timestamp: new Date() } as const] : []),
                  ...(aiText ? [{ role: 'assistant', text: aiText, timestamp: new Date(), audioUrl } as const] : []),
                ]);
              }
              currentInputTranscription.current = ''; currentOutputTranscription.current = ''; currentTurnAudioChunks.current = [];
            }
            if (message.serverContent?.interrupted) {
              sourcesRef.current.forEach(s => { try { s.stop(); } catch(e) {} });
              sourcesRef.current.clear();
              nextStartTimeRef.current = 0; setIsSpeaking(false); currentTurnAudioChunks.current = [];
            }
          },
          onerror: (e) => {
            console.error("Live session error", e);
            setStatus(ConnectionStatus.ERROR);
            setErrorMsg("Conexión perdida. Dale a reconectar si quieres hablar.");
            stopSession();
          },
          onclose: () => {
            setStatus(ConnectionStatus.IDLE);
            stopSession();
          }
        }
      });
      sessionPromiseRef.current = sessionPromise;
    } catch (error) {
      console.error("Mic Error", error);
      setStatus(ConnectionStatus.ERROR);
      setErrorMsg("No pude abrir el micrófono.");
    }
  };

  const startEdit = (idx: number, text: string) => { setEditingIdx(idx); setEditValue(text); };
  const saveEdit = (idx: number) => {
    if (!editValue.trim()) return;
    const newHistory = [...history];
    newHistory[idx] = { ...newHistory[idx], text: editValue };
    setHistory(newHistory); setEditingIdx(null); handleTTS(editValue, true);
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#fefcf8] text-slate-900" onClick={resumeAudioContexts}>
      <header className="bg-white/90 backdrop-blur-md border-b border-orange-100 px-4 md:px-6 py-4 flex items-center justify-between sticky top-0 z-20 shadow-sm">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 bg-gradient-to-tr from-orange-500 to-amber-400 rounded-2xl flex items-center justify-center shadow-lg shadow-orange-100">
            <svg className="w-6 h-6 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M14.828 14.828a4 4 0 01-5.656 0M9 10h.01M15 10h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
            </svg>
          </div>
          <div>
            <h1 className="text-xl font-bold text-slate-800 tracking-tight italic">Renata</h1>
            <p className="text-[10px] text-orange-600 font-bold uppercase tracking-widest flex items-center gap-1">Esencia Dominicana 🇩🇴</p>
          </div>
        </div>
        <div className={`flex items-center gap-1.5 px-3 py-1.5 rounded-full text-[10px] font-bold border uppercase tracking-tighter transition-all duration-300 ${status === ConnectionStatus.CONNECTED ? 'bg-green-50 text-green-600 border-green-100' : 'bg-slate-50 text-slate-500 border-slate-100'}`}>
           <div className={`w-2 h-2 rounded-full ${status === ConnectionStatus.CONNECTED ? 'bg-green-500 animate-pulse' : 'bg-slate-300'}`}></div>
           {status === ConnectionStatus.CONNECTED ? 'En vivo' : 'Lectura'}
        </div>
      </header>

      {errorMsg && (
        <div className="bg-rose-50 border-b border-rose-100 px-6 py-3 flex items-center justify-between animate-in slide-in-from-top duration-300">
          <p className="text-xs font-bold text-rose-600 flex items-center gap-2">
            <svg className="w-4 h-4 shrink-0" fill="currentColor" viewBox="0 0 20 20"><path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7 4a1 1 0 11-2 0 1 1 0 012 0zm-1-9a1 1 0 00-1 1v4a1 1 0 102 0V6a1 1 0 00-1-1z" clipRule="evenodd" /></svg>
            {errorMsg}
          </p>
          <button onClick={() => setErrorMsg(null)} className="text-rose-400 hover:text-rose-600 font-black text-[10px] uppercase ml-4">Cerrar</button>
        </div>
      )}

      <main className="flex-1 flex flex-col md:flex-row max-w-7xl mx-auto w-full p-4 md:p-6 gap-6 overflow-hidden">
        <div className="md:w-1/3 flex flex-col items-center justify-center bg-white rounded-[2.5rem] shadow-xl shadow-orange-50/50 border border-orange-50/50 p-8 space-y-6">
          <div className="text-center space-y-3">
            <h2 className="text-3xl font-black text-slate-800">¡Dime a ver! ✨</h2>
            <p className="text-slate-500 text-sm max-w-xs mx-auto leading-relaxed font-medium italic">
              {isRetrying ? "Saturación detectada: Reintentando..." : "Sube un archivo o escribe y elige una expresión."}
            </p>
          </div>
          <VoiceVisualizer isSpeaking={isSpeaking || isProcessingTTS} isListening={isListening && status === ConnectionStatus.CONNECTED} />
          <div className="w-full space-y-4">
            {status !== ConnectionStatus.CONNECTED ? (
              <button onClick={startSession} disabled={isProcessingTTS} className="w-full py-4 bg-gradient-to-r from-orange-500 to-amber-500 hover:from-orange-600 hover:to-amber-600 text-white rounded-[1.5rem] font-bold text-lg shadow-xl shadow-orange-100 transition-all flex items-center justify-center gap-2 active:scale-[0.98] disabled:opacity-50">
                Hablar con Renata
              </button>
            ) : (
              <button onClick={stopSession} className="w-full py-4 bg-rose-500 hover:bg-rose-600 text-white rounded-[1.5rem] font-bold text-lg shadow-xl shadow-rose-100 transition-all flex items-center justify-center gap-2 active:scale-[0.98]">
                Detener Conversación
              </button>
            )}
            <p className="text-[10px] text-center text-slate-400 font-black uppercase tracking-[0.15em]">Renata Vidal • 🇩🇴</p>
          </div>
        </div>

        <div className="flex-1 flex flex-col bg-white rounded-[2.5rem] shadow-xl shadow-slate-100 border border-slate-100/50 overflow-hidden min-h-[500px]">
          <div className="p-5 border-b border-slate-50 bg-slate-50/20 flex items-center justify-between">
            <h3 className="font-bold text-slate-600 flex items-center gap-2 text-sm">
              <span className={`w-2 h-2 rounded-full ${isSpeaking ? 'bg-orange-500 animate-ping' : 'bg-orange-200'}`}></span>
              Transmisión
            </h3>
            <button onClick={() => setHistory([])} className="text-[10px] font-black text-slate-400 hover:text-orange-500 uppercase tracking-widest">Limpiar</button>
          </div>
          
          <div className="flex-1 overflow-y-auto p-4 md:p-6 space-y-6 no-scrollbar">
            {history.length === 0 ? (
              <div className="h-full flex flex-col items-center justify-center text-slate-300 space-y-4 opacity-70">
                <p className="text-sm font-bold italic text-slate-400 text-center px-8">Escribe algo abajo o adjunta un PDF para que Renata lo lea.</p>
              </div>
            ) : (
              history.map((entry, idx) => (
                <div key={idx} className={`flex ${entry.role === 'user' ? 'justify-end' : 'justify-start'} animate-in fade-in slide-in-from-bottom-4 group`}>
                  <div className={`max-w-[90%] md:max-w-[85%] rounded-[1.8rem] px-5 py-4 shadow-sm relative ${entry.role === 'user' ? 'bg-slate-800 text-white rounded-tr-none' : 'bg-orange-50/70 text-slate-800 rounded-tl-none border border-orange-100/30'}`}>
                    <div className="flex items-center justify-between gap-6 mb-2">
                      <div className="flex items-center gap-2">
                        <span className={`text-[10px] font-black uppercase tracking-widest ${entry.role === 'user' ? 'text-orange-400' : 'text-orange-600'}`}>{entry.role === 'user' ? 'Tú' : 'Renata'}</span>
                      </div>
                      <div className="flex items-center gap-2">
                        {entry.audioUrl && (
                          <div className="flex items-center gap-1.5">
                             <button onClick={() => playAudio(entry.audioUrl!)} className={`flex items-center gap-1 px-2 py-1 rounded-full text-[9px] font-black transition-all border ${entry.role === 'user' ? 'bg-white/10 border-white/20 hover:bg-white/20 text-white' : 'bg-orange-500 border-orange-600 text-white hover:bg-orange-600'}`}>PLAY</button>
                             <a href={entry.audioUrl} download={`renata_${entry.timestamp.getTime()}.wav`} className={`flex items-center gap-1 px-2 py-1 rounded-full text-[9px] font-black transition-all border ${entry.role === 'user' ? 'bg-white/10 border-white/20 text-white' : 'bg-white border-orange-100 text-orange-600'}`}>BAJAR</a>
                          </div>
                        )}
                      </div>
                    </div>
                    {editingIdx === idx ? (
                      <div className="space-y-3">
                        <textarea value={editValue} onChange={(e) => setEditValue(e.target.value)} className="w-full bg-slate-700/50 border border-slate-600 rounded-xl p-3 text-sm text-white focus:outline-none min-h-[80px] resize-none" autoFocus />
                        <div className="flex items-center justify-end gap-2">
                          <button onClick={() => setEditingIdx(null)} className="px-3 py-1 text-[10px] font-bold text-white/60">CANCELAR</button>
                          <button onClick={() => saveEdit(idx)} className="px-4 py-1 text-[10px] font-black bg-orange-500 rounded-lg shadow-md active:scale-95">GUARDAR</button>
                        </div>
                      </div>
                    ) : (
                      <p className="text-sm leading-relaxed font-semibold italic whitespace-pre-wrap">{entry.text}</p>
                    )}
                  </div>
                </div>
              ))
            )}
            <div ref={historyEndRef} />
          </div>

          <div className="p-4 md:p-6 bg-white border-t border-slate-50 space-y-4">
            {attachedFileName && (
              <div className="flex items-center gap-2 bg-orange-50 border border-orange-100 rounded-xl px-3 py-2 animate-in slide-in-from-left-2">
                <div className="flex-1 min-w-0">
                  <p className="text-[10px] font-black text-orange-600 uppercase tracking-widest leading-none mb-1">Archivo cargado</p>
                  <p className="text-xs font-bold text-slate-700 truncate">{attachedFileName}</p>
                </div>
                <button onClick={clearAttachment} className="p-1 text-orange-400"><svg className="w-5 h-5" fill="currentColor" viewBox="0 0 20 20"><path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z" clipRule="evenodd" /></svg></button>
              </div>
            )}

            <div className="flex flex-col gap-2">
              <span className={`text-[10px] font-black uppercase tracking-widest transition-colors ${(textInput.trim() || attachedText.trim()) ? 'text-orange-500' : 'text-slate-400'}`}>
                {isRetrying ? 'Esperando cuota de Google... reintentando.' : (textInput.trim() || attachedText.trim()) ? '¿Con qué ánimo lo leo?' : 'Lectura rápida:'}
              </span>
              <div className="flex items-center gap-2 overflow-x-auto pb-2 no-scrollbar scroll-smooth">
                {EMOTIONS.map((emotion) => (
                  <button
                    key={emotion.label}
                    onClick={() => handleTTS('', false, emotion)}
                    disabled={isProcessingTTS || isRetrying}
                    className={`flex items-center gap-2 px-4 py-2.5 rounded-full text-[11px] font-bold text-white whitespace-nowrap transition-all shadow-md ${emotion.color} ${isProcessingTTS || isRetrying ? 'opacity-50 grayscale cursor-not-allowed' : 'hover:scale-105 active:scale-95'} ${(textInput.trim() || attachedText.trim()) && !isRetrying ? 'ring-2 ring-white ring-offset-2 ring-offset-orange-200 animate-pulse' : ''}`}
                  >
                    <span>{emotion.emoji}</span>
                    <span>{emotion.label}</span>
                  </button>
                ))}
              </div>
            </div>

            <div className="flex items-start gap-3 bg-slate-50/80 rounded-[1.8rem] p-1.5 md:p-2 pr-5 border border-slate-100 focus-within:border-orange-200 focus-within:bg-white transition-all shadow-inner relative">
              <input type="file" ref={fileInputRef} className="hidden" accept=".pdf,.docx,.txt" onChange={handleFileUpload} />
              <button onClick={() => fileInputRef.current?.click()} className="p-3 text-slate-400 hover:text-orange-500 mt-0.5" title="Sube un archivo">
                <svg className="w-6 h-6" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15.172 7l-6.586 6.586a2 2 0 102.828 2.828l6.414-6.586a4 4 0 00-5.656-5.656l-6.415 6.585a6 6 0 108.486 8.486L20.5 13" /></svg>
              </button>
              <div className="flex-1 flex items-end gap-2">
                <textarea
                  value={textInput}
                  onChange={(e) => setTextInput(e.target.value)}
                  onFocus={resumeAudioContexts}
                  placeholder={attachedFileName ? "Documento cargado..." : "Escribe aquí... (Enter para saltar línea)"}
                  className="flex-1 bg-transparent border-none focus:ring-0 text-sm py-3 px-2 text-slate-700 placeholder:text-slate-400 font-bold min-h-[48px] max-h-[150px] resize-none overflow-y-auto no-scrollbar"
                  disabled={isProcessingTTS || !!attachedFileName || isRetrying}
                  rows={1}
                />
                <button 
                  onClick={() => handleTTS(textInput)}
                  disabled={(!textInput.trim() && !attachedText.trim()) || isProcessingTTS || isRetrying} 
                  className="bg-gradient-to-r from-orange-500 to-amber-500 text-white p-3 md:p-3.5 rounded-full shadow-lg transition-all active:scale-90 disabled:opacity-30 mb-1"
                >
                  {isProcessingTTS || isRetrying ? (
                    <svg className="animate-spin h-5 w-5" viewBox="0 0 24 24"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none"></circle><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path></svg>
                  ) : (
                    <svg className="w-5 h-5" fill="currentColor" viewBox="0 0 24 24"><path d="M12 14c1.66 0 3-1.34 3-3V5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3z"/><path d="M17 11c0 2.76-2.24 5-5 5s-5-2.24-5-5H5c0 3.53 2.61 6.43 6 6.92V21h2v-3.08c3.39-.49 6-3.39 6-6.92h-2z"/></svg>
                  )}
                </button>
              </div>
            </div>
          </div>
        </div>
      </main>
      <footer className="py-6 px-4 text-center text-slate-400 text-[9px] font-black uppercase tracking-[0.2em] mt-auto">Renata AI • 🇩🇴</footer>
    </div>
  );
};

export default App;
